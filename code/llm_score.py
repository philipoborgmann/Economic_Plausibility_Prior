"""Score Gate-1 items with a local ChronoGPT checkpoint (Idee 6).

Two modes
  instruct : token-probability answers to frozen Yes/No and Higher/Lower prompts
             (ChronoGPT-Instruct). Score = log P(positive answer) - log P(negative answer)
             at the first response token, summed over spelling variants. A content-free
             item ("N/A") is scored with every prompt for contextual calibration.
  base     : familiarity control (ChronoGPT base). Mean token log-likelihood of the item
             text after a fixed neutral prefix.

No generated text is used, so results are deterministic given weights and dtype.

Usage (GPU server)
  python code/llm_score.py --mode instruct \
      --model_dir data/raw/chrono-gpt-instruct-v1-19991231 \
      --items data/gate1/items_tau1999.csv --out out/gate1/scores_instruct_1999.csv
  python code/llm_score.py --mode base \
      --model_dir data/raw/chrono-gpt-v1-19991231 \
      --items data/gate1/items_tau1999.csv --out out/gate1/scores_base_1999.csv
Options: --device cuda|cpu  --batch 16  --groups SMOKE (subset)  --limit N

The tokenizer is tiktoken "gpt2". Offline machines: pre-download it once and set
TIKTOKEN_CACHE_DIR.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import platform
import time
from pathlib import Path

import torch  # only torch + tiktoken: no pandas/numpy (blocked by application control on some machines)

PROMPT_VERSION = "gate1-v1-DRAFT"  # v1: 2 wordings x 2 orders; single-token answers (1 Dec 2026)

SYSTEM = ("You are ChronoGPT, a large language model trained by ManelaLab at WashU.\n"
          "    Below is an instruction that describes a task.\n"
          "    Write a response that appropriately completes the request.")
# identical to extract_response() in ChronoGPT_instruct.py (incl. its indentation)

_P1 = ("Consider the following stock characteristic computed from company financial statements: "
       "{text}. Is this characteristic likely to reliably predict differences in future stock returns "
       "across companies? Answer {opts}.")
_P2 = ("An investor sorts stocks each year on this accounting signal: {text}. Would you expect the "
       "sort to produce a reliable difference in later stock returns? Answer {opts}.")
_D1 = ("Consider the stock characteristic: {text}. Do firms with a high value of this characteristic "
       "earn {hl} future stock returns than firms with a low value? Answer with one word: {opts}.")
_D2 = ("Accounting signal: {text}. Compared with firms with low values of this signal, do firms with "
       "high values earn {hl} average stock returns over the following year? Answer with one word: {opts}.")


def _mk(t, **kw):
    return t.replace("{opts}", kw["opts"]).replace("{hl}", kw.get("hl", ""))


# 2 wordings x 2 option orders per question (a = positive option first, b = negative first).
# The order-balanced score per wording is the mean of a and b, which cancels first-option bias.
PROMPTS = {
    "P1a": ("plaus", _mk(_P1, opts="Yes or No")),
    "P1b": ("plaus", _mk(_P1, opts="No or Yes")),
    "P2a": ("plaus", _mk(_P2, opts="Yes or No")),
    "P2b": ("plaus", _mk(_P2, opts="No or Yes")),
    "D1a": ("dir", _mk(_D1, hl="higher or lower", opts="Higher or Lower")),
    "D1b": ("dir", _mk(_D1, hl="lower or higher", opts="Lower or Higher")),
    "D2a": ("dir", _mk(_D2, hl="higher or lower", opts="Higher or Lower")),
    "D2b": ("dir", _mk(_D2, hl="lower or higher", opts="Lower or Higher")),
}
# Only variants that are ONE GPT-2 token are scored (multi-token words would be scored by
# their first piece, e.g. "Higher" = "H"+"igher"). Dropped variants are listed in the log.
ANSWERS = {"plaus": (["Yes", " Yes", "yes", " yes", "YES"], ["No", " No", "no", " no", "NO"]),
           "dir": (["Higher", " Higher", "higher", " higher", "High", " High", "high", " high"],
                   ["Lower", " Lower", "lower", " lower", "Low", " Low", "low", " low"])}
CONTENT_FREE = "N/A"
BASE_PREFIX = "Accounting signal: "
EOT = 50256


def fmt_instruct(instr):
    return f"\n\n### Instruction:\n{SYSTEM}\n{instr}\n\n### Input:\n### Response:\n"


def load_model(model_dir, mode, device, dtype, random_init=False, null_seed=12345):
    md = Path(model_dir)
    src = md / ("ChronoGPT_instruct.py" if mode == "instruct" else "ChronoGPT_inference.py")
    spec = importlib.util.spec_from_file_location("chrono_src", src)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = torch.load(md / "config.pt", map_location="cpu")
    model = mod.ChronoGPT(**cfg)
    if random_init:  # R1 null-model check: same architecture and tokenizer, no knowledge
        g = torch.Generator().manual_seed(null_seed)
        with torch.no_grad():
            for p_ in model.parameters():
                p_.normal_(0.0, 0.02, generator=g)
    else:
        sd = torch.load(md / "pytorch_model.bin", map_location="cpu", mmap=True, weights_only=True)
        model.load_state_dict(sd, strict=True)
        del sd
    model = model.to(dtype).to(device).eval()
    return model, cfg


def single_token_ids(enc, variants):
    ids, dropped = set(), []
    for v in variants:
        t = enc.encode(v)
        if len(t) == 1:
            ids.add(t[0])
        else:
            dropped.append(v)
    if not ids:
        raise ValueError(f"no single-token answer variant among {variants}")
    return sorted(ids), dropped


@torch.inference_mode()
def forward_logprobs(model, batch_ids, positions, device):
    """Log-probs over the vocabulary, only at the requested positions per row.

    Right padding with EOT: causal attention leaves all real positions exact.
    Returns a list (one tensor [len(positions[b]), vocab] per row) on CPU.
    """
    L = max(len(x) for x in batch_ids)
    x = torch.full((len(batch_ids), L), EOT, dtype=torch.long)
    for i, s in enumerate(batch_ids):
        x[i, :len(s)] = torch.tensor(s)
    out = model(x.to(device))
    logits = out[0] if isinstance(out, tuple) else out
    return [logits[b, pos].float().log_softmax(-1).cpu() for b, pos in enumerate(positions)]


def run_instruct(model, enc, items, device, batch):
    rows, jobs = [], []
    tok = {q: (single_token_ids(enc, p), single_token_ids(enc, n)) for q, (p, n) in ANSWERS.items()}
    pos_neg = {q: (tp[0], tn[0]) for q, (tp, tn) in tok.items()}
    texts = [("__content_free__", CONTENT_FREE)] + [(r["item_id"], r["text"]) for r in items]
    for pid, (q, tmpl) in PROMPTS.items():
        for iid, text in texts:
            ids = enc.encode(fmt_instruct(tmpl.format(text=text)), allowed_special={"<|endoftext|>"})
            jobs.append((iid, pid, q, ids))
    jobs.sort(key=lambda j: len(j[3]))  # length bucketing
    for k in range(0, len(jobs), batch):
        chunk = jobs[k:k + batch]
        lp = forward_logprobs(model, [j[3] for j in chunk], [[len(j[3]) - 1] for j in chunk], device)
        for b, (iid, pid, q, ids) in enumerate(chunk):
            last = lp[b][0]
            pi, ni = pos_neg[q]
            lpos = torch.logsumexp(last[pi], 0).item()
            lneg = torch.logsumexp(last[ni], 0).item()
            top = last.topk(5)
            rows.append({"item_id": iid, "prompt_id": pid, "question": q,
                         "lp_pos": lpos, "lp_neg": lneg, "logodds_raw": lpos - lneg,
                         "mass_pos_neg": math.exp(lpos) + math.exp(lneg),
                         "top5": "|".join(enc.decode([int(t)]) for t in top.indices),
                         "n_tokens": len(ids)})
        print(f"\r{min(k + batch, len(jobs))}/{len(jobs)}", end="", flush=True)
    print()
    cf = {r["prompt_id"]: r["logodds_raw"] for r in rows if r["item_id"] == "__content_free__"}
    for r in rows:
        r["logodds_cal"] = r["logodds_raw"] - cf[r["prompt_id"]]
    meta = {"answer_token_ids": {q: {"pos": tp[0], "neg": tn[0],
                                     "dropped_multitoken": tp[1] + tn[1]} for q, (tp, tn) in tok.items()}}
    return rows, meta


def run_base(model, enc, items, device, batch):
    pre = enc.encode(BASE_PREFIX)
    jobs = []
    for iid, text in [(r["item_id"], r["text"]) for r in items]:
        t = enc.encode(text)
        jobs.append((iid, pre + t, len(pre), len(t)))
    jobs.sort(key=lambda j: len(j[1]))
    rows = []
    for k in range(0, len(jobs), batch):
        chunk = jobs[k:k + batch]
        pos = [list(range(j[2] - 1, j[2] - 1 + j[3])) for j in chunk]
        lp = forward_logprobs(model, [j[1] for j in chunk], pos, device)
        for b, (iid, ids, npre, nt) in enumerate(chunk):
            tgt = torch.tensor(ids[npre:])
            pred = lp[b]
            ll = pred.gather(1, tgt[:, None]).squeeze(1)
            rows.append({"item_id": iid, "sum_ll": ll.sum().item(), "mean_ll": ll.mean().item(),
                         "n_text_tokens": nt})
        print(f"\r{min(k + batch, len(jobs))}/{len(jobs)}", end="", flush=True)
    print()
    return rows, {"base_prefix": BASE_PREFIX}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["instruct", "base"], required=True)
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--groups", default="", help="comma list, e.g. SMOKE; default all")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--random_init", action="store_true",
                    help="R1 null-model check: random weights instead of the checkpoint")
    ap.add_argument("--null_seed", type=int, default=12345, help="seed for --random_init (R1 uses several)")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = torch default)")
    ap.add_argument("--hash_weights", action="store_true", help="sha256 of weights (slow)")
    a = ap.parse_args()

    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    with open(a.items, newline="", encoding="utf-8") as f:
        items = list(csv.DictReader(f))
    if a.groups:
        keep = set(a.groups.split(","))
        items = [r for r in items if r["group"] in keep]
    if a.limit:
        items = items[:a.limit]
    torch.manual_seed(0)
    if a.threads:
        torch.set_num_threads(a.threads)
    t0 = time.time()
    model, cfg = load_model(a.model_dir, a.mode, a.device, getattr(torch, a.dtype), a.random_init, a.null_seed)
    t_load = time.time() - t0
    fn = run_instruct if a.mode == "instruct" else run_base
    df, meta = fn(model, enc, items, a.device, a.batch)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(df[0].keys()))
        w.writeheader()
        w.writerows(df)
    wpath = Path(a.model_dir) / "pytorch_model.bin"
    log = {"mode": a.mode, "model_dir": str(a.model_dir), "config": cfg,
           "prompt_version": PROMPT_VERSION, "random_init": a.random_init, "null_seed": a.null_seed if a.random_init else None,
           "torch_threads": torch.get_num_threads(), "prompts": PROMPTS if a.mode == "instruct" else None,
           "items_file": a.items, "items_sha256": hashlib.sha256(Path(a.items).read_bytes()).hexdigest(),
           "n_items": len(items), "groups": a.groups or "all", "device": a.device, "dtype": a.dtype,
           "torch": torch.__version__, "python": platform.python_version(),
           "weights_bytes": wpath.stat().st_size,
           "weights_sha256": (hashlib.sha256(wpath.read_bytes()).hexdigest() if a.hash_weights else None),
           "seconds_load": round(t_load, 1), "seconds_total": round(time.time() - t0, 1), **meta}
    out.with_suffix(".log.json").write_text(json.dumps(log, indent=2, default=str))
    print(f"wrote {out} ({len(df)} rows) in {log['seconds_total']} s")


if __name__ == "__main__":
    main()
