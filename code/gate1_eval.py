"""Evaluate Gate 1 (Idee 6) from scored items. Decision rules come from PREREG_gate1.md.

Primary  G1-A  matched concordance: for each MATCH item, share of its matched negatives
               (data/gate1/matched_sets_tau<tau>.csv: same form, same scaling variable, +/-1 word)
               with a lower plausibility score (ties 0.5); C = mean over MATCH items.
               PASS if C >= 0.60 and one-sided bootstrap p(C <= 0.5) < 0.05
               (bootstrap over positives, and over negatives within each positive).
               Unmatched MATCH vs RAND AUC is reported as a diagnostic only (length-confounded, see R1).
Secondary G1-B direction accuracy on MATCH: share with sign(D) == clz_sign (OSAP sign, flipped
               when the CLZ ratio is the inverse), one-sided exact binomial test vs 0.5.
Diagnostics (no decision): MATCH split pre-tau / post-tau; AUC by prompt;
               PUB_PRE vs RAND (format-confounded, shown for comparison only), PUB_PRE vs RAND with
               <= 6 words, PUB_PRE vs PLACEBO_PRE; logit with log(n_words) [+ base familiarity];
               answer-token mass. Prerequisites: R1 null-model check and R3 (rel_eval.py).

Usage
  python code/gate1_eval.py --items data/gate1/items_tau1999.csv \
      --instruct out/gate1/scores_instruct_1999.csv [--base out/gate1/scores_base_1999.csv]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

AUC_MIN, ALPHA, B = 0.60, 0.05, 5000


def boot_auc(y, s, rng, b=B):
    y, s = np.asarray(y), np.asarray(s)
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    out = np.empty(b)
    for k in range(b):
        j = np.r_[rng.choice(i1, len(i1)), rng.choice(i0, len(i0))]
        out[k] = roc_auc_score(y[j], s[j])
    return out


def auc_block(df, pos, neg, col, rng):
    d = df[df.group.isin([pos, neg])]
    y = (d.group == pos).astype(int).values
    if y.sum() == 0 or y.sum() == len(y):
        return None
    a = roc_auc_score(y, d[col])
    bs = boot_auc(y, d[col].values, rng)
    return {"pos": pos, "neg": neg, "n_pos": int(y.sum()), "n_neg": int(len(y) - y.sum()),
            "auc": round(a, 4), "ci90": [round(np.quantile(bs, .05), 4), round(np.quantile(bs, .95), 4)],
            "p_le_half": round(float((bs <= 0.5).mean()), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--instruct", required=True)
    ap.add_argument("--base", default="")
    ap.add_argument("--score", default="logodds_cal", choices=["logodds_cal", "logodds_raw"])
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="")
    ap.add_argument("--sets", default="", help="matched sets csv (default: data/gate1/matched_sets_tau<tau>.csv next to items)")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    it = pd.read_csv(a.items)
    sc = pd.read_csv(a.instruct)
    sc = sc[sc.item_id != "__content_free__"]
    wide = sc.pivot_table(index="item_id", columns="prompt_id", values=a.score)
    df = it.set_index("item_id").join(wide, how="inner")
    pcols = [c for c in wide.columns if c.startswith("P")]
    dcols = [c for c in wide.columns if c.startswith("D")]
    z = lambda c: (df[c] - df[c].mean()) / df[c].std()
    df["P"] = np.mean([z(c) for c in pcols], axis=0)      # standardise each prompt, then average
    df["D"] = df[dcols].mean(axis=1)                        # sign matters: keep raw log-odds
    df = df.reset_index()
    R = {"score": a.score, "n_by_group": df.group.value_counts().to_dict()}

    # G1-A: matched concordance
    f_sets = a.sets or str(Path(a.items).with_name(Path(a.items).name.replace("items_", "matched_sets_")))
    ms = pd.read_csv(f_sets)
    P = df.set_index("item_id")["P"]
    ms = ms[ms.pos_item.isin(P.index) & ms.neg_item.isin(P.index)]
    per = {}
    for pos, g in ms.groupby("pos_item"):
        d_ = P[pos] - P.loc[g.neg_item].values
        per[pos] = (d_ > 0).astype(float) + 0.5 * (d_ == 0)
    c_i = pd.Series({k: v.mean() for k, v in per.items()})
    keys = list(per)
    bs = np.empty(B)
    for b in range(B):
        ks = rng.choice(len(keys), len(keys))
        bs[b] = np.mean([rng.choice(per[keys[k]], len(per[keys[k]])).mean() for k in ks])
    C = float(c_i.mean())
    R["G1A"] = {"stat": "matched concordance", "n_pos": int(len(c_i)), "n_pairs": int(len(ms)),
                "C": round(C, 4), "ci90": [round(np.quantile(bs, .05), 4), round(np.quantile(bs, .95), 4)],
                "p_le_half": round(float((bs <= 0.5).mean()), 4),
                "pass": bool(C >= AUC_MIN and (bs <= 0.5).mean() < ALPHA),
                "per_positive": c_i.round(3).to_dict()}
    yr = df.set_index("item_id")["year"]
    tau_ = int(df.loc[df.group == "PUB_PRE", "year"].max()) if (df.group == "PUB_PRE").any() else 1999
    R["G1A_pre_tau_C"] = round(float(c_i[[k for k in c_i.index if yr[k] <= tau_]].mean()), 4)
    R["G1A_post_tau_C"] = round(float(c_i[[k for k in c_i.index if yr[k] > tau_]].mean()), 4)
    R["MATCH_vs_RAND_unmatched_diagnostic"] = auc_block(df, "MATCH", "RAND", "P", rng)

    # G1-B
    d = df[(df.group == "MATCH") & df.known_sign.isin([1, -1])]
    hit = int((np.sign(d["D"]) == d["known_sign"]).sum())
    bt = binomtest(hit, len(d), 0.5, alternative="greater")
    R["G1B"] = {"n": len(d), "hits": hit, "accuracy": round(hit / max(len(d), 1), 4),
                "p_one_sided": round(bt.pvalue, 4), "share_pred_higher": round(float((d["D"] > 0).mean()), 4),
                "share_true_plus": round(float((d["known_sign"] > 0).mean()), 4)}

    # Diagnostics
    R["auc_by_prompt"] = {c: auc_block(df, "MATCH", "RAND", c, rng)["auc"] for c in pcols}
    tau = int(df.loc[df.group == "PUB_PRE", "year"].max()) if (df.group == "PUB_PRE").any() else 1999
    R["PUB_PRE_vs_RAND_format_confounded"] = auc_block(df, "PUB_PRE", "RAND", "P", rng)
    short = df[(df.group == "PUB_PRE") | ((df.group == "RAND") & (df.n_words <= 6))]
    R["PUB_PRE_vs_RAND_le6words"] = auc_block(short, "PUB_PRE", "RAND", "P", rng)
    R["PUB_PRE_vs_PLACEBO"] = auc_block(df, "PUB_PRE", "PLACEBO_PRE", "P", rng)
    R["PUB_POST_vs_RAND"] = auc_block(df, "PUB_POST", "RAND", "P", rng)
    R["answer_mass_median"] = sc.groupby("prompt_id")["mass_pos_neg"].median().round(3).to_dict()
    try:
        import statsmodels.api as sm
        dd = df[df.group.isin(["MATCH", "RAND"])].copy()
        dd["y"] = (dd.group == "MATCH").astype(int)
        dd["log_words"] = np.log(dd["n_words"])
        X = ["P", "log_words"]
        if a.base:
            b = pd.read_csv(a.base)[["item_id", "mean_ll"]]
            dd = dd.merge(b, on="item_id", how="left")
            X.append("mean_ll")
        m = sm.Logit(dd["y"], sm.add_constant(dd[X])).fit(disp=0)
        R["logit_controls"] = {k: {"coef": round(m.params[k], 4), "z": round(m.tvalues[k], 2)} for k in X}
    except Exception as e:  # noqa: BLE001
        R["logit_controls"] = f"skipped: {e}"

    txt = json.dumps(R, indent=2, default=str)
    print(txt)
    out = Path(a.out or Path(a.instruct).with_name("gate1_result.json"))
    out.write_text(txt)


if __name__ == "__main__":
    main()
