"""Build the Gate-1 item set for Idee 6 (validity check of point-in-time LLM scores).

Uses only text and pre-tau information. No CLZ return after tau is read.

Groups
  PUB_PRE      OSAP predictors (Cat.Signal == Predictor) published <= tau   -> positives
  PLACEBO_PRE  OSAP placebos published <= tau                               -> diagnostic
  PUB_POST     OSAP predictors published > tau ("foresight", diagnostic; uses no CLZ returns)
  RAND         random CLZ mined strategies with >= min_months in-sample      -> negatives
  SMOKE        10 further random CLZ strategies, disjoint from RAND, for the format smoke test only
  REL          100 further random CLZ strategies (separate RNG stream seed+1), disjoint from RAND and
               SMOKE, unlabelled; used only for the R3 prompt-reliability check
  MATCH        CLZ strategies that are exact (tier 1) or near-exact (tier 2) equivalents of OSAP
               predictors, from data/gate1/pub_to_clz_mapping.csv; only rows with verified == yes.
               Text in the CLZ template -> format-matched positives for the primary G1-A test.
               Mapped signalids are removed from RAND, SMOKE and REL.
  MNEG         matched negatives for G1-A (added 1 Dec 2026 after R1 showed that MATCH vs RAND is
               length-confounded): for each MATCH item, k random CLZ strategies with the same form and
               the same scaling variable in the same position (v2; v1 for inverted ratios such as
               "Market equity FYE to X"; v1 == v2 for growth rates), within +/-1 word (widened to +/-2,
               then any length if fewer than k), eligible in-sample, not mapped. Sets are written to
               data/gate1/matched_sets_tau<tau>.csv; a negative may serve several positives and may
               also be a RAND item (then it keeps its RAND row).

Text
  published / placebo : OSAP LongDescription (as written by OSAP)
  CLZ v1/v2           : "<v1 short> to <v2 short>"
  CLZ diff(v1)/lag(v2): "Change in <v1 short> scaled by lagged <v2 short>"
  (short names = Yan-Zheng 'shortername', the labels CLZ use in their own tables)

Usage
  python code/build_gate1_items.py --tau 1999 --n_rand 500 --seed 20261130
Writes data/gate1/items_tau<tau>.csv and a manifest with input hashes.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def clz_text(form, v1, v2):
    if form == "v1/v2":
        return f"{v1} to {v2}"
    if form == "diff(v1)/lag(v2)":
        return f"Change in {v1} scaled by lagged {v2}"
    raise ValueError(form)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--tau", type=int, default=1999)
    ap.add_argument("--n_rand", type=int, default=500)
    ap.add_argument("--n_smoke", type=int, default=10)
    ap.add_argument("--min_months", type=int, default=120)
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--n_rel", type=int, default=100)
    ap.add_argument("--mapping", default="data/gate1/pub_to_clz_mapping.csv")
    ap.add_argument("--allow_unverified", action="store_true", help="TEST ONLY: use mapping rows not marked verified")
    ap.add_argument("--k_neg", type=int, default=20, help="matched negatives per MATCH item")
    a = ap.parse_args()
    root = Path(a.root)

    f_doc = root / "data/raw/osap/SignalDoc.csv"
    f_sl = root / "out/signal_labels.csv"
    f_is = root / f"out/insample_stats_EW_tau{a.tau}.csv"
    f_yz = root / "data/raw/flex-mining_DataInput/Yan-Zheng-Compustat-Vars.xlsx"
    f_map = root / a.mapping

    # Published predictors and placebos -----------------------------------
    doc = pd.read_csv(f_doc)
    doc = doc[doc["Cat.Signal"].isin(["Predictor", "Placebo"])].copy()
    doc["text"] = doc["LongDescription"].astype(str).str.strip()
    doc["group"] = np.select(
        [(doc["Cat.Signal"] == "Predictor") & (doc["Year"] <= a.tau),
         (doc["Cat.Signal"] == "Placebo") & (doc["Year"] <= a.tau),
         (doc["Cat.Signal"] == "Predictor") & (doc["Year"] > a.tau)],
        ["PUB_PRE", "PLACEBO_PRE", "PUB_POST"], default="")
    doc = doc[doc["group"] != ""]
    pub = pd.DataFrame({
        "item_id": "osap_" + doc["Acronym"].astype(str),
        "group": doc["group"], "source": "OSAP", "text": doc["text"],
        "known_sign": pd.to_numeric(doc["Sign"], errors="coerce"),
        "year": doc["Year"], "signalid": np.nan, "signal_form": "",
    })

    # Random CLZ strategies (eligibility uses only in-sample month counts) --
    yz = pd.read_excel(f_yz)
    short = dict(zip(yz["acronym"].str.strip().str.lower(), yz["shortername"].astype(str).str.strip()))
    sl = pd.read_csv(f_sl)
    ins = pd.read_csv(f_is)
    elig = set(ins.loc[ins["n"] >= a.min_months, "signalid"])
    pool = sl[sl["signalid"].isin(elig)].sort_values("signalid").reset_index(drop=True)
    rng = np.random.default_rng(a.seed)
    draw = rng.choice(len(pool), size=a.n_rand + a.n_smoke, replace=False)
    sel = pool.iloc[draw].copy()
    sel["group"] = ["RAND"] * a.n_rand + ["SMOKE"] * a.n_smoke
    # REL: separate stream so that RAND and SMOKE stay identical to the 29 Nov draw
    rest = pool[~pool["signalid"].isin(sel["signalid"])].reset_index(drop=True)
    rng_rel = np.random.default_rng(a.seed + 1)
    rel = rest.iloc[rng_rel.choice(len(rest), size=a.n_rel, replace=False)].copy()
    rel["group"] = "REL"
    # MATCH: format-matched positives from the verified mapping
    mp = pd.read_csv(root / a.mapping)
    mp = mp[mp["signalid"].notna()]
    if not a.allow_unverified:
        mp = mp[mp["verified"].astype(str).str.strip().str.lower() == "yes"]
    match = sl[sl["signalid"].isin(mp["signalid"].astype(int))].copy()
    match["group"] = "MATCH"
    sel = pd.concat([sel, rel], ignore_index=True)
    dropped = sel.loc[sel["signalid"].isin(match["signalid"]), ["signalid", "group"]]
    sel = pd.concat([sel[~sel["signalid"].isin(match["signalid"])], match], ignore_index=True)
    sel["text"] = [clz_text(f, short[v1.lower()], short[v2.lower()])
                   for f, v1, v2 in zip(sel["signal_form"], sel["v1"], sel["v2"])]
    msign = dict(zip(mp["signalid"].astype(int), mp["clz_sign"]))
    myear = dict(zip(mp["signalid"].astype(int), mp["year"]))
    macr = dict(zip(mp["signalid"].astype(int), mp["acronym"]))
    sid = sel["signalid"].astype(int)
    rnd = pd.DataFrame({
        "item_id": "clz_" + sid.astype(str),
        "group": sel["group"].values, "source": "CLZ", "text": sel["text"].values,
        "known_sign": sid.map(msign).values, "year": sid.map(myear).values,
        "signalid": sid.values, "signal_form": sel["signal_form"].values,
        "osap_match": sid.map(macr).values,
    })

    # MNEG: matched negatives ----------------------------------------------
    rng_m = np.random.default_rng(a.seed + 2)
    cand = pool[~pool["signalid"].isin(mp["signalid"].astype(int))].copy()
    cand["v1l"], cand["v2l"] = cand["v1"].str.lower(), cand["v2"].str.lower()
    cand["text"] = [clz_text(f, short[x.lower()], short[y.lower()])
                    for f, x, y in zip(cand["signal_form"], cand["v1"], cand["v2"])]
    cand["n_words"] = cand["text"].str.split().str.len()
    inv = dict(zip(mp["signalid"].astype(int), mp["inverted"]))
    sets, neg_rows = [], []
    for _, r in rnd[rnd["group"] == "MATCH"].iterrows():
        row = sl[sl["signalid"] == r["signalid"]].iloc[0]
        v1, v2, f = row["v1"].lower(), row["v2"].lower(), row["signal_form"]
        if v1 == v2:
            c, anchor = cand[(cand.signal_form == f) & (cand.v1l == cand.v2l)], "v1==v2"
        elif str(inv.get(int(r["signalid"]), 0)) in ("1", "1.0"):
            c, anchor = cand[(cand.signal_form == f) & (cand.v1l == v1) & (cand.v2l != cand.v1l)], f"v1={v1}"
        else:
            c, anchor = cand[(cand.signal_form == f) & (cand.v2l == v2) & (cand.v2l != cand.v1l)], f"v2={v2}"
        nw = len(r["text"].split())
        for tol in (1, 2, 99):
            cc = c[(c["n_words"] - nw).abs() <= tol]
            if len(cc) >= a.k_neg:
                break
        take = cc.sort_values("signalid").iloc[rng_m.choice(len(cc), size=min(a.k_neg, len(cc)), replace=False)]
        for sid_n, txt, nwn in zip(take["signalid"], take["text"], take["n_words"]):
            sets.append({"pos_item": r["item_id"], "neg_item": f"clz_{int(sid_n)}", "anchor": anchor,
                         "len_tol": tol, "pos_words": nw, "neg_words": int(nwn)})
            neg_rows.append({"item_id": f"clz_{int(sid_n)}", "group": "MNEG", "source": "CLZ", "text": txt,
                             "known_sign": np.nan, "year": np.nan, "signalid": int(sid_n),
                             "signal_form": f, "osap_match": np.nan})
    mneg = pd.DataFrame(neg_rows).drop_duplicates("item_id")
    mneg = mneg[~mneg["item_id"].isin(rnd["item_id"])]  # already present (e.g. in RAND): keep that row
    pd.DataFrame(sets).to_csv(root / f"data/gate1/matched_sets_tau{a.tau}.csv", index=False)

    items = pd.concat([pub, rnd, mneg], ignore_index=True)
    items["n_words"] = items["text"].str.split().str.len()
    assert items["item_id"].is_unique
    out = root / "data/gate1"
    out.mkdir(parents=True, exist_ok=True)
    f_out = out / f"items_tau{a.tau}.csv"
    items.to_csv(f_out, index=False)

    man = {"tau": a.tau, "seed": a.seed, "n_rand": a.n_rand, "n_smoke": a.n_smoke,
           "min_months": a.min_months,
           "inputs": {str(p.relative_to(root)): sha(p) for p in [f_doc, f_sl, f_is, f_yz, f_map]},
           "n_rel": a.n_rel, "allow_unverified": a.allow_unverified,
           "removed_from_random_groups_because_mapped": dropped.astype(str).values.tolist(),
           "output_sha256": sha(f_out),
           "counts": items["group"].value_counts().to_dict()}
    (out / f"items_tau{a.tau}_manifest.json").write_text(json.dumps(man, indent=2))
    print(json.dumps(man["counts"], indent=1))
    print(items.groupby("group")["n_words"].describe().round(1).to_string())


if __name__ == "__main__":
    main()
