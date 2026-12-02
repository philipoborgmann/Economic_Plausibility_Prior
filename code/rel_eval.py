"""R3 prompt-reliability check (Idee 6). Runs on the unlabelled REL items only.

For each question (plaus, dir):
  per prompt: z-score of logodds_cal across REL items
  wording score W1 = mean(z(x1a), z(x1b)), W2 = mean(z(x2a), z(x2b))   (order-balanced)
  reliability = Spearman(W1, W2), bootstrap 90% CI over items
  order consistency = Spearman(x_a, x_b) within each wording
  answer mass = median P(pos) + P(neg) per prompt

Proposed rule (PREREG_gate1_DRAFT.md, R3): a question is usable only if Spearman(W1, W2) >= 0.5
AND it exceeds the same statistic of the random-weights null model (--null) by >= 0.2.
Reason (1 Dec 2026): a random-weights model already reaches ~0.3, because both wordings react to
the same surface features of the item text.
Plausibility must pass for G1-A to run; direction must pass for G1-B / H2.

Usage: python code/rel_eval.py --scores out/gate1/rel_instruct_1999.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

R3_MIN = 0.5
R3_MARGIN = 0.2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--items", default="data/gate1/items_tau1999.csv")
    ap.add_argument("--out", default="")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--null", default="", help="scores of the --random_init run (same items)")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    rel_ids = set(pd.read_csv(a.items).query("group == 'REL'")["item_id"])

    def wording_rho(path):
        x = pd.read_csv(path)
        x = x[x.item_id.isin(rel_ids)].pivot_table(index="item_id", columns="prompt_id", values="logodds_cal")
        zz = (x - x.mean()) / x.std()
        return {pre: float(spearmanr(zz[[f"{pre}1a", f"{pre}1b"]].mean(axis=1),
                                     zz[[f"{pre}2a", f"{pre}2b"]].mean(axis=1)).statistic) for pre in ("P", "D")}

    null_rho = wording_rho(a.null) if a.null else None
    sc = pd.read_csv(a.scores)
    mass = sc.groupby("prompt_id")["mass_pos_neg"].median().round(3).to_dict()
    sc = sc[sc.item_id.isin(rel_ids)]
    w = sc.pivot_table(index="item_id", columns="prompt_id", values="logodds_cal")
    z = (w - w.mean()) / w.std()
    R = {"n_rel_items": int(len(w)), "answer_mass_median": mass, "rule_min_spearman": R3_MIN,
         "rule_min_margin_over_null": R3_MARGIN, "null_file": a.null or None}
    for q, pre in [("plaus", "P"), ("dir", "D")]:
        c = sorted(x for x in w.columns if x.startswith(pre))
        if len(c) < 4:
            continue
        w1 = z[[f"{pre}1a", f"{pre}1b"]].mean(axis=1)
        w2 = z[[f"{pre}2a", f"{pre}2b"]].mean(axis=1)
        rho = spearmanr(w1, w2).statistic
        bs = []
        idx = np.arange(len(w1))
        for _ in range(2000):
            j = rng.choice(idx, len(idx))
            bs.append(spearmanr(w1.iloc[j], w2.iloc[j]).statistic)
        R[q] = {
            "spearman_wordings": round(float(rho), 3),
            "ci90": [round(float(np.nanquantile(bs, .05)), 3), round(float(np.nanquantile(bs, .95)), 3)],
            "order_consistency": {f"{pre}{k}": round(float(spearmanr(w[f"{pre}{k}a"], w[f"{pre}{k}b"]).statistic), 3)
                                  for k in (1, 2)},
            "spearman_all_prompts": z[c].corr(method="spearman").round(2).to_dict(),
            "null_spearman_wordings": None if null_rho is None else round(null_rho[pre], 3),
            "R3_pass": (None if null_rho is None else
                        bool(rho >= R3_MIN and rho - null_rho[pre] >= R3_MARGIN)),
        }
    txt = json.dumps(R, indent=2)
    print(txt)
    Path(a.out or Path(a.scores).with_name("R3_result.json")).write_text(txt)


if __name__ == "__main__":
    main()
