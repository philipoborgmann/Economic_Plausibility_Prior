"""Gate 0 (Idee 6): can every CLZ data-mined strategy be mapped to verbal
numerator/denominator labels, and what does the return panel look like?

Descriptive checks only. No post-tau return statistic is computed here
(the post-sample period stays closed until prompts and scoring are frozen).

Expected inputs (see DATA_SOURCES.md):
  data/raw/clz_drive/DataMinedLongShortReturnsSignalList.csv   (required)
  data/raw/clz_drive/DataMinedLongShortReturnsEW.csv           (required)
  data/raw/clz_drive/DataMinedLongShortReturnsVW.csv           (optional)
  data/raw/flex-mining_DataInput/Yan-Zheng-Compustat-Vars.xlsx  (in repo copy)
  data/raw/flex-mining_DataInput/SignalsTheoryChecked.csv       (in repo copy)
  data/raw/osap/SignalDoc.csv                                   (optional)

Usage:  python code/gate0_check.py [--tau 1999] [--root .]
Writes: out/gate0_report.txt, out/signal_labels.csv
"""
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

GATE_UNMAPPED_MAX = 0.0  # Gate 0 rule: every v1/v2 needs a verbal label


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find(folder: Path, *names):
    for n in names:
        for p in folder.glob(n):
            return p
    return None


def load_returns(path: Path) -> pd.DataFrame:
    head = pd.read_csv(path, nrows=5)
    need = {"signalid", "year", "month", "ret"}
    miss = need - set(head.columns)
    if miss:
        sys.exit(f"{path.name}: missing columns {miss}; found {list(head.columns)}")
    dt = {"signalid": "int32", "year": "int16", "month": "int8", "ret": "float32"}
    return pd.read_csv(path, usecols=list(need), dtype=dt)


def insample_stats(ret: pd.DataFrame, tau: int, start: int) -> pd.DataFrame:
    """Per-signal mean, sd, t-stat, months using return months start..Dec tau."""
    ym = ret["year"].astype(int) * 100 + ret["month"].astype(int)
    r = ret[(ret["year"] <= tau) & (ym >= start)]
    g = r.groupby("signalid")["ret"]
    s = pd.DataFrame({"n": g.size(), "mean": g.mean(), "sd": g.std()})
    s["t"] = s["mean"] / s["sd"] * np.sqrt(s["n"])
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--tau", type=int, default=1999)
    ap.add_argument("--min_months", type=int, default=120)
    ap.add_argument("--start", type=int, default=196307,
                    help="first return month YYYYMM (CLZ: Jul 1963; pre-1963 Compustat unreliable)")
    a = ap.parse_args()

    root = Path(a.root)
    clz, fm, osap = root / "data/raw/clz_drive", root / "data/raw/flex-mining_DataInput", root / "data/raw/osap"
    out = root / "out"
    out.mkdir(exist_ok=True)
    L = []
    say = lambda s="": (print(s), L.append(s))

    f_list = find(clz, "*SignalList*.csv")
    f_ew = find(clz, "*LongShortReturnsEW.csv", "*EW.csv")
    f_vw = find(clz, "*LongShortReturnsVW.csv", "*VW.csv")
    if f_list is None or f_ew is None:
        sys.exit(f"Put SignalList and EW csv into {clz} (see DATA_SOURCES.md).")

    say(f"Gate 0 report, tau = {a.tau}")
    for p in [f_list, f_ew, f_vw]:
        if p:
            say(f"  {p.name}: {p.stat().st_size/1e6:.1f} MB, sha256 {sha256(p)[:16]}")

    # 1. Signal list and labels ------------------------------------------
    sl = pd.read_csv(f_list)
    say(f"\n[1] SignalList: {len(sl):,} rows; columns {list(sl.columns)}")
    for c in ["signalid", "signal_form", "v1", "v2"]:
        if c not in sl.columns:
            say(f"  !! column '{c}' missing -> Gate 0 cannot be evaluated as planned")
    if "signal_form" in sl.columns:
        say("  by signal_form:\n" + sl["signal_form"].value_counts().to_string())

    yz = pd.read_excel(fm / "Yan-Zheng-Compustat-Vars.xlsx")
    yz["key"] = yz["acronym"].astype(str).str.strip().str.lower()
    lab = dict(zip(yz["key"], yz["longname"]))
    say(f"  Yan-Zheng label table: {len(yz)} acronyms")

    vars_used = pd.unique(pd.concat([sl["v1"], sl["v2"]]).dropna().astype(str).str.strip().str.lower())
    unm = sorted(v for v in vars_used if v not in lab)
    share = len(unm) / max(len(vars_used), 1)
    say(f"  distinct variables used: {len(vars_used)}; unmapped: {len(unm)} ({share:.1%})")
    if unm:
        say("  unmapped: " + ", ".join(unm[:60]) + (" ..." if len(unm) > 60 else ""))

    sl["v1_label"] = sl["v1"].astype(str).str.strip().str.lower().map(lab)
    sl["v2_label"] = sl["v2"].astype(str).str.strip().str.lower().map(lab)
    need_v2 = sl["v2"].notna()
    ok = sl["v1_label"].notna() & (~need_v2 | sl["v2_label"].notna())
    say(f"  strategies fully labelled: {ok.sum():,} of {len(sl):,} ({ok.mean():.1%})")
    sl.to_csv(out / "signal_labels.csv", index=False)

    # 2. Return panels (descriptive, pre-tau statistics only) --------------
    for name, f in [("EW", f_ew), ("VW", f_vw)]:
        if f is None:
            say(f"\n[2] {name}: not found (optional)")
            continue
        r = load_returns(f)
        ym = r["year"].astype(int) * 100 + r["month"].astype(int)
        say(f"\n[2] {name}: {len(r):,} rows, {r.signalid.nunique():,} signals, months {ym.min()}-{ym.max()}")
        say(f"  ret: median |ret| {r.ret.abs().median():.4f}  (if ~0.01 -> decimals; if ~1 -> percent)")
        say(f"  signals in returns but not in list: {len(set(r.signalid) - set(sl.signalid)):,}; "
            f"in list but no returns: {len(set(sl.signalid) - set(r.signalid)):,}")
        say(f"  months before {a.start} (excluded from in-sample): {(ym < a.start).sum():,} rows")
        s = insample_stats(r, a.tau, a.start)
        elig = s[s["n"] >= a.min_months]
        say(f"  in-sample {a.start}-{a.tau}12: {len(s):,} signals with data, {len(elig):,} with >= {a.min_months} months")
        q = elig["t"].abs().quantile([.5, .9, .99]).round(2).to_dict()
        say(f"  |t| quantiles (in-sample): {q}; share |t|>2: {(elig.t.abs()>2).mean():.1%}")
        s.to_csv(out / f"insample_stats_{name}_tau{a.tau}.csv")
        del r

    # 3. Gate-1 sample: published predictors up to tau ---------------------
    th = pd.read_csv(fm / "SignalsTheoryChecked.csv")
    pre = th[th["Year"] <= a.tau]
    say(f"\n[3] SignalsTheoryChecked: {len(th)} predictors; published <= {a.tau}: {len(pre)}")
    say("  by theory (<= tau):\n" + pre["theory"].value_counts().to_string())
    say("  has LongDescription: " + f"{pre['LongDescription'].notna().mean():.0%}")

    sd = find(osap, "SignalDoc*.csv", "*signal_doc*.csv")
    if sd is not None:
        d = pd.read_csv(sd)
        if "Cat.Signal" in d.columns:
            say(f"  OSAP Cat.Signal counts: {d['Cat.Signal'].value_counts().to_dict()}")
            d = d[d["Cat.Signal"] == "Predictor"]
        ycol = next((c for c in d.columns if c.lower() in ("year", "pubyear")), None)
        say(f"  OSAP SignalDoc: {len(d)} rows; columns {list(d.columns)[:15]}")
        if ycol:
            say(f"  OSAP predictors with {ycol} <= {a.tau}: {(d[ycol] <= a.tau).sum()}")
    else:
        say("  OSAP SignalDoc not present (optional; adds predictors for Gate 1)")

    # Verdict ---------------------------------------------------------------
    say("\n[Gate 0 label criterion] " + ("PASS" if share <= GATE_UNMAPPED_MAX and ok.all()
                                         else "NOT YET: fix unmapped variables manually before Gate 1"))
    (out / "gate0_report.txt").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
