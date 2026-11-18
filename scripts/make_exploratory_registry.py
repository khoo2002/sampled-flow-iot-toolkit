"""Exploratory comparisons (owner decision 2026-10-09): median per-device difference, paired bootstrap 95 % CI
(devices as unit, scripts' wilcoxon_rows ci_lo/ci_hi), k of n devices improved, ties.  Raw p-values are NOT
registered for the text: they only appear in the appendix tables ("exploratory, uncorrected").

Key pattern  expl.<ds>.<setup>.<comparison>.r<rate>[.<horizon>].<col>,  col in med lo hi k n tied.
Sign: comparison ``fixed``      = SPRT minus fixed window at the SPRT's mean time;
      comparison ``first_tau5`` / ``first_k3`` = that rule minus SPRT at matched mean time.
Exposes ``E`` (collected by scripts/build_registry.py).
"""
from pathlib import Path

import pandas as pd

R = Path("results/final")
COLS = {"median_difference": ("med", "f1"), "ci_lo": ("lo", "f1"), "ci_hi": ("hi", "f1"),
        "k_improved": ("k", "count"), "n_devices": ("n", "count"), "n_tied": ("tied", "count")}
HZ = {"unsw": ["plus0", "test_p1", "test_p2", "test_p4", "test_latest"],
      "diot": ["plus0", "test_p1", "test_p8", "test_p9", "test_latest"]}
SPRT_LOW = {"unsw": "round5/sprt_low/wilcoxon.csv", "diot": "diot/sprt_low/wilcoxon.csv"}
ACC_LONG = {"unsw": "accumulators_long/wilcoxon.csv", "diot": "diot/accumulators_long/wilcoxon.csv"}
R5_LONG = {"unsw": lambda r: "round5/wilcoxon_long.csv", "diot": lambda r: f"diot/round5_episodes/long_r{r}/wilcoxon_long.csv"}
R5_7 = {"unsw": lambda r: "round5/wilcoxon_7day.csv", "diot": lambda r: f"diot/round5_episodes/r{r}/wilcoxon_7day.csv"}

E = []


def add(key, path, filt, desc):
    df = pd.read_csv(R / path)
    sel = df
    for k, v in filt.items():
        sel = sel[sel[k] == v]
    if len(sel) != 1:
        return  # comparison not available at this rate/horizon
    if "ci_lo" not in df.columns:
        raise SystemExit(f"{path} has no ci_lo/ci_hi: re-run scripts/run_ci_rerun.sh first")
    for col, (name, unit) in COLS.items():
        E.append({"key": f"{key}.{name}", "claim": "C4", "section": 6, "description": f"{desc}: {col}",
                  "note": "exploratory comparison, uncorrected (scripts/make_exploratory_registry.py)",
                  "path": path, "filter": filt, "column": col, "agg": "single", "unit": unit,
                  "rule": "export", "round": 3 if unit == "f1" else 0})


for ds in ("unsw", "diot"):
    for r in (1, 10, 100, 1000):
        add(f"expl.{ds}.7day.fixed.r{r}", SPRT_LOW[ds], {"rate": r, "method_b": "fixed@matched"},
            f"{ds} 7-day 1:{r}, SPRT minus fixed window at matched time")
        for m, p, tag in (("first_tau", 5.0, "first_tau5"), ("first_k", 3.0, "first_k3")):
            add(f"expl.{ds}.7day.{tag}.r{r}", R5_7[ds](r), {"rate": r, "method": m, "param": p},
                f"{ds} 7-day 1:{r}, {tag} minus SPRT at matched time")
    for r in (1, 10, 100):
        for h in HZ[ds]:
            add(f"expl.{ds}.long.fixed.r{r}.{h}", ACC_LONG[ds],
                {"rate": r, "horizon": h, "device_set": "per_horizon", "method_b": "fixed@SPRT5t"},
                f"{ds} long horizon {h} 1:{r}, SPRT minus fixed window at SPRT mean time")
            add(f"expl.{ds}.long.first_tau5.r{r}.{h}", R5_LONG[ds](r),
                {"rate": r, "horizon": h, "device_set": "per_horizon", "method": "first_tau", "param": 5},
                f"{ds} long horizon {h} 1:{r}, first flow + 5 min minus SPRT at matched time")

if __name__ == "__main__":
    from build_registry import main

    raise SystemExit(main())
