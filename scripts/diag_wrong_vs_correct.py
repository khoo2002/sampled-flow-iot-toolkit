#!/usr/bin/env python3
"""Track A item 2: decision time and error rate of WRONG vs CORRECT final decisions, per method.

Reads the per-episode dumps of the Round-5 long-horizon runs (one parquet per rate).  A decision is
'wrong' when pred_final != device and pred_final != 'none'; 'none' (no flow / undecided without
prediction) is counted separately.  Methods: sprt@5, first_tau@5, first_k@3, first_flow@point.
Hypothesis under test (owner): SPRT's wrong decisions are fast and confident.  'Confident' holds by
construction for a stopped SPRT (log-prob gap >= threshold), so the table shows time and error only.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

METHODS = [("sprt", "5"), ("first_tau", "5"), ("first_k", "3"), ("first_flow", "point")]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rates", type=int, nargs="+", default=[1, 10, 100])
    args = ap.parse_args()
    rows = []
    for rate in args.rates:
        d = pd.read_parquet(Path(args.dump_dir) / f"episodes_long_r{rate}.parquet",
                            columns=["rate", "seed", "device", "method", "param", "decision_time_min",
                                     "pred_final", "horizon", "in_per_horizon"])
        d = d[d["in_per_horizon"]]
        for method, param in METHODS:
            m = d[(d.method == method) & (d.param.astype(str) == param)]
            for horizon, g in m.groupby("horizon"):
                dec = g[g.pred_final != "none"]
                wrong = dec[dec.pred_final != dec.device]
                right = dec[dec.pred_final == dec.device]
                rows.append({
                    "rate": rate, "horizon": horizon, "method": f"{method}@{param}",
                    "n_episodes": len(g), "share_none": float((g.pred_final == "none").mean()),
                    "error_rate_decided": float(len(wrong) / max(len(dec), 1)),
                    "mean_time_wrong": float(wrong.decision_time_min.mean()) if len(wrong) else np.nan,
                    "mean_time_correct": float(right.decision_time_min.mean()) if len(right) else np.nan,
                    "median_time_wrong": float(wrong.decision_time_min.median()) if len(wrong) else np.nan,
                    "median_time_correct": float(right.decision_time_min.median()) if len(right) else np.nan,
                    "share_wrong_within_10min": float((wrong.decision_time_min <= 10).mean()) if len(wrong) else np.nan,
                    "share_correct_within_10min": float((right.decision_time_min <= 10).mean()) if len(right) else np.nan,
                })
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(len(rows), "rows ->", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
