#!/usr/bin/env python3
"""Long horizon: window macro-F1 deltas at matched mean decision time (the single effect measure of Section 7).

For every dataset, rate and horizon (per-horizon device set):
  delta_sprt_fixed = SPRT@5 macro-F1 minus fixed-window macro-F1 interpolated (log t) at the SPRT's mean time
                     (same construction as ``fixed@SPRT5t`` in accumulators_long/report.md);
  delta_tau5, delta_k3 = (first flow + 5 min, first-3) macro-F1 minus SPRT macro-F1 at the rule's own mean time
                     (round5 matched_time_long.csv, copied).
Writes results/final/long_matched_f1.csv.  Device-level median recall differences (Wilcoxon CSVs) are a different
measure and live in the appendix.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from iotdrift.eval.accumulators import interp_at_time  # noqa: E402

R = Path("results/final")
ACC = {"unsw": R / "accumulators_long", "diot": R / "diot/accumulators_long"}
M5 = {"unsw": lambda r: R / "round5/matched_time_long.csv", "diot": lambda r: R / f"diot/round5_episodes/long_r{r}/matched_time_long.csv"}
rows = []
for ds, acc in ACC.items():
    sprt = pd.read_csv(acc / "sprt.csv")
    summ = pd.read_csv(acc / "summary.csv")
    for rate in (1, 10, 100):
        mt = pd.read_csv(M5[ds](rate))
        mt = mt[(mt.rate == rate) & (mt.device_set == "per_horizon")]
        for h in sprt[(sprt.rate == rate)].horizon.unique():
            s = sprt[(sprt.rate == rate) & (sprt.horizon == h) & (sprt.device_set == "per_horizon") & (sprt.threshold == 5.0)]
            if s.empty:
                continue
            s = s.iloc[0]
            fx = summ[(summ.rate == rate) & (summ.horizon == h) & (summ.device_set == "per_horizon") & (summ.method == "fixed")].sort_values("t")
            f_at, clamped = interp_at_time(fx.t.to_numpy(), fx.macro_f1.to_numpy(), s.mean_time_minutes)
            row = {"dataset": ds, "rate": rate, "horizon": h, "sprt_f1": s.macro_f1, "sprt_time": s.mean_time_minutes,
                   "fixed_f1_at_m": f_at, "delta_sprt_fixed": s.macro_f1 - f_at, "fixed_clamped": bool(clamped)}
            for tag, method, param in (("tau5", "first_tau", 5), ("k3", "first_k", 3)):
                c = mt[(mt.horizon == h) & (mt.method == method) & (mt.param.astype(float) == param)]
                row[f"delta_{tag}"] = float(c.delta_f1.iloc[0]) if len(c) == 1 else float("nan")
            rows.append(row)
out = pd.DataFrame(rows)
out.to_csv(R / "long_matched_f1.csv", index=False)
print(out[out.rate == 100].round(3).to_string())
