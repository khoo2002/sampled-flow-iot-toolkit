#!/usr/bin/env python3
"""Long horizon on the devices present in EVERY horizon (the "core" device set), UNSW-IoTraffic and D-IoT (Deep Review P2-1).

Same construction as ``scripts/long_matched_f1.py`` (SPRT@5 against the fixed window at the SPRT's mean time, first flow + 5 min against
the SPRT at the rule's own mean time) but on ``device_set == "core"``, plus the random-forest window macro-F1 (T = 10 min) and the number
of devices.  Writes results/final/long_core_matched.csv.  No model is trained; everything is read from stored outputs.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from iotdrift.eval.accumulators import interp_at_time  # noqa: E402

R = Path("results/final")
ACC = {"unsw": R / "accumulators_long", "diot": R / "diot/accumulators_long"}
LONG = {"unsw": R / "long_horizon_summary_export.csv", "diot": R / "diot/long_horizon_summary_export.csv"}
M5 = {"unsw": lambda r: R / "round5/matched_time_long.csv", "diot": lambda r: R / f"diot/round5_episodes/long_r{r}/matched_time_long.csv"}
CORE = "core"


def main() -> None:
    rows = []
    for ds, acc in ACC.items():
        sprt = pd.read_csv(acc / "sprt.csv")
        summ = pd.read_csv(acc / "summary.csv")
        lh = pd.read_csv(LONG[ds])
        lh = lh[(lh.model == "random_forest") & (lh.device_set == CORE) & lh.use_src_port & ~lh.drop_device_to_device
                & (lh.timeout_mode == "fixed") & (lh.window_rule == "export") & (lh.train_rate == "same")]
        for rate in (1, 10, 100):
            mt = pd.read_csv(M5[ds](rate))
            mt = mt[(mt.rate == rate) & (mt.device_set == CORE)]
            for h in sprt[sprt.rate == rate].horizon.unique():
                s = sprt[(sprt.rate == rate) & (sprt.horizon == h) & (sprt.device_set == CORE) & (sprt.threshold == 5.0)]
                if s.empty:
                    continue
                s = s.iloc[0]
                fx = summ[(summ.rate == rate) & (summ.horizon == h) & (summ.device_set == CORE) & (summ.method == "fixed")].sort_values("t")
                f_at, clamped = interp_at_time(fx.t.to_numpy(), fx.macro_f1.to_numpy(), s.mean_time_minutes)
                rf = lh[(lh.rate == rate) & (lh.horizon == h)]
                row = {"dataset": ds, "rate": rate, "horizon": h, "n_devices": int(s.n_devices),
                       "rf_window_f1": float(rf.window_macro_f1_mean.iloc[0]) if len(rf) == 1 else float("nan"),
                       "sprt_f1": s.macro_f1, "sprt_time": s.mean_time_minutes, "fixed_f1_at_m": f_at,
                       "delta_sprt_fixed": s.macro_f1 - f_at, "fixed_clamped": bool(clamped)}
                for tag, method, param in (("tau5", "first_tau", 5), ("k3", "first_k", 3)):
                    c = mt[(mt.horizon == h) & (mt.method == method) & (mt.param.astype(float) == param)]
                    row[f"delta_{tag}"] = float(c.delta_f1.iloc[0]) if len(c) == 1 else float("nan")
                rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(R / "long_core_matched.csv", index=False)
    print(out[out.rate == 100].round(3).to_string())


if __name__ == "__main__":
    main()
