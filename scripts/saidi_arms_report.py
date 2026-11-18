#!/usr/bin/env python3
"""Saidi-style baseline: arm comparison at f = 0.01, endpoint-only arm, and the best-f check (both datasets).

Writes results/final/saidi_arms_matched.csv (dataset, arm, rate, f1, time, none share, delta vs SPRT at matched time)
and results/final/saidi_best_f.csv (per dataset, arm, rate: the f with the highest matched-time delta and the delta at
f = 0.01).  Matched time: SPRT macro-F1 interpolated (log t) on the seed-mean SPRT curve of sprt_low, as in
run_saidi_services.py.  Arms: main, ports, services (results/final*/saidi_services/adaptive.csv) and endpoint
(results/final*/saidi/adaptive.csv, IP:port items only, shared items dropped).
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from iotdrift.eval.accumulators import interp_at_time  # noqa: E402

SRC = {"unsw": ("results/final/saidi/adaptive.csv", "results/final/round5/saidi_services/adaptive.csv", "results/final/round5/sprt_low/sprt.csv"),
       "diot": ("results/final/diot/saidi/adaptive.csv", "results/final/diot/saidi_services/adaptive.csv", "results/final/diot/sprt_low/sprt.csv")}
RATES = (1, 10, 100, 1000)
main_rows, best_rows = [], []
for ds, (p_old, p_svc, p_sprt) in SRC.items():
    old, svc, sprt = pd.read_csv(p_old), pd.read_csv(p_svc), pd.read_csv(p_sprt)
    arms = {"endpoint": old[old.arm == "endpoint"], "main": svc[svc.arm == "main"], "ports": svc[svc.arm == "ports"],
            "services": svc[svc.arm == "services"]}
    for arm, df in arms.items():
        for r in RATES:
            cur = sprt[sprt.rate == r].groupby("threshold")[["mean_time_minutes", "macro_f1"]].mean().sort_values("mean_time_minutes")
            c = df[df.rate == r].copy()
            c["sprt_f1"] = [interp_at_time(cur.mean_time_minutes.to_numpy(), cur.macro_f1.to_numpy(), t)[0] for t in c.mean_time_min]
            c["delta_f1"] = c.macro_f1 - c.sprt_f1
            at = c[c.f == 0.01].iloc[0]
            main_rows.append({"dataset": ds, "arm": arm, "rate": r, "f1": at.macro_f1, "time_min": at.mean_time_min,
                              "none_share": at.undecided_share, "delta_f1": at.delta_f1})
            b = c.loc[c.delta_f1.idxmax()]
            best_rows.append({"dataset": ds, "arm": arm, "rate": r, "best_f": b.f, "best_delta_f1": b.delta_f1,
                              "delta_f1_at_f001": at.delta_f1, "f001_is_best": bool(b.f == 0.01)})
pd.DataFrame(main_rows).to_csv("results/final/saidi_arms_matched.csv", index=False)
pd.DataFrame(best_rows).to_csv("results/final/saidi_best_f.csv", index=False)
print(pd.DataFrame(best_rows)[lambda d: d.arm == "ports"].round(3).to_string())
