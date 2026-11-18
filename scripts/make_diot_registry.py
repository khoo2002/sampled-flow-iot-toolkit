"""Fold the D-IoT headline numbers into paper/numbers.yaml (idempotent).

Writes results/final/diot/theory/mae.csv (packet/flow MAE of coverage model A, non-pooled rows)
and exposes the ``diot.*`` / ``unsw.table1.*`` entries as ``E`` (collected by scripts/build_registry.py).  Values are then resolved by
scripts/paper_numbers.py like every other key.
"""
from pathlib import Path

import pandas as pd
import yaml

R = Path("results/final/diot")

cf = pd.read_csv(R / "theory/coverage_fit.csv")
d = cf[cf.device != "ALL"]
pd.DataFrame(
    {
        "kind": ["packet", "flow"],
        "mae": [
            (d.pred_A - d.measured_packet).abs().mean(),
            (d.pred_A - d.measured_flow).abs().mean(),
        ],
    }
).to_csv(R / "theory/mae.csv", index=False)


def entry(key, claim, section, desc, path, filt, col, unit, rnd):
    return {
        "key": key, "claim": claim, "section": section, "description": desc,
        "note": "D-IoT (second dataset), see results/final/diot_report.md",
        "path": "diot/" + path, "filter": filt, "column": col, "agg": "single",
        "unit": unit, "rule": "export", "round": rnd,
    }


E = []
t09 = pd.read_csv(R / "sprt_low/t09.csv").dropna(subset=["t09_minutes"])
for _, r in t09.iterrows():
    E.append(entry(f"diot.t09.r{int(r.rate)}.{r.method}", "C4", 6,
                   f"D-IoT T_0.9 at 1:{int(r.rate)}, {r.method} (min)", "sprt_low/t09.csv",
                   {"rate": int(r.rate), "method": r.method}, "t09_minutes", "min", 1))
for kind in ("packet", "flow"):
    E.append(entry(f"diot.c3.mae_{kind}", "C3", 5, f"D-IoT coverage model A, {kind}-level MAE",
                   "theory/mae.csv", {"kind": kind}, "mae", "mae", 3))
aut = pd.read_csv(R / "long_horizon_aut_export.csv")
aut = aut[(aut.device_set == "per_horizon") & aut.model.isin(["random_forest", "lightgbm"])]
for _, r in aut.iterrows():
    E.append(entry(f"diot.c5.aut_equal.{r.model}.r{int(r.rate)}", "C5", 7,
                   f"D-IoT long-horizon AUT (equal weights), {r.model}, 1:{int(r.rate)}, per-horizon devices",
                   "long_horizon_aut_export.csv",
                   {"model": r.model, "rate": int(r.rate), "device_set": "per_horizon"}, "aut_equal", "f1", 3))
sv = pd.read_csv(R / "saidi_services/matched_time.csv")
for _, r in sv[sv.f == 0.01].iterrows():
    for col in ("macro_f1", "delta_f1"):
        E.append(entry(f"diot.saidi.{r.arm}.r{int(r.rate)}.{col}", "C4", 6,
                       f"D-IoT Saidi-style {r.arm} arm, 1:{int(r.rate)}, f=0.01, {col}",
                       "saidi_services/matched_time.csv",
                       {"arm": r.arm, "rate": int(r.rate), "f": 0.01}, col, "f1", 3))


# --- Sections 3-5 numbers (dataset, single-packet share, coverage theory) ---------------------------
T1 = "table1_diot.csv"
E.append(entry("diot.table1.label_set_7day", "setup", 3, "D-IoT: devices above the 20-flow reference-rate training minimum, 7-day window",
               T1, {"metric": "label_set_7day"}, "value", "count", 0))
E.append(entry("diot.table1.window_days", "setup", 3, "D-IoT: days in the 7-day window", T1, {"metric": "window_days"}, "value", "count", 0))
E.append(entry("diot.table1.packets_1to1", "setup", 3, "D-IoT: packets in the 7-day window at 1:1", T1, {"metric": "packets_1to1"}, "value", "count", 0))
for rate in (1, 10, 100, 1000):
    E.append(entry(f"diot.table1.flows.r{rate}", "setup", 3, f"D-IoT: flows in the 7-day window at 1:{rate}", T1,
                   {"metric": "flows", "rate": rate}, "value", "count", 0))
    E.append(entry(f"diot.c2.single_packet.r{rate}", "C2", 4, f"D-IoT: share (%) of TRAIN-day flows with one packet, 1:{rate}", T1,
                   {"metric": "single_packet_share_train", "rate": rate}, "value", "share", 1))
for col, name in (("measured_packet", "measured_packet"), ("pred_A", "pred_packet")):
    E.append(entry(f"diot.c3.tstar.r100.{name}", "C3", 5, f"D-IoT: T* (90 % coverage), 1:100, {col}", "theory/tstar.csv",
                   {"device": "ALL", "N": 100, "method": col}, "tstar_minutes", "min", 1))
for col, name in (("measured_packet", "measured"),):  # the old pooled Poisson value (total rate) is retired, see predb.* keys
    E.append(entry(f"diot.c3.poisson.r100.t1.{name}", "C3", 5, f"D-IoT: pooled coverage at 1:100, T = 1: {col}", "theory/coverage_fit.csv",
                   {"device": "ALL", "N": 100, "T": 1}, col, "share", 3))

# --- UNSW 7-day dataset numbers for the Section 3 table (results/final/table1_unsw.csv) -------------
def unsw_entry(key, desc, filt, rnd=0):
    e = entry(key, "setup", 3, desc, "table1_unsw.csv", filt, "value", "count", rnd)
    e["path"] = "table1_unsw.csv"
    e["note"] = "UNSW-IoTraffic 7-day window (scripts/unsw_table1.py)"
    return e


E.append(unsw_entry("unsw.table1.packets_1to1", "UNSW: packets in the 7-day window at 1:1", {"metric": "packets_1to1"}))
for rate in (1, 10, 100, 1000):
    E.append(unsw_entry(f"unsw.table1.flows.r{rate}", f"UNSW: flows in the 7-day window at 1:{rate}", {"metric": "flows", "rate": rate}))

# --- figure-caption numbers (sweep7, train rate, Round-5 episodes) -------------------------------
SW = {"model": "random_forest", "horizon": "7day", "bin_minutes": 10, "device_set": "per_horizon"}
for rate in (10, 100, 1000):
    for col in ("gap", "loss_empty", "coverage", "F1"):
        E.append(entry(f"diot.c1.7day.rf.r{rate}.t10.{col}", "C1", 4,
                       f"D-IoT 7-day sweep, RF, 1:{rate}, T=10 min: {col}", "sweep7/summary.csv",
                       {**SW, "rate": rate}, col, "f1", 3))
for rate in (10, 100, 1000):
    for col in ("window_f1_same", "window_f1_train1"):
        E.append(entry(f"diot.c2.rf.r{rate}.t10.{col}", "C2", 5,
                       f"D-IoT train-rate report, RF, 1:{rate}, T=10 min: {col}", "train_rate_summary.csv",
                       {"dataset": "window", "model": "random_forest", "rate": rate, "bin_minutes": 10.0}, col, "f1", 3))
R5 = "round5_episodes/"
E.append(entry("diot.r5.7day.first_tau5.r1.delta_f1", "C4", 6, "D-IoT: first flow + 5 min minus SPRT at matched time, 1:1",
               R5 + "matched_time_7day.csv", {"rate": 1, "method": "first_tau", "param": 5.0}, "delta_f1", "f1", 3))
E.append(entry("diot.r5.7day.first_tau5.r1.p", "C4", 6, "D-IoT: same, two-sided Wilcoxon p, 1:1",
               R5 + "wilcoxon_7day.csv", {"rate": 1, "method": "first_tau", "param": 5.0}, "p_value", "p", 3))
for rate in (10, 100):
    E.append(entry(f"diot.r5.7day.first_k3.r{rate}.delta_f1", "C4", 6, f"D-IoT: first-k (k=3) minus SPRT at matched time, 1:{rate}",
                   R5 + "matched_time_7day.csv", {"rate": rate, "method": "first_k", "param": 3.0}, "delta_f1", "f1", 3))
E.append(entry("diot.r5.7day.fixed_vs_sprt.r100.p", "C4", 6, "D-IoT: SPRT vs fixed window at matched time, 1:100, Wilcoxon p",
               "sprt_low/wilcoxon.csv", {"rate": 100, "method_b": "fixed@matched"}, "p_value", "p", 3))
E.append(entry("diot.r5.7day.fixed_vs_sprt.r100.median_diff", "C4", 6, "D-IoT: SPRT minus fixed at matched time, 1:100, median over devices",
               "sprt_low/wilcoxon.csv", {"rate": 100, "method_b": "fixed@matched"}, "median_difference", "f1", 3))
for h in ("plus0", "test_p1", "test_p8", "test_p9", "test_latest"):
    E.append(entry(f"diot.c5.sprt5.r100.{h}.macro_f1", "C5", 7, f"D-IoT long horizon, SPRT (threshold 5), 1:100, {h}",
                   "accumulators_long/sprt.csv", {"rate": 100, "device_set": "per_horizon", "threshold": 5.0, "horizon": h}, "macro_f1", "f1", 3))
for h in ("test_p8", "test_p9", "test_latest"):
    flt = {"rate": 100, "horizon": h, "device_set": "per_horizon", "method": "first_tau", "param": 5}
    E.append(entry(f"diot.c5.first_tau5.r100.{h}.delta_f1", "C5", 7, f"D-IoT long horizon: first flow + 5 min minus SPRT, 1:100, {h}",
                   R5 + "matched_time_long.csv", flt, "delta_f1", "f1", 3))
    E.append(entry(f"diot.c5.first_tau5.r100.{h}.p", "C5", 7, f"D-IoT long horizon: same, Wilcoxon p, {h}",
                   R5 + "wilcoxon_long.csv", flt, "p_value", "p", 3))

# GRU accumulator on D-IoT (1:100 only): GRU minus SPRT at the GRU's own mean time, per stopping probability p
for p_ in (0.5, 0.7, 0.8, 0.9, 0.95, 0.99):
    E.append(entry(f"diot.gru.r100.p{int(round(p_ * 100))}.delta_f1", "C4", 6, f"D-IoT GRU accumulator, 1:100, stop at p = {p_}: F1 minus SPRT at matched time",
                   "gru_accumulator/matched_time.csv", {"rate": 100, "p": p_}, "delta_f1", "f1", 3))

if __name__ == "__main__":
    from build_registry import main

    raise SystemExit(main())
