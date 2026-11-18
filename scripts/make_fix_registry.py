"""Registry entries for the fix-brief analyses: out-of-sample coverage model (item 14), theory-to-decision-time link (item 15),
D-IoT duplicate removal.  Exposes ``E``.  Entries are only written for result files that exist."""
from pathlib import Path

R = Path("results/final")
SRC = {"unsw": "theory", "diot": "diot/theory"}
E = []


def entry(key, desc, path, filt, col, unit, rnd, claim="C3", section=5):
    return {"key": key, "claim": claim, "section": section, "description": desc, "note": "scripts/make_fix_registry.py",
            "path": path, "filter": filt, "column": col, "agg": "single", "unit": unit, "rule": "export", "round": rnd}


for ds, base in SRC.items():
    f = R / base / "coverage_oos_summary.csv"
    if f.is_file():
        for est in ("pred_A_insample", "pred_A_oos", "pred_A_sampled"):
            for n in (0, 10, 100, 1000):
                suffix = "" if n == 0 else f".r{n}"
                E.append(entry(f"oos.{ds}.mae.{est}{suffix}", f"{ds}: MAE of predicted vs measured packet coverage, {est}, N={n or 'all'}",
                               f"{base}/coverage_oos_summary.csv", {"metric": "mae_packet", "estimator": est, "N": n}, "value", "share", 3))
        for est in ("measured_packet", "pred_A_insample", "pred_A_oos", "pred_A_sampled"):
            for n in (10, 100):  # T* is not reached at 1:1000 within the day, so there is no value to register
                E.append(entry(f"oos.{ds}.tstar.r{n}.{est}", f"{ds}: T* (90 % coverage), 1:{n}, {est}",
                               f"{base}/coverage_oos_summary.csv", {"metric": "tstar", "estimator": est, "N": n}, "value", "min", 1))
    f = R / base / "coverage_predb_summary.csv"
    if f.is_file():
        for est in ("pred_B_matched", "pred_B_calendar", "pred_B_calendar_testday"):
            for n in (0, 10, 100, 1000):
                suffix = "" if n == 0 else f".r{n}"
                for met, tag, unit in (("mae_packet", "mae", "share"), ("signed_error", "bias", "share")):
                    E.append(entry(f"predb.{ds}.{tag}.{est}{suffix}", f"{ds}: {met} of {est} vs measured packet coverage, N={n or 'all'}",
                                   f"{base}/coverage_predb_summary.csv", {"metric": met, "estimator": est, "N": n}, "value", unit, 3))
        for est in ("measured_packet", "pred_B_matched", "pred_B_calendar", "pred_B_calendar_testday"):
            for n in (10, 100, 1000):
                E.append(entry(f"predb.{ds}.pooled_t1.r{n}.{est}", f"{ds}: pooled coverage at T = 1, 1:{n}, {est}",
                               f"{base}/coverage_predb_summary.csv", {"metric": "pooled_T1", "estimator": est, "N": n}, "value", "share", 3))
            for n in (10, 100):
                E.append(entry(f"predb.{ds}.tstar.r{n}.{est}", f"{ds}: pooled T* (90 % coverage), 1:{n}, {est}",
                               f"{base}/coverage_predb_summary.csv", {"metric": "tstar", "estimator": est, "N": n}, "value", "min", 1))
        for n in (0, 10, 100, 1000):
            suffix = "" if n == 0 else f".r{n}"
            E.append(entry(f"predb.{ds}.b_ge_a_share{suffix}", f"{ds}: share of device-window cells where matched B >= A, N={n or 'all'}",
                           f"{base}/coverage_predb_summary.csv", {"metric": "b_ge_a_share", "estimator": "pred_B_matched", "N": n}, "value", "share", 3))
            E.append(entry(f"predb.{ds}.b_minus_a{suffix}", f"{ds}: mean of matched B minus A, N={n or 'all'}",
                           f"{base}/coverage_predb_summary.csv", {"metric": "b_minus_a", "estimator": "pred_B_matched", "N": n}, "value", "share", 3))
    f = R / base / "decision_time_link_summary.csv"
    if f.is_file():
        for rule in ("first_flow", "first_k3", "sprt"):
            for n in (10, 100, 1000):
                for col, unit, rnd in (("mae_min", "min", 1), ("median_ratio", "ratio", 2), ("spearman", "ratio", 2),
                                       ("within_factor2", "share", 2), ("bracket_share", "share", 2), ("n_devices", "count", 0)):
                    E.append(entry(f"link.{ds}.{rule}.r{n}.{col}", f"{ds}: predicted vs measured decision time, {rule}, 1:{n}: {col}",
                                   f"{base}/decision_time_link_summary.csv", {"N": n, "rule": rule}, col, unit, rnd, claim="C4", section=6))
# Decomposition orders (Deep Review P1-c): order A fills the empty windows with the 1:1 predictions.
for ds, path in (("unsw", "round5/sweep7/summary.csv"), ("diot", "diot/sweep7/summary.csv")):
    if (R / path).is_file():
        for n in (10, 100, 1000):
            for col in ("gap", "loss_empty_A", "loss_empty_B", "loss_empty_S", "loss_misclass_A", "loss_misclass_B"):
                E.append(entry(f"orderA.{ds}.r{n}.{col}", f"{ds}: 7-day sweep, RF, T = 10, 1:{n}: {col} (order A fills with the 1:1 predictions)",
                               path, {"model": "random_forest", "horizon": "7day", "bin_minutes": 10, "device_set": "per_horizon", "rate": n},
                               col, "f1", 3, claim="C1", section=4))
# AUT (area under the F1-versus-horizon curve): equal spacing next to time-weighted, both on the four test horizons after +0.
for ds, path in (("unsw", "long_horizon_aut_export.csv"), ("diot", "diot/long_horizon_aut_export.csv")):
    if (R / path).is_file():
        for dset in ("per_horizon", "core"):
            for n in (1, 10, 100, 1000):
                for col in ("aut_equal", "aut_time"):
                    E.append(entry(f"aut.{ds}.{dset}.rf.r{n}.{col}", f"{ds}: long-horizon AUT ({col}), random forest, 1:{n}, device set {dset} (+0 excluded)",
                                   path, {"model": "random_forest", "rate": n, "device_set": dset}, col, "f1", 3, claim="C5", section=7))
# Implementation-details appendix (Deep Review P3): per-device F1 of the 1:1 reference and the systematic-vs-Bernoulli T*.
for dev in ("WithingsSmartScale", "NestDropCam", "NetatmoWeatherStation"):
    for col, unit, rnd in (("F1", "f1", 3), ("n_windows", "count", 0)):
        E.append(entry(f"impl.unsw.r1.t10.{dev}.{col}", f"UNSW 7-day, RF, 1:1, T = 10: per-device {col} of {dev}", "round5/sweep7/per_device.csv",
                       {"model": "random_forest", "horizon": "7day", "bin_minutes": 10, "rate": 1, "device": dev}, col, unit, rnd, claim="C1",
                       section=4))
for ds, base in SRC.items():
    if (R / base / "tstar.csv").is_file():
        for n in (100,):
            E.append(entry(f"impl.{ds}.tstar.r{n}.measured_bernoulli", f"{ds}: T* (90 % coverage), 1:{n}, measured with Bernoulli sampling",
                           f"{base}/tstar.csv", {"device": "ALL", "N": n, "method": "measured_bernoulli"}, "tstar_minutes", "min", 1))
            E.append(entry(f"impl.{ds}.tstar.r{n}.measured_systematic", f"{ds}: T* (90 % coverage), 1:{n}, measured with systematic sampling",
                           f"{base}/tstar.csv", {"device": "ALL", "N": n, "method": "measured_packet"}, "tstar_minutes", "min", 1))
# Episode counts (supervisor comment on Fig. 7): the episode set is defined on 1:1 availability, so it is the same at every rate.
for ds, base in (("unsw", "accumulators"), ("diot", "diot/accumulators")):
    if (R / base / "summary.csv").is_file():
        E.append(entry(f"impl.{ds}.episodes.7day", f"{ds}: episodes per rate and seed, 7-day window", f"{base}/summary.csv",
                       {"rate": 100, "seed": 0, "method": "fixed", "t": 1}, "n_episodes", "count", 0, claim="setup", section=6))
# Why T = 10 min (supervisor comment on Fig. D.13): coverage at 1:10 for T = 5 and T = 10 on both datasets.
for ds, base in (("unsw", "round5/sweep7"), ("diot", "diot/sweep7")):
    if (R / base / "summary.csv").is_file():
        for t in (5, 10):
            E.append(entry(f"impl.{ds}.r10.t{t}.coverage", f"{ds}: 7-day sweep, RF, 1:10, T = {t} min: coverage", f"{base}/summary.csv",
                           {"model": "random_forest", "horizon": "7day", "bin_minutes": t, "device_set": "per_horizon", "rate": 10},
                           "coverage", "share", 3, claim="C1", section=4))
LONG_H = {"unsw": ("plus0", "test_p1", "test_p2", "test_p4", "test_latest"), "diot": ("plus0", "test_p1", "test_p8", "test_p9", "test_latest")}
for ds, base in (("unsw", "accumulators_long"), ("diot", "diot/accumulators_long")):
    if (R / base / "summary.csv").is_file():
        for h in LONG_H[ds]:
            for dset in ("per_horizon", "core"):
                for col in ("n_episodes", "n_devices"):
                    E.append(entry(f"impl.{ds}.episodes.long.{h}.{dset}.{col}", f"{ds}: long horizon {h}, {dset} devices, {col} per rate",
                                   f"{base}/summary.csv", {"rate": 100, "horizon": h, "device_set": dset, "method": "fixed", "t": 10},
                                   col, "count", 0, claim="setup", section=7))

import csv  # noqa: E402

for row in csv.DictReader((R / "literature_numbers.csv").open(encoding="utf-8")):
    E.append(entry(f"lit.{row['key']}", f"Literature value: {row['source']}", "literature_numbers.csv", {"key": row["key"]}, "value", "percent",
                   2 if "." in row["value"] else 0, claim="lit", section=2))
f = R / "diot/dedup_validation.csv"
if f.is_file():
    for col, unit, rnd in (("raw_ip_packets", "count", 0), ("kept_1ms", "count", 0), ("kept_5ms", "count", 0), ("kept_20ms", "count", 0),
                           ("single_packet_flows_raw", "share", 3), ("single_packet_flows_kept", "share", 3),
                           ("zero_iat_raw", "share", 3), ("zero_iat_kept", "share", 3)):
        for day in ("2023-07-27", "2023-07-31"):
            E.append(entry(f"diot.dedup.{day[-2:]}.{col}", f"D-IoT copy removal, raw capture {day}: {col}", "diot/dedup_validation.csv",
                           {"day": day}, col, unit, rnd, claim="setup", section=3))

if __name__ == "__main__":
    from build_registry import main

    raise SystemExit(main())
