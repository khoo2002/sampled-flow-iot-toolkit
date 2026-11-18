#!/usr/bin/env python3
r"""Predictor B redone per device, from the TRAINING days (Deep Review P1-a).

Two variants of the Poisson predictor  P_B = 1 - exp(-lambda_d * 60 T / N):

* ``matched``  lambda_d = (mean n_w per ACTIVE training window of device d) / (60 T).  The windows are the same reference windows
  predictor A averages over (device-window pairs holding a 1:1 flow), so P_B = 1 - exp(-mean(n_w)/N) and the only difference to
  predictor A is the order of "average" and "1 - (1-1/N)^n_w" (Jensen).
* ``calendar`` lambda_d = packets of device d on the training days / (training days * 86400 s), the naive rate that also counts
  silent windows.  The test-day rate of the old figure is kept as ``calendar_testday`` for traceability.

The pooled (ALL) value weights the devices by their number of TEST windows (as the measured and predictor-A pooled values do);
``*_unweighted`` is the plain mean over devices.  Writes <theory>/coverage_predb.csv, tstar_predb_device.csv, tstar_predb.csv,
coverage_predb_mae.csv, coverage_predb.md.
Usage: python scripts/coverage_predb.py --config configs/final/theory.yaml
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from iotdrift.config import load_config
from iotdrift.data.labels import load_device_macs
from iotdrift.data.load import load_flows
from iotdrift.eval.windows import idle_timeout_ms_for, reference_universe
from iotdrift.models.train import filter_to_label_set
from iotdrift.splits.chrono import chronological_split
from iotdrift.theory.coverage import attach_sampling_flags, packet_events, pred_b, tstar_b, tstar_from_grid, universe_packet_frame

VARIANTS = ("pred_B_matched", "pred_B_calendar", "pred_B_calendar_testday")


def resolve(root: Path, value) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (root / p).resolve()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/final/theory.yaml")
    args = parser.parse_args()
    cfg_path = Path(args.config).resolve()
    root = next((p.parent for p in cfg_path.parents if p.name == "configs"), cfg_path.parent)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    data_config = load_config(resolve(root, cfg["data_config"]))
    split_cfg = yaml.safe_load(resolve(root, cfg["split_config"]).read_text(encoding="utf-8"))
    baseline_cfg = yaml.safe_load(resolve(root, cfg["baseline_config"]).read_text(encoding="utf-8"))
    rates = [int(v) for v in cfg["rates"]]
    grid = sorted(set(int(v) for v in cfg["bin_minutes"]) | set(int(v) for v in cfg["tstar_grid_minutes"]))
    target = float(cfg["tstar_target"])
    seed = int(cfg["bernoulli_seed"])
    train_days = [str(d) for d in split_cfg["train_days"]]
    test_days = [str(d) for d in split_cfg["test_days"]]
    days = [str(d) for d in split_cfg["train_days"] + split_cfg["val_days"] + split_cfg["test_days"]]

    packets = pd.read_parquet(resolve(root, cfg["packets_parquet"]))
    events = attach_sampling_flags(packet_events(packets), len(packets), rates, seed)
    events["device"] = events["device"].astype("category")
    tr_events = events[events["day"].isin(train_days)]
    te_events = events[events["day"].isin(test_days)]
    lam_cal = (tr_events.groupby("device", observed=True).size() / (len(train_days) * 86_400)).to_dict()
    lam_cal_te = (te_events.groupby("device", observed=True).size() / (len(test_days) * 86_400)).to_dict()

    flow_dir = resolve(root, data_config.flows["out_dir"])
    all_flows = load_flows(flow_dir, 1, days)
    min_train = int(baseline_cfg["label_set"]["min_train_flows"])
    counts = all_flows[all_flows["day"].isin(train_days)]["device"].value_counts()
    catalog = set(load_device_macs(data_config.paths.devices_csv).values())
    label_set = sorted(n for n in sorted(set(all_flows["device"].unique()) | catalog) if int(counts.get(n, 0)) >= min_train)
    splits, _ = chronological_split(load_flows(flow_dir, 1, days), split_cfg)
    splits, _ = filter_to_label_set(splits, label_set)
    idle = idle_timeout_ms_for(data_config.flows, 1, str(data_config.flows.get("timeout_mode", "fixed")))

    rows = []
    for t in grid:
        u_te = reference_universe(splits["test"], t, label_set, rule="start", idle_timeout_ms=idle)
        u_tr = reference_universe(splits["train"], t, label_set, rule="start", idle_timeout_ms=idle)
        m_te = universe_packet_frame(te_events, u_te, t, rates)
        m_tr = universe_packet_frame(tr_events, u_tr, t, rates)
        mean_nw = m_tr.groupby("device", observed=True)["n_w"].mean().to_dict()
        dev_te = m_te["device"].to_numpy()
        for n in rates:
            meas = m_te[f"sys{n}"].to_numpy()
            pred_a_in = m_te[f"pred_A_{n}"].to_numpy()
            per_dev = []
            for dev in pd.unique(dev_te):
                mask = dev_te == dev
                k = int(mask.sum())
                lam_m = mean_nw.get(dev, np.nan) / (60.0 * t)  # packets/s per ACTIVE window
                vals = {
                    "pred_B_matched": pred_b(lam_m, t, n) if not np.isnan(lam_m) else np.nan,
                    "pred_B_calendar": pred_b(lam_cal[dev], t, n) if dev in lam_cal else np.nan,
                    "pred_B_calendar_testday": pred_b(lam_cal_te[dev], t, n) if dev in lam_cal_te else np.nan,
                }
                per_dev.append((k, vals))
                rows.append({"device": str(dev), "N": n, "T": t, "n_windows": k, "measured_packet": float(meas[mask].mean()),
                             "lambda_matched": lam_m, "lambda_calendar": lam_cal.get(dev, np.nan), **vals})
            pooled = {"device": "ALL", "N": n, "T": t, "n_windows": len(m_te), "measured_packet": float(meas.mean()),
                      "lambda_matched": np.nan, "lambda_calendar": np.nan}
            for v in VARIANTS:
                ok = [(k, vals[v]) for k, vals in per_dev if not np.isnan(vals[v])]
                w = sum(k for k, _ in ok)
                pooled[v] = sum(k * x for k, x in ok) / w if w else np.nan
                pooled[v + "_unweighted"] = float(np.mean([x for _, x in ok])) if ok else np.nan
            rows.append(pooled)
    df = pd.DataFrame(rows)
    out = resolve(root, cfg["output"]["tstar_csv"]).parent
    df.to_csv(out / "coverage_predb.csv", index=False)

    bins = [int(v) for v in cfg["bin_minutes"]]
    dev = df[df.device != "ALL"]
    sel = dev[dev["T"].isin(bins)]
    mae_rows = []
    for v in VARIANTS:
        ok = sel[sel[v].notna()]
        mae_rows.append({"estimator": v, "N": 0, "mae_packet": float(np.mean(np.abs(ok[v] - ok.measured_packet))),
                         "mean_signed_error": float(np.mean(ok[v] - ok.measured_packet))})
        for n in rates:
            o = ok[ok.N == n]
            mae_rows.append({"estimator": v, "N": n, "mae_packet": float(np.mean(np.abs(o[v] - o.measured_packet))),
                             "mean_signed_error": float(np.mean(o[v] - o.measured_packet))})
    pd.DataFrame(mae_rows).to_csv(out / "coverage_predb_mae.csv", index=False)

    # T*: pooled curve (grid) per variant, per-device curve for the matched variant (it depends on T), closed form for the calendar one
    ts_rows, dev_rows = [], []
    for n in rates:
        a = df[(df.device == "ALL") & (df.N == n)].sort_values("T")
        for col in ("measured_packet",) + VARIANTS:
            v, flag = tstar_from_grid(a["T"].to_numpy(), a[col].to_numpy(), target)
            ts_rows.append({"N": n, "method": col, "tstar_minutes": v, "flag": flag})
        for dname in sorted(dev.device.unique()):
            d = dev[(dev.device == dname) & (dev.N == n)].sort_values("T")
            if not d["pred_B_matched"].isna().any():
                v, flag = tstar_from_grid(d["T"].to_numpy(), d["pred_B_matched"].to_numpy(), target)
                dev_rows.append({"device": dname, "N": n, "method": "pred_B_matched", "tstar_minutes": v, "flag": flag})
            for col, lam in (("pred_B_calendar", lam_cal), ("pred_B_calendar_testday", lam_cal_te)):
                lam_d = float(lam.get(dname, 0.0))
                dev_rows.append({"device": dname, "N": n, "method": col, "tstar_minutes": tstar_b(lam_d, n) if lam_d > 0 else np.nan,
                                 "flag": "closed"})
    ts = pd.DataFrame(ts_rows)
    ts.to_csv(out / "tstar_predb.csv", index=False)
    pd.DataFrame(dev_rows).to_csv(out / "tstar_predb_device.csv", index=False)

    # tidy summary for the registry: pooled values at T = 1, MAE / bias, B vs A (Jensen) on the device-window grid
    oos = pd.read_csv(out / "coverage_oos.csv")
    both = dev.merge(oos[oos.device != "ALL"][["device", "N", "T", "pred_A_oos"]], on=["device", "N", "T"])
    both = both[both["T"].isin(bins)].dropna(subset=["pred_A_oos", "pred_B_matched"])
    tidy = []
    for r in mae_rows:
        tidy.append({"metric": "mae_packet", "estimator": r["estimator"], "N": r["N"], "value": r["mae_packet"]})
        tidy.append({"metric": "signed_error", "estimator": r["estimator"], "N": r["N"], "value": r["mean_signed_error"]})
    for n in rates:
        row = df[(df.device == "ALL") & (df.N == n) & (df["T"] == 1)].iloc[0]
        for col in ("measured_packet", *VARIANTS):
            tidy.append({"metric": "pooled_T1", "estimator": col, "N": n, "value": float(row[col])})
        b = both[both.N == n]
        tidy.append({"metric": "b_ge_a_share", "estimator": "pred_B_matched", "N": n, "value": float((b.pred_B_matched >= b.pred_A_oos - 1e-12).mean())})
        tidy.append({"metric": "b_minus_a", "estimator": "pred_B_matched", "N": n, "value": float((b.pred_B_matched - b.pred_A_oos).mean())})
        for col in ("measured_packet", *VARIANTS):
            tidy.append({"metric": "tstar", "estimator": col, "N": n, "value": float(ts[(ts.N == n) & (ts.method == col)].tstar_minutes.iloc[0])})
    tidy.append({"metric": "b_ge_a_share", "estimator": "pred_B_matched", "N": 0, "value": float((both.pred_B_matched >= both.pred_A_oos - 1e-12).mean())})
    tidy.append({"metric": "b_minus_a", "estimator": "pred_B_matched", "N": 0, "value": float((both.pred_B_matched - both.pred_A_oos).mean())})
    pd.DataFrame(tidy).to_csv(out / "coverage_predb_summary.csv", index=False)
    lines = ["# Predictor B from the training days", "", "MAE / mean signed error of predicted minus measured packet-level coverage "
             "(device x N x T, T in " + str(bins) + "); N = 0 pools the rates:", "", pd.DataFrame(mae_rows).round(4).to_string(index=False), "",
             "Pooled coverage at T = 1 min:", ""]
    p1 = df[(df.device == "ALL") & (df["T"] == 1)][["N", "measured_packet", *VARIANTS]]
    lines += [p1.round(4).to_string(index=False), "", "T* (min) from the pooled coverage curve:", "",
              ts.pivot(index="N", columns="method", values="tstar_minutes").round(2).to_string()]
    (out / "coverage_predb.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
