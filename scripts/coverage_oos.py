#!/usr/bin/env python3
r"""Out-of-sample test of the coverage model (fix brief, item 14).

(a) Each device's per-window packet-count distribution is taken from the TRAINING days; the coverage of the TEST days is
    predicted as  g_d(T, N) = mean over the device's training windows of 1 - (1 - 1/N)^{n_w}  (predictor A, fitted out of
    sample) and compared with the measured packet-level coverage of the test days.  T* is read from the predicted pooled
    coverage curve and compared with the measured T* (and with the in-sample predictor A).
(b) Predictor A from SAMPLED counts only (what an operator who has no unsampled capture can do).  In a window with s kept
    packets the unsampled count is estimated as n_hat = N * s; windows with s = 0 are invisible, so the number of windows is
    estimated by Horvitz-Thompson, M_hat = sum over covered windows of 1 / (1 - (1 - 1/N)^{n_hat}), and the coverage is
    |covered| / M_hat.  Fitted on the sampled training days at the deployed rate, predicted for the test days.
The window universe (device-window pairs with a flow at 1:1) comes from the training / test days respectively; the pooled
(ALL) value weights the devices by their number of TEST windows, as the measured pooled coverage does.
Writes <results>/theory/coverage_oos.csv, tstar_oos.csv, coverage_oos.md.  Usage: python scripts/coverage_oos.py --config configs/final/theory.yaml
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
from iotdrift.theory.coverage import attach_sampling_flags, pred_a, packet_events, tstar_from_grid, universe_packet_frame


def resolve(root: Path, value) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (root / p).resolve()


def sampled_counts(events: pd.DataFrame, universe: pd.DataFrame, t_minutes: int, n: int) -> np.ndarray:
    """Number of KEPT (systematic 1-in-N) packets of each universe window."""
    ev = events.assign(device=events["device"].astype("category"))
    cats = ev["device"].cat.categories
    codes = ev["device"].cat.codes.to_numpy().astype("int64")
    ms = np.floor(ev["ts"].to_numpy(dtype=float) * 1000.0).astype("int64")
    bins = ms // (int(t_minutes) * 60_000)
    ub = universe["bin"].to_numpy().astype("int64")
    uc = pd.Categorical(universe["device"], categories=cats).codes.astype("int64")
    lo = int(min(bins.min(), ub.min()))
    span = int(max(bins.max(), ub.max())) - lo + 1
    key = codes * span + (bins - lo)
    kept = ev[f"sys{n}"].to_numpy()
    counts = np.bincount(key[kept], minlength=len(cats) * span)
    ukey = np.where(uc >= 0, uc * span + (ub - lo), -1)
    out = np.zeros(len(universe), dtype="int64")
    ok = ukey >= 0
    out[ok] = counts[ukey[ok]]
    return out


def ht_coverage(s: np.ndarray, n: int) -> float:
    """Horvitz-Thompson coverage estimate from the kept counts of the windows the observer sees."""
    s = s[s > 0]
    if s.size == 0:
        return float("nan")
    p_hat = 1.0 - (1.0 - 1.0 / n) ** (n * s.astype(float))
    return float(s.size / np.sum(1.0 / p_hat))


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
        for n in rates:
            s_tr = sampled_counts(tr_events, u_tr, t, n)
            fit_a, fit_b = {}, {}
            for dev in set(m_tr["device"]):
                mask = (m_tr["device"] == dev).to_numpy()
                fit_a[dev] = float(np.mean(m_tr.loc[mask, f"pred_A_{n}"]))
                fit_b[dev] = ht_coverage(s_tr[mask], n)
            dev_te = m_te["device"].to_numpy()
            meas = m_te[f"sys{n}"].to_numpy()
            ins = m_te[f"pred_A_{n}"].to_numpy()
            pooled = {"device": "ALL", "N": n, "T": t, "n_windows": len(m_te), "measured_packet": float(meas.mean()), "pred_A_insample": float(ins.mean())}
            wa = wb = wsum = 0.0
            for dev in pd.unique(dev_te):
                mask = dev_te == dev
                k = int(mask.sum())
                a = fit_a.get(dev, np.nan)
                b = fit_b.get(dev, np.nan)
                rows.append({"device": str(dev), "N": n, "T": t, "n_windows": k, "measured_packet": float(meas[mask].mean()),
                             "pred_A_insample": float(ins[mask].mean()), "pred_A_oos": a, "pred_A_sampled": b})
                if not np.isnan(a):
                    wa += k * a
                    wsum += k
                if not np.isnan(b):
                    wb += k * b
            pooled["pred_A_oos"] = wa / wsum if wsum else np.nan
            pooled["pred_A_sampled"] = wb / wsum if wsum else np.nan
            rows.append(pooled)
    df = pd.DataFrame(rows)
    out = resolve(root, cfg["output"]["tstar_csv"]).parent
    df.to_csv(out / "coverage_oos.csv", index=False)

    dev = df[df.device != "ALL"]
    bins = [int(v) for v in cfg["bin_minutes"]]
    sel = dev[dev["T"].isin(bins)]
    summary = {}
    for col in ("pred_A_insample", "pred_A_oos", "pred_A_sampled"):
        ok = sel[sel[col].notna()]
        summary[col] = float(np.mean(np.abs(ok[col] - ok.measured_packet)))
    ts_rows = []
    for n in rates:
        a = df[(df.device == "ALL") & (df.N == n)].sort_values("T")
        for col in ("measured_packet", "pred_A_insample", "pred_A_oos", "pred_A_sampled"):
            v, flag = tstar_from_grid(a["T"].to_numpy(), a[col].to_numpy(), target)
            ts_rows.append({"N": n, "method": col, "tstar_minutes": v, "flag": flag})
    ts = pd.DataFrame(ts_rows)
    ts.to_csv(out / "tstar_oos.csv", index=False)
    pd.DataFrame([{"estimator": k, "mae_packet": v} for k, v in summary.items()]).to_csv(out / "coverage_oos_mae.csv", index=False)
    # per-device T* (all devices that have a full curve) for the scatter of Figure 4(b); predictor B uses the mean packet rate
    sec = len(test_days) * 86_400
    lam = (te_events.groupby("device", observed=True).size() / sec).to_dict()
    dev_rows = []
    for n in rates:
        for dname in sorted(dev.device.unique()):
            a = dev[(dev.device == dname) & (dev.N == n)].sort_values("T")
            for col in ("measured_packet", "pred_A_insample", "pred_A_oos", "pred_A_sampled"):
                if a[col].isna().any():
                    continue
                v, flag = tstar_from_grid(a["T"].to_numpy(), a[col].to_numpy(), target)
                dev_rows.append({"device": dname, "N": n, "method": col, "tstar_minutes": v, "flag": flag})
            lam_d = float(lam.get(dname, 0.0))
            dev_rows.append({"device": dname, "N": n, "method": "pred_B", "tstar_minutes": (n * np.log(10.0) / (lam_d * 60.0)) if lam_d > 0 else np.nan, "flag": "closed"})
    pd.DataFrame(dev_rows).to_csv(out / "tstar_oos_device.csv", index=False)
    tidy = []
    for col in ("pred_A_insample", "pred_A_oos", "pred_A_sampled"):
        ok = sel[sel[col].notna()]
        tidy.append({"metric": "mae_packet", "estimator": col, "N": 0, "value": summary[col]})
        for n in rates:
            o = ok[ok.N == n]
            tidy.append({"metric": "mae_packet", "estimator": col, "N": n, "value": float(np.mean(np.abs(o[col] - o.measured_packet)))})
    for r in ts_rows:
        tidy.append({"metric": "tstar", "estimator": r["method"], "N": r["N"], "value": r["tstar_minutes"]})
    pd.DataFrame(tidy).to_csv(out / "coverage_oos_summary.csv", index=False)
    lines = ["# Out-of-sample coverage model", "", "MAE of predicted vs measured packet-level coverage (device x N x T, T in " + str(bins) + "):", ""]
    lines += [f"- {k}: {v:.4f}" for k, v in summary.items()]
    lines += ["", "T* (min) from the pooled coverage curve:", "", ts.pivot(index="N", columns="method", values="tstar_minutes").round(2).to_string()]
    (out / "coverage_oos.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
