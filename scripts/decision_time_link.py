#!/usr/bin/env python3
r"""Link the coverage model to the stopping rules (fix brief, item 15).

For every device and rate the model predicts the mean time until the k-th exported flow (k = 1 and 3), and the prediction is
compared with the measured mean decision time of the first-flow rule, the first-3 rule and the SPRT.

Prediction.  The device's per-window packet counts n_w come from the TRAINING days (as in coverage_oos.py).  The probability
that a window of length t holds at least k kept packets is  P_k(t) = mean_w P(Binomial(n_w, 1/N) >= k)  (k = 1 is predictor A).
The mean time to the k-th kept packet, capped at C minutes, is  E[min(tau_k, C)] = integral_0^C (1 - P_k(t)) dt  (trapezoid on
the window grid).  A flow is exported one idle timeout after its last packet, so the predicted time to the k-th exported flow
is E[min(tau_k, cap - idle)] + idle, with cap = 240 min and idle = 2 min.  Measured: the mean over episodes (seed 0) of
decision_time_min (episodes without a decision count at the cap), exactly as scored by the Round-5 episode scripts.
Usage: python scripts/decision_time_link.py --config configs/final/theory.yaml --episodes-dir data/interim/final/round5 \
          --out results/final/theory --figure paper/figures/fig7_decision_time_link.pdf
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy.stats import binom, spearmanr  # noqa: E402

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from coverage_oos import resolve  # noqa: E402
from iotdrift.config import load_config  # noqa: E402
from iotdrift.data.labels import load_device_macs  # noqa: E402
from iotdrift.data.load import load_flows  # noqa: E402
from iotdrift.eval.windows import idle_timeout_ms_for, reference_universe  # noqa: E402
from iotdrift.models.train import filter_to_label_set  # noqa: E402
from iotdrift.splits.chrono import chronological_split  # noqa: E402
from iotdrift.theory.coverage import attach_sampling_flags, packet_events, universe_packet_frame  # noqa: E402

CAP = 240.0
IDLE_MIN = 2.0
SPRT_PARAM = "5"  # the primary SPRT threshold (overridable with --sprt-param)
RULES = {"first_flow": (1, "first flow"), "first_k3": (3, "first-3"), "sprt": (None, "SPRT")}


def plot_link(df: pd.DataFrame, rates: list[int], figure: Path) -> None:
    """(a)-(c) forecast (x) vs measured mean decision time (y), one panel per rule."""
    import paper_style as style

    fig, axes = plt.subplots(1, 3, figsize=(style.FULL, 2.6), sharex=True, sharey=True)
    for letter, ax, (rule, (_, name)) in zip("abc", axes, RULES.items(), strict=True):
        for n in rates:
            st = style.rate_style(n)
            g = df[(df.rule == rule) & (df.N == n)]
            ax.scatter(g.pred, g.measured, s=14, marker=st["marker"], color=st["color"], alpha=0.8,
                       linewidths=0)
        ax.plot([1, 300], [1, 300], color=style.REFERENCE_GREY, lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1, 300)
        ax.set_ylim(1, 300)
        ax.set_box_aspect(1)
        style.panel_label(ax, letter, name + (" vote" if rule == "first_k3" else ""))
        ax.tick_params(labelleft=True)
    axes[1].set_xlabel("forecast mean decision time (min)")
    axes[0].set_ylabel("measured (min)")
    handles = [Line2D([], [], marker=style.rate_style(n)["marker"], linestyle="none",
                      color=style.rate_style(n)["color"], label=style.rate_style(n)["label"])
               for n in rates]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(rates))
    style.save(fig, figure.stem, figure.parent)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/final/theory.yaml")
    ap.add_argument("--episodes-dir", default="data/interim/final/round5")
    ap.add_argument("--out", default="results/final/theory")
    ap.add_argument("--figure", default="paper/figures/fig7_decision_time_link.pdf")
    ap.add_argument("--rates", default="10,100,1000")
    ap.add_argument("--sprt-param", default=SPRT_PARAM)
    ap.add_argument("--replot", action="store_true", help="redraw the figure from the saved CSV only")
    args = ap.parse_args()
    if args.replot:
        df = pd.read_csv(Path(args.out) / "decision_time_link.csv")
        plot_link(df, sorted(int(v) for v in df.N.unique()), Path(args.figure))
        return 0
    cfg_path = Path(args.config).resolve()
    root = next((p.parent for p in cfg_path.parents if p.name == "configs"), cfg_path.parent)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    data_config = load_config(resolve(root, cfg["data_config"]))
    split_cfg = yaml.safe_load(resolve(root, cfg["split_config"]).read_text(encoding="utf-8"))
    baseline_cfg = yaml.safe_load(resolve(root, cfg["baseline_config"]).read_text(encoding="utf-8"))
    rates = [int(v) for v in args.rates.split(",")]
    cfg_rates = [int(v) for v in cfg["rates"]]
    grid = sorted(int(v) for v in cfg["tstar_grid_minutes"])
    train_days = [str(d) for d in split_cfg["train_days"]]
    days = [str(d) for d in split_cfg["train_days"] + split_cfg["val_days"] + split_cfg["test_days"]]

    packets = pd.read_parquet(resolve(root, cfg["packets_parquet"]))
    events = attach_sampling_flags(packet_events(packets), len(packets), cfg_rates, int(cfg["bernoulli_seed"]))
    events["device"] = events["device"].astype("category")
    tr_events = events[events["day"].isin(train_days)]
    flow_dir = resolve(root, data_config.flows["out_dir"])
    all_flows = load_flows(flow_dir, 1, days)
    counts = all_flows[all_flows["day"].isin(train_days)]["device"].value_counts()
    catalog = set(load_device_macs(data_config.paths.devices_csv).values())
    min_train = int(baseline_cfg["label_set"]["min_train_flows"])
    label_set = sorted(n for n in sorted(set(all_flows["device"].unique()) | catalog) if int(counts.get(n, 0)) >= min_train)
    splits, _ = chronological_split(load_flows(flow_dir, 1, days), split_cfg)
    splits, _ = filter_to_label_set(splits, label_set)
    idle = idle_timeout_ms_for(data_config.flows, 1, str(data_config.flows.get("timeout_mode", "fixed")))

    nw_by_t = {}
    for t in grid:
        u = reference_universe(splits["train"], t, label_set, rule="start", idle_timeout_ms=idle)
        m = universe_packet_frame(tr_events, u, t, cfg_rates)
        nw_by_t[t] = (m["device"].to_numpy(), m["n_w"].to_numpy())

    def predict(device: str, n: int, k: int) -> float:
        cover = [0.0]
        for t in grid:
            dev, nw = nw_by_t[t]
            w = nw[dev == device]
            cover.append(float(np.mean(binom.sf(k - 1, w, 1.0 / n))) if len(w) else np.nan)
        ts = np.array([0.0] + [float(t) for t in grid])
        surv = 1.0 - np.array(cover)
        c = CAP - IDLE_MIN
        keep = ts <= c
        tt = np.append(ts[keep], c)
        ss = np.append(surv[keep], np.interp(c, ts, surv))
        return float(np.trapezoid(ss, tt)) + IDLE_MIN

    rows = []
    for n in rates:
        ep = pd.read_parquet(Path(args.episodes_dir) / f"episodes_7day_r{n}.parquet")
        ep = ep[ep.seed == 0]
        meas = {
            "first_flow": ep[ep.method == "first_flow"].groupby("device").decision_time_min.mean(),
            "first_k3": ep[(ep.method == "first_k") & (ep.param.astype(str) == "3")].groupby("device").decision_time_min.mean(),
            "sprt": ep[(ep.method == "sprt") & (ep.param.astype(str) == args.sprt_param)].groupby("device").decision_time_min.mean(),
        }
        for dev in label_set:
            p1, p3 = predict(dev, n, 1), predict(dev, n, 3)
            for rule, (k, _) in RULES.items():
                if dev not in meas[rule].index or np.isnan(p1):
                    continue
                rows.append({"device": dev, "N": n, "rule": rule, "pred_k1": p1, "pred_k3": p3,
                             "pred": p1 if rule in ("first_flow", "sprt") else p3, "measured": float(meas[rule][dev])})
    df = pd.DataFrame(rows)
    out = Path(args.out)
    df.to_csv(out / "decision_time_link.csv", index=False)
    summ = []
    for (n, rule), g in df.groupby(["N", "rule"]):
        ratio = g.measured / g.pred
        rho = spearmanr(g.pred, g.measured)[0] if len(g) > 2 else np.nan
        summ.append({"N": n, "rule": rule, "n_devices": len(g), "mae_min": float(np.mean(np.abs(g.pred - g.measured))),
                     "median_ratio": float(np.median(ratio)), "spearman": float(rho),
                     "within_factor2": float(np.mean((ratio > 0.5) & (ratio < 2.0))),
                     "bracket_share": float(np.mean((g.measured >= g.pred_k1 * 0.999) & (g.measured <= g.pred_k3 * 1.001)))})
    s = pd.DataFrame(summ)
    s.to_csv(out / "decision_time_link_summary.csv", index=False)
    print(s.round(3).to_string())

    plot_link(df, rates, Path(args.figure))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
