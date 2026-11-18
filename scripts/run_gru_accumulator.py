#!/usr/bin/env python3
"""Task O: compact learned accumulator (GRU) on the Task L episodes.

One GRU reads the per-minute episode features (mean/max flow probabilities,
flow count, empty flag, time since the last non-empty step) and decides at every
budget causally.  It is trained on the calibration episodes (2016-11-21/22) with
the AUXILIARY per-rate RF probabilities, sampling-augmented over rates 1/10/100/
1000 (mixed in every batch), and tested on the Task L test episodes with the MAIN
per-rate RF probabilities.  Comparisons against the Task L fixed/bayes/ewma/hmm
and SPRT numbers are read from ``results/accumulators/*.csv`` (a missing file
yields ``missing`` cells).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from iotdrift.config import load_config
from iotdrift.data.labels import is_device_to_device, load_device_macs
from iotdrift.data.load import load_flows
from iotdrift.eval.accumulate import availability_frame, test_grid_bounds
from iotdrift.eval.accumulators import (
    MINUTE_MS,
    build_episodes,
    episode_flow_index,
    interp_at_time,
    per_device_recall,
    score_labels,
    wilcoxon_rows,
)
from iotdrift.features.build import split_xy
from iotdrift.models.calibration import smooth
from iotdrift.models.gru_accumulator import (
    count_parameters,
    predict_adaptive,
    predict_budgets,
    step_features,
    time_per_step,
    train_gru,
)
from iotdrift.models.train import (
    aligned_proba,
    build_model_configs,
    filter_to_label_set,
    fit_model,
)
from iotdrift.provenance import write_run_metadata
from iotdrift.splits.chrono import chronological_split

ACCUMULATORS = ["bayes", "ewma", "hmm"]


def _load_sibling() -> ModuleType:
    """Import scripts/run_accumulators.py (``scripts`` is not a package)."""
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import run_accumulators

    return run_accumulators


ra = _load_sibling()


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _seed_mean_recall(records: list[dict[str, tuple[float, int]]]) -> dict[str, tuple[float, int]]:
    """Seed-mean per-device recall from a list of per-device recall mappings."""
    collected: dict[str, list[float]] = {}
    sizes: dict[str, int] = {}
    for per_device in records:
        for device, (recall, count) in per_device.items():
            collected.setdefault(device, []).append(recall)
            sizes[device] = count
    return {device: (float(np.mean(values)), sizes[device]) for device, values in collected.items()}


def _taskl_recall(
    per_device_df: pd.DataFrame, rate: int, method: str, budget: float
) -> dict[str, tuple[float, int]]:
    """Task L seed-mean per-device recall for one (rate, method, t)."""
    subset = per_device_df[
        (per_device_df["rate"] == rate)
        & (per_device_df["method"] == method)
        & (per_device_df["t"] == budget)
    ]
    return {
        str(row.device): (float(row.recall), int(row.n_episodes)) for row in subset.itertuples()
    }


def _best_accumulator(summary_df: pd.DataFrame, rate: int, best_at: int) -> str:
    """Task L's best statistical accumulator at ``best_at`` (by seed-mean F1)."""
    subset = summary_df[
        (summary_df["rate"] == rate)
        & (summary_df["t"] == best_at)
        & (summary_df["method"].isin(ACCUMULATORS))
    ]
    if subset.empty:
        return "missing"
    means = subset.groupby("method")["macro_f1"].mean()
    return str(means.idxmax())


def _taskl_f1(summary_df: pd.DataFrame, rate: int, method: str, t: int) -> float:
    """Task L seed-mean macro-F1 for one (rate, method, t), or NaN."""
    subset = summary_df[
        (summary_df["rate"] == rate) & (summary_df["method"] == method) & (summary_df["t"] == t)
    ]
    return float(subset["macro_f1"].mean()) if not subset.empty else float("nan")


def _sprt_curve(sprt_df: pd.DataFrame, rate: int) -> pd.DataFrame:
    """SPRT seed-mean (time, F1, accuracy) per threshold, sorted by time."""
    subset = sprt_df[sprt_df["rate"] == rate]
    if subset.empty:
        return pd.DataFrame(columns=["t", "macro_f1", "accuracy"])
    grouped = subset.groupby("threshold").agg(
        t=("mean_time_minutes", "mean"),
        macro_f1=("macro_f1", "mean"),
        accuracy=("accuracy", "mean"),
    )
    return grouped.sort_values("t")


def _fmt(value: float, digits: int = 4) -> str:
    """Format a float, or ``n/a`` for NaN/None."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "n/a"
    return f"{value:.{digits}f}"


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    """Write a list of dicts to CSV, creating the parent directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"Wrote {path}")


# --------------------------------------------------------------------------- #
# Comparisons
# --------------------------------------------------------------------------- #
def _wilcoxon_table(
    gru_recall: dict[tuple[int, int], list[dict[str, tuple[float, int]]]],
    gru_adaptive_recall: dict[tuple[int, float], list[dict[str, tuple[float, int]]]],
    adaptive_rows: list[dict[str, Any]],
    summary_df: pd.DataFrame | None,
    per_device_df: pd.DataFrame | None,
    sprt_df: pd.DataFrame | None,
    rates: list[int],
    compare_budgets: list[int],
    best_at: int,
    p_values: list[float],
    target: float,
) -> tuple[list[dict[str, Any]], dict[int, str]]:
    """Fixed-budget and matched-time per-device Wilcoxon rows.

    Fixed budgets: GRU vs Task L ``fixed`` and vs the best statistical
    accumulator.  Matched time: for the ``p`` whose GRU mean time is closest to
    ``target`` minutes, GRU vs SPRT interpolated at the GRU mean time.
    """
    rows: list[dict[str, Any]] = []
    best_by_rate: dict[int, str] = {}
    for rate in rates:
        best = "missing"
        if summary_df is not None:
            best = _best_accumulator(summary_df, rate, best_at)
        best_by_rate[rate] = best
        for budget in compare_budgets:
            gru = _seed_mean_recall(gru_recall.get((rate, budget), []))
            if not gru:
                continue
            if per_device_df is not None:
                fixed = _taskl_recall(per_device_df, rate, "fixed", budget)
                if fixed:
                    row = wilcoxon_rows(gru, fixed, rate, budget, "gru", "fixed")
                    row["section"] = "fixed"
                    rows.append(row)
                if best != "missing":
                    reference = _taskl_recall(per_device_df, rate, best, budget)
                    if reference:
                        row = wilcoxon_rows(gru, reference, rate, budget, "gru", best)
                        row["section"] = "fixed"
                        rows.append(row)
    # Matched-time row: the p closest to the target mean time.
    if per_device_df is not None and sprt_df is not None:
        for rate in rates:
            curve = _sprt_curve(sprt_df, rate)
            if curve.empty:
                continue
            candidates = {
                p: float(
                    np.mean(
                        [
                            row["mean_time_minutes"]
                            for row in adaptive_rows
                            if row["rate"] == rate and row["p"] == p
                        ]
                    )
                )
                for p in p_values
            }
            p_star = min(candidates, key=lambda p: abs(candidates[p] - target))
            m = candidates[p_star]
            gru = _seed_mean_recall(gru_adaptive_recall.get((rate, p_star), []))
            subset = per_device_df[
                (per_device_df["rate"] == rate) & (per_device_df["method"] == "sprt")
            ]
            device_curves: dict[str, dict[float, tuple[float, int]]] = {}
            for row in subset.itertuples():
                device_curves.setdefault(str(row.device), {})[float(row.threshold)] = (
                    float(row.recall),
                    int(row.n_episodes),
                )
            times = {float(threshold): float(value) for threshold, value in curve["t"].items()}
            sprt_at: dict[str, tuple[float, int]] = {}
            for device, values in device_curves.items():
                xs = [times[th] for th in values if th in times]
                ys = [values[th][0] for th in values if th in times]
                if not xs:
                    continue
                value, _ = interp_at_time(xs, ys, m)
                sprt_at[device] = (value, next(iter(values.values()))[1])
            if gru and sprt_at:
                row = wilcoxon_rows(gru, sprt_at, rate, m, f"gru@{p_star:g}", "sprt@matched")
                row["section"] = "matched_time"
                rows.append(row)
    return rows, best_by_rate


def _matched_time_rows(
    adaptive_rows: list[dict[str, Any]],
    sprt_df: pd.DataFrame | None,
    rates: list[int],
    p_values: list[float],
) -> list[dict[str, Any]]:
    """GRU adaptive vs SPRT interpolated at each p's GRU mean time."""
    rows: list[dict[str, Any]] = []
    for rate in rates:
        if sprt_df is None:
            continue
        curve = _sprt_curve(sprt_df, rate)
        if curve.empty:
            continue
        for p in p_values:
            cell = [r for r in adaptive_rows if r["rate"] == rate and r["p"] == p]
            if not cell:
                continue
            m = float(np.mean([r["mean_time_minutes"] for r in cell]))
            f1 = float(np.mean([r["macro_f1"] for r in cell]))
            acc = float(np.mean([r["accuracy"] for r in cell]))
            f1_at, clamp_f1 = interp_at_time(curve["t"].to_numpy(), curve["macro_f1"].to_numpy(), m)
            acc_at, clamp_acc = interp_at_time(
                curve["t"].to_numpy(), curve["accuracy"].to_numpy(), m
            )
            rows.append(
                {
                    "rate": rate,
                    "p": p,
                    "gru_mean_time": m,
                    "gru_macro_f1": f1,
                    "gru_accuracy": acc,
                    "sprt_macro_f1_at_m": f1_at,
                    "sprt_accuracy_at_m": acc_at,
                    "delta_f1": f1 - f1_at,
                    "delta_acc": acc - acc_at,
                    "clamped": bool(clamp_f1 or clamp_acc),
                }
            )
    return rows


# --------------------------------------------------------------------------- #
# Figure
# --------------------------------------------------------------------------- #
def make_figure(
    summary_rows: list[dict[str, Any]],
    adaptive_rows: list[dict[str, Any]],
    summary_df: pd.DataFrame | None,
    sprt_df: pd.DataFrame | None,
    best_by_rate: dict[int, str],
    rates: list[int],
    budgets: list[int],
    path: Path,
) -> None:
    """Left: macro-F1 vs t, GRU vs the best Task L accumulator.  Right: accuracy
    vs mean time, GRU adaptive vs SPRT."""
    rate_colors = {1: "tab:blue", 10: "tab:orange", 100: "tab:green", 1000: "tab:red"}
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5))
    ax = axes[0]
    for rate in rates:
        color = rate_colors.get(rate, "grey")
        gru = [
            float(
                np.mean([r["macro_f1"] for r in summary_rows if r["rate"] == rate and r["t"] == t])
            )
            for t in budgets
        ]
        ax.plot(budgets, gru, marker="o", color=color, label=f"GRU 1:{rate}")
        best = best_by_rate.get(rate, "missing")
        if summary_df is not None and best != "missing":
            curve = [_taskl_f1(summary_df, rate, best, t) for t in budgets]
            ax.plot(
                budgets,
                curve,
                marker="s",
                linestyle="--",
                color=color,
                alpha=0.6,
                label=f"{best} 1:{rate}",
            )
    ax.set_xscale("log")
    ax.set_xticks(budgets)
    ax.set_xticklabels([str(b) for b in budgets], fontsize=7)
    ax.set_xlabel("Budget t (minutes, log scale)")
    ax.set_ylabel("Macro-F1 (missed = wrong)")
    ax.set_ylim(0.0, 1.02)
    ax.set_title("Macro-F1 vs budget: GRU vs best Task L accumulator")
    ax.legend(fontsize=7, loc="lower right")

    ax = axes[1]
    for rate in rates:
        color = rate_colors.get(rate, "grey")
        rows = sorted(
            [r for r in adaptive_rows if r["rate"] == rate], key=lambda r: r["mean_time_minutes"]
        )
        ax.plot(
            [r["mean_time_minutes"] for r in rows],
            [r["accuracy"] for r in rows],
            marker="o",
            color=color,
            label=f"GRU 1:{rate}",
        )
        if sprt_df is not None:
            curve = _sprt_curve(sprt_df, rate)
            if not curve.empty:
                ax.plot(
                    curve["t"],
                    curve["accuracy"],
                    marker=".",
                    linestyle="--",
                    color=color,
                    alpha=0.6,
                    label=f"SPRT 1:{rate}",
                )
    ax.set_xscale("log")
    ax.set_xlabel("Mean time to decision (minutes, log scale)")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.02)
    ax.set_title("Accuracy vs mean time: GRU adaptive vs SPRT")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {path}")


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def _write_report(
    summary_rows: list[dict[str, Any]],
    adaptive_rows: list[dict[str, Any]],
    training_rows: list[dict[str, Any]],
    timing_rows: list[dict[str, Any]],
    wilcoxon_table: list[dict[str, Any]],
    matched_time_rows: list[dict[str, Any]],
    summary_df: pd.DataFrame | None,
    sprt_df: pd.DataFrame | None,
    best_by_rate: dict[int, str],
    rates: list[int],
    seeds: list[int],
    budgets: list[int],
    p_values: list[float],
    compare_budgets: list[int],
    meta: dict[str, Any],
    path: Path,
) -> None:
    """Write results/gru_accumulator/report.md (numbers only)."""
    lines: list[str] = [
        "# Task O: compact learned accumulator (GRU)",
        "",
        "## Setup",
        "",
        f"- One 1-layer GRU (hidden {meta['hidden']}) for all rates; parameter count "
        f"{meta['n_params']} (< 100k).",
        "- Rates " + ", ".join(f"1:{r}" for r in rates) + f", seeds {seeds}.",
        f"- Step = {meta['step_minutes']} min, cap = {meta['cap_minutes']} min, episodes every "
        f"{meta['episode_every']} min on the Task L export-rule universe "
        f"({meta['n_episodes']} episodes).",
        f"- Training: calibration episodes ({', '.join(meta['cal_days'])}) with the AUXILIARY RF "
        "of each rate; sampling augmentation over rates "
        + ", ".join(f"1:{r}" for r in meta["augment_rates"])
        + " (mixed in every batch).",
        f"- Validation: calibration episodes whose start is in the last "
        f"{meta['validation_share']:.0%} of the calibration grid; Adam lr "
        f"{meta['learning_rate']:g}, batch {meta['batch_size']}, max {meta['max_epochs']} "
        f"epochs, patience {meta['patience']}.",
        "- Test: Task L test episodes with the MAIN per-rate RF probabilities "
        f"(smoothed, eps = {meta['eps']:g}); prediction at budget t is the arg-max of the head "
        "output after step t-1, ``none`` when the episode has had no flow in [s, s + t).",
        f"- Adaptive stopping thresholds p = {p_values}.",
        "",
        "## Parameters and CPU inference time (1 thread, batch 1, single step)",
        "",
        "| seed | median us | p95 us | repetitions | n_params |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in timing_rows:
        lines.append(
            f"| {row['seed']} | {_fmt(row['median_us'], 1)} | {_fmt(row['p95_us'], 1)} | "
            f"{row['repetitions']} | {row['n_params']} |"
        )

    lines += ["", "## Training (last rows per seed)", ""]
    lines += ["| seed | epoch | train_loss | val_loss |", "|---:|---:|---:|---:|"]
    for seed in seeds:
        seed_rows = [r for r in training_rows if r["seed"] == seed]
        for row in seed_rows[-5:]:
            lines.append(
                f"| {row['seed']} | {row['epoch']} | {_fmt(row['train_loss'])} | "
                f"{_fmt(row['val_loss'])} |"
            )

    lines += ["", "## Summary: GRU vs Task L (seed-mean macro-F1, compare budgets)", ""]
    for rate in rates:
        best = best_by_rate.get(rate, "missing")
        lines += [
            f"### Rate 1:{rate} (best Task L accumulator = {best})",
            "",
            "| t | GRU F1 | fixed F1 | best F1 | GRU - best |",
            "|---:|---:|---:|---:|---:|",
        ]
        for t in compare_budgets:
            gru = float(
                np.mean([r["macro_f1"] for r in summary_rows if r["rate"] == rate and r["t"] == t])
            )
            fixed = (
                _taskl_f1(summary_df, rate, "fixed", t) if summary_df is not None else float("nan")
            )
            best_f1 = (
                _taskl_f1(summary_df, rate, best, t)
                if summary_df is not None and best != "missing"
                else float("nan")
            )
            lines.append(
                f"| {t} | {_fmt(gru)} | {_fmt(fixed)} | {_fmt(best_f1)} | {_fmt(gru - best_f1)} |"
            )
        lines.append("")

    lines += ["## Summary CSV (all rows)", ""]
    lines += [
        "| rate | seed | method | t | macro_f1 | accuracy | coverage | n_episodes |",
        "|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            f"| 1:{row['rate']} | {row['seed']} | {row['method']} | {row['t']} | "
            f"{_fmt(row['macro_f1'])} | {_fmt(row['accuracy'])} | {_fmt(row['coverage'])} | "
            f"{row['n_episodes']} |"
        )

    lines += ["", "## Adaptive stopping (seed-mean per p)", ""]
    for rate in rates:
        lines += [
            f"### Rate 1:{rate}",
            "",
            "| seed | p | macro_f1 | accuracy | mean time | median time | undecided |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in adaptive_rows:
            if row["rate"] != rate:
                continue
            lines.append(
                f"| {row['seed']} | {row['p']:g} | {_fmt(row['macro_f1'])} | "
                f"{_fmt(row['accuracy'])} | {_fmt(row['mean_time_minutes'], 3)} | "
                f"{_fmt(row['median_time_minutes'], 3)} | {_fmt(row['undecided_share'], 3)} |"
            )
        lines.append("")

    lines += [
        "",
        "## Matched mean time (GRU adaptive vs SPRT at the GRU mean time)",
        "",
        "For every rate and p, the SPRT macro-F1 and accuracy are read at the GRU's "
        "seed-mean time (log-t interpolation on the SPRT threshold curve; `clamped` marks "
        "a time outside the SPRT curve, where the endpoint value is reported). `delta` = "
        "GRU minus SPRT.",
        "",
        "| rate | p | GRU m (min) | GRU F1 | GRU acc | SPRT F1 @ m | SPRT acc @ m | "
        "delta F1 | delta acc | clamped |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in matched_time_rows:
        lines.append(
            f"| 1:{row['rate']} | {row['p']:g} | {_fmt(row['gru_mean_time'], 3)} | "
            f"{_fmt(row['gru_macro_f1'])} | {_fmt(row['gru_accuracy'])} | "
            f"{_fmt(row['sprt_macro_f1_at_m'])} | {_fmt(row['sprt_accuracy_at_m'])} | "
            f"{_fmt(row['delta_f1'], 4)} | {_fmt(row['delta_acc'], 4)} | {row['clamped']} |"
        )

    lines += [
        "",
        "## Wilcoxon signed-rank (per-device recall, paired over devices, seed-mean)",
        "",
        "`k/n` counts the devices with a strictly positive difference `a - b`; `n_tied` the "
        "exact ties.  `fixed` rows compare GRU at a budget with Task L fixed and with the best "
        "Task L accumulator at the same budget.  `matched_time` compares GRU adaptive (at the "
        "p whose mean time is closest to 30 min) with SPRT at the GRU mean time "
        "(per-device SPRT recall interpolated on log t).",
        "",
        "| section | rate | t | method_a | method_b | n_devices | k/n | n_tied | statistic | "
        "p_value | median_diff |",
        "|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in wilcoxon_table:
        ties = int(row.get("n_tied", 0))
        improved = int(row.get("k_improved", 0))
        lines.append(
            f"| {row['section']} | 1:{row['rate']} | {row['t']:g} | {row['method_a']} | "
            f"{row['method_b']} | {row['n_devices']} | {improved}/{row['n_devices']} | {ties} | "
            f"{_fmt(row['statistic'], 3)} | {_fmt(row['p_value'], 4)} | "
            f"{_fmt(row['median_difference'], 4)} |"
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {path}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    """CLI entry point for the Task O GRU accumulator."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/gru_accumulator.yaml")
    parser.add_argument("--rates", type=int, nargs="+", default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    args = parser.parse_args()

    started = time.perf_counter()
    cfg_path = Path(args.config).resolve()
    root = ra._project_root(cfg_path)
    cfg = ra._load_yaml(cfg_path)
    # CPU threads for the RF fits and GRU training (the timing probe stays at 1).
    threads = int(cfg.get("threads", 4))
    torch.set_num_threads(threads)

    acc_cfg_path = ra._resolve(root, cfg["accumulators_config"])
    acc_cfg = ra._load_yaml(acc_cfg_path)
    windows_cfg_path = ra._resolve(root, acc_cfg["windows_config"])
    windows_cfg = ra._load_yaml(windows_cfg_path)
    baseline_cfg_path = ra._resolve(root, windows_cfg["baseline_config"])
    baseline_cfg = ra._load_yaml(baseline_cfg_path)
    data_cfg_path = ra._resolve(root, baseline_cfg["data_config"])
    data_config = load_config(data_cfg_path)
    split_cfg_path = ra._resolve(root, baseline_cfg["split_config"])
    split_cfg = ra._load_yaml(split_cfg_path)

    # --- shared Task L settings ------------------------------------------
    rates = [int(r) for r in (args.rates or acc_cfg["rates"])]
    seeds = [int(s) for s in (args.seeds or acc_cfg["seeds"])]
    step_minutes = int(acc_cfg["step_minutes"])
    step_ms = step_minutes * MINUTE_MS
    episode_every = int(acc_cfg["episode_every_minutes"])
    cap_minutes = int(acc_cfg["cap_minutes"])
    cap_ms = cap_minutes * MINUTE_MS
    budgets = [int(b) for b in acc_cfg["budgets_minutes"]]
    eps = float(acc_cfg["smoothing_eps"])
    cal_days = [str(day) for day in acc_cfg["calibration"]["days"]]
    aux_exclude_days = [str(day) for day in acc_cfg["calibration"]["aux_exclude_days"]]
    model = str(acc_cfg["model"])
    model_cfg = build_model_configs([model], baseline_cfg["models"])[model]
    # RF threads: at most `threads`, and never more than the baseline config allows,
    # so the final config mirror (n_jobs=1) keeps the RF single-threaded.
    model_cfg["n_jobs"] = min(threads, int(model_cfg.get("n_jobs", threads)))

    # --- Task O settings --------------------------------------------------
    augment_rates = [int(r) for r in cfg["augment_rates"]]
    hidden = int(cfg["hidden"])
    lr = float(cfg["learning_rate"])
    batch = int(cfg["batch_size"])
    max_epochs = int(cfg["max_epochs"])
    patience = int(cfg["patience"])
    val_share = float(cfg["validation_share"])
    p_values = [float(p) for p in cfg["p_values"]]
    time_reps = int(cfg["time_repetitions"])
    compare_budgets = [int(b) for b in cfg["compare_budgets"]]
    best_at = int(cfg["best_at_minutes"])
    matched_target = float(cfg["matched_time_target_minutes"])
    task_l_dir = ra._resolve(root, cfg["task_l_dir"])

    use_src_port = bool(windows_cfg.get("use_src_port", True))
    exclude_features = () if use_src_port else ("src_port",)
    categorical_features = [str(c) for c in baseline_cfg["categorical_features"]]
    max_train_rows = int(baseline_cfg["max_train_rows_per_class"])
    drop_d2d = bool(baseline_cfg.get("drop_device_to_device", False))

    # --- flows, label set, chronological splits ---------------------------
    flow_dir = Path(data_config.flows["out_dir"])
    train_days = [str(day) for day in split_cfg["train_days"]]
    test_days = [str(day) for day in split_cfg["test_days"]]
    all_days = train_days + [str(day) for day in split_cfg["val_days"]] + test_days

    flow_cache: dict[int, pd.DataFrame] = {}

    def get_flows(rate: int) -> pd.DataFrame:
        if rate not in flow_cache:
            frame = load_flows(flow_dir, rate, all_days)
            if drop_d2d:
                frame = frame.loc[~is_device_to_device(frame, data_config.paths.devices_csv)]
            flow_cache[rate] = frame.reset_index(drop=True)
        return flow_cache[rate]

    reference_rate = int(baseline_cfg["label_set"]["reference_rate"])
    min_train_flows = int(baseline_cfg["label_set"]["min_train_flows"])
    reference = get_flows(reference_rate)
    train_counts = reference[reference["day"].isin(train_days)]["device"].value_counts()
    catalog = set(load_device_macs(data_config.paths.devices_csv).values())
    all_devices = sorted(set(reference["device"].unique()) | catalog)
    label_set = sorted(d for d in all_devices if int(train_counts.get(d, 0)) >= min_train_flows)
    if not label_set:
        raise SystemExit("empty label set; check min_train_flows")
    n_classes = len(label_set)
    device_index = {device: index for index, device in enumerate(label_set)}

    needed_rates = sorted(set(rates) | {reference_rate} | set(augment_rates))
    chrono_splits: dict[int, dict[str, pd.DataFrame]] = {}
    for rate in needed_rates:
        splits, _ = chronological_split(get_flows(rate), split_cfg)
        splits, _ = filter_to_label_set(splits, label_set)
        chrono_splits[rate] = splits
    print(f"[timing] flows + splits: {time.perf_counter() - started:.1f} s", flush=True)

    idle_timeout_ms = int(float(data_config.flows["idle_timeout_s"]) * 1000)

    # --- episodes (test grid and calibration grid, export timing) ---------
    grid_start, grid_len = test_grid_bounds(test_days, step_ms)
    grid_end_ms = (grid_start + grid_len) * step_ms
    cand_ms = ra._starts_on_grid(grid_start, grid_len, episode_every, step_ms)
    avail_rate1 = availability_frame(chrono_splits[reference_rate]["test"], idle_timeout_ms)
    episodes = build_episodes(
        cand_ms, ra._device_times(avail_rate1, "avail_ms"), cap_ms, grid_end_ms
    )
    y_true = episodes["device"].to_numpy(dtype=object)

    cal_start, cal_len = test_grid_bounds(cal_days, step_ms)
    cal_end_ms = (cal_start + cal_len) * step_ms
    cal_cand_ms = ra._starts_on_grid(cal_start, cal_len, episode_every, step_ms)
    cal_rate1 = get_flows(reference_rate)
    cal_rate1 = cal_rate1[
        cal_rate1["day"].isin(cal_days) & cal_rate1["device"].isin(label_set)
    ].reset_index(drop=True)
    cal_avail1 = availability_frame(cal_rate1, idle_timeout_ms)
    cal_episodes = build_episodes(
        cal_cand_ms, ra._device_times(cal_avail1, "avail_ms"), cap_ms, cal_end_ms
    )
    cal_y = np.array(
        [device_index[str(device)] for device in cal_episodes["device"]], dtype=np.int64
    )
    cal_starts = cal_episodes["start_ms"].to_numpy(dtype="int64")
    threshold_ms = (cal_start * step_ms) + (1.0 - val_share) * (cal_end_ms - cal_start * step_ms)
    val_mask = cal_starts >= threshold_ms
    train_idx = np.flatnonzero(~val_mask)
    val_idx = np.flatnonzero(val_mask)

    # --- seed-independent availability frames and flow indices -----------
    test_frames: dict[int, pd.DataFrame] = {}
    test_index: dict[int, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for rate in rates:
        frame = chrono_splits[rate]["test"]
        avail = availability_frame(frame, idle_timeout_ms)
        test_frames[rate] = frame
        test_index[rate] = episode_flow_index(
            avail["device"].to_numpy(dtype=object), avail["avail_ms"].to_numpy(dtype="int64")
        )

    cal_frames: dict[int, pd.DataFrame] = {}
    cal_index: dict[int, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for rate in augment_rates:
        frame = get_flows(rate)
        frame = frame[frame["day"].isin(cal_days) & frame["device"].isin(label_set)].reset_index(
            drop=True
        )
        avail = availability_frame(frame, idle_timeout_ms)
        cal_frames[rate] = frame
        cal_index[rate] = episode_flow_index(
            avail["device"].to_numpy(dtype=object), avail["avail_ms"].to_numpy(dtype="int64")
        )

    print(
        f"episodes={len(episodes)} cal_episodes={len(cal_episodes)} "
        f"train={len(train_idx)} val={len(val_idx)} label_set={n_classes} rates={rates}",
        flush=True,
    )
    print(f"[timing] episodes + frames: {time.perf_counter() - started:.1f} s", flush=True)

    # --- per-seed training and prediction --------------------------------
    summary_rows: list[dict[str, Any]] = []
    adaptive_rows: list[dict[str, Any]] = []
    training_rows: list[dict[str, Any]] = []
    timing_rows: list[dict[str, Any]] = []
    gru_recall: dict[tuple[int, int], list[dict[str, tuple[float, int]]]] = {}
    gru_adaptive_recall: dict[tuple[int, float], list[dict[str, tuple[float, int]]]] = {}
    n_params = 0

    for seed in seeds:
        raw_test: dict[int, np.ndarray] = {}
        for rate in rates:
            pipeline = fit_model(
                chrono_splits[rate]["train"],
                label_set,
                model,
                model_cfg,
                categorical_features,
                max_train_rows,
                seed,
                exclude_features=exclude_features,
            )
            X_test, _ = split_xy(test_frames[rate], label_set, exclude=exclude_features)
            raw_test[rate] = smooth(aligned_proba(pipeline, X_test, label_set), eps)
        cal_matrix: dict[int, np.ndarray] = {}
        for rate in augment_rates:
            aux_train = chrono_splits[rate]["train"][
                ~chrono_splits[rate]["train"]["day"].isin(aux_exclude_days)
            ].reset_index(drop=True)
            pipeline_aux = fit_model(
                aux_train,
                label_set,
                model,
                model_cfg,
                categorical_features,
                max_train_rows,
                seed,
                exclude_features=exclude_features,
            )
            X_cal, _ = split_xy(cal_frames[rate], label_set, exclude=exclude_features)
            cal_matrix[rate] = smooth(aligned_proba(pipeline_aux, X_cal, label_set), eps)

        print(f"[timing] seed {seed} RF fits: {time.perf_counter() - started:.1f} s", flush=True)
        cal_feats = {
            rate: step_features(cal_episodes, cal_index[rate], cal_matrix[rate])
            for rate in augment_rates
        }
        x_train = np.concatenate([cal_feats[rate][train_idx] for rate in augment_rates], axis=0)
        x_val = np.concatenate([cal_feats[rate][val_idx] for rate in augment_rates], axis=0)
        y_train = np.concatenate([cal_y[train_idx] for _ in augment_rates], axis=0)
        y_val = np.concatenate([cal_y[val_idx] for _ in augment_rates], axis=0)

        gru, history = train_gru(
            x_train,
            y_train,
            x_val,
            y_val,
            n_classes,
            seed,
            hidden=hidden,
            lr=lr,
            batch=batch,
            max_epochs=max_epochs,
            patience=patience,
            threads=threads,
        )
        print(
            f"[timing] seed {seed} GRU trained: {time.perf_counter() - started:.1f} s", flush=True
        )
        for epoch, train_loss, val_loss in history:
            training_rows.append(
                dict(seed=seed, epoch=epoch, train_loss=train_loss, val_loss=val_loss)
            )
        n_params = count_parameters(gru)
        timing = time_per_step(gru, x_train.shape[2], repetitions=time_reps)
        timing_rows.append(dict(seed=seed, **timing))

        for rate in rates:
            feats = step_features(episodes, test_index[rate], raw_test[rate])
            budget_pred = predict_budgets(gru, feats, budgets, label_set, cap_minutes)
            for budget in budgets:
                score = score_labels(y_true, budget_pred[budget], label_set)
                summary_rows.append(
                    dict(
                        rate=rate,
                        seed=seed,
                        method="gru",
                        t=budget,
                        macro_f1=score["macro_f1"],
                        accuracy=score["accuracy"],
                        coverage=score["coverage"],
                        n_episodes=int(len(y_true)),
                    )
                )
                gru_recall.setdefault((rate, budget), []).append(
                    per_device_recall(y_true, budget_pred[budget])
                )
            adaptive = predict_adaptive(gru, feats, p_values, label_set, cap_minutes)
            for p in p_values:
                cell = adaptive[p]
                score = score_labels(y_true, cell["y_pred"], label_set)
                adaptive_rows.append(
                    dict(
                        rate=rate,
                        seed=seed,
                        p=p,
                        macro_f1=score["macro_f1"],
                        accuracy=score["accuracy"],
                        mean_time_minutes=float(np.mean(cell["time_minutes"])),
                        median_time_minutes=float(np.median(cell["time_minutes"])),
                        undecided_share=float(np.mean(cell["undecided"])),
                    )
                )
                gru_adaptive_recall.setdefault((rate, p), []).append(
                    per_device_recall(y_true, cell["y_pred"])
                )
        print(
            f"seed={seed} n_params={n_params} epochs={len(history)} "
            f"median_us={timing['median_us']:.1f} p95_us={timing['p95_us']:.1f}"
        )
        del cal_feats, x_train, x_val

    # --- Task L comparison inputs ----------------------------------------
    summary_df = (
        pd.read_csv(task_l_dir / "summary.csv") if (task_l_dir / "summary.csv").exists() else None
    )
    sprt_df = pd.read_csv(task_l_dir / "sprt.csv") if (task_l_dir / "sprt.csv").exists() else None
    per_device_df = (
        pd.read_csv(task_l_dir / "per_device.csv")
        if (task_l_dir / "per_device.csv").exists()
        else None
    )

    wilcoxon_table, best_by_rate = _wilcoxon_table(
        gru_recall,
        gru_adaptive_recall,
        adaptive_rows,
        summary_df,
        per_device_df,
        sprt_df,
        rates,
        compare_budgets,
        best_at,
        p_values,
        matched_target,
    )
    matched_time_rows = _matched_time_rows(adaptive_rows, sprt_df, rates, p_values)

    # --- outputs ----------------------------------------------------------
    output = cfg["output"]
    summary_csv = ra._resolve(root, output["summary_csv"])
    _write_csv(summary_rows, summary_csv)
    _write_csv(adaptive_rows, ra._resolve(root, output["adaptive_csv"]))
    _write_csv(training_rows, ra._resolve(root, output["training_csv"]))
    _write_csv(wilcoxon_table, ra._resolve(root, output["wilcoxon_csv"]))
    _write_csv(matched_time_rows, ra._resolve(root, output["matched_time_csv"]))

    make_figure(
        summary_rows,
        adaptive_rows,
        summary_df,
        sprt_df,
        best_by_rate,
        rates,
        budgets,
        ra._resolve(root, output["figure"]),
    )
    _write_report(
        summary_rows,
        adaptive_rows,
        training_rows,
        timing_rows,
        wilcoxon_table,
        matched_time_rows,
        summary_df,
        sprt_df,
        best_by_rate,
        rates,
        seeds,
        budgets,
        p_values,
        compare_budgets,
        {
            "hidden": hidden,
            "n_params": n_params,
            "step_minutes": step_minutes,
            "cap_minutes": cap_minutes,
            "episode_every": episode_every,
            "n_episodes": int(len(episodes)),
            "cal_days": cal_days,
            "augment_rates": augment_rates,
            "validation_share": val_share,
            "learning_rate": lr,
            "batch_size": batch,
            "max_epochs": max_epochs,
            "patience": patience,
            "eps": eps,
        },
        ra._resolve(root, output["report_md"]),
    )

    meta_path = write_run_metadata(
        summary_csv,
        config_paths=[
            cfg_path,
            acc_cfg_path,
            windows_cfg_path,
            data_cfg_path,
            baseline_cfg_path,
            split_cfg_path,
        ],
        seeds=seeds,
        extra={
            "rates": rates,
            "augment_rates": augment_rates,
            "budgets_minutes": budgets,
            "p_values": p_values,
            "cap_minutes": cap_minutes,
            "episode_every_minutes": episode_every,
            "hidden": hidden,
            "n_params": n_params,
            "window_rule": "export",
            "label_set": label_set,
        },
    )
    print(f"Wrote {meta_path}")
    print(f"elapsed: {time.perf_counter() - started:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
