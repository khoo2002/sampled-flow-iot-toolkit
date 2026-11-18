#!/usr/bin/env python3
"""Task K-b: turn the Task K-a per-window predictions into the sweep report.

Reads the per-window predictions and the fixed universe written by
``run_sweep.py``, computes the loss decomposition with paired device-stratified
bootstrap confidence intervals, and writes ``results/sweep/summary.csv``,
``results/sweep/per_device.csv``, the three figures, the markdown report and the
provenance sidecar.  The heavy lifting lives in ``iotdrift.eval.sweep_report``.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from iotdrift.eval.sweep_report import (
    PER_DEVICE_COLUMNS,
    SUMMARY_COLUMNS,
    compute_group,
    order_horizons,
    per_device_rows_for_group,
    summary_rows_for_group,
    write_decomposition_figure,
    write_f1_vs_T_figure,
    write_heatmap_figure,
    write_per_device_csv,
    write_report,
    write_summary_csv,
)
from iotdrift.provenance import write_run_metadata


def _project_root(config_path: Path) -> Path:
    """Infer the project root from the config file location.

    The config lives under ``<root>/configs`` or a generated mirror such as
    ``<root>/configs/final``, so the root is the parent of the ``configs``
    directory on the path.
    """
    config_path = config_path.resolve()
    for parent in config_path.parents:
        if parent.name == "configs":
            return parent.parent
    return config_path.parent


def _resolve(root: Path, value: str | Path) -> Path:
    """Resolve a YAML path value (absolute or relative to root)."""
    path = Path(value)
    return path if path.is_absolute() else (root / path).resolve()


def _relpath(target: Path, start: Path) -> str:
    """Return a forward-slash relative path for the markdown figures."""
    return os.path.relpath(str(target), str(start)).replace(os.sep, "/")


def _group_keys(
    universe: pd.DataFrame,
    preds: pd.DataFrame,
) -> list[tuple[str, str, int]]:
    """Return every ``(model, horizon, bin_minutes)`` present in the predictions."""
    models = sorted(str(value) for value in preds["model"].unique())
    horizons = order_horizons(sorted(str(value) for value in preds["horizon"].unique()))
    bins = sorted(int(value) for value in preds["bin_minutes"].unique())
    keys: list[tuple[str, str, int]] = []
    for model in models:
        for horizon in horizons:
            for bin_minutes in bins:
                subset = preds[
                    (preds["model"] == model)
                    & (preds["horizon"] == horizon)
                    & (preds["bin_minutes"] == bin_minutes)
                ]
                if not subset.empty:
                    keys.append((model, horizon, bin_minutes))
    return keys


def main() -> int:
    """CLI entry point for the sweep report."""
    parser = argparse.ArgumentParser(
        description="Loss decomposition, bootstrap CIs, per-device table, figures and report."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/sweep_report.yaml",
        help="Path to sweep report config (default: configs/sweep_report.yaml)",
    )
    args = parser.parse_args()

    cfg_path = Path(args.config).resolve()
    root = _project_root(cfg_path)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

    universe = pd.read_parquet(_resolve(root, cfg["universe_parquet"]))
    preds = pd.read_parquet(_resolve(root, cfg["predictions_parquet"]))
    for column in ("rate", "seed", "bin_minutes"):
        preds[column] = preds[column].astype(int)

    n_resamples = int(cfg["bootstrap"]["n_resamples"])
    seed = int(cfg["bootstrap"].get("seed", 0))
    rng = np.random.default_rng(seed)

    keys = _group_keys(universe, preds)
    summary_rows: list[dict] = []
    per_device_rows: list[dict] = []
    started = time.perf_counter()
    for model, horizon, bin_minutes in tqdm(keys, desc="sweep-report", unit="group"):
        subset = preds[
            (preds["model"] == model)
            & (preds["horizon"] == horizon)
            & (preds["bin_minutes"] == bin_minutes)
        ]
        base = (universe["horizon"] == horizon) & (universe["bin_minutes"] == bin_minutes)
        for device_set, flag in (("per_horizon", "in_per_horizon"), ("core", "in_core")):
            universe_group = universe.loc[base & universe[flag], ["device", "bin"]]
            universe_group = universe_group.reset_index(drop=True)
            if universe_group.empty:
                continue
            group_started = time.perf_counter()
            group = compute_group(universe_group, subset, device_set, n_resamples, rng)
            summary_rows += summary_rows_for_group(model, horizon, bin_minutes, group)
            per_device_rows += per_device_rows_for_group(model, horizon, bin_minutes, group)
            tqdm.write(
                f"{model} {horizon} T={bin_minutes} {device_set}: "
                f"n={group['n_universe']} classes={group['n_classes']} "
                f"({time.perf_counter() - group_started:.1f}s)"
            )
    total_seconds = time.perf_counter() - started
    print(f"Computed {len(keys)} groups in {total_seconds:.1f} s ({total_seconds / 60.0:.1f} min)")

    summary_path = _resolve(root, cfg["summary_csv"])
    per_device_path = _resolve(root, cfg["per_device_csv"])
    write_summary_csv(summary_rows, str(summary_path))
    write_per_device_csv(per_device_rows, str(per_device_path))
    print(f"Wrote {summary_path} ({len(summary_rows)} rows)")
    print(f"Wrote {per_device_path} ({len(per_device_rows)} rows)")

    summary = pd.DataFrame(summary_rows, columns=SUMMARY_COLUMNS)
    per_device = pd.DataFrame(per_device_rows, columns=PER_DEVICE_COLUMNS)

    figures = cfg["figures"]
    f1_path = _resolve(root, figures["f1_vs_T"])
    decomposition_path = _resolve(root, figures["decomposition"])
    heatmap_path = _resolve(root, figures["heatmap"])
    write_f1_vs_T_figure(
        summary, str(cfg["main_model"]), list(cfg["figure_horizons"]), str(f1_path)
    )
    write_decomposition_figure(
        summary,
        str(cfg["main_model"]),
        str(cfg["main_horizon"]),
        [int(rate) for rate in cfg["decomposition_rates"]],
        str(decomposition_path),
    )
    write_heatmap_figure(summary, str(cfg["main_model"]), int(cfg["main_bin"]), str(heatmap_path))
    print(f"Wrote {f1_path}, {decomposition_path}, {heatmap_path}")

    report_path = _resolve(root, cfg["report_md"])
    report_dir = report_path.parent
    figure_rel = {
        "f1_vs_T": _relpath(f1_path, report_dir),
        "decomposition": _relpath(decomposition_path, report_dir),
        "heatmap": _relpath(heatmap_path, report_dir),
    }
    write_report(summary, per_device, cfg, str(report_path), figure_rel)
    print(f"Wrote {report_path}")

    seeds = [int(value) for value in sorted(preds["seed"].unique())]
    meta_path = write_run_metadata(
        summary_path,
        config_paths=[cfg_path],
        seeds=seeds,
        extra={
            "bootstrap": {"n_resamples": n_resamples, "seed": seed},
            "main_model": str(cfg["main_model"]),
            "main_bin": int(cfg["main_bin"]),
            "main_horizon": str(cfg["main_horizon"]),
            "figure_horizons": [str(value) for value in cfg["figure_horizons"]],
            "rates": [int(value) for value in sorted(preds["rate"].unique())],
            "models": sorted(str(value) for value in preds["model"].unique()),
        },
    )
    print(f"Wrote {meta_path}")

    # The main table (a): main model, per_horizon, main horizon.
    table = summary[
        (summary["model"] == str(cfg["main_model"]))
        & (summary["device_set"] == "per_horizon")
        & (summary["horizon"] == str(cfg["main_horizon"]))
    ][
        [
            "bin_minutes",
            "rate",
            "F1",
            "coverage",
            "gap",
            "loss_empty",
            "loss_misclass",
            "loss_empty_A",
            "loss_misclass_A",
            "loss_empty_B",
            "loss_misclass_B",
        ]
    ]
    print("Table (a):")
    print(table.sort_values(["bin_minutes", "rate"]).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
