#!/usr/bin/env python3
"""Run the leakage-safe Random Forest / LightGBM baselines.

For each sampling rate this script builds a chronological split (with the
session boundary policy) and, per seed, a deliberately leaky random split.  A
single label set is chosen from the chronological training days at the
reference rate and reused everywhere so all numbers stay comparable.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from iotdrift.config import load_config
from iotdrift.data.labels import is_device_to_device, load_device_macs
from iotdrift.data.load import load_flows
from iotdrift.eval.metrics import aggregate, evaluate
from iotdrift.eval.report import (
    tagged_path,
    write_figure,
    write_markdown,
    write_metrics_json,
    write_summary_csv,
)
from iotdrift.features.build import split_xy
from iotdrift.models.train import (
    aligned_proba,
    cap_training_rows,
    filter_to_label_set,
    fit_model,
)
from iotdrift.splits.chrono import chronological_split
from iotdrift.splits.random_split import random_split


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


def _parse_ints(value: str | None, fallback: list[int]) -> list[int]:
    """Split a comma-separated list of ints, or return ``fallback``."""
    if value is None:
        return list(fallback)
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def _parse_models(value: str | None, available: list[str]) -> list[str]:
    """Split a comma-separated model list and validate the names."""
    models = [item.strip() for item in value.split(",") if item.strip()] if value else available
    unknown = [model for model in models if model not in available]
    if unknown:
        print(f"unknown model(s): {', '.join(unknown)}", file=sys.stderr)
        raise SystemExit(1)
    return models


def main() -> int:
    """CLI entry point for the baseline run."""
    parser = argparse.ArgumentParser(description="Run the Task D baselines.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/baseline.yaml",
        help="Path to baseline config (default: configs/baseline.yaml)",
    )
    parser.add_argument(
        "--rates",
        type=str,
        default=None,
        help="Comma-separated sampling rates (default: config rates)",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default=None,
        help="Comma-separated seeds (default: config seeds)",
    )
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help="Comma-separated models (default: all config models)",
    )
    parser.add_argument(
        "--drop-device-to-device",
        action="store_true",
        help="Sensitivity run: drop flows with an IoT device at both ends",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default=None,
        help="Suffix for all output file names, e.g. d2d-dropped",
    )
    args = parser.parse_args()

    cfg_path = Path(args.config).resolve()
    root = _project_root(cfg_path)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

    data_config = load_config(_resolve(root, cfg["data_config"]))
    split_cfg_path = _resolve(root, cfg["split_config"])
    split_cfg = yaml.safe_load(split_cfg_path.read_text(encoding="utf-8")) or {}

    out_dir = Path(data_config.flows["out_dir"])
    all_days = (
        list(split_cfg["train_days"]) + list(split_cfg["val_days"]) + list(split_cfg["test_days"])
    )

    rates = _parse_ints(args.rates, [int(rate) for rate in cfg["rates"]])
    seeds = _parse_ints(args.seeds, [int(seed) for seed in cfg["seeds"]])
    available_models = [str(model) for model in cfg["models"]]
    models = _parse_models(args.models, available_models)
    model_cfgs = {model: dict(cfg["models"][model]) for model in models}

    label_cfg = cfg["label_set"]
    reference_rate = int(label_cfg["reference_rate"])
    min_train_flows = int(label_cfg["min_train_flows"])
    max_train_rows = int(cfg["max_train_rows_per_class"])
    categorical_features = [str(column) for column in cfg["categorical_features"]]

    drop_d2d = bool(cfg.get("drop_device_to_device", False)) or args.drop_device_to_device
    devices_csv = data_config.paths.devices_csv
    d2d_counts: dict[int, int] = {}

    flow_cache: dict[int, pd.DataFrame] = {}

    def get_flows(rate: int) -> pd.DataFrame:
        """Load (and cache) the 7-day flow frame for ``rate``.

        Device-to-device flows are counted for every rate and, when the switch
        is on, removed before any split or label-set selection sees them.
        """
        if rate not in flow_cache:
            frame = load_flows(out_dir, rate, all_days)
            mask = is_device_to_device(frame, devices_csv)
            d2d_counts[rate] = int(mask.sum())
            if drop_d2d:
                frame = frame.loc[~mask].reset_index(drop=True)
            flow_cache[rate] = frame
        return flow_cache[rate]

    reference = get_flows(reference_rate)
    train_days = [str(day) for day in split_cfg["train_days"]]
    train_counts = reference[reference["day"].isin(train_days)]["device"].value_counts()
    catalog_devices = set(load_device_macs(data_config.paths.devices_csv).values())
    all_devices = sorted(set(reference["device"].unique()) | catalog_devices)
    label_set = sorted(
        device for device in all_devices if int(train_counts.get(device, 0)) >= min_train_flows
    )
    excluded_devices = {
        device: int(train_counts.get(device, 0))
        for device in all_devices
        if int(train_counts.get(device, 0)) < min_train_flows
    }
    if not label_set:
        print("label set is empty; check min_train_flows", file=sys.stderr)
        return 1

    per_rate: dict[str, Any] = {}
    chrono_splits_cache: dict[int, dict[str, pd.DataFrame]] = {}
    random_splits_cache: dict[tuple[int, int], dict[str, pd.DataFrame]] = {}

    for rate in rates:
        df = get_flows(rate)

        chrono_splits, chrono_counts = chronological_split(df, split_cfg)
        chrono_splits, chrono_label_drops = filter_to_label_set(chrono_splits, label_set)
        chrono_splits_cache[rate] = chrono_splits

        random_label_drop_totals = {"train": 0, "val": 0, "test": 0}
        for seed in seeds:
            random_splits_seed = random_split(df, split_cfg["random_split"], seed)
            random_splits_seed, random_label_drops = filter_to_label_set(
                random_splits_seed,
                label_set,
            )
            random_splits_cache[(rate, seed)] = random_splits_seed
            for split_name in random_label_drop_totals:
                random_label_drop_totals[split_name] += random_label_drops[split_name]
        random_label_drop_means = {
            split_name: total / len(seeds) for split_name, total in random_label_drop_totals.items()
        }

        per_rate[str(rate)] = {
            "chronological": {
                "split_counts": chrono_counts,
                "label_drop_counts": chrono_label_drops,
                "models": {model: {"test": [], "val": []} for model in models},
            },
            "random": {
                "label_drop_counts": random_label_drop_means,
                "models": {model: {"test": [], "val": []} for model in models},
            },
        }

    jobs = [
        (rate, split_type, seed, model)
        for rate in rates
        for split_type in ("chronological", "random")
        for seed in seeds
        for model in models
    ]

    job_rows: list[dict[str, Any]] = []
    for rate, split_type, seed, model in tqdm(jobs, desc="baseline", unit="job"):
        if split_type == "chronological":
            splits = chrono_splits_cache[rate]
        else:
            splits = random_splits_cache[(rate, seed)]

        pipeline = fit_model(
            splits["train"],
            label_set,
            model,
            model_cfgs[model],
            categorical_features,
            max_train_rows,
            seed,
        )
        # The summary records the capped training size; replay the same per-seed
        # cap (same seed, so it matches the rows the fit actually saw).
        X_train, y_train = split_xy(splits["train"], label_set)
        _, y_train = cap_training_rows(X_train, y_train, max_train_rows, seed, label_set)
        X_val, y_val = split_xy(splits["val"], label_set)
        X_test, y_test = split_xy(splits["test"], label_set)

        y_pred_val = pipeline.predict(X_val)
        val_metrics = evaluate(
            y_val,
            y_pred_val,
            aligned_proba(pipeline, X_val, label_set),
            label_set,
        )
        y_pred_test = pipeline.predict(X_test)
        test_metrics = evaluate(
            y_test,
            y_pred_test,
            aligned_proba(pipeline, X_test, label_set),
            label_set,
        )

        per_rate[str(rate)][split_type]["models"][model]["test"].append(test_metrics)
        per_rate[str(rate)][split_type]["models"][model]["val"].append(val_metrics)

        job_rows.append(
            {
                "rate": rate,
                "split_type": split_type,
                "seed": seed,
                "model": model,
                "n_train": int(len(y_train)),
                "n_val": int(len(y_val)),
                "test": test_metrics,
                "val": val_metrics,
            }
        )
        tqdm.write(
            f"rate={rate} split={split_type} model={model} seed={seed} "
            f"macro-F1(test)={test_metrics['macro_f1']:.4f}"
        )

    summary_rows = []
    for rate in rates:
        for split_type in ("chronological", "random"):
            for model in models:
                rows = [
                    row
                    for row in job_rows
                    if row["rate"] == rate
                    and row["split_type"] == split_type
                    and row["model"] == model
                ]
                test_agg = aggregate([row["test"] for row in rows])
                val_agg = aggregate([row["val"] for row in rows])
                summary_rows.append(
                    {
                        "split_type": split_type,
                        "model": model,
                        "rate": rate,
                        "macro_f1_mean": test_agg["macro_f1"][0],
                        "macro_f1_std": test_agg["macro_f1"][1],
                        "auprc_mean": test_agg["macro_auprc"][0],
                        "auprc_std": test_agg["macro_auprc"][1],
                        "val_macro_f1_mean": val_agg["macro_f1"][0],
                        "n_train": int(round(float(np.mean([row["n_train"] for row in rows])))),
                        "n_val": int(round(float(np.mean([row["n_val"] for row in rows])))),
                        "n_test": int(
                            round(float(np.mean([row["test"]["n_test"] for row in rows])))
                        ),
                        "n_classes": len(label_set),
                        "n_seeds": len(rows),
                    }
                )

    full_metrics = {
        "config": {
            "data_config": str(cfg["data_config"]),
            "split_config": str(cfg["split_config"]),
            "boundary_policy": split_cfg.get("boundary_policy"),
            "session_gap_s": split_cfg.get("session_gap_s", 600),
            "drop_device_to_device": drop_d2d,
            "reference_rate": reference_rate,
            "min_train_flows": min_train_flows,
            "max_train_rows_per_class": max_train_rows,
            "categorical_features": categorical_features,
        },
        "label_set": label_set,
        "excluded_devices": excluded_devices,
        "min_train_flows": min_train_flows,
        "device_to_device": {
            "dropped": drop_d2d,
            "counts_per_rate": {str(rate): int(d2d_counts.get(rate, 0)) for rate in rates},
            "total": sum(int(d2d_counts.get(rate, 0)) for rate in rates),
        },
        "rates": rates,
        "seeds": seeds,
        "models": models,
        "per_rate": per_rate,
    }

    output_cfg = cfg["output"]
    summary_csv = tagged_path(_resolve(root, output_cfg["summary_csv"]), args.tag)
    metrics_json = tagged_path(_resolve(root, output_cfg["metrics_json"]), args.tag)
    figure_path = tagged_path(_resolve(root, output_cfg["figure"]), args.tag)
    report_md = tagged_path(_resolve(root, output_cfg["report_md"]), args.tag)

    write_summary_csv(summary_rows, summary_csv)
    write_metrics_json(full_metrics, metrics_json)
    write_figure(summary_rows, figure_path)
    write_markdown(summary_rows, full_metrics, report_md)

    print(f"Wrote {summary_csv}")
    print(f"Wrote {metrics_json}")
    print(f"Wrote {figure_path}")
    print(f"Wrote {report_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
