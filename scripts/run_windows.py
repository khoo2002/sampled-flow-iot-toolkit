#!/usr/bin/env python3
"""Score every sampling rate on the SAME set of (device, time-window) pairs.

The reference universe is built once from the 1:1 chronological test split
(after the session-boundary drop) and reused for every rate, so windows that
lose all their flows under sampling stay in the score and count as failures.
This script reuses the Task D label set, chronological split, cap and seeds,
so its flow-level numbers line up with the baseline.
"""

from __future__ import annotations

import argparse
import sys
import time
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
    final_tag,
    rule_tag,
    tagged_path,
    train_tag,
    write_metrics_json,
)
from iotdrift.eval.window_report import (
    write_summary_csv,
    write_window_figure,
    write_window_markdown,
)
from iotdrift.eval.windows import (
    RULES,
    idle_timeout_ms_for,
    reference_universe,
    score_windows,
    window_predictions,
)
from iotdrift.features.build import split_xy
from iotdrift.models.train import (
    aligned_proba,
    build_model_configs,
    filter_to_label_set,
    fit_model,
)
from iotdrift.provenance import write_run_metadata
from iotdrift.splits.chrono import chronological_split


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


def select_train(
    splits_by_rate: dict[int, dict[str, pd.DataFrame]],
    rate: int,
    train_rate: str,
) -> pd.DataFrame:
    """Return the training split for ``rate`` under the train-rate arm (Task M-a).

    ``train_rate == "1"`` always returns the RATE-1 training split, so every
    rate's model is trained on the 1:1 flows and only tested on its own rate;
    ``"same"`` returns this rate's own training split (today's behaviour).
    """
    source = 1 if str(train_rate) == "1" else rate
    return splits_by_rate[source]["train"]


def _parse_rules(
    cli_rules: str | None,
    cli_rule: str | None,
    window_cfg: dict[str, Any],
) -> list[str]:
    """Return the ordered, de-duplicated list of window rules to score.

    Precedence: ``--window-rules`` (a comma-separated list) beats ``--window-rule``
    beats the config ``window_rules`` key (a list) beats the single config
    ``window_rule`` (default ``start``).  Scoring several rules in one run scores
    them from the SAME trained models, so a list run is identical to running the
    rules one by one.  A typo fails loudly.
    """
    if cli_rules:
        raw = [item.strip() for item in cli_rules.split(",") if item.strip()]
    elif cli_rule:
        raw = [cli_rule]
    elif window_cfg.get("window_rules"):
        values = window_cfg["window_rules"]
        raw = [str(value) for value in (values if isinstance(values, list) else [values])]
    else:
        raw = [str(window_cfg.get("window_rule", "start"))]

    rules: list[str] = []
    for rule in raw:
        if rule not in RULES:
            print(f"unknown window rule {rule!r}", file=sys.stderr)
            raise SystemExit(1)
        if rule not in rules:
            rules.append(rule)
    return rules


def main() -> int:
    """CLI entry point for the window evaluation."""
    parser = argparse.ArgumentParser(description="Score rates on a fixed window universe.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/windows.yaml",
        help="Path to window config (default: configs/windows.yaml)",
    )
    parser.add_argument(
        "--rates",
        type=str,
        default=None,
        help="Comma-separated sampling rates (default: baseline config rates)",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default=None,
        help="Comma-separated seeds (default: baseline config seeds)",
    )
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help="Comma-separated models (default: all baseline config models)",
    )
    parser.add_argument(
        "--no-src-port",
        action="store_true",
        help="Ablation: drop src_port from the features",
    )
    parser.add_argument(
        "--drop-device-to-device",
        action="store_true",
        help="Sensitivity run: drop flows with an IoT device at both ends",
    )
    parser.add_argument(
        "--aggregate",
        type=str,
        default=None,
        help="Window aggregation method: mean or vote (default: config aggregate)",
    )
    parser.add_argument(
        "--timeout-mode",
        choices=["fixed", "scaled"],
        default=None,
        help="Ablation: fixed timeouts, or the scaled flow export (default: config)",
    )
    parser.add_argument(
        "--train-rate",
        choices=["same", "1"],
        default=None,
        help="Training split for every rate (default: config train_rate, else "
        "same).  'same' trains each rate on its own training split (today's "
        "behaviour); '1' trains every rate's model on the RATE-1 training split "
        "(fit once per model and seed) and tests on that rate's test data.  '1' "
        "adds the tag train1 after the --tag/--final tags and before the rule "
        "tag, i.e. the order is <tag>[_final][_train1][_<rule>], e.g. "
        "window_summary_train1_export.csv",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default=None,
        help="Suffix for all output file names, e.g. smoke",
    )
    parser.add_argument(
        "--window-rule",
        choices=["start", "export", "span"],
        default=None,
        help="Flow-to-window rule (default: config window_rule; export is the "
        "Round 3 main rule, start reproduces Round 2)",
    )
    parser.add_argument(
        "--window-rules",
        type=str,
        default=None,
        help="Comma-separated list of window rules to score from the SAME trained "
        "models, e.g. export,start,span.  Each rule writes the files a single-rule "
        "run would (config window_rules is used when this flag is absent)",
    )
    parser.add_argument(
        "--max-minutes",
        type=float,
        default=60.0,
        help="Stop and print a projection if the run is projected to exceed this "
        "many minutes after the first jobs (default: 60)",
    )
    parser.add_argument(
        "--final",
        action="store_true",
        help="Final run: n_jobs=1 for every model (plus LightGBM deterministic), "
        "and outputs get a _final tag so development files are not overwritten",
    )
    args = parser.parse_args()

    cfg_path = Path(args.config).resolve()
    root = _project_root(cfg_path)
    window_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

    baseline_cfg_path = _resolve(root, window_cfg["baseline_config"])
    baseline_cfg = yaml.safe_load(baseline_cfg_path.read_text(encoding="utf-8")) or {}
    data_cfg_path = _resolve(root, baseline_cfg["data_config"])
    data_config = load_config(data_cfg_path)
    split_cfg_path = _resolve(root, baseline_cfg["split_config"])
    split_cfg = yaml.safe_load(split_cfg_path.read_text(encoding="utf-8")) or {}

    out_dir = Path(data_config.flows["out_dir"])
    timeout_mode = str(args.timeout_mode or window_cfg.get("timeout_mode", "fixed"))
    # Task M-a: train every rate on the rate-1 split ("1") or each rate's own.
    train_rate = str(args.train_rate or window_cfg.get("train_rate", "same"))
    if train_rate not in ("same", "1"):
        print(f"unknown train_rate {train_rate!r} (expected 'same' or '1')", file=sys.stderr)
        return 1
    # One ordered list of rules; a single rule reproduces the old single-rule run.
    rules = _parse_rules(args.window_rules, args.window_rule, window_cfg)
    # The idle timeout the export rule waits for; scaled mode scales it per rate.
    idle_ms_by_rate = {
        int(rate): idle_timeout_ms_for(data_config.flows, int(rate), timeout_mode)
        for rate in [*baseline_cfg["rates"], int(baseline_cfg["label_set"]["reference_rate"])]
    }
    # In scaled mode every rate is read from <flows out_dir><scaled_out_suffix>.
    # The reference universe is still built from rate 1; rate-1 flows are
    # identical in both modes (120 s / 1800 s after capping), so it is unchanged.
    flow_dir = out_dir
    if timeout_mode == "scaled":
        flow_dir = Path(str(out_dir) + str(data_config.flows["scaled_out_suffix"]))
    all_days = (
        list(split_cfg["train_days"]) + list(split_cfg["val_days"]) + list(split_cfg["test_days"])
    )
    train_days = [str(day) for day in split_cfg["train_days"]]

    rates = _parse_ints(args.rates, [int(rate) for rate in baseline_cfg["rates"]])
    seeds = _parse_ints(args.seeds, [int(seed) for seed in baseline_cfg["seeds"]])
    available_models = [str(model) for model in baseline_cfg["models"]]
    models = _parse_models(args.models, available_models)
    # Copies of the baseline model configs; --final pins n_jobs=1 (and LightGBM
    # deterministic) so the paper numbers are reproducible (Task J-b).
    model_cfgs = build_model_configs(models, baseline_cfg["models"], args.final)

    bin_minutes = [int(value) for value in window_cfg["bin_minutes"]]
    default_bin = int(window_cfg["default_bin_minutes"])
    aggregate_method = str(args.aggregate or window_cfg.get("aggregate", "mean"))
    use_src_port = bool(window_cfg.get("use_src_port", True)) and not args.no_src_port
    exclude_features = () if use_src_port else ("src_port",)

    label_cfg = baseline_cfg["label_set"]
    reference_rate = int(label_cfg["reference_rate"])
    min_train_flows = int(label_cfg["min_train_flows"])
    max_train_rows = int(baseline_cfg["max_train_rows_per_class"])
    categorical_features = [str(column) for column in baseline_cfg["categorical_features"]]

    drop_d2d = bool(baseline_cfg.get("drop_device_to_device", False)) or args.drop_device_to_device
    devices_csv = data_config.paths.devices_csv

    flow_cache: dict[int, pd.DataFrame] = {}

    def get_flows(rate: int) -> pd.DataFrame:
        """Load (and cache) the 7-day flow frame for ``rate``.

        Device-to-device flows are counted for every rate and, when the switch
        is on, removed before any split or label-set selection sees them.
        """
        if rate not in flow_cache:
            frame = load_flows(flow_dir, rate, all_days)
            mask = is_device_to_device(frame, devices_csv)
            if drop_d2d:
                frame = frame.loc[~mask].reset_index(drop=True)
            flow_cache[rate] = frame
        return flow_cache[rate]

    # Label set: same rule as the baseline (train days at the reference rate).
    reference = get_flows(reference_rate)
    train_counts = reference[reference["day"].isin(train_days)]["device"].value_counts()
    catalog_devices = set(load_device_macs(devices_csv).values())
    all_devices = sorted(set(reference["device"].unique()) | catalog_devices)
    label_set = sorted(
        device for device in all_devices if int(train_counts.get(device, 0)) >= min_train_flows
    )
    if not label_set:
        print("label set is empty; check min_train_flows", file=sys.stderr)
        return 1

    # Splits are needed for every scored rate; with train_rate == "1" the RATE-1
    # split is also needed even when 1 is not scored.
    split_rates = set(rates) | {reference_rate}
    if train_rate == "1":
        split_rates.add(1)
    chrono_splits: dict[int, dict[str, pd.DataFrame]] = {}
    for rate in sorted(split_rates):
        splits, _ = chronological_split(get_flows(rate), split_cfg)
        splits, _ = filter_to_label_set(splits, label_set)
        chrono_splits[rate] = splits

    # Universe: the 1:1 TEST split AFTER the boundary-policy drop, built under
    # each window rule.  Windows whose only flows continue a training session
    # are not scorable at any rate, so they are left out instead of counting as
    # "missed" even at 1:1.  Every rule's 1:1 universe uses the rate-1 idle
    # timeout (identical to the fixed one after capping).
    test_rate1 = chrono_splits[reference_rate]["test"]
    universes = {
        rule: {
            bin_index: reference_universe(
                test_rate1,
                bin_index,
                label_set,
                rule=rule,
                idle_timeout_ms=idle_ms_by_rate[reference_rate],
            )
            for bin_index in bin_minutes
        }
        for rule in rules
    }

    # Per-rule accumulator with the SAME shape a single-rule run used, so each
    # rule's metrics JSON / summary CSV is identical to running it alone.
    per_rule: dict[str, dict[str, Any]] = {
        rule: {
            str(rate): {
                model: {
                    "flow": [],
                    "windows": {str(bin_index): [] for bin_index in bin_minutes},
                }
                for model in models
            }
            for rate in rates
        }
        for rule in rules
    }

    jobs = [(rate, seed, model) for rate in rates for seed in seeds for model in models]
    max_seconds = float(args.max_minutes) * 60.0
    # With train_rate == "1" the fitted model depends only on (model, seed), so it
    # is fitted once per (model, seed) on the RATE-1 split and reused across every
    # rate (10 fits instead of 40).  The fits happen before the timed scoring loop
    # below, so the --max-minutes projection reflects the work it bounds.
    pipeline_cache: dict[tuple[str, int], Any] = {}
    if train_rate == "1":
        train_frame = select_train(chrono_splits, rates[0], train_rate)
        for seed in seeds:
            for model in models:
                tqdm.write(
                    f"fitting {model} seed={seed} on the rate-1 training split",
                    file=sys.stderr,
                )
                pipeline_cache[(model, seed)] = fit_model(
                    train_frame,
                    label_set,
                    model,
                    model_cfgs[model],
                    categorical_features,
                    max_train_rows,
                    seed,
                    exclude_features=exclude_features,
                )
    run_started = time.perf_counter()
    job_iter = tqdm(jobs, desc="windows", unit="job")
    for job_index, (rate, seed, model) in enumerate(job_iter, start=1):
        job_started = time.perf_counter()
        splits = chrono_splits[rate]
        if train_rate == "1":
            pipeline = pipeline_cache[(model, seed)]
        else:
            pipeline = fit_model(
                select_train(chrono_splits, rate, train_rate),
                label_set,
                model,
                model_cfgs[model],
                categorical_features,
                max_train_rows,
                seed,
                exclude_features=exclude_features,
            )
        X_test, y_test = split_xy(splits["test"], label_set, exclude=exclude_features)
        proba = aligned_proba(pipeline, X_test, label_set)
        y_pred = pipeline.predict(X_test)
        flow_metrics = evaluate(y_test, y_pred, proba, label_set)

        # The test rows in the same order as proba, for the window join.
        test_label = splits["test"][splits["test"]["device"].isin(label_set)].reset_index(drop=True)

        # Score EVERY rule from the same fitted model and probabilities: the rule
        # only changes the windowing, never the model output.  Flow metrics do
        # not depend on the rule, so the same dict is stored per rule.
        for rule in rules:
            entry = per_rule[rule][str(rate)][model]
            entry["flow"].append({"seed": seed, **flow_metrics})
            for bin_index in bin_minutes:
                preds = window_predictions(
                    test_label,
                    proba,
                    label_set,
                    bin_index,
                    aggregate_method,
                    rule=rule,
                    idle_timeout_ms=idle_ms_by_rate[rate],
                )
                scores = score_windows(universes[rule][bin_index], preds, label_set)
                entry["windows"][str(bin_index)].append({"seed": seed, **scores})

        job_seconds = time.perf_counter() - job_started
        elapsed = time.perf_counter() - run_started
        projected = elapsed / job_index * len(jobs)
        tqdm.write(
            f"rate={rate} model={model} seed={seed} flow macro-F1={flow_metrics['macro_f1']:.4f} "
            f"({job_seconds:.1f}s, total {elapsed:.1f}s, projected {projected / 60.0:.1f} min)"
        )
        if projected > max_seconds:
            print(
                f"STOP: projected run time {projected / 60.0:.1f} min > "
                f"{args.max_minutes:.1f} min after {job_index}/{len(jobs)} jobs "
                f"({elapsed:.1f}s elapsed); not finishing",
                file=sys.stderr,
            )
            return 2

    total_seconds = time.perf_counter() - run_started
    print(f"Scored {len(jobs)} jobs in {total_seconds:.1f} s ({total_seconds / 60.0:.1f} min)")

    # The baseline summary is an input of the report; read its path from the
    # window config so a mirror (configs/final) can redirect it under results/final/.
    baseline_summary = _resolve(
        root, window_cfg.get("baseline_summary_csv", "results/baseline_summary.csv")
    )
    output_cfg = window_cfg["output"]
    meta_paths: list[Path] = []
    for rule in rules:
        summary_rows = _summary_rows(
            per_rule[rule],
            rates,
            models,
            bin_minutes,
            aggregate_method,
            use_src_port,
            drop_d2d,
            timeout_mode,
            rule,
            train_rate,
        )
        full_metrics = {
            "config": {
                "baseline_config": str(window_cfg["baseline_config"]),
                "data_config": str(baseline_cfg["data_config"]),
                "split_config": str(baseline_cfg["split_config"]),
                "boundary_policy": split_cfg.get("boundary_policy"),
                "reference_rate": reference_rate,
                "min_train_flows": min_train_flows,
                "max_train_rows_per_class": max_train_rows,
                "categorical_features": categorical_features,
                "timeout_mode": timeout_mode,
                "window_rule": rule,
                "final": bool(args.final),
                "train_rate": train_rate,
                "model_n_jobs": {model: model_cfgs[model].get("n_jobs") for model in models},
            },
            "label_set": label_set,
            "rates": rates,
            "seeds": seeds,
            "models": models,
            "bins": bin_minutes,
            "default_bin_minutes": default_bin,
            "aggregate": aggregate_method,
            "use_src_port": use_src_port,
            "drop_device_to_device": drop_d2d,
            "window_rule": rule,
            "per_rate": per_rule[rule],
        }

        # The rule becomes an output tag (start adds nothing) so a non-start run
        # never overwrites the Round 2 files; --final and --train-rate 1 add
        # further tags in the order <tag>[_final][_train1][_<rule>].
        out_tag = rule_tag(rule, train_tag(train_rate, final_tag(args.tag, args.final)))
        summary_csv = tagged_path(_resolve(root, output_cfg["summary_csv"]), out_tag)
        metrics_json = tagged_path(_resolve(root, output_cfg["metrics_json"]), out_tag)
        figure_path = tagged_path(_resolve(root, output_cfg["figure"]), out_tag)
        report_md = tagged_path(_resolve(root, output_cfg["report_md"]), out_tag)

        write_summary_csv(summary_rows, summary_csv)
        write_metrics_json(full_metrics, metrics_json)
        write_window_figure(summary_rows, figure_path)
        write_window_markdown(summary_rows, full_metrics, baseline_summary, report_md)

        print(f"Wrote {summary_csv}")
        print(f"Wrote {metrics_json}")
        print(f"Wrote {figure_path}")
        print(f"Wrote {report_md}")

        # Provenance sidecar next to each rule's summary CSV (Task J-b).
        meta_paths.append(
            write_run_metadata(
                summary_csv,
                config_paths=[cfg_path, data_cfg_path, baseline_cfg_path, split_cfg_path],
                seeds=seeds,
                extra={
                    "final": bool(args.final),
                    "window_rule": rule,
                    "window_rules": rules,
                    "timeout_mode": timeout_mode,
                    "aggregate": aggregate_method,
                    "use_src_port": use_src_port,
                    "train_rate": train_rate,
                    "model_n_jobs": {model: model_cfgs[model].get("n_jobs") for model in models},
                    "n_meters": int(data_config.flows.get("n_meters", 0)),
                },
            )
        )
        print(f"Wrote {meta_paths[-1]}")
    return 0


def _summary_rows(
    per_rate: dict[str, Any],
    rates: list[int],
    models: list[str],
    bin_minutes: list[int],
    aggregate_method: str,
    use_src_port: bool,
    drop_d2d: bool,
    timeout_mode: str,
    window_rule: str,
    train_rate: str,
) -> list[dict[str, Any]]:
    """Aggregate the per-seed window scores into one row per (model, rate, bin)."""
    rows: list[dict[str, Any]] = []
    for rate in rates:
        for model in models:
            entry = per_rate[str(rate)][model]
            flow_agg = aggregate(entry["flow"])
            for bin_index in bin_minutes:
                seed_rows = entry["windows"][str(bin_index)]
                win_agg = aggregate(
                    [
                        {
                            "window_macro_f1": row["window_macro_f1"],
                            "covered_macro_f1": row["covered_macro_f1"],
                            "coverage": row["coverage"],
                        }
                        for row in seed_rows
                    ]
                )
                rows.append(
                    {
                        "model": model,
                        "rate": rate,
                        "bin_minutes": bin_index,
                        "aggregate": aggregate_method,
                        "use_src_port": use_src_port,
                        "drop_device_to_device": drop_d2d,
                        "timeout_mode": timeout_mode,
                        "window_rule": window_rule,
                        "window_macro_f1_mean": win_agg["window_macro_f1"][0],
                        "window_macro_f1_std": win_agg["window_macro_f1"][1],
                        "covered_macro_f1_mean": win_agg["covered_macro_f1"][0],
                        "covered_macro_f1_std": win_agg["covered_macro_f1"][1],
                        "coverage": win_agg["coverage"][0],
                        "flow_macro_f1_mean": flow_agg["macro_f1"][0],
                        "flow_macro_f1_std": flow_agg["macro_f1"][1],
                        "n_universe": int(seed_rows[0]["n_universe"]),
                        "n_covered": int(
                            round(float(np.mean([row["n_covered"] for row in seed_rows])))
                        ),
                        "n_extra": int(
                            round(float(np.mean([row["n_extra"] for row in seed_rows])))
                        ),
                        "n_seeds": len(seed_rows),
                        "train_rate": train_rate,
                    }
                )
    return rows


if __name__ == "__main__":
    raise SystemExit(main())
