#!/usr/bin/env python3
"""Task I: long-horizon device-identification baselines.

Train RF, LightGBM and DNS TF-IDF on the training month only, then score the
"+0" week (the last week of the training month, through the chronological split)
and four far test weeks.  Each horizon is scored on its own device set and on
the ``core`` devices that survive every week.  Outputs are the summary CSV, the
AUT CSV, the metrics JSON, two figures and the markdown report; see
PLAN_ROUND2.md section 5 and ``src/iotdrift/eval/long_horizon_report.py``.

Horizon test frames are simply the flows of those days: they sit months after
training, so there is no session-boundary handling to do (a session cannot span
the gap).  Only the +0 week is adjacent to training and uses the boundary drop.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from tqdm import tqdm

from iotdrift.config import load_config
from iotdrift.data.labels import is_device_to_device
from iotdrift.data.load import load_flows
from iotdrift.eval.long_horizon_report import (
    RANDOM_HORIZON,
    build_aut_rows,
    horizon_days,
    summary_row,
    write_aut_csv,
    write_horizon_figure,
    write_rate_figure,
    write_report,
    write_summary_csv,
)
from iotdrift.eval.metrics import aggregate, evaluate
from iotdrift.eval.report import (
    final_tag,
    rule_tag,
    tagged_path,
    train_tag,
    write_metrics_json,
)
from iotdrift.eval.windows import (
    idle_timeout_ms_for,
    reference_universe,
    restrict_universe,
    score_windows,
    window_predictions,
)
from iotdrift.features.build import split_xy
from iotdrift.models.dns_tfidf import fit_dns, predict_dns
from iotdrift.models.train import (
    aligned_proba,
    build_model_configs,
    filter_to_label_set,
    fit_model,
)
from iotdrift.provenance import write_run_metadata
from iotdrift.splits.chrono import chronological_split
from iotdrift.splits.random_split import random_split

NAN = float("nan")
REFERENCE_RATE = 1
# train 23/30 days, test 7/30, no validation (the split code must still be told
# a val fraction, so 0 is passed and random_split returns an empty val frame).
RANDOM_FRACTIONS = {"train": 0.77, "val": 0.0, "test": 0.23}
SESSION_GAP_S = 120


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
    prepared_by_rate: dict[int, dict[str, Any]],
    rate: int,
    train_rate: str,
) -> pd.DataFrame:
    """Return the training frame for ``rate`` under the train-rate arm (Task M-a).

    ``train_rate == "1"`` always returns the RATE-1 training month, so every
    rate's model is trained on the 1:1 flows and only tested on that rate's own
    test frames; ``"same"`` returns this rate's own training month (today's
    behaviour).
    """
    source = 1 if str(train_rate) == "1" else rate
    return prepared_by_rate[source]["train"]


def _day_range(spec: dict[str, Any] | list[str]) -> list[dt.date]:
    """Expand an inclusive ``{start, end}`` day range into a list of dates.

    A plain list of days is also accepted (D-IoT: its training days have a gap).
    """
    if isinstance(spec, list):
        return [dt.date.fromisoformat(str(day)) for day in spec]
    start = dt.date.fromisoformat(str(spec["start"]))
    end = dt.date.fromisoformat(str(spec["end"]))
    days = []
    day = start
    while day <= end:
        days.append(day)
        day += dt.timedelta(days=1)
    return days


def _expand_period(spec: Any) -> list[dt.date]:
    """Expand one period spec: a day list, ``{start, days}`` or ``{start, end}``."""
    if isinstance(spec, list):
        return [dt.date.fromisoformat(str(day)) for day in spec]
    if isinstance(spec, dict) and "days" in spec:
        start = dt.date.fromisoformat(str(spec["start"]))
        return [start + dt.timedelta(days=index) for index in range(int(spec["days"]))]
    if isinstance(spec, dict) and "end" in spec:
        return _day_range(spec)
    raise ValueError(f"cannot read a period spec from {spec!r}")


def _periods(exp: dict[str, Any], data_config: Any) -> dict[str, list[dt.date]]:
    """Return the named periods, from the experiment override or data.yaml."""
    override = exp.get("periods")
    if override:
        return {str(name): _expand_period(spec) for name, spec in override.items()}
    if data_config.long_horizon is not None:
        return dict(data_config.long_horizon.periods)
    raise ValueError("no periods: set experiment.periods or data.yaml long_horizon.periods")


def _design(exp: dict[str, Any], root: Path) -> dict[str, Any]:
    """Return the design: inline (``experiment.design``) or from the design JSON.

    An inline design with ``None`` fields means "no fixed device list": the
    train devices become every device with flows and the per-horizon and core
    sets become the whole label set.  This is what the smoke config uses so it
    does not depend on the long-horizon design JSON.
    """
    inline = exp.get("design")
    if inline is not None:
        periods = {
            str(name): [str(device) for device in devices]
            for name, devices in (inline.get("periods") or {}).items()
        }
        return {
            "train_devices": inline.get("train_devices"),
            "periods": periods or None,
            "core": inline.get("core"),
        }

    design_path = _resolve(root, exp["design_json"])
    chosen = json.loads(Path(design_path).read_text(encoding="utf-8"))["chosen"]
    return {
        "train_devices": [str(device) for device in chosen["train_devices"]],
        "periods": {
            str(name): [str(device) for device in spec["devices"]]
            for name, spec in chosen["periods"].items()
        },
        "core": [str(device) for device in chosen["core"]],
    }


def _flows_dir(root: Path, exp: dict[str, Any], data_config: Any, timeout_mode: str) -> Path:
    """Return the flow directory for a rate-independent base and timeout mode."""
    configured = exp.get("flows_dir")
    if configured:
        base = _resolve(root, configured)
    elif data_config.long_horizon is not None:
        base = Path(data_config.long_horizon.flows_out_dir)
    else:
        base = Path(data_config.flows["out_dir"])
    if timeout_mode == "scaled":
        base = Path(str(base) + str(data_config.flows["scaled_out_suffix"]))
    return base


def _prepare_rate(
    frame: pd.DataFrame,
    train_strs: list[str],
    plus0_strs: list[str],
    chrono_cfg: dict[str, Any],
    label_set: list[str],
    horizon_periods: dict[str, list[dt.date]],
    test_horizons: list[str],
) -> dict[str, Any]:
    """Return the +0 train/test split and the per-horizon label-set test frames."""
    split_frame = frame[frame["day"].isin(train_strs + plus0_strs)]
    splits, _ = chronological_split(split_frame, chrono_cfg)
    splits, _ = filter_to_label_set(splits, label_set)
    test_frames = {"plus0": splits["test"]}
    for horizon in test_horizons:
        days = [day.isoformat() for day in horizon_periods[horizon]]
        horizon_frame = frame[frame["day"].isin(days)]
        test_frames[horizon] = horizon_frame[horizon_frame["device"].isin(label_set)].reset_index(
            drop=True
        )
    return {"train": splits["train"], "test_frames": test_frames}


def _reference_frames(
    get_flows: Callable[[int], pd.DataFrame],
    design: dict[str, Any],
    train_strs: list[str],
    plus0_strs: list[str],
    horizon_periods: dict[str, list[dt.date]],
    test_horizons: list[str],
    min_train_flows: int,
) -> dict[str, Any]:
    """Build the label set, device sets, core set, chrono config and 1:1 frames.

    Extracted from :func:`main` so the long-horizon runner and the Task K
    window-length sweep start from exactly the same label set, chronological +0
    split and per-horizon device lists.  ``frames`` holds the raw 1:1 frames
    keyed by horizon: the boundary-dropped chronological test split for ``plus0``
    and the raw day frames for the far horizons; the caller builds a universe
    from them at the window length(s) it needs.
    """
    reference = get_flows(REFERENCE_RATE)
    train_counts = reference[reference["day"].isin(train_strs)]["device"].value_counts()
    if design["train_devices"]:
        candidates = [str(device) for device in design["train_devices"]]
    else:
        candidates = sorted(str(device) for device in reference["device"].unique())
    label_set = sorted(
        device for device in candidates if int(train_counts.get(device, 0)) >= min_train_flows
    )

    device_sets = {"plus0": list(label_set)}
    for horizon in test_horizons:
        devices = (design["periods"] or {}).get(horizon)
        device_sets[horizon] = (
            list(label_set) if devices is None else sorted(set(devices) & set(label_set))
        )
    core_set = (
        sorted(set(str(device) for device in design["core"]) & set(label_set))
        if design["core"]
        else list(label_set)
    )

    chrono_cfg = {
        "train_days": train_strs,
        "val_days": [],
        "test_days": plus0_strs,
        "boundary_policy": "drop",
        "session_gap_s": SESSION_GAP_S,
    }

    plus0_frame = reference[reference["day"].isin(train_strs + plus0_strs)]
    ref_splits, _ = chronological_split(plus0_frame, chrono_cfg)
    ref_splits, _ = filter_to_label_set(ref_splits, label_set)
    frames = {"plus0": ref_splits["test"]}
    for horizon in test_horizons:
        days = [day.isoformat() for day in horizon_periods[horizon]]
        frames[horizon] = reference[reference["day"].isin(days)]

    return {
        "label_set": label_set,
        "device_sets": device_sets,
        "core_set": core_set,
        "chrono_cfg": chrono_cfg,
        "frames": frames,
    }


def _flow_metrics(
    pipeline: Any,
    scored: pd.DataFrame,
    label_set: list[str],
    exclude_features: tuple[str, ...],
) -> dict[str, Any]:
    """Return flow-level metrics for a fitted pipeline on scored-device flows."""
    if len(scored) == 0:
        return {"macro_f1": NAN, "per_class_recall": {}}
    X, y = split_xy(scored, label_set, exclude=exclude_features)
    proba = aligned_proba(pipeline, X, label_set)
    y_pred = pipeline.predict(X)
    return evaluate(y, y_pred, proba, label_set)


def _window_preds(
    pipeline: Any,
    model: str,
    test_label: pd.DataFrame,
    label_set: list[str],
    bin_minutes: int,
    aggregate_method: str,
    exclude_features: tuple[str, ...],
    window_rule: str,
    idle_timeout_ms: int,
) -> pd.DataFrame:
    """Return window-level predictions for one fitted pipeline and test frame."""
    if len(test_label) == 0:
        return pd.DataFrame({"device": [], "bin": [], "pred": []})
    if model == "dns_tfidf":
        return predict_dns(
            pipeline,
            test_label,
            bin_minutes,
            rule=window_rule,
            idle_timeout_ms=idle_timeout_ms,
        )
    X, _ = split_xy(test_label, label_set, exclude=exclude_features)
    proba = aligned_proba(pipeline, X, label_set)
    return window_predictions(
        test_label,
        proba,
        label_set,
        bin_minutes,
        aggregate_method,
        rule=window_rule,
        idle_timeout_ms=idle_timeout_ms,
    )


def _record_windows(
    window_records: list[dict[str, Any]],
    model: str,
    rate: int,
    seed: int,
    horizon: str,
    n_seeds: int,
    universe: pd.DataFrame,
    preds: pd.DataFrame,
    label_set: list[str],
    per_horizon_set: list[str],
    core_set: list[str],
) -> None:
    """Score one horizon's predictions on both device sets and append records."""
    for device_set, devices in (("per_horizon", per_horizon_set), ("core", core_set)):
        restricted = restrict_universe(universe, devices)
        if restricted.empty:
            # No scored device has a 1:1 window here; score_windows needs at
            # least one window, so record an empty score instead of crashing.
            score: dict[str, Any] = {
                "window_macro_f1": NAN,
                "covered_macro_f1": NAN,
                "coverage": 0.0,
                "n_universe": 0,
                "n_covered": 0,
                "n_extra": 0,
                "per_device_coverage": {},
            }
        else:
            score = score_windows(restricted, preds, label_set)
        window_records.append(
            {
                "rate": int(rate),
                "model": model,
                "seed": int(seed),
                "horizon": horizon,
                "device_set": device_set,
                "n_seeds": int(n_seeds),
                "window_macro_f1": float(score["window_macro_f1"]),
                "covered_macro_f1": float(score["covered_macro_f1"]),
                "coverage": float(score["coverage"]),
                "n_universe": int(score["n_universe"]),
                "n_covered": int(score["n_covered"]),
                "n_extra": int(score["n_extra"]),
                "n_devices": len(score["per_device_coverage"]),
                "per_device_coverage": {
                    str(device): float(value)
                    for device, value in score["per_device_coverage"].items()
                },
            }
        )


def _report_only(
    root: Path,
    output_cfg: dict[str, Any],
    tag: str | None,
    window_rule: str,
    train_rate: str,
) -> int:
    """Rewrite the figures and report from the saved CSV/JSON for one tag.

    No data is loaded and no model is fitted: the summary and AUT CSVs already
    hold the rows the runner aggregates and the metrics JSON holds everything
    ``write_report`` reads, so this only changes the axis labels in the figures
    and re-emits the report.
    """
    tag = rule_tag(window_rule, train_tag(train_rate, tag))
    summary_csv = tagged_path(_resolve(root, output_cfg["summary_csv"]), tag)
    aut_csv = tagged_path(_resolve(root, output_cfg["aut_csv"]), tag)
    metrics_json = tagged_path(_resolve(root, output_cfg["metrics_json"]), tag)
    report_md = tagged_path(_resolve(root, output_cfg["report_md"]), tag)
    fig_horizon = tagged_path(_resolve(root, output_cfg["fig_horizon"]), tag)
    fig_rate = tagged_path(_resolve(root, output_cfg["fig_rate"]), tag)

    missing = [path for path in (summary_csv, aut_csv, metrics_json) if not Path(path).exists()]
    if missing:
        print(
            "missing saved result(s): " + ", ".join(str(path) for path in missing),
            file=sys.stderr,
        )
        return 1

    summary_rows = pd.read_csv(summary_csv).to_dict("records")
    aut_rows = pd.read_csv(aut_csv).to_dict("records")
    metrics_payload = json.loads(Path(metrics_json).read_text(encoding="utf-8"))

    write_horizon_figure(summary_rows, fig_horizon)
    write_rate_figure(summary_rows, fig_rate)
    figure_rel = {
        "horizon": Path(os.path.relpath(fig_horizon, report_md.parent)).as_posix(),
        "rate": Path(os.path.relpath(fig_rate, report_md.parent)).as_posix(),
    }
    write_report(summary_rows, aut_rows, metrics_payload, report_md, figure_rel)

    for path in (report_md, fig_horizon, fig_rate):
        print(f"Wrote {path}")
    return 0


def main() -> int:
    """CLI entry point for the long-horizon baselines."""
    parser = argparse.ArgumentParser(description="Long-horizon device-identification baselines.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/long_horizon.yaml",
        help="Path to long-horizon config (default: configs/long_horizon.yaml)",
    )
    parser.add_argument("--rates", type=str, default=None, help="Comma-separated sampling rates")
    parser.add_argument("--seeds", type=str, default=None, help="Comma-separated seeds")
    parser.add_argument("--models", type=str, default=None, help="Comma-separated models")
    parser.add_argument(
        "--no-src-port", action="store_true", help="Ablation: drop src_port from the features"
    )
    parser.add_argument(
        "--timeout-mode",
        choices=["fixed", "scaled"],
        default=None,
        help="Ablation: fixed timeouts, or the scaled flow export (default: config)",
    )
    parser.add_argument(
        "--drop-device-to-device",
        action="store_true",
        help="Sensitivity run: drop flows with an IoT device at both ends",
    )
    parser.add_argument(
        "--window-rule",
        choices=["start", "export", "span"],
        default=None,
        help="Flow-to-window rule (default: config window_rule)",
    )
    parser.add_argument("--tag", type=str, default=None, help="Suffix for every output file name")
    parser.add_argument(
        "--train-rate",
        choices=["same", "1"],
        default=None,
        help="Training split for every rate (default: config train_rate, else "
        "same).  'same' trains each rate on its own training month (today's "
        "behaviour); '1' trains every rate's model on the RATE-1 training month "
        "(RF/LightGBM and dns_tfidf, fit once per model and seed) and tests on "
        "that rate's test frames.  '1' adds the tag train1 after the "
        "--tag/--final tags and before the rule tag, i.e. the order is "
        "<tag>[_final][_train1][_<rule>], e.g. "
        "long_horizon_summary_train1_export.csv, and skips the +0 random-split arm",
    )
    parser.add_argument(
        "--final",
        action="store_true",
        help="Final run: n_jobs=1 for every model (plus LightGBM deterministic), "
        "and outputs get a _final tag so development files are not overwritten",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Load the saved summary/aut CSV and metrics JSON for this tag and only "
        "rewrite the figures and report (no model fitting)",
    )
    args = parser.parse_args()

    cfg_path = Path(args.config).resolve()
    root = _project_root(cfg_path)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    exp = cfg["experiment"]
    output_cfg = cfg["experiment_output"]
    window_rule = str(args.window_rule or exp.get("window_rule", "start"))
    # Task M-a: train every rate on the rate-1 month ("1") or each rate's own.
    train_rate = str(args.train_rate or exp.get("train_rate", "same"))
    if train_rate not in ("same", "1"):
        print(f"unknown train_rate {train_rate!r} (expected 'same' or '1')", file=sys.stderr)
        return 1

    # Rebuild the figures and report from the saved results without fitting.
    if args.report_only:
        return _report_only(
            root, output_cfg, final_tag(args.tag, args.final), window_rule, train_rate
        )

    data_cfg_path = _resolve(root, exp["data_config"])
    baseline_cfg_path = _resolve(root, exp["baseline_config"])
    data_config = load_config(data_cfg_path)
    baseline_cfg = yaml.safe_load(baseline_cfg_path.read_text()) or {}

    rates = _parse_ints(args.rates, [int(rate) for rate in exp["rates"]])
    seeds = _parse_ints(args.seeds, [int(seed) for seed in exp["seeds"]])
    model_names = _parse_models(args.models, [str(model) for model in exp["models"]])
    use_src_port = bool(exp.get("use_src_port", True)) and not args.no_src_port
    timeout_mode = str(args.timeout_mode or exp.get("timeout_mode", "fixed"))
    drop_d2d = bool(exp.get("drop_device_to_device", False)) or args.drop_device_to_device
    # The export rule waits for a rate's idle timeout; the 1:1 universe uses the
    # rate-1 value (identical to the fixed one after capping).
    idle_ms_by_rate = {
        int(rate): idle_timeout_ms_for(data_config.flows, int(rate), timeout_mode)
        for rate in [*rates, REFERENCE_RATE]
    }
    bin_minutes = int(exp["bin_minutes"])
    aggregate_method = str(exp.get("aggregate", "mean"))
    min_train_flows = int(exp.get("min_train_flows", 20))
    random_split_at_plus0 = bool(exp.get("random_split_at_plus0", True))
    if train_rate == "1" and random_split_at_plus0:
        print(
            "note: --train-rate 1 trains on the rate-1 month, so the +0 "
            "random-split arm is skipped",
            file=sys.stderr,
        )
    dns_cfg = dict(exp.get("dns_tfidf") or {})
    exclude_features: tuple[str, ...] = () if use_src_port else ("src_port",)

    max_train_rows = int(baseline_cfg["max_train_rows_per_class"])
    categorical_features = [str(column) for column in baseline_cfg["categorical_features"]]
    # --final pins n_jobs=1 (and LightGBM deterministic); dns_tfidf is skipped.
    model_cfgs = build_model_configs(model_names, baseline_cfg["models"], args.final)

    train_days = _day_range(exp["train_days"])
    plus0_days = _day_range(exp["plus0_days"])
    periods = _periods(exp, data_config)
    test_horizons = [str(horizon) for horizon in exp["horizons"]]
    horizon_periods = {horizon: periods[horizon] for horizon in test_horizons}
    design = _design(exp, root)
    flows_dir = _flows_dir(root, exp, data_config, timeout_mode)

    train_strs = [day.isoformat() for day in train_days]
    plus0_strs = [day.isoformat() for day in plus0_days]
    all_days = sorted(
        {
            day
            for day in train_days
            + plus0_days
            + [d for days in horizon_periods.values() for d in days]
        }
    )
    day_strs = [day.isoformat() for day in all_days]

    devices_csv = data_config.paths.devices_csv
    flow_cache: dict[int, pd.DataFrame] = {}

    def get_flows(rate: int) -> pd.DataFrame:
        """Load (and cache) the flows for ``rate``, applying the d2d drop."""
        if rate not in flow_cache:
            frame = load_flows(flows_dir, rate, day_strs)
            if drop_d2d:
                frame = frame.loc[~is_device_to_device(frame, devices_csv)].reset_index(drop=True)
            flow_cache[rate] = frame
        return flow_cache[rate]

    # Label set, device sets, core set, chrono config and 1:1 reference frames.
    setup = _reference_frames(
        get_flows,
        design,
        train_strs,
        plus0_strs,
        horizon_periods,
        test_horizons,
        min_train_flows,
    )
    label_set = setup["label_set"]
    if not label_set:
        print("label set is empty; check min_train_flows / design devices", file=sys.stderr)
        return 1
    device_sets = setup["device_sets"]
    core_set = setup["core_set"]
    chrono_cfg = setup["chrono_cfg"]

    # Reference universes at 1:1 (built once, reused for every rate and model).
    universes = {
        "plus0": reference_universe(
            setup["frames"]["plus0"],
            bin_minutes,
            label_set,
            rule=window_rule,
            idle_timeout_ms=idle_ms_by_rate[REFERENCE_RATE],
        )
    }
    for horizon in test_horizons:
        universes[horizon] = reference_universe(
            setup["frames"][horizon],
            bin_minutes,
            label_set,
            rule=window_rule,
            idle_timeout_ms=idle_ms_by_rate[REFERENCE_RATE],
        )

    train_end = train_days[-1]
    horizon_positions = {"plus0": horizon_days(train_end, plus0_days)}
    for horizon in test_horizons:
        horizon_positions[horizon] = horizon_days(train_end, horizon_periods[horizon])
    horizon_order = ["plus0"] + test_horizons

    window_records: list[dict[str, Any]] = []
    flow_records: list[dict[str, Any]] = []
    rate_data: dict[int, dict[str, Any]] = {}

    jobs = [
        (rate, model, seed)
        for rate in rates
        for model in model_names
        for seed in (seeds if model != "dns_tfidf" else [seeds[0]])
    ]
    # With train_rate == "1" the fitted model depends only on (model, seed), so
    # it is fitted on the rate-1 month once and reused across rates.
    pipeline_cache: dict[tuple[str, int], Any] = {}
    for rate, model, seed in tqdm(jobs, desc="long-horizon", unit="job"):
        # The fit source is rate 1 under train_rate == "1" (prepare it if needed).
        fit_rate = 1 if train_rate == "1" else rate
        for prep_rate in {rate, fit_rate}:
            if prep_rate not in rate_data:
                rate_data[prep_rate] = _prepare_rate(
                    get_flows(prep_rate),
                    train_strs,
                    plus0_strs,
                    chrono_cfg,
                    label_set,
                    horizon_periods,
                    test_horizons,
                )
        prepared = rate_data[rate]
        train_frame = select_train(rate_data, rate, train_rate)
        n_seeds = 1 if model == "dns_tfidf" else len(seeds)
        cache_key = (model, seed)
        if train_rate == "1" and cache_key in pipeline_cache:
            pipeline = pipeline_cache[cache_key]
        elif model == "dns_tfidf":
            pipeline = fit_dns(
                train_frame,
                label_set,
                bin_minutes,
                dns_cfg,
                rule=window_rule,
                idle_timeout_ms=idle_ms_by_rate[fit_rate],
            )
        else:
            pipeline = fit_model(
                train_frame,
                label_set,
                model,
                model_cfgs[model],
                categorical_features,
                max_train_rows,
                seed,
                exclude_features=exclude_features,
            )
        if train_rate == "1":
            pipeline_cache[cache_key] = pipeline

        for horizon in horizon_order:
            test_label = prepared["test_frames"][horizon]
            preds = _window_preds(
                pipeline,
                model,
                test_label,
                label_set,
                bin_minutes,
                aggregate_method,
                exclude_features,
                window_rule,
                idle_ms_by_rate[rate],
            )
            _record_windows(
                window_records,
                model,
                rate,
                seed,
                horizon,
                n_seeds,
                universes[horizon],
                preds,
                label_set,
                device_sets[horizon],
                core_set,
            )
            if model != "dns_tfidf":
                for device_set, devices in (
                    ("per_horizon", device_sets[horizon]),
                    ("core", core_set),
                ):
                    scored = test_label[test_label["device"].isin(devices)]
                    metrics = _flow_metrics(pipeline, scored, label_set, exclude_features)
                    flow_records.append(
                        {
                            "rate": int(rate),
                            "model": model,
                            "seed": int(seed),
                            "horizon": horizon,
                            "device_set": device_set,
                            "macro_f1": float(metrics["macro_f1"]),
                            "per_class_recall": {
                                str(device): float(value)
                                for device, value in metrics["per_class_recall"].items()
                            },
                        }
                    )

        # Random split at +0: the same train+plus0 flows, mixed (leaky).  It is
        # skipped under train_rate == "1" (the model is trained on rate-1 flows).
        if model != "dns_tfidf" and random_split_at_plus0 and train_rate != "1":
            combined = get_flows(rate)
            combined = combined[combined["day"].isin(train_strs + plus0_strs)]
            combined = combined[combined["device"].isin(label_set)].reset_index(drop=True)
            random_splits = random_split(combined, RANDOM_FRACTIONS, seed)
            random_pipeline = fit_model(
                random_splits["train"],
                label_set,
                model,
                model_cfgs[model],
                categorical_features,
                max_train_rows,
                seed,
                exclude_features=exclude_features,
            )
            metrics = _flow_metrics(
                random_pipeline, random_splits["test"], label_set, exclude_features
            )
            flow_records.append(
                {
                    "rate": int(rate),
                    "model": model,
                    "seed": int(seed),
                    "horizon": RANDOM_HORIZON,
                    "device_set": "per_horizon",
                    "macro_f1": float(metrics["macro_f1"]),
                    "per_class_recall": {
                        str(device): float(value)
                        for device, value in metrics["per_class_recall"].items()
                    },
                }
            )

    summary_rows = _summary_rows(
        window_records,
        flow_records,
        rates,
        model_names,
        horizon_order,
        horizon_positions,
        use_src_port,
        timeout_mode,
        window_rule,
        drop_d2d,
        len(label_set),
        train_rate,
    )
    aut_rows = build_aut_rows(summary_rows, test_horizons)

    metrics_payload = _metrics_payload(
        window_records,
        flow_records,
        label_set,
        device_sets,
        core_set,
        horizon_positions,
        horizon_order,
        test_horizons,
        horizon_periods,
        train_strs,
        plus0_strs,
        rates,
        seeds,
        model_names,
        exp,
        flows_dir,
        bin_minutes,
        aggregate_method,
        use_src_port,
        timeout_mode,
        window_rule,
        drop_d2d,
        random_split_at_plus0,
        min_train_flows,
        dns_cfg,
        train_rate,
        reference_rate=REFERENCE_RATE,
    )

    metrics_payload["config"]["final"] = bool(args.final)
    metrics_payload["config"]["model_n_jobs"] = {
        model: model_cfgs[model].get("n_jobs") for model in model_cfgs
    }

    out_tag = rule_tag(window_rule, train_tag(train_rate, final_tag(args.tag, args.final)))
    summary_csv = tagged_path(_resolve(root, output_cfg["summary_csv"]), out_tag)
    aut_csv = tagged_path(_resolve(root, output_cfg["aut_csv"]), out_tag)
    metrics_json = tagged_path(_resolve(root, output_cfg["metrics_json"]), out_tag)
    report_md = tagged_path(_resolve(root, output_cfg["report_md"]), out_tag)
    fig_horizon = tagged_path(_resolve(root, output_cfg["fig_horizon"]), out_tag)
    fig_rate = tagged_path(_resolve(root, output_cfg["fig_rate"]), out_tag)

    write_summary_csv(summary_rows, summary_csv)
    write_aut_csv(aut_rows, aut_csv)
    write_metrics_json(metrics_payload, metrics_json)
    write_horizon_figure(summary_rows, fig_horizon)
    write_rate_figure(summary_rows, fig_rate)
    figure_rel = {
        "horizon": Path(os.path.relpath(fig_horizon, report_md.parent)).as_posix(),
        "rate": Path(os.path.relpath(fig_rate, report_md.parent)).as_posix(),
    }
    write_report(summary_rows, aut_rows, metrics_payload, report_md, figure_rel)

    for path in (summary_csv, aut_csv, metrics_json, report_md, fig_horizon, fig_rate):
        print(f"Wrote {path}")

    # Provenance sidecar next to the summary CSV (Task J-b).
    meta_path = write_run_metadata(
        summary_csv,
        config_paths=[cfg_path, data_cfg_path, baseline_cfg_path],
        seeds=seeds,
        extra={
            "final": bool(args.final),
            "window_rule": window_rule,
            "timeout_mode": timeout_mode,
            "train_rate": train_rate,
            "model_n_jobs": {model: model_cfgs[model].get("n_jobs") for model in model_cfgs},
            "n_meters": int(data_config.flows.get("n_meters", 0)),
        },
    )
    print(f"Wrote {meta_path}")
    return 0


def _summary_rows(
    window_records: list[dict[str, Any]],
    flow_records: list[dict[str, Any]],
    rates: list[int],
    models: list[str],
    horizon_order: list[str],
    horizon_positions: dict[str, float],
    use_src_port: bool,
    timeout_mode: str,
    window_rule: str,
    drop_d2d: bool,
    n_label_set: int,
    train_rate: str,
) -> list[dict[str, Any]]:
    """Aggregate the per-seed records into the long-horizon summary rows."""
    window_index: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for record in window_records:
        window_index[
            (record["rate"], record["model"], record["horizon"], record["device_set"])
        ].append(record)
    flow_index: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for record in flow_records:
        flow_index[
            (record["rate"], record["model"], record["horizon"], record["device_set"])
        ].append(record)

    rows: list[dict[str, Any]] = []
    for rate in rates:
        for model in models:
            for horizon in horizon_order:
                for device_set in ("per_horizon", "core"):
                    wins = window_index.get((rate, model, horizon, device_set), [])
                    if not wins:
                        continue
                    window_agg = aggregate(
                        [
                            {
                                "window_macro_f1": win["window_macro_f1"],
                                "covered_macro_f1": win["covered_macro_f1"],
                                "coverage": win["coverage"],
                            }
                            for win in wins
                        ]
                    )
                    flows = flow_index.get((rate, model, horizon, device_set), [])
                    flow_agg = aggregate([{"macro_f1": flow["macro_f1"]} for flow in flows])
                    first = wins[0]
                    rows.append(
                        summary_row(
                            model=model,
                            rate=rate,
                            horizon=horizon,
                            days_after_train=horizon_positions[horizon],
                            device_set=device_set,
                            n_devices=first["n_devices"],
                            n_seeds=first["n_seeds"],
                            window_macro_f1=window_agg["window_macro_f1"],
                            covered_macro_f1=window_agg["covered_macro_f1"],
                            coverage=window_agg["coverage"][0],
                            flow_macro_f1=((NAN, NAN) if not flows else flow_agg["macro_f1"]),
                            n_universe=first["n_universe"],
                            n_covered=first["n_covered"],
                            n_extra=first["n_extra"],
                            use_src_port=use_src_port,
                            timeout_mode=timeout_mode,
                            window_rule=window_rule,
                            drop_device_to_device=drop_d2d,
                            train_rate=train_rate,
                        )
                    )

            randoms = flow_index.get((rate, model, RANDOM_HORIZON, "per_horizon"), [])
            if randoms:
                flow_agg = aggregate([{"macro_f1": flow["macro_f1"]} for flow in randoms])
                rows.append(
                    summary_row(
                        model=model,
                        rate=rate,
                        horizon=RANDOM_HORIZON,
                        days_after_train=horizon_positions["plus0"],
                        device_set="per_horizon",
                        n_devices=n_label_set,
                        n_seeds=len(randoms),
                        flow_macro_f1=flow_agg["macro_f1"],
                        use_src_port=use_src_port,
                        timeout_mode=timeout_mode,
                        window_rule=window_rule,
                        drop_device_to_device=drop_d2d,
                        train_rate=train_rate,
                    )
                )
    return rows


def _metrics_payload(
    window_records: list[dict[str, Any]],
    flow_records: list[dict[str, Any]],
    label_set: list[str],
    device_sets: dict[str, list[str]],
    core_set: list[str],
    horizon_positions: dict[str, float],
    horizon_order: list[str],
    test_horizons: list[str],
    horizon_periods: dict[str, list[dt.date]],
    train_strs: list[str],
    plus0_strs: list[str],
    rates: list[int],
    seeds: list[int],
    models: list[str],
    exp: dict[str, Any],
    flows_dir: Path,
    bin_minutes: int,
    aggregate_method: str,
    use_src_port: bool,
    timeout_mode: str,
    window_rule: str,
    drop_d2d: bool,
    random_split_at_plus0: bool,
    min_train_flows: int,
    dns_cfg: dict[str, Any],
    train_rate: str,
    reference_rate: int,
) -> dict[str, Any]:
    """Build the metrics JSON payload: config, device sets, records and recalls."""
    per_device_coverage: dict[str, Any] = {}
    for record in window_records:
        node = per_device_coverage.setdefault(f"rate{record['rate']}", {})
        node = node.setdefault(record["horizon"], {})
        node = node.setdefault(record["device_set"], {})
        node.setdefault(record["model"], record["per_device_coverage"])

    recall_rf: dict[str, dict[str, dict[str, list[float]]]] = {}
    for record in flow_records:
        if record["rate"] != reference_rate or record["model"] != "random_forest":
            continue
        if record["horizon"] == RANDOM_HORIZON:
            continue
        node = recall_rf.setdefault(record["horizon"], {}).setdefault(record["device_set"], {})
        for device, value in record["per_class_recall"].items():
            node.setdefault(device, []).append(float(value))
    recall_rf_mean = {
        horizon: {
            device_set: {device: sum(values) / len(values) for device, values in devices.items()}
            for device_set, devices in sets.items()
        }
        for horizon, sets in recall_rf.items()
    }

    config = {
        "data_config": str(exp["data_config"]),
        "baseline_config": str(exp["baseline_config"]),
        "design_json": str(exp.get("design_json")),
        "flows_dir": str(flows_dir),
        "train_days": train_strs,
        "plus0_days": plus0_strs,
        "horizons": test_horizons,
        "rates": rates,
        "seeds": seeds,
        "models": models,
        "bin_minutes": bin_minutes,
        "aggregate": aggregate_method,
        "use_src_port": use_src_port,
        "timeout_mode": timeout_mode,
        "window_rule": window_rule,
        "drop_device_to_device": drop_d2d,
        "random_split_at_plus0": random_split_at_plus0,
        "min_train_flows": min_train_flows,
        "reference_rate": reference_rate,
        "train_rate": train_rate,
        "dns_tfidf": dns_cfg,
    }
    return {
        "config": config,
        "label_set": label_set,
        "periods": {
            horizon: [day.isoformat() for day in horizon_periods[horizon]]
            for horizon in test_horizons
        },
        "horizon_days": {horizon: horizon_positions[horizon] for horizon in horizon_order},
        "device_sets": {
            **{horizon: device_sets[horizon] for horizon in horizon_order},
            "core": core_set,
        },
        "per_seed_window": window_records,
        "per_seed_flow": flow_records,
        "per_device_coverage": per_device_coverage,
        "per_device_recall_rf_rate1": recall_rf_mean,
    }


if __name__ == "__main__":
    raise SystemExit(main())
