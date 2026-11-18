#!/usr/bin/env python3
"""Task K: window-length x rate x horizon sweep (Round 3 Phase 1).

For every ``(rate, model, seed)`` the model is fitted ONCE on the Task I train
month and scored on every horizon's test frame; each horizon's flow
probabilities are aggregated into windows at every window length ``T`` in
``bin_minutes``.  The only output of this task is the raw per-window prediction
for the fixed 1:1 universe: Task K-b turns it into bootstrap confidence
intervals and the loss decomposition.

The sweep reuses the Task I setup exactly.  ``run_long_horizon`` (imported as
``lh``) owns the label set, the +0 chronological split, the four far test weeks
and the per-horizon device sets, so the long-horizon run and this sweep score
the same devices on the same days.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from iotdrift.config import load_config
from iotdrift.data.labels import is_device_to_device
from iotdrift.data.load import load_flows
from iotdrift.eval.report import final_tag, tagged_path
from iotdrift.eval.windows import (
    MISSING_LABEL,
    idle_timeout_ms_for,
    reference_universe,
    window_predictions,
)
from iotdrift.features.build import split_xy
from iotdrift.models.train import aligned_proba, build_model_configs, fit_model
from iotdrift.provenance import write_run_metadata


def _import_long_horizon() -> ModuleType:
    """Import the sibling ``run_long_horizon`` script and return it.

    ``scripts/`` is not a package, so the directory is put on ``sys.path`` first.
    ``run_long_horizon`` owns the Task I setup this sweep reuses.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import run_long_horizon

    return run_long_horizon


lh = _import_long_horizon()


def _empty_predictions() -> pd.DataFrame:
    """Return an empty frame with the ``window_predictions`` columns."""
    return pd.DataFrame({"device": [], "bin": [], "pred": [], "n_flows": []})


def join_universe(universe: pd.DataFrame, preds: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Left-join window predictions onto a universe and fill misses with "none".

    Mirrors ``iotdrift.eval.windows.score_windows``: the result holds exactly the
    universe rows, in universe order, with ``pred`` set to ``"none"``
    (``MISSING_LABEL``) where the job produced no prediction for that
    ``(device, bin)``.  Predicted windows outside the universe are dropped and
    counted in the returned ``n_extra``.
    """
    universe = universe[["device", "bin"]].copy()
    preds = preds[["device", "bin", "pred"]].copy()
    merged = universe.merge(preds, on=["device", "bin"], how="left")
    merged["pred"] = merged["pred"].fillna(MISSING_LABEL)
    universe_keys = set(zip(universe["device"], universe["bin"], strict=True))
    pred_keys = set(zip(preds["device"], preds["bin"], strict=True))
    n_extra = len(pred_keys - universe_keys)
    return merged, n_extra


def _sort_windows(frame: pd.DataFrame, horizon_order: list[str]) -> pd.DataFrame:
    """Sort by ``(horizon, bin_minutes, device, bin)`` with horizon in run order.

    The universe and every job's predictions share this order, so a downstream
    reader can align them row by row.  ``device`` is still a plain string column
    when this is called, so its sort is lexicographic.
    """
    horizon = pd.Categorical(frame["horizon"], categories=list(horizon_order), ordered=True)
    ordered = frame.assign(_horizon=horizon)
    ordered = ordered.sort_values(["_horizon", "bin_minutes", "device", "bin"], kind="mergesort")
    return ordered.drop(columns="_horizon").reset_index(drop=True)


def main() -> int:
    """CLI entry point for the window-length sweep."""
    parser = argparse.ArgumentParser(
        description="Window-length x rate x horizon sweep (per-window predictions)."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/sweep.yaml",
        help="Path to sweep config (default: configs/sweep.yaml)",
    )
    parser.add_argument("--rates", type=str, default=None, help="Comma-separated sampling rates")
    parser.add_argument("--seeds", type=str, default=None, help="Comma-separated seeds")
    parser.add_argument("--models", type=str, default=None, help="Comma-separated models")
    parser.add_argument(
        "--bins",
        type=str,
        default=None,
        help="Comma-separated window lengths in minutes (default: config bin_minutes)",
    )
    parser.add_argument(
        "--final",
        action="store_true",
        help="Final run: n_jobs=1 for every model (plus LightGBM deterministic), "
        "and outputs get a _final tag so development files are not overwritten",
    )
    args = parser.parse_args()

    cfg_path = Path(args.config).resolve()
    root = lh._project_root(cfg_path)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    output_cfg = cfg["output"]

    # The Task I experiment settings (days, horizons, label set, model config).
    lh_cfg_path = lh._resolve(root, cfg["long_horizon_config"])
    lh_cfg = yaml.safe_load(lh_cfg_path.read_text(encoding="utf-8")) or {}
    exp = lh_cfg["experiment"]

    window_rule = str(cfg.get("window_rule", exp.get("window_rule", "start")))
    rates = lh._parse_ints(args.rates, [int(rate) for rate in cfg["rates"]])
    seeds = lh._parse_ints(args.seeds, [int(seed) for seed in cfg["seeds"]])
    bin_minutes = sorted(lh._parse_ints(args.bins, [int(value) for value in cfg["bin_minutes"]]))
    model_names = lh._parse_models(args.models, [str(model) for model in cfg["models"]])
    tag = final_tag(None, args.final)

    data_cfg_path = lh._resolve(root, exp["data_config"])
    baseline_cfg_path = lh._resolve(root, exp["baseline_config"])
    data_config = load_config(data_cfg_path)
    baseline_cfg = yaml.safe_load(baseline_cfg_path.read_text(encoding="utf-8")) or {}

    use_src_port = bool(exp.get("use_src_port", True))
    timeout_mode = str(exp.get("timeout_mode", "fixed"))
    drop_d2d = bool(exp.get("drop_device_to_device", False))
    min_train_flows = int(exp.get("min_train_flows", 20))
    aggregate_method = str(exp.get("aggregate", "mean"))
    exclude_features: tuple[str, ...] = () if use_src_port else ("src_port",)
    max_train_rows = int(baseline_cfg["max_train_rows_per_class"])
    categorical_features = [str(column) for column in baseline_cfg["categorical_features"]]
    # --final pins n_jobs=1 (and LightGBM deterministic); dns_tfidf is not used.
    model_cfgs = build_model_configs(model_names, baseline_cfg["models"], args.final)
    idle_ms_by_rate = {
        int(rate): idle_timeout_ms_for(data_config.flows, int(rate), timeout_mode)
        for rate in [*rates, lh.REFERENCE_RATE]
    }

    train_days = lh._day_range(exp["train_days"])
    plus0_days = lh._day_range(exp["plus0_days"])
    periods = lh._periods(exp, data_config)
    test_horizons = [str(horizon) for horizon in exp["horizons"]]
    horizon_periods = {horizon: periods[horizon] for horizon in test_horizons}
    horizon_order = ["plus0"] + test_horizons
    design = lh._design(exp, root)
    flows_dir = lh._flows_dir(root, exp, data_config, timeout_mode)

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
    setup = lh._reference_frames(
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
    frames = setup["frames"]

    # One universe row per (horizon, T, device, bin): the 1:1 windows every job
    # is scored on, built with the same reference rate/rule/idle timeout as the
    # long-horizon runner.  The two flags mark the scored device sets.
    in_per_horizon = {horizon: set(device_sets[horizon]) for horizon in horizon_order}
    in_core = set(core_set)
    universe_frames = []
    for horizon in horizon_order:
        for bin_index in bin_minutes:
            windows = reference_universe(
                frames[horizon],
                bin_index,
                label_set,
                rule=window_rule,
                idle_timeout_ms=idle_ms_by_rate[lh.REFERENCE_RATE],
            )
            universe_frames.append(
                windows.assign(
                    horizon=horizon,
                    bin_minutes=np.int16(bin_index),
                    in_per_horizon=windows["device"].isin(in_per_horizon[horizon]),
                    in_core=windows["device"].isin(in_core),
                )
            )
    universe = pd.concat(universe_frames, ignore_index=True)
    universe = universe[["horizon", "bin_minutes", "device", "bin", "in_per_horizon", "in_core"]]
    universe = _sort_windows(universe, horizon_order)
    universe["bin_minutes"] = universe["bin_minutes"].astype("int16")
    universe["bin"] = universe["bin"].astype("int64")

    universe_by_key = {
        (str(horizon), int(bin_index)): group[["device", "bin"]].reset_index(drop=True)
        for (horizon, bin_index), group in universe.groupby(["horizon", "bin_minutes"], sort=False)
    }

    universe_parquet = tagged_path(lh._resolve(root, output_cfg["universe_parquet"]), tag)
    universe_parquet.parent.mkdir(parents=True, exist_ok=True)
    universe.to_parquet(universe_parquet, index=False)
    print(f"Wrote {universe_parquet} ({len(universe)} rows)")

    n_jobs = len(rates) * len(model_names) * len(seeds)
    # Rough in-memory estimate for the concatenated predictions (int64 bin plus
    # a handful of small columns); printed so an oversized sweep is obvious early.
    projected_rows = len(universe) * n_jobs
    print(
        f"Universe rows: {len(universe)}; jobs: {n_jobs}; "
        f"projected prediction rows: {projected_rows} (~{projected_rows * 24 / 1e9:.2f} GB)"
    )

    pred_frames: list[pd.DataFrame] = []
    extra_records: list[dict[str, Any]] = []
    rate_data: dict[int, dict[str, Any]] = {}
    jobs = [(rate, model, seed) for rate in rates for model in model_names for seed in seeds]

    run_started = time.perf_counter()
    for job_index, (rate, model, seed) in enumerate(tqdm(jobs, desc="sweep", unit="job"), start=1):
        job_started = time.perf_counter()
        if rate not in rate_data:
            rate_data[rate] = lh._prepare_rate(
                get_flows(rate),
                train_strs,
                plus0_strs,
                chrono_cfg,
                label_set,
                horizon_periods,
                test_horizons,
            )
        prepared = rate_data[rate]
        pipeline = fit_model(
            prepared["train"],
            label_set,
            model,
            model_cfgs[model],
            categorical_features,
            max_train_rows,
            seed,
            exclude_features=exclude_features,
        )

        for horizon in horizon_order:
            test_label = prepared["test_frames"][horizon]
            proba = None
            if len(test_label) > 0:
                X_test, _ = split_xy(test_label, label_set, exclude=exclude_features)
                proba = aligned_proba(pipeline, X_test, label_set)
            for bin_index in bin_minutes:
                preds = (
                    _empty_predictions()
                    if proba is None
                    else window_predictions(
                        test_label,
                        proba,
                        label_set,
                        bin_index,
                        aggregate_method,
                        rule=window_rule,
                        idle_timeout_ms=idle_ms_by_rate[rate],
                    )
                )
                merged, n_extra = join_universe(universe_by_key[(horizon, int(bin_index))], preds)
                merged["rate"] = np.int16(rate)
                merged["model"] = model
                merged["seed"] = np.int8(seed)
                merged["horizon"] = horizon
                merged["bin_minutes"] = np.int16(bin_index)
                pred_frames.append(merged)
                extra_records.append(
                    {
                        "rate": int(rate),
                        "model": model,
                        "seed": int(seed),
                        "horizon": horizon,
                        "bin_minutes": int(bin_index),
                        "n_extra": int(n_extra),
                    }
                )

        job_seconds = time.perf_counter() - job_started
        elapsed = time.perf_counter() - run_started
        projected = elapsed / job_index * len(jobs)
        tqdm.write(
            f"rate={rate} model={model} seed={seed} ({job_seconds:.1f}s, "
            f"total {elapsed:.1f}s, projected {projected / 60.0:.1f} min)"
        )

    total_seconds = time.perf_counter() - run_started
    print(f"Scored {len(jobs)} jobs in {total_seconds:.1f} s ({total_seconds / 60.0:.1f} min)")

    pred_columns = ["rate", "model", "seed", "horizon", "bin_minutes", "device", "bin", "pred"]
    predictions = pd.concat(pred_frames, ignore_index=True)
    predictions = _sort_windows(predictions, horizon_order)
    predictions = predictions.astype(
        {
            "rate": "int16",
            "model": "category",
            "seed": "int8",
            "horizon": "category",
            "bin_minutes": "int16",
            "device": "category",
            "bin": "int64",
            "pred": "category",
        }
    )[pred_columns]

    predictions_parquet = tagged_path(lh._resolve(root, output_cfg["predictions_parquet"]), tag)
    predictions_parquet.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(predictions_parquet, index=False)
    print(f"Wrote {predictions_parquet} ({len(predictions)} rows)")

    n_extra_path = tagged_path(predictions_parquet.parent / "n_extra.csv", tag)
    pd.DataFrame(
        extra_records,
        columns=["rate", "model", "seed", "horizon", "bin_minutes", "n_extra"],
    ).to_csv(n_extra_path, index=False)
    print(f"Wrote {n_extra_path}")

    # Provenance: write the sidecar next to the predictions, then copy it to the
    # configured results path (the meta name is derived from the predictions stem).
    meta_json = tagged_path(lh._resolve(root, output_cfg["meta_json"]), tag)
    upstream_meta = write_run_metadata(
        predictions_parquet,
        config_paths=[cfg_path, lh_cfg_path, data_cfg_path, baseline_cfg_path],
        seeds=seeds,
        extra={
            "label_set": label_set,
            "device_sets": {**device_sets, "core": core_set},
            "core_set": core_set,
            "rates": rates,
            "models": model_names,
            "bins": bin_minutes,
            "window_rule": window_rule,
            "final": bool(args.final),
            "model_n_jobs": {model: model_cfgs[model].get("n_jobs") for model in model_cfgs},
        },
    )
    meta_json.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(upstream_meta, meta_json)
    print(f"Wrote {upstream_meta} (copied to {meta_json})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
