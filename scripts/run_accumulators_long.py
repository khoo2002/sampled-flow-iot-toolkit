#!/usr/bin/env python3
"""Task L-b: fixed window vs first flow vs SPRT on the long horizon.

Reuses the Task I long-horizon setup (``run_long_horizon`` imported as ``lh``):
the Random Forest is trained on the training month only (2016-11-01..23) and
each horizon is scored on its own test days -- the "+0" week through the
chronological split with the session-boundary drop, and the four far test weeks
on their raw days.  The Task L-a episode accumulators
(``iotdrift.eval.accumulators``) then compare, all under the export rule
(``avail_ms = flow_end_ms + idle timeout of that rate``):

* ``fixed`` / ``bayes`` at fixed budgets ``t`` -- the mean / summed-log raw
  smoothed probabilities of the device's rate-N flows available in ``[s, s+t)``;
* ``first_flow`` -- the first available flow decides, as a point and per budget;
* ``sprt`` -- a capped sequential test on the top-minus-runner-up log-probability
  gap.

Every ``(rate, seed)`` model is fitted ONCE and scored on every horizon.  Each
horizon is scored on its own per-horizon device set and on the ``core`` set.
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
import yaml
from tqdm import tqdm

from iotdrift.config import load_config
from iotdrift.data.labels import is_device_to_device
from iotdrift.data.load import load_flows
from iotdrift.eval.accumulate import availability_frame, test_grid_bounds
from iotdrift.eval.accumulators import (
    MINUTE_MS,
    build_episodes,
    episode_flow_index,
    first_flow,
    fixed_bayes_ewma,
    interp_at_time,
    per_device_recall,
    score_labels,
    sprt_capped,
    wilcoxon_rows,
)
from iotdrift.eval.long_horizon_report import horizon_label
from iotdrift.eval.windows import idle_timeout_ms_for
from iotdrift.features.build import split_xy
from iotdrift.models.calibration import smooth
from iotdrift.models.train import aligned_proba, build_model_configs, fit_model
from iotdrift.provenance import write_run_metadata

DEVICE_SETS = ("per_horizon", "core")
PLOT_RATES = (10, 100)


# --------------------------------------------------------------------------- #
# Sibling scripts and config helpers
# --------------------------------------------------------------------------- #
def _load_siblings() -> tuple[ModuleType, ModuleType]:
    """Import the sibling Task I and Task L-a scripts (``scripts`` is no package)."""
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import run_accumulators
    import run_long_horizon

    return run_long_horizon, run_accumulators


lh, ra = _load_siblings()


def _load_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML file as a dict (an empty file gives an empty dict)."""
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def horizon_episode_grid(
    days: list[str],
    step_ms: int,
    episode_every_minutes: int,
) -> tuple[np.ndarray, int]:
    """Candidate episode starts and grid end for exactly one horizon's days.

    ``days`` are the ISO day strings of a single horizon (the +0 week or one far
    test week).  The grid runs from the first day's 00:00 to the end of the last
    day, so a start can never fall before the first day, and the cap check in
    :func:`build_episodes` (``s + cap <= grid_end``) keeps every kept episode from
    ending after the last day.
    """
    grid_start, grid_len = test_grid_bounds(list(days), int(step_ms))
    grid_end_ms = (int(grid_start) + int(grid_len)) * int(step_ms)
    starts = ra._starts_on_grid(grid_start, grid_len, int(episode_every_minutes), int(step_ms))
    return starts, grid_end_ms


# --------------------------------------------------------------------------- #
# Metric aggregation
# --------------------------------------------------------------------------- #
def _mean_or_nan(values: np.ndarray) -> float:
    """Mean of ``values``, or NaN when there are none."""
    values = np.asarray(values, dtype=float)
    return float(np.mean(values)) if values.size else float("nan")


def _median_or_nan(values: np.ndarray) -> float:
    """Median of ``values``, or NaN when there are none."""
    values = np.asarray(values, dtype=float)
    return float(np.median(values)) if values.size else float("nan")


def _metric(
    records: dict[tuple, dict[str, Any]],
    rate: int,
    seeds: list[int],
    horizon: str,
    device_set: str,
    method: str,
    key: Any,
    field: str,
) -> float:
    """Seed-mean of one method's scalar metric for a horizon and device set."""
    values = []
    for seed in seeds:
        entry = records[(rate, seed, horizon, device_set)]
        if method == "first_flow_point":
            values.append(entry["first_flow_point"][field])
        elif method == "first_flow":
            values.append(entry["first_flow"][key][field])
        elif method == "sprt":
            values.append(entry["sprt"][key][field])
        else:
            values.append(entry[method][key][field])
    return float(np.mean(values))


def _seed_mean_recall(
    records: dict[tuple, dict[str, Any]],
    rate: int,
    seeds: list[int],
    horizon: str,
    device_set: str,
    method: str,
    key: Any,
) -> dict[str, tuple[float, int]]:
    """Seed-mean per-device recall ``{device: (recall, n_episodes)}``."""
    collected: dict[str, list[float]] = {}
    sizes: dict[str, int] = {}
    for seed in seeds:
        per_device = records[(rate, seed, horizon, device_set)]["per_device"]
        if method == "first_flow_point":
            cell = per_device["first_flow_point"]
        else:
            cell = per_device[method][key]
        for device, (recall, count) in cell.items():
            collected.setdefault(device, []).append(recall)
            sizes[device] = count
    return {device: (float(np.mean(values)), sizes[device]) for device, values in collected.items()}


# --------------------------------------------------------------------------- #
# Per-horizon methods
# --------------------------------------------------------------------------- #
def _horizon_results(
    episodes: pd.DataFrame,
    flow_index: dict[str, tuple[np.ndarray, np.ndarray]],
    raw: np.ndarray,
    logp_raw: np.ndarray,
    classes: list[str],
    budgets: list[int],
    budgets_ms: list[int],
    thresholds: list[float],
    cap_ms: int,
    cap_minutes: int,
) -> dict[str, Any]:
    """Run fixed/bayes, first-flow and SPRT on one horizon's episode universe."""
    fbe = fixed_bayes_ewma(episodes, flow_index, raw, logp_raw, classes, budgets_ms, 60.0)
    first = first_flow(episodes, flow_index, raw, classes, budgets_ms, cap_ms)
    sprt = sprt_capped(episodes, flow_index, logp_raw, classes, thresholds, cap_minutes)
    return {
        "fixed": {b: fbe[b * MINUTE_MS]["fixed"] for b in budgets},
        "bayes": {b: fbe[b * MINUTE_MS]["bayes"] for b in budgets},
        "first_flow": {b: first["budget_pred"][b * MINUTE_MS] for b in budgets},
        "first_flow_point": {
            "pred": first["point_pred"],
            "time": first["point_time_minutes"],
            "undecided": first["point_undecided"],
        },
        "sprt": {
            t: {
                "pred": sprt[t]["y_pred"],
                "time": sprt[t]["time_minutes"],
                "undecided": sprt[t]["undecided"],
            }
            for t in thresholds
        },
        "y_true": episodes["device"].to_numpy(dtype=object),
    }


def _score_device_set(
    methods: dict[str, Any],
    devices: list[str],
    budgets: list[int],
    thresholds: list[float],
) -> dict[str, Any]:
    """Score every method for one device set (an ``isin`` mask over the episodes)."""
    mask = np.isin(methods["y_true"], devices)
    y_true = methods["y_true"][mask]
    record: dict[str, Any] = {
        "n_episodes": int(mask.sum()),
        "n_devices": int(len(set(y_true.tolist()))),
        "fixed": {},
        "bayes": {},
        "first_flow": {},
        "first_flow_point": {},
        "sprt": {},
        "per_device": {"fixed": {}, "sprt": {}, "first_flow_point": {}},
    }
    for budget in budgets:
        fixed = methods["fixed"][budget][mask]
        bayes = methods["bayes"][budget][mask]
        ff = methods["first_flow"][budget][mask]
        record["fixed"][budget] = score_labels(y_true, fixed, devices)
        record["bayes"][budget] = score_labels(y_true, bayes, devices)
        record["first_flow"][budget] = score_labels(y_true, ff, devices)
        record["per_device"]["fixed"][budget] = per_device_recall(y_true, fixed)

    point = methods["first_flow_point"]
    point_time = point["time"][mask]
    record["first_flow_point"] = {
        **score_labels(y_true, point["pred"][mask], devices),
        "mean_time_minutes": _mean_or_nan(point_time),
        "median_time_minutes": _median_or_nan(point_time),
        "undecided_share": _mean_or_nan(point["undecided"][mask].astype(float)),
    }
    record["per_device"]["first_flow_point"] = per_device_recall(y_true, point["pred"][mask])

    for threshold in thresholds:
        cell = methods["sprt"][threshold]
        pred = cell["pred"][mask]
        times = cell["time"][mask]
        record["sprt"][threshold] = {
            **score_labels(y_true, pred, devices),
            "mean_time_minutes": _mean_or_nan(times),
            "median_time_minutes": _median_or_nan(times),
            "undecided_share": _mean_or_nan(cell["undecided"][mask].astype(float)),
        }
        record["per_device"]["sprt"][threshold] = per_device_recall(y_true, pred)
    return record


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    """CLI entry point for the Task L-b long-horizon accumulator run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/accumulators_long.yaml")
    parser.add_argument("--rates", type=int, nargs="+", default=None, help="Override the rates")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Override the seeds")
    args = parser.parse_args()

    started = time.perf_counter()
    cfg_path = Path(args.config).resolve()
    root = lh._project_root(cfg_path)
    cfg = _load_yaml(cfg_path)

    lh_cfg_path = lh._resolve(root, cfg["long_horizon_config"])
    lh_cfg = _load_yaml(lh_cfg_path)
    exp = lh_cfg["experiment"]
    acc_cfg_path = lh._resolve(root, cfg["accumulators_config"])
    acc_cfg = _load_yaml(acc_cfg_path)

    data_cfg_path = lh._resolve(root, exp["data_config"])
    baseline_cfg_path = lh._resolve(root, exp["baseline_config"])
    data_config = load_config(data_cfg_path)
    baseline_cfg = _load_yaml(baseline_cfg_path)

    # --- settings ---------------------------------------------------------
    rates = [int(rate) for rate in (args.rates or cfg["rates"])]
    seeds = [int(seed) for seed in (args.seeds or cfg["seeds"])]
    model = str(cfg["model"])
    model_cfg = build_model_configs([model], baseline_cfg["models"], False)[model]
    step_minutes = int(cfg["step_minutes"])
    step_ms = step_minutes * MINUTE_MS
    episode_every = int(cfg["episode_every_minutes"])
    cap_minutes = int(cfg["cap_minutes"])
    cap_ms = cap_minutes * MINUTE_MS
    budgets = [int(b) for b in cfg["budgets_minutes"]]
    budgets_ms = [b * MINUTE_MS for b in budgets]
    thresholds = [float(t) for t in cfg["sprt"]["thresholds"]]
    eps = float(acc_cfg.get("smoothing_eps", cfg["smoothing_eps"]))
    wilcoxon_threshold = float(cfg["wilcoxon"]["sprt_threshold"])

    use_src_port = bool(exp.get("use_src_port", True))
    exclude_features: tuple[str, ...] = () if use_src_port else ("src_port",)
    categorical_features = [str(column) for column in baseline_cfg["categorical_features"]]
    max_train_rows = int(baseline_cfg["max_train_rows_per_class"])
    drop_d2d = bool(exp.get("drop_device_to_device", False))
    timeout_mode = str(exp.get("timeout_mode", "fixed"))
    min_train_flows = int(exp.get("min_train_flows", 20))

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

    horizon_days = {"plus0": plus0_strs}
    for horizon in test_horizons:
        horizon_days[horizon] = [day.isoformat() for day in horizon_periods[horizon]]

    # Episode universe per horizon (seed- and rate-independent): starts every
    # ``episode_every`` minutes on the horizon's own days, cap 240 min, kept when
    # the device has a 1:1 flow available in [s, s + cap).
    horizon_episodes: dict[str, pd.DataFrame] = {}
    for horizon in horizon_order:
        reference = frames[horizon]
        reference = reference[reference["device"].isin(label_set)].reset_index(drop=True)
        avail1 = availability_frame(reference, idle_ms_by_rate[lh.REFERENCE_RATE])
        device_times = ra._device_times(avail1, "avail_ms")
        starts, grid_end_ms = horizon_episode_grid(horizon_days[horizon], step_ms, episode_every)
        horizon_episodes[horizon] = build_episodes(starts, device_times, cap_ms, grid_end_ms)

    records: dict[tuple, dict[str, Any]] = {}
    rate_data: dict[int, dict[str, Any]] = {}
    jobs = [(rate, seed) for rate in rates for seed in seeds]
    for rate, seed in tqdm(jobs, desc="acc-long", unit="fit"):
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
            model_cfg,
            categorical_features,
            max_train_rows,
            seed,
            exclude_features=exclude_features,
        )
        for horizon in horizon_order:
            test_label = prepared["test_frames"][horizon]
            if len(test_label) == 0:
                proba = np.zeros((0, len(label_set)))
            else:
                X_test, _ = split_xy(test_label, label_set, exclude=exclude_features)
                proba = aligned_proba(pipeline, X_test, label_set)
            raw = smooth(proba, eps)
            avail = availability_frame(test_label, idle_ms_by_rate[rate])
            flow_index = episode_flow_index(
                avail["device"].to_numpy(dtype=object),
                avail["avail_ms"].to_numpy(dtype="int64"),
            )
            methods = _horizon_results(
                horizon_episodes[horizon],
                flow_index,
                raw,
                np.log(raw),
                label_set,
                budgets,
                budgets_ms,
                thresholds,
                cap_ms,
                cap_minutes,
            )
            for device_set, devices in (
                ("per_horizon", device_sets[horizon]),
                ("core", core_set),
            ):
                records[(rate, seed, horizon, device_set)] = _score_device_set(
                    methods, devices, budgets, thresholds
                )
        tqdm.write(f"rate=1:{rate} seed={seed} fitted")

    elapsed = time.perf_counter() - started

    # --- CSVs -------------------------------------------------------------
    output = cfg["output"]
    summary_rows = _summary_rows(records, rates, seeds, horizon_order, budgets)
    sprt_rows = _sprt_rows(records, rates, seeds, horizon_order, thresholds)
    first_flow_rows = _first_flow_rows(records, rates, seeds, horizon_order, budgets)
    wilcoxon_table = _wilcoxon_table(
        records, rates, seeds, horizon_order, budgets, wilcoxon_threshold
    )

    summary_csv = lh._resolve(root, output["summary_csv"])
    _write_csv(summary_rows, summary_csv)
    _write_csv(sprt_rows, lh._resolve(root, output["sprt_csv"]))
    _write_csv(first_flow_rows, lh._resolve(root, output["first_flow_csv"]))
    _write_csv(wilcoxon_table, lh._resolve(root, output["wilcoxon_csv"]))

    # --- figure + report --------------------------------------------------
    make_figure(
        records,
        rates,
        seeds,
        horizon_order,
        budgets,
        thresholds,
        lh._resolve(root, output["figure"]),
    )
    _write_report(
        records,
        rates,
        seeds,
        horizon_order,
        budgets,
        thresholds,
        wilcoxon_table,
        {
            "model": model,
            "eps": eps,
            "idle_timeout_s": data_config.flows["idle_timeout_s"],
            "timeout_mode": timeout_mode,
            "cap_minutes": cap_minutes,
            "episode_every": episode_every,
            "train_days": train_strs,
            "plus0_days": plus0_strs,
            "horizons": {horizon: horizon_days[horizon] for horizon in horizon_order},
            "label_set_size": len(label_set),
            "core_set": core_set,
            "n_episodes": {
                horizon: int(len(episodes)) for horizon, episodes in horizon_episodes.items()
            },
        },
        lh._resolve(root, output["report_md"]),
    )

    meta_path = write_run_metadata(
        summary_csv,
        config_paths=[cfg_path, lh_cfg_path, acc_cfg_path, data_cfg_path, baseline_cfg_path],
        seeds=seeds,
        extra={
            "model": model,
            "model_n_jobs": model_cfg.get("n_jobs"),
            "rates": rates,
            "budgets_minutes": budgets,
            "thresholds": thresholds,
            "cap_minutes": cap_minutes,
            "episode_every_minutes": episode_every,
            "timeout_mode": timeout_mode,
            "window_rule": "export",
            "label_set": label_set,
            "device_sets": {**device_sets, "core": core_set},
        },
    )
    print(f"Wrote {meta_path}")
    print(f"elapsed: {elapsed:.1f} s")
    return 0


# --------------------------------------------------------------------------- #
# Row builders (seed-mean)
# --------------------------------------------------------------------------- #
def _summary_rows(
    records: dict[tuple, dict[str, Any]],
    rates: list[int],
    seeds: list[int],
    horizon_order: list[str],
    budgets: list[int],
) -> list[dict[str, Any]]:
    """One seed-mean row per (rate, horizon, device_set, method, t) for fixed/bayes."""
    rows: list[dict[str, Any]] = []
    for rate in rates:
        for horizon in horizon_order:
            for device_set in DEVICE_SETS:
                first = records[(rate, seeds[0], horizon, device_set)]
                for method in ("fixed", "bayes"):
                    for budget in budgets:
                        score = {
                            field: _metric(
                                records, rate, seeds, horizon, device_set, method, budget, field
                            )
                            for field in ("macro_f1", "accuracy", "coverage")
                        }
                        rows.append(
                            {
                                "rate": rate,
                                "horizon": horizon,
                                "device_set": device_set,
                                "method": method,
                                "t": budget,
                                **score,
                                "n_episodes": first["n_episodes"],
                                "n_devices": first["n_devices"],
                                "n_seeds": len(seeds),
                            }
                        )
    return rows


def _sprt_rows(
    records: dict[tuple, dict[str, Any]],
    rates: list[int],
    seeds: list[int],
    horizon_order: list[str],
    thresholds: list[float],
) -> list[dict[str, Any]]:
    """One seed-mean row per (rate, horizon, device_set, threshold)."""
    rows: list[dict[str, Any]] = []
    for rate in rates:
        for horizon in horizon_order:
            for device_set in DEVICE_SETS:
                first = records[(rate, seeds[0], horizon, device_set)]
                for threshold in thresholds:
                    cells = {
                        field: _metric(
                            records, rate, seeds, horizon, device_set, "sprt", threshold, field
                        )
                        for field in (
                            "macro_f1",
                            "accuracy",
                            "mean_time_minutes",
                            "median_time_minutes",
                            "undecided_share",
                        )
                    }
                    rows.append(
                        {
                            "rate": rate,
                            "horizon": horizon,
                            "device_set": device_set,
                            "threshold": threshold,
                            **cells,
                            "n_episodes": first["n_episodes"],
                            "n_devices": first["n_devices"],
                            "n_seeds": len(seeds),
                        }
                    )
    return rows


def _first_flow_rows(
    records: dict[tuple, dict[str, Any]],
    rates: list[int],
    seeds: list[int],
    horizon_order: list[str],
    budgets: list[int],
) -> list[dict[str, Any]]:
    """First-flow point and per-budget seed-mean rows."""
    rows: list[dict[str, Any]] = []
    for rate in rates:
        for horizon in horizon_order:
            for device_set in DEVICE_SETS:
                first = records[(rate, seeds[0], horizon, device_set)]
                point = {
                    field: _metric(
                        records, rate, seeds, horizon, device_set, "first_flow_point", None, field
                    )
                    for field in (
                        "macro_f1",
                        "accuracy",
                        "mean_time_minutes",
                        "median_time_minutes",
                        "undecided_share",
                    )
                }
                rows.append(
                    {
                        "rate": rate,
                        "horizon": horizon,
                        "device_set": device_set,
                        "scope": "point",
                        "t": float("nan"),
                        **point,
                        "n_episodes": first["n_episodes"],
                        "n_devices": first["n_devices"],
                        "n_seeds": len(seeds),
                    }
                )
                for budget in budgets:
                    cells = {
                        field: _metric(
                            records, rate, seeds, horizon, device_set, "first_flow", budget, field
                        )
                        for field in ("macro_f1", "accuracy")
                    }
                    rows.append(
                        {
                            "rate": rate,
                            "horizon": horizon,
                            "device_set": device_set,
                            "scope": "budget",
                            "t": float(budget),
                            **cells,
                            "mean_time_minutes": float("nan"),
                            "median_time_minutes": float("nan"),
                            "undecided_share": float("nan"),
                            "n_episodes": first["n_episodes"],
                            "n_devices": first["n_devices"],
                            "n_seeds": len(seeds),
                        }
                    )
    return rows


def _wilcoxon_table(
    records: dict[tuple, dict[str, Any]],
    rates: list[int],
    seeds: list[int],
    horizon_order: list[str],
    budgets: list[int],
    sprt_threshold: float,
) -> list[dict[str, Any]]:
    """SPRT@threshold vs fixed at its own mean time and vs the first-flow point.

    The fixed comparison is fixed at **SPRT@threshold's own mean time**: each
    device's fixed recall curve is interpolated (linear in ``log(t)``) at that
    mean time, so SPRT is never compared with ``fixed@30`` alone.
    """
    rows: list[dict[str, Any]] = []
    for rate in rates:
        for horizon in horizon_order:
            device_set = "per_horizon"
            sprt = _seed_mean_recall(
                records, rate, seeds, horizon, device_set, "sprt", sprt_threshold
            )
            mean_time = _metric(
                records,
                rate,
                seeds,
                horizon,
                device_set,
                "sprt",
                sprt_threshold,
                "mean_time_minutes",
            )
            fixed_curves = {
                budget: _seed_mean_recall(
                    records, rate, seeds, horizon, device_set, "fixed", budget
                )
                for budget in budgets
            }
            fixed_at_m: dict[str, tuple[float, int]] = {}
            for device, (_, count) in sprt.items():
                values = [
                    fixed_curves[budget].get(device, (float("nan"), 0))[0] for budget in budgets
                ]
                value, _ = interp_at_time(budgets, values, mean_time)
                fixed_at_m[device] = (value, count)
            point = _seed_mean_recall(
                records, rate, seeds, horizon, device_set, "first_flow_point", None
            )
            for method_b, reference, t in (
                ("fixed@SPRT5t", fixed_at_m, mean_time),
                ("first_flow_point", point, float("nan")),
            ):
                row = wilcoxon_rows(sprt, reference, rate, t, f"sprt@{sprt_threshold:g}", method_b)
                rows.append(
                    {
                        "rate": rate,
                        "horizon": horizon,
                        "device_set": device_set,
                        "method_a": row["method_a"],
                        "method_b": row["method_b"],
                        "t": row["t"],
                        "n_devices": row["n_devices"],
                        "k_improved": row["k_improved"],
                        "n_tied": row["n_tied"],
                        "statistic": row["statistic"],
                        "p_value": row["p_value"],
                        "median_difference": row["median_difference"],
                        "ci_lo": row["ci_lo"],
                        "ci_hi": row["ci_hi"],
                    }
                )
    return rows


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    """Write a list of dicts to CSV, creating the parent directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"Wrote {path}")


def _fmt(value: float, digits: int = 4) -> str:
    """Format a float, or ``n/a`` for NaN/None."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "n/a"
    return f"{value:.{digits}f}"


# --------------------------------------------------------------------------- #
# Figure
# --------------------------------------------------------------------------- #
def make_figure(
    records: dict[tuple, dict[str, Any]],
    rates: list[int],
    seeds: list[int],
    horizon_order: list[str],
    budgets: list[int],
    thresholds: list[float],
    path: Path,
) -> None:
    """Macro-F1 vs horizon, one panel per rate, for fixed/first-flow/SPRT.

    The fixed-window curve is evaluated at SPRT@threshold's own mean time for
    each horizon (log-``t`` interpolation on the budget grid), not at a fixed
    budget, so the two curves are at matched mean time.
    """
    panels = [rate for rate in PLOT_RATES if rate in rates]
    if not panels:
        print("no plot rate (10/100) in --rates; skipping figure")
        return
    sprt_threshold = float(thresholds[len(thresholds) // 2]) if thresholds else 5.0
    x = np.arange(len(horizon_order))
    fig, axes = plt.subplots(1, len(panels), figsize=(5.5 * len(panels), 4.5), squeeze=False)
    for ax, rate in zip(axes[0], panels, strict=True):
        fixed_at_t = []
        for horizon in horizon_order:
            mean_t = _metric(
                records,
                rate,
                seeds,
                horizon,
                "per_horizon",
                "sprt",
                sprt_threshold,
                "mean_time_minutes",
            )
            fixed_curve = np.array(
                [
                    _metric(
                        records, rate, seeds, horizon, "per_horizon", "fixed", budget, "macro_f1"
                    )
                    for budget in budgets
                ]
            )
            value, _ = interp_at_time(budgets, fixed_curve, mean_t)
            fixed_at_t.append(value)
        ff = [
            _metric(records, rate, seeds, h, "per_horizon", "first_flow_point", None, "macro_f1")
            for h in horizon_order
        ]
        sprt = [
            _metric(records, rate, seeds, h, "per_horizon", "sprt", sprt_threshold, "macro_f1")
            for h in horizon_order
        ]
        ax.plot(
            x,
            fixed_at_t,
            label=f"fixed at SPRT@{sprt_threshold:g} mean time",
            marker="o",
            color="black",
            linewidth=1.4,
        )
        ax.plot(x, ff, label="first_flow point", marker="v", color="tab:orange", linewidth=1.4)
        ax.plot(
            x, sprt, label=f"SPRT@{sprt_threshold:g}", marker="D", color="tab:blue", linewidth=1.4
        )
        for xi, yi, horizon in zip(x, sprt, horizon_order, strict=True):
            time_minutes = _metric(
                records,
                rate,
                seeds,
                horizon,
                "per_horizon",
                "sprt",
                sprt_threshold,
                "mean_time_minutes",
            )
            ax.annotate(
                f"{time_minutes:.0f}m",
                (xi, yi),
                textcoords="offset points",
                xytext=(0, 7),
                ha="center",
                fontsize=7,
                color="tab:blue",
            )
        ax.set_xticks(x)
        ax.set_xticklabels([horizon_label(horizon) for horizon in horizon_order])
        ax.set_xlabel("Test horizon")
        ax.set_ylabel("Macro-F1 (missed = wrong)")
        ax.set_title(f"Sampling rate 1:{rate} (per-horizon device set)")
        ax.set_ylim(0.0, 1.05)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {path}")


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def _horizon_method_table(
    records: dict[tuple, dict[str, Any]],
    rate: int,
    seeds: list[int],
    horizon_order: list[str],
    device_set: str,
    sprt_threshold: float,
    budgets: list[int],
) -> list[str]:
    """The horizon x method table: fixed at SPRT@5's mean time, first flow, SPRT.

    ``fixed@SPRT5t`` is the fixed-window macro-F1 interpolated (log-``t``) at the
    SPRT@threshold mean time for that horizon, so the comparison is at matched
    mean time rather than at a fixed budget.
    """
    header = (
        f"| horizon | fixed@SPRT{sprt_threshold:g}t F1 | first_flow F1 | first_flow mean t | "
        f"SPRT@{sprt_threshold:g} F1 | SPRT@{sprt_threshold:g} mean t | "
        f"SPRT@{sprt_threshold:g} undecided |"
    )
    lines = [header, "|---|---:|---:|---:|---:|---:|---:|"]
    for horizon in horizon_order:
        st = _metric(
            records, rate, seeds, horizon, device_set, "sprt", sprt_threshold, "mean_time_minutes"
        )
        fixed_curve = np.array(
            [
                _metric(records, rate, seeds, horizon, device_set, "fixed", budget, "macro_f1")
                for budget in budgets
            ]
        )
        fixed_at_t, _ = interp_at_time(budgets, fixed_curve, st)
        ff1 = _metric(
            records, rate, seeds, horizon, device_set, "first_flow_point", None, "macro_f1"
        )
        fft = _metric(
            records,
            rate,
            seeds,
            horizon,
            device_set,
            "first_flow_point",
            None,
            "mean_time_minutes",
        )
        s1 = _metric(records, rate, seeds, horizon, device_set, "sprt", sprt_threshold, "macro_f1")
        su = _metric(
            records, rate, seeds, horizon, device_set, "sprt", sprt_threshold, "undecided_share"
        )
        lines.append(
            f"| {horizon_label(horizon)} | {_fmt(fixed_at_t)} | "
            f"{_fmt(ff1)} | {_fmt(fft, 2)} | {_fmt(s1)} | {_fmt(st, 2)} | {_fmt(su, 3)} |"
        )
    return lines


def _full_sprt_table(
    records: dict[tuple, dict[str, Any]],
    rate: int,
    seeds: list[int],
    horizon_order: list[str],
    device_set: str,
    thresholds: list[float],
) -> list[str]:
    """The full SPRT table: one row per (horizon, threshold)."""
    lines = [
        "| horizon | threshold | macro_f1 | accuracy | mean time | median time | undecided |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for horizon in horizon_order:
        for threshold in thresholds:
            f1 = _metric(records, rate, seeds, horizon, device_set, "sprt", threshold, "macro_f1")
            acc = _metric(records, rate, seeds, horizon, device_set, "sprt", threshold, "accuracy")
            mean_t = _metric(
                records, rate, seeds, horizon, device_set, "sprt", threshold, "mean_time_minutes"
            )
            med_t = _metric(
                records,
                rate,
                seeds,
                horizon,
                device_set,
                "sprt",
                threshold,
                "median_time_minutes",
            )
            und = _metric(
                records, rate, seeds, horizon, device_set, "sprt", threshold, "undecided_share"
            )
            lines.append(
                f"| {horizon_label(horizon)} | {threshold:g} | {_fmt(f1)} | {_fmt(acc)} | "
                f"{_fmt(mean_t, 2)} | {_fmt(med_t, 2)} | {_fmt(und, 3)} |"
            )
    return lines


def _write_report(
    records: dict[tuple, dict[str, Any]],
    rates: list[int],
    seeds: list[int],
    horizon_order: list[str],
    budgets: list[int],
    thresholds: list[float],
    wilcoxon_table: list[dict[str, Any]],
    meta: dict[str, Any],
    path: Path,
) -> None:
    """Write results/accumulators_long/report.md (numbers only)."""
    sprt_threshold = 5.0
    lines: list[str] = [
        "# Task L-b: fixed window vs first flow vs SPRT on the long horizon",
        "",
        "## Setup",
        "",
        f"- Model {meta['model']}; rates "
        + ", ".join(f"1:{rate}" for rate in rates)
        + f"; seeds {seeds}.",
        f"- Train {meta['train_days'][0]} .. {meta['train_days'][-1]}; "
        f"+0 = {meta['plus0_days'][0]} .. {meta['plus0_days'][-1]} through the chronological "
        "split with the boundary drop; far horizons on their raw days:",
    ]
    for horizon in horizon_order:
        if horizon == "plus0":
            continue
        days = meta["horizons"][horizon]
        lines.append(f"  - {horizon_label(horizon)} (`{horizon}`): {days[0]} .. {days[-1]}.")
    lines += [
        f"- Timing = export rule: a flow is usable at `avail_ms = flow_end_ms + "
        f"{meta['idle_timeout_s']} s` (fixed timeouts, {meta['timeout_mode']}); the rate-N "
        "flows use that rate's idle timeout.",
        f"- Episodes: starts every {meta['episode_every']} min on each horizon's own test-day "
        f"grid, cap {meta['cap_minutes']} min, kept when the device has >= 1 1:1 flow available "
        "in `[s, s + cap)`.  A method at budget t may only use the device's rate-N flows with "
        "`avail_ms` in `[s, s + t)`.",
        f"- Smoothing eps = {meta['eps']}; methods use RAW smoothed probabilities.",
        f"- Budgets t = {budgets} min; SPRT thresholds = {thresholds} with the "
        f"{meta['cap_minutes']}-min cap.",
        f"- Label set: {meta['label_set_size']} devices.  Episode counts per horizon: "
        + ", ".join(f"{horizon_label(h)}={meta['n_episodes'][h]}" for h in horizon_order)
        + ".",
        "- Each horizon is scored on its own per-horizon device set and on the `core` set "
        f"({len(meta['core_set'])} devices).  Classes are the devices present in that episode "
        "set; a prediction of an unscored label-set device is a mistake.",
        "",
    ]

    for rate in rates:
        lines += [f"## Rate 1:{rate}", ""]
        for device_set in DEVICE_SETS:
            if device_set == "per_horizon":
                lines += ["### per-horizon device set", ""]
            else:
                lines += [f"### core device set ({len(meta['core_set'])} devices)", ""]
            lines += _horizon_method_table(
                records,
                rate,
                seeds,
                horizon_order,
                device_set,
                sprt_threshold,
                budgets,
            )
            lines += ["", f"#### SPRT (rate 1:{rate}, {device_set})", ""]
            lines += _full_sprt_table(records, rate, seeds, horizon_order, device_set, thresholds)
            lines += [""]

    lines += [
        "## Wilcoxon signed-rank (per-device recall, seed-mean, per_horizon set)",
        "",
        "Every row compares SPRT@5 with a baseline at **SPRT@5's own mean time** (`fixed` "
        "recall interpolated on log t) or with the first-flow point; `k/n` is the number of "
        "devices improved out of the paired devices, `n_tied` the exact ties.",
        "",
        "| rate | horizon | method_a | method_b | n_devices | k/n | n_tied | statistic | "
        "p_value | median_diff |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in wilcoxon_table:
        lines.append(
            f"| 1:{row['rate']} | {horizon_label(row['horizon'])} | {row['method_a']} | "
            f"{row['method_b']} | {row['n_devices']} | "
            f"{row.get('k_improved', 0)}/{row['n_devices']} | "
            f"{row.get('n_tied', 0)} | {_fmt(row['statistic'], 3)} | "
            f"{_fmt(row['p_value'], 4)} | {_fmt(row['median_difference'], 4)} |"
        )
    lines += [
        "",
        "Note: `fixed@SPRT5t` is the fixed window at the SPRT@5 mean time for that horizon "
        "(per-device recall interpolated on log t); the `first_flow_point` row uses the "
        "first-flow point decision (t = point).",
        "",
    ]

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {path}")


if __name__ == "__main__":
    raise SystemExit(main())
