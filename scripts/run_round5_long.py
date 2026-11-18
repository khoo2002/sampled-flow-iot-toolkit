#!/usr/bin/env python3
"""Round 5 (R5-1b): adaptive non-SPRT baselines on the Task L-b long horizon.

Re-creates ``scripts/run_accumulators_long.py main()`` exactly (same rates
1/10/100, seeds 0/1/2, Random Forest config incl. ``n_jobs``, label set, the
``per_horizon`` + ``core`` device sets, horizon episode grids, budgets, eps and
SPRT thresholds) by importing its functions as a sibling module (the same trick
``scripts/run_round5_episodes.py`` uses for Task L).  On top of the Task L-b
methods it adds the Round 5 adaptive rules ``first_k`` and ``first_tau`` (the
R5-1a helpers imported from ``run_round5_episodes.py``) and the anytime
predictions at the wider budget grid ``anytime_budgets_minutes``.

For every ``(rate, seed, horizon)`` it

a. runs the Task L-b methods via ``run_accumulators_long._horizon_results`` with
   the ORIGINAL budgets (so the acceptance check can reproduce the Task L-b
   CSVs), and
b. computes the anytime predictions for fixed/bayes (``fixed_bayes_ewma`` with
   half-life 60.0 and the anytime budgets), first_flow (point + the R5-1a
   ``_adaptive_anytime`` rule), SPRT (every threshold via the R5-1a
   ``_sprt_forced`` / ``sprt_anytime`` path) and first_k / first_tau (the R5-1a
   ``_episode_loop``).

``--check-only`` reproduces ``results/final/accumulators_long/{summary,sprt,
first_flow,wilcoxon}.csv`` to abs tol 1e-9 with the long-horizon row builders and
exits 1 (writing nothing) when a value differs.  Those files are seed-mean, so a
partial ``--seeds`` grid cannot reproduce them and the comparison is skipped
then; a partial ``--rates`` grid compares only the rows that exist.

Outputs (only when not ``--check-only``): ``results/final/round5/adaptive_long.csv``
(new-method seed means), ``matched_time_long.csv`` / ``wilcoxon_long.csv`` (the
R5-1a matched-time logic, per ``(horizon, device_set)``), the per-episode dumps
``data/interim/final/round5/episodes_long_r<rate>.parquet`` and a run-metadata
JSON beside ``adaptive_long.csv``.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from iotdrift.config import load_config
from iotdrift.data.labels import is_device_to_device
from iotdrift.data.load import load_flows
from iotdrift.eval.accumulate import availability_frame
from iotdrift.eval.accumulators import (
    MINUTE_MS,
    MISSING_LABEL,
    build_episodes,
    episode_flow_index,
    first_flow,
    fixed_bayes_ewma,
    per_device_recall,
    score_labels,
)
from iotdrift.eval.round5 import assemble_dump
from iotdrift.eval.windows import idle_timeout_ms_for
from iotdrift.features.build import split_xy
from iotdrift.models.calibration import smooth
from iotdrift.models.train import aligned_proba, build_model_configs, fit_model
from iotdrift.provenance import write_run_metadata

TOL = 1e-9
DEVICE_SETS = ("per_horizon", "core")


def _load_siblings() -> tuple[ModuleType, ModuleType, ModuleType]:
    """Import the Task L-a, Task L-b and R5-1a scripts (``scripts`` is no package)."""
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import run_accumulators
    import run_accumulators_long
    import run_round5_episodes

    return run_accumulators, run_accumulators_long, run_round5_episodes


ra, rl, r5 = _load_siblings()
lh = rl.lh


# --------------------------------------------------------------------------- #
# Scoring helpers for the new adaptive points
# --------------------------------------------------------------------------- #
def _score_new_point(
    pred: np.ndarray,
    times: np.ndarray,
    y_true: np.ndarray,
    devices: list[str],
) -> dict[str, Any]:
    """Score one new adaptive point on a device set (like ``_score_device_set``).

    Episodes are restricted to ``devices``; an episode is undecided when the rule
    declared ``"none"``.  Returns macro-F1, accuracy, coverage, mean / median
    decision time, undecided share, the per-device recall and the episode count.
    """
    y_true = np.asarray(y_true, dtype=object)
    pred = np.asarray(pred, dtype=object)
    times = np.asarray(times, dtype=float)
    mask = np.isin(y_true, list(devices))
    yt = y_true[mask]
    p = pred[mask]
    tt = times[mask]
    undecided = (p == MISSING_LABEL).astype(float)
    score = score_labels(yt, p, devices)
    return {
        "macro_f1": score["macro_f1"],
        "accuracy": score["accuracy"],
        "coverage": score["coverage"],
        "mean_time": rl._mean_or_nan(tt),
        "median_time": rl._median_or_nan(tt),
        "undecided_share": float(np.mean(undecided)) if undecided.size else float("nan"),
        "recall": per_device_recall(yt, p),
        "n_episodes": int(mask.sum()),
    }


def _adaptive_rows(
    new_records: dict[tuple[int, str, str, str, str], list[dict[str, Any]]],
    horizon_order: list[str],
) -> list[dict[str, Any]]:
    """One seed-mean row per new-method point (rate, horizon, device_set, method, param)."""
    order = {horizon: index for index, horizon in enumerate(horizon_order)}
    rows: list[dict[str, Any]] = []
    for key in sorted(
        new_records,
        key=lambda k: (k[0], order.get(k[1], len(order)), k[2], k[3], r5._param_sort(k[4])),
    ):
        rate, horizon, device_set, method, param = key
        records = new_records[key]
        rows.append(
            {
                "rate": rate,
                "horizon": horizon,
                "device_set": device_set,
                "method": method,
                "param": param,
                "macro_f1": float(np.mean([r["macro_f1"] for r in records])),
                "accuracy": float(np.mean([r["accuracy"] for r in records])),
                "mean_time_minutes": float(np.mean([r["mean_time"] for r in records])),
                "median_time_minutes": float(np.mean([r["median_time"] for r in records])),
                "undecided_share": float(np.mean([r["undecided_share"] for r in records])),
                "n_episodes": int(records[0]["n_episodes"]),
            }
        )
    return rows


# --------------------------------------------------------------------------- #
# Per-episode dump points
# --------------------------------------------------------------------------- #
def _dump_points(
    episodes: pd.DataFrame,
    flow_index: dict[str, tuple[np.ndarray, np.ndarray]],
    raw: np.ndarray,
    logp_raw: np.ndarray,
    label_set: list[str],
    methods: dict[str, Any],
    first_k_points: dict[int, dict[str, Any]],
    first_tau_points: dict[int, dict[str, Any]],
    budgets: list[int],
    budgets_ms: list[int],
    cap_ms: int,
    thresholds: list[float],
) -> list[dict[str, Any]]:
    """The dump points of one horizon: fixed/bayes, first_flow, SPRT, first_k, first_tau."""
    n = len(episodes)
    fbe = fixed_bayes_ewma(episodes, flow_index, raw, logp_raw, label_set, budgets_ms, 60.0)
    points: list[dict[str, Any]] = []
    for method in ("fixed", "bayes"):
        anytime = {b: fbe[b * MINUTE_MS][method] for b in budgets}
        for b in budgets:
            points.append(
                {
                    "method": method,
                    "param": str(b),
                    "pred": fbe[b * MINUTE_MS][method],
                    "time_min": np.full(n, float(b)),
                    "anytime": anytime,
                }
            )
    ff = first_flow(episodes, flow_index, raw, label_set, budgets_ms, cap_ms)
    ff_budget = {b // MINUTE_MS: value for b, value in ff["budget_pred"].items()}
    points.append(
        {
            "method": "first_flow",
            "param": "point",
            "pred": ff["point_pred"],
            "time_min": ff["point_time_minutes"],
            "anytime": r5._adaptive_anytime(
                ff["point_pred"], ff["point_time_minutes"], ff_budget, budgets
            ),
        }
    )
    forced = r5._sprt_forced(
        flow_index,
        r5._prefix_by_device(flow_index, logp_raw, len(label_set)),
        label_set,
        episodes,
        budgets_ms,
    )
    for threshold in thresholds:
        cell = methods["sprt"][threshold]
        points.append(
            {
                "method": "sprt",
                "param": f"{threshold:g}",
                "pred": cell["pred"],
                "time_min": cell["time"],
                "anytime": r5._adaptive_anytime(cell["pred"], cell["time"], forced, budgets),
            }
        )
    points.extend(first_k_points.values())
    points.extend(first_tau_points.values())
    return points


def _tag_dump_frame(
    frame: pd.DataFrame,
    horizon: str,
    per_horizon_devices: list[str],
    core_devices: list[str],
) -> pd.DataFrame:
    """Add the ``horizon`` / ``in_per_horizon`` / ``in_core`` columns to a dump frame."""
    frame = frame.copy()
    frame["horizon"] = str(horizon)
    frame["in_per_horizon"] = frame["device"].isin(list(per_horizon_devices))
    frame["in_core"] = frame["device"].isin(list(core_devices))
    return frame


# --------------------------------------------------------------------------- #
# Matched-time tables (R5-1a logic, per horizon / device set)
# --------------------------------------------------------------------------- #
def _sub_new_points(
    new_records: dict[tuple[int, str, str, str, str], list[dict[str, Any]]],
    rate: int,
    horizon: str,
    device_set: str,
) -> dict[tuple[int, str, str], list[dict[str, Any]]]:
    """Restrict the new-method records to one (rate, horizon, device_set), R5-1a keyed."""
    sub: dict[tuple[int, str, str], list[dict[str, Any]]] = {}
    for (r, h, ds, method, param), records in new_records.items():
        if (r, h, ds) == (rate, horizon, device_set):
            sub[(r, method, param)] = records
    return sub


def _sprt_curve_results(
    rate: int,
    seeds: list[int],
    records: dict[tuple, dict[str, Any]],
    sprt_pdt: dict[tuple, dict[float, dict[str, tuple[float, float]]]],
    horizon: str,
    device_set: str,
    thresholds: list[float],
) -> dict[int, dict[int, dict[str, Any]]]:
    """Build the R5-1a ``results`` shape for one (rate, horizon, device_set).

    ``{rate: {seed: {"sprt": {threshold: <metric cell + per_device + per_device_time>}}}}``
    so the imported ``_sprt_curve`` / ``_seed_mean_sprt`` helpers run unchanged.
    """
    out: dict[int, dict[int, dict[str, Any]]] = {rate: {}}
    for seed in seeds:
        record = records[(rate, seed, horizon, device_set)]
        cell: dict[float, dict[str, Any]] = {}
        for threshold in thresholds:
            entry = dict(record["sprt"][threshold])
            entry["per_device"] = record["per_device"]["sprt"][threshold]
            entry["per_device_time"] = sprt_pdt[(rate, seed, horizon, device_set)][threshold]
            cell[threshold] = entry
        out[rate][seed] = {"sprt": cell}
    return out


def _matched_time_long(
    new_records: dict[tuple[int, str, str, str, str], list[dict[str, Any]]],
    records: dict[tuple, dict[str, Any]],
    sprt_pdt: dict[tuple, dict[float, dict[str, tuple[float, float]]]],
    rates: list[int],
    seeds: list[int],
    horizon_order: list[str],
    thresholds: list[float],
) -> list[dict[str, Any]]:
    """SPRT read at each new point's seed-mean time, per (rate, horizon, device_set)."""
    rows: list[dict[str, Any]] = []
    for rate in rates:
        for horizon in horizon_order:
            for device_set in DEVICE_SETS:
                sub_new = _sub_new_points(new_records, rate, horizon, device_set)
                if not sub_new:
                    continue
                results = _sprt_curve_results(
                    rate, seeds, records, sprt_pdt, horizon, device_set, thresholds
                )
                for row in r5._matched_time_rows(sub_new, results, [rate], seeds, thresholds):
                    rows.append(
                        {
                            "rate": row["rate"],
                            "horizon": horizon,
                            "device_set": device_set,
                            **{key: value for key, value in row.items() if key != "rate"},
                        }
                    )
    return rows


def _matched_wilcoxon_long(
    new_records: dict[tuple[int, str, str, str, str], list[dict[str, Any]]],
    records: dict[tuple, dict[str, Any]],
    sprt_pdt: dict[tuple, dict[float, dict[str, tuple[float, float]]]],
    rates: list[int],
    seeds: list[int],
    horizon_order: list[str],
    thresholds: list[float],
) -> list[dict[str, Any]]:
    """Per-device Wilcoxon of each new point vs SPRT at matched time, per horizon/set."""
    rows: list[dict[str, Any]] = []
    for rate in rates:
        for horizon in horizon_order:
            for device_set in DEVICE_SETS:
                sub_new = _sub_new_points(new_records, rate, horizon, device_set)
                if not sub_new:
                    continue
                results = _sprt_curve_results(
                    rate, seeds, records, sprt_pdt, horizon, device_set, thresholds
                )
                for row in r5._matched_wilcoxon_rows(sub_new, results, [rate], seeds, thresholds):
                    rows.append(
                        {
                            "rate": row["rate"],
                            "horizon": horizon,
                            "device_set": device_set,
                            **{key: value for key, value in row.items() if key != "rate"},
                        }
                    )
    return rows


# --------------------------------------------------------------------------- #
# Acceptance check (reproduces the Task L-b CSVs)
# --------------------------------------------------------------------------- #
def _acceptance(
    root: Path,
    long_cfg: dict[str, Any],
    records: dict[tuple, dict[str, Any]],
    rates: list[int],
    seeds: list[int],
    horizon_order: list[str],
    budgets: list[int],
    thresholds: list[float],
    wilcoxon_threshold: float,
    full_seeds: bool,
    tol: float,
) -> list[dict[str, Any]]:
    """Reproduce every Task L-b CSV to abs tol (skipped on a partial seed grid)."""
    output = long_cfg["output"]
    checks: list[dict[str, Any]] = []
    if not full_seeds:
        print("acceptance: partial seed grid; the seed-mean Task L-b files are skipped")
        return checks
    summary = pd.DataFrame(rl._summary_rows(records, rates, seeds, horizon_order, budgets))
    checks.append(
        r5._compare_file(
            "summary.csv",
            summary,
            lh._resolve(root, output["summary_csv"]),
            ["rate", "horizon", "device_set", "method", "t"],
            ["macro_f1", "accuracy", "coverage", "n_episodes"],
            tol,
        )
    )
    sprt = pd.DataFrame(rl._sprt_rows(records, rates, seeds, horizon_order, thresholds))
    checks.append(
        r5._compare_file(
            "sprt.csv",
            sprt,
            lh._resolve(root, output["sprt_csv"]),
            ["rate", "horizon", "device_set", "threshold"],
            [
                "macro_f1",
                "accuracy",
                "mean_time_minutes",
                "median_time_minutes",
                "undecided_share",
                "n_episodes",
            ],
            tol,
        )
    )
    first_flow_frame = pd.DataFrame(
        rl._first_flow_rows(records, rates, seeds, horizon_order, budgets)
    )
    checks.append(
        r5._compare_file(
            "first_flow.csv",
            first_flow_frame,
            lh._resolve(root, output["first_flow_csv"]),
            ["rate", "horizon", "device_set", "scope", "t"],
            [
                "macro_f1",
                "accuracy",
                "mean_time_minutes",
                "median_time_minutes",
                "undecided_share",
                "n_episodes",
            ],
            tol,
        )
    )
    wilcoxon = pd.DataFrame(
        rl._wilcoxon_table(records, rates, seeds, horizon_order, budgets, wilcoxon_threshold)
    )
    checks.append(
        r5._compare_file(
            "wilcoxon.csv",
            wilcoxon,
            lh._resolve(root, output["wilcoxon_csv"]),
            ["rate", "horizon", "device_set", "method_a", "method_b"],
            ["n_devices", "statistic", "p_value", "median_difference", "k_improved", "n_tied"],
            tol,
        )
    )
    return checks


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    """CLI entry point for the Round 5 R5-1b long-horizon episode run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/round5_long.yaml")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--rates", type=int, nargs="+", default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    args = parser.parse_args()

    started = time.perf_counter()
    cfg_path = Path(args.config).resolve()
    root = lh._project_root(cfg_path)
    cfg = rl._load_yaml(cfg_path)

    long_cfg_path = lh._resolve(root, cfg["accumulators_long_config"])
    long_cfg = rl._load_yaml(long_cfg_path)
    lh_cfg_path = lh._resolve(root, long_cfg["long_horizon_config"])
    lh_cfg = rl._load_yaml(lh_cfg_path)
    exp = lh_cfg["experiment"]
    acc_cfg_path = lh._resolve(root, long_cfg["accumulators_config"])
    acc_cfg = rl._load_yaml(acc_cfg_path)

    data_cfg_path = lh._resolve(root, exp["data_config"])
    baseline_cfg_path = lh._resolve(root, exp["baseline_config"])
    data_config = load_config(data_cfg_path)
    baseline_cfg = rl._load_yaml(baseline_cfg_path)

    # --- Task L-b settings (run_accumulators_long.main lines 291-318) --------
    cfg_seeds = [int(seed) for seed in long_cfg["seeds"]]
    rates = [int(rate) for rate in (args.rates or long_cfg["rates"])]
    seeds = [int(seed) for seed in (args.seeds or cfg_seeds)]
    full_seeds = seeds == cfg_seeds
    model = str(long_cfg["model"])
    model_cfg = build_model_configs([model], baseline_cfg["models"], False)[model]
    step_minutes = int(long_cfg["step_minutes"])
    step_ms = step_minutes * MINUTE_MS
    episode_every = int(long_cfg["episode_every_minutes"])
    cap_minutes = int(long_cfg["cap_minutes"])
    cap_ms = cap_minutes * MINUTE_MS
    budgets = [int(b) for b in long_cfg["budgets_minutes"]]
    budgets_ms = [b * MINUTE_MS for b in budgets]
    thresholds = [float(t) for t in long_cfg["sprt"]["thresholds"]]
    eps = float(acc_cfg.get("smoothing_eps", long_cfg["smoothing_eps"]))
    wilcoxon_threshold = float(long_cfg["wilcoxon"]["sprt_threshold"])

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
        if rate not in flow_cache:
            frame = load_flows(flows_dir, rate, day_strs)
            if drop_d2d:
                frame = frame.loc[~is_device_to_device(frame, devices_csv)].reset_index(drop=True)
            flow_cache[rate] = frame
        return flow_cache[rate]

    # --- Round 5 settings ---------------------------------------------------
    first_k_ks = [int(k) for k in cfg["first_k"]]
    first_tau_minutes = [int(t) for t in cfg["first_tau_minutes"]]
    anytime_budgets = [int(b) for b in cfg["anytime_budgets_minutes"]]
    anytime_budgets_ms = [b * MINUTE_MS for b in anytime_budgets]
    output_dir = lh._resolve(root, cfg["output_dir"])
    dump_dir = lh._resolve(root, cfg["dump_dir"])
    dump_prefix = str(cfg["dump_prefix"])
    matched_target = float(cfg["matched_time_target_minutes"])

    # --- label set, device sets, core set, chrono config, 1:1 frames ---------
    setup = lh._reference_frames(
        get_flows, design, train_strs, plus0_strs, horizon_periods, test_horizons, min_train_flows
    )
    label_set = setup["label_set"]
    device_sets = setup["device_sets"]
    core_set = setup["core_set"]
    chrono_cfg = setup["chrono_cfg"]
    frames = setup["frames"]

    horizon_days = {"plus0": plus0_strs}
    for horizon in test_horizons:
        horizon_days[horizon] = [day.isoformat() for day in horizon_periods[horizon]]

    # Episode universe per horizon (seed- and rate-independent).
    horizon_episodes: dict[str, pd.DataFrame] = {}
    for horizon in horizon_order:
        reference = frames[horizon]
        reference = reference[reference["device"].isin(label_set)].reset_index(drop=True)
        avail1 = availability_frame(reference, idle_ms_by_rate[lh.REFERENCE_RATE])
        device_times = ra._device_times(avail1, "avail_ms")
        starts, grid_end_ms = rl.horizon_episode_grid(horizon_days[horizon], step_ms, episode_every)
        horizon_episodes[horizon] = build_episodes(starts, device_times, cap_ms, grid_end_ms)

    records: dict[tuple, dict[str, Any]] = {}
    sprt_pdt: dict[tuple, dict[float, dict[str, tuple[float, float]]]] = {}
    new_records: dict[tuple[int, str, str, str, str], list[dict[str, Any]]] = {}
    dump_frames: dict[int, list[pd.DataFrame]] = {rate: [] for rate in rates}
    rate_data: dict[int, dict[str, Any]] = {}
    jobs = [(rate, seed) for rate in rates for seed in seeds]

    for rate, seed in tqdm(jobs, desc="r5-long", unit="fit"):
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
            logp_raw = np.log(raw)
            avail = availability_frame(test_label, idle_ms_by_rate[rate])
            flow_index = episode_flow_index(
                avail["device"].to_numpy(dtype=object),
                avail["avail_ms"].to_numpy(dtype="int64"),
            )
            episodes = horizon_episodes[horizon]
            y_true = episodes["device"].to_numpy(dtype=object)
            methods = rl._horizon_results(
                episodes,
                flow_index,
                raw,
                logp_raw,
                label_set,
                budgets,
                budgets_ms,
                thresholds,
                cap_ms,
                cap_minutes,
            )
            first_k_points = {
                k: r5._episode_loop(
                    flow_index, raw, label_set, episodes, anytime_budgets_ms, cap_ms, "first_k", k
                )
                for k in first_k_ks
            }
            first_tau_points = {
                tau: r5._episode_loop(
                    flow_index,
                    raw,
                    label_set,
                    episodes,
                    anytime_budgets_ms,
                    cap_ms,
                    "first_tau",
                    tau,
                )
                for tau in first_tau_minutes
            }
            for device_set, devices in (
                ("per_horizon", device_sets[horizon]),
                ("core", core_set),
            ):
                records[(rate, seed, horizon, device_set)] = rl._score_device_set(
                    methods, devices, budgets, thresholds
                )
                mask = np.isin(y_true, devices)
                yt = y_true[mask]
                sprt_pdt[(rate, seed, horizon, device_set)] = {
                    threshold: ra._per_device_stats(
                        yt,
                        methods["sprt"][threshold]["time"][mask],
                        methods["sprt"][threshold]["undecided"][mask].astype(float),
                    )
                    for threshold in thresholds
                }
                for method, points in (
                    ("first_k", first_k_points),
                    ("first_tau", first_tau_points),
                ):
                    for param, point in points.items():
                        record = _score_new_point(point["pred"], point["time_min"], y_true, devices)
                        new_records.setdefault(
                            (rate, horizon, device_set, method, str(param)), []
                        ).append(record)
            if not args.check_only:
                points = _dump_points(
                    episodes,
                    flow_index,
                    raw,
                    logp_raw,
                    label_set,
                    methods,
                    first_k_points,
                    first_tau_points,
                    anytime_budgets,
                    anytime_budgets_ms,
                    cap_ms,
                    thresholds,
                )
                frame = assemble_dump(
                    rate,
                    seed,
                    episodes["device"].to_numpy(dtype=object),
                    np.arange(len(episodes), dtype="int64"),
                    points,
                    anytime_budgets,
                )
                dump_frames[rate].append(
                    _tag_dump_frame(frame, horizon, device_sets[horizon], core_set)
                )
        tqdm.write(f"rate=1:{rate} seed={seed} fitted")

    # --- acceptance (must pass before anything is written) -------------------
    checks = _acceptance(
        root,
        long_cfg,
        records,
        rates,
        seeds,
        horizon_order,
        budgets,
        thresholds,
        wilcoxon_threshold,
        full_seeds,
        TOL,
    )
    passed = r5._print_acceptance(checks, TOL)
    print(f"elapsed: {time.perf_counter() - started:.1f} s")
    if not passed:
        print("acceptance FAILED; nothing written")
        return 1
    if args.check_only:
        print("acceptance passed; --check-only so nothing written")
        return 0

    # --- new-method summaries -----------------------------------------------
    adaptive_rows = _adaptive_rows(new_records, horizon_order)
    adaptive_csv = output_dir / cfg["outputs"]["adaptive_csv"]
    rl._write_csv(adaptive_rows, adaptive_csv)
    rl._write_csv(
        _matched_time_long(new_records, records, sprt_pdt, rates, seeds, horizon_order, thresholds),
        output_dir / cfg["outputs"]["matched_time_csv"],
    )
    rl._write_csv(
        _matched_wilcoxon_long(
            new_records, records, sprt_pdt, rates, seeds, horizon_order, thresholds
        ),
        output_dir / cfg["outputs"]["wilcoxon_csv"],
    )

    # --- per-episode dump (one parquet per rate) ----------------------------
    for rate in rates:
        frame = pd.concat(dump_frames[rate], ignore_index=True)
        path = dump_dir / f"{dump_prefix}_r{rate}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
        print(f"Wrote {path} ({len(frame)} rows)")

    meta_path = write_run_metadata(
        adaptive_csv,
        config_paths=[
            cfg_path,
            long_cfg_path,
            lh_cfg_path,
            acc_cfg_path,
            data_cfg_path,
            baseline_cfg_path,
        ],
        seeds=seeds,
        extra={
            "rates": rates,
            "budgets_minutes": budgets,
            "anytime_budgets_minutes": anytime_budgets,
            "thresholds": thresholds,
            "cap_minutes": cap_minutes,
            "episode_every_minutes": episode_every,
            "horizons": horizon_order,
            "first_k": first_k_ks,
            "first_tau_minutes": first_tau_minutes,
            "matched_time_target_minutes": matched_target,
            "timeout_mode": timeout_mode,
            "window_rule": "export",
            "label_set": label_set,
            "device_sets": {**device_sets, "core": core_set},
        },
    )
    print(f"Wrote {meta_path}")
    print(f"elapsed: {time.perf_counter() - started:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
