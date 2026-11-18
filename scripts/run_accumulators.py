#!/usr/bin/env python3
"""Task L-a: calibration and statistical accumulators on episodes (export timing).

Reuses the Round 2 pipeline (same label set, chronological split, train at the
test rate) on the 7-day data, but every decision is under the **export rule**: a
flow is usable only at ``avail_ms = flow_end_ms + idle_timeout_s``.  Episodes
start every 10 min per device on the test grid, need a 1:1 test flow available in
``[s, s + cap)`` (cap 240 min) and may use only the device's rate-N flows whose
``avail_ms`` falls in the budget window ``[s, s + t)``.

The main temperature is fitted on 2016-11-21 + 2016-11-22 with an auxiliary RF
trained on 2016-11-18..20; the sensitivity temperature is fitted on 2016-11-22
with the main model (exactly as P0-2).  Fixed/Bayes/EWMA/SPRT use raw (smoothed)
probabilities; only the HMM uses the temperature-scaled ones.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from iotdrift.config import load_config
from iotdrift.data.labels import is_device_to_device, load_device_macs
from iotdrift.data.load import load_flows
from iotdrift.eval.accumulate import (
    availability_frame,
    monotone_envelope,
    reached_x,
    test_grid_bounds,
)
from iotdrift.eval.accumulators import (
    MINUTE_MS,
    MISSING_LABEL,
    build_episodes,
    episode_flow_index,
    first_flow,
    fixed_bayes_ewma,
    hmm_filter,
    interp_at_time,
    macro_device_share,
    oracle_bounds,
    per_device_recall,
    score_labels,
    sprt_capped,
    wilcoxon_rows,
)
from iotdrift.eval.report import final_tag, tagged_path
from iotdrift.features.build import split_xy
from iotdrift.models.calibration import apply_temperature, ece, fit_temperature, nll, smooth
from iotdrift.models.train import (
    aligned_proba,
    build_model_configs,
    filter_to_label_set,
    fit_model,
)
from iotdrift.provenance import write_run_metadata
from iotdrift.splits.chrono import chronological_split
from iotdrift.theory.coverage import packet_events

METHODS = ["fixed", "bayes", "ewma", "hmm", "first_flow"]
ACCUMULATORS = ["bayes", "ewma", "hmm"]
# Phase 0 (P0-2) SPRT threshold grid, used by the T_0.9 reconciliation table so
# the rows differ only in the one setting each changes.
PHASE0_THRESHOLDS = [0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0]
# The per-rate SPRT threshold whose mean time is closest to this many minutes is
# the one compared with fixed at its own mean time (never fixed@30 alone).
MATCHED_TIME_TARGET_MINUTES = 30.0

# T_0.9 reconciliation: one setting changes per row, cumulatively.  "universe_col"
# is the 1:1 time column that defines the episode universe, "universe_cap_min"
# its window; "flow_col" the rate-N time the SPRT consumes; "cap_min" the SPRT
# cap; "scores" picks the raw or tau-scaled log-probabilities.
T09_RECONCILE_ROWS = [
    {
        "row": 0,
        "label": "Phase 0",
        "change": "Phase 0 baseline: start timing, 60-min universe and cap, tau-scaled "
        "scores (tau fitted on 2016-11-22), starts every 10 min.",
        "universe_col": "flow_start_ms",
        "universe_cap_min": 60,
        "flow_col": "flow_start_ms",
        "cap_min": 60,
        "scores": "scaled",
    },
    {
        "row": 1,
        "label": "raw scores",
        "change": "scores = raw log-probabilities (no temperature scaling).",
        "universe_col": "flow_start_ms",
        "universe_cap_min": 60,
        "flow_col": "flow_start_ms",
        "cap_min": 60,
        "scores": "raw",
    },
    {
        "row": 2,
        "label": "export timing",
        "change": "flow time = avail_ms (a flow is usable only once exported).",
        "universe_col": "flow_start_ms",
        "universe_cap_min": 60,
        "flow_col": "avail_ms",
        "cap_min": 60,
        "scores": "raw",
    },
    {
        "row": 3,
        "label": "availability universe",
        "change": "the episode universe uses 1:1 availability (avail in [s, s + 60)).",
        "universe_col": "avail_ms",
        "universe_cap_min": 60,
        "flow_col": "avail_ms",
        "cap_min": 60,
        "scores": "raw",
    },
    {
        "row": 4,
        "label": "240-min cap",
        "change": "cap = universe window = 240 min (the Task L setting).",
        "universe_col": "avail_ms",
        "universe_cap_min": 240,
        "flow_col": "avail_ms",
        "cap_min": 240,
        "scores": "raw",
    },
]


def _seed_mean_acc(
    results: dict[int, dict[int, dict[str, Any]]], rate: int, seeds: list[int], method: str, t: Any
) -> float:
    """Mean over seeds of one method's accuracy at budget ``t``."""
    return float(np.mean([results[rate][s]["scores"][method][t]["accuracy"] for s in seeds]))


# --------------------------------------------------------------------------- #
# Config helpers
# --------------------------------------------------------------------------- #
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
    """Resolve a YAML path value (absolute or relative to the project root)."""
    path = Path(value)
    return path if path.is_absolute() else (root / path).resolve()


def _load_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML file as a dict (an empty file gives an empty dict)."""
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _device_times(frame: pd.DataFrame, time_col: str) -> dict[str, np.ndarray]:
    """Map every device to its sorted ``time_col`` values (ms)."""
    index = episode_flow_index(
        frame["device"].to_numpy(dtype=object), frame[time_col].to_numpy(dtype="int64")
    )
    return {device: times for device, (times, _) in index.items()}


def _starts_on_grid(grid_start: int, grid_len: int, every_minutes: int, step_ms: int) -> np.ndarray:
    """Candidate episode starts (ms) every ``every_minutes`` on a minute grid."""
    bins_per_minute = max(1, MINUTE_MS // int(step_ms))
    step = int(every_minutes) * bins_per_minute
    bins = int(grid_start) + np.arange(0, int(grid_len), step)
    return (bins * int(step_ms)).astype("int64")


def _seed_mean_f1(
    results: dict[int, dict[int, dict[str, Any]]], rate: int, seeds: list[int], method: str, t: Any
) -> float:
    """Mean over seeds of one method's macro-F1 at budget ``t``."""
    return float(np.mean([results[rate][s]["scores"][method][t]["macro_f1"] for s in seeds]))


def _seed_mean_recall(
    results: dict[int, dict[int, dict[str, Any]]], rate: int, seeds: list[int], method: str, t: Any
) -> dict[str, tuple[float, int]]:
    """Seed-mean per-device recall ``{device: (recall, n_episodes)}``."""
    collected: dict[str, list[float]] = {}
    sizes: dict[str, int] = {}
    for seed in seeds:
        per_device = results[rate][seed]["per_device"][method][t]
        for device, (recall, count) in per_device.items():
            collected.setdefault(device, []).append(recall)
            sizes[device] = count
    return {device: (float(np.mean(values)), sizes[device]) for device, values in collected.items()}


def _best_accumulator(
    results: dict[int, dict[int, dict[str, Any]]], rate: int, seeds: list[int], at: int
) -> str:
    """The accumulator with the highest seed-mean macro-F1 at budget ``at``."""
    scores = {method: _seed_mean_f1(results, rate, seeds, method, at) for method in ACCUMULATORS}
    return max(scores, key=lambda method: scores[method])


def _per_device_stats(
    y_true: np.ndarray, times: np.ndarray, undecided: np.ndarray
) -> dict[str, tuple[float, float]]:
    """Per device: ``(median time to decision, undecided share)``."""
    out: dict[str, tuple[float, float]] = {}
    for device in np.unique(y_true):
        mask = y_true == device
        out[str(device)] = (float(np.median(times[mask])), float(np.mean(undecided[mask])))
    return out


def _none_share_by_device(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Per device: the share of episodes predicted ``"none"``."""
    out: dict[str, float] = {}
    for device in np.unique(y_true):
        mask = y_true == device
        out[str(device)] = float(np.mean(y_pred[mask] == MISSING_LABEL))
    return out


def _hmm_predictions(
    episodes: pd.DataFrame,
    flow_index: dict[str, tuple[np.ndarray, np.ndarray]],
    emissions: np.ndarray,
    budgets_ms: list[int],
    eps: float,
    classes: list[str],
) -> dict[int, np.ndarray]:
    """Per-budget HMM labels (``"none"`` where the window holds no flow)."""
    budgets = [int(b) for b in budgets_ms]
    devices = episodes["device"].to_numpy(dtype=object)
    starts = episodes["start_ms"].to_numpy(dtype="int64")
    classes_arr = np.asarray([str(c) for c in classes], dtype=object)
    out = {b: np.empty(len(episodes), dtype=object) for b in budgets}
    empty = (np.zeros(0, dtype="int64"), np.zeros(0, dtype="int64"))
    for device in np.unique(devices):
        mask = devices == device
        times, rows = flow_index.get(str(device), empty)
        decisions = hmm_filter(times, emissions[rows], starts[mask], budgets, eps)
        for bi, budget in enumerate(sorted(budgets)):
            column = decisions[:, bi]
            labels = np.where(
                column >= 0, classes_arr[np.clip(column, 0, None)], np.asarray(MISSING_LABEL)
            )
            out[budget][mask] = labels
    return out


def _tune_ewma(
    episodes: pd.DataFrame,
    flow_index: dict[str, tuple[np.ndarray, np.ndarray]],
    raw: np.ndarray,
    logp: np.ndarray,
    label_set: list[str],
    budgets_ms: list[int],
    h_grid: list[float],
) -> tuple[float, list[tuple[float, float]]]:
    """Pick the EWMA half-life (minutes) with the best mean macro-F1; ties -> smaller."""
    y_true = episodes["device"].to_numpy(dtype=object)
    grid: list[tuple[float, float]] = []
    for half_life in h_grid:
        out = fixed_bayes_ewma(episodes, flow_index, raw, logp, label_set, budgets_ms, half_life)
        f1s = [score_labels(y_true, out[b]["ewma"], label_set)["macro_f1"] for b in budgets_ms]
        grid.append((float(half_life), float(np.mean(f1s))))
    best_value, best_score = grid[0][0], -1.0
    for value, score in grid:
        if score > best_score + 1e-12:
            best_score, best_value = score, value
    return best_value, grid


def _tune_hmm(
    episodes: pd.DataFrame,
    flow_index: dict[str, tuple[np.ndarray, np.ndarray]],
    emissions: np.ndarray,
    label_set: list[str],
    budgets_ms: list[int],
    eps_grid: list[float],
) -> tuple[float, list[tuple[float, float]]]:
    """Pick the HMM switch probability with the best mean macro-F1; ties -> smaller."""
    y_true = episodes["device"].to_numpy(dtype=object)
    grid: list[tuple[float, float]] = []
    for eps in eps_grid:
        preds = _hmm_predictions(episodes, flow_index, emissions, budgets_ms, eps, label_set)
        mean_f1 = float(
            np.mean([score_labels(y_true, preds[b], label_set)["macro_f1"] for b in budgets_ms])
        )
        grid.append((float(eps), mean_f1))
    best_value, best_score = grid[0][0], -1.0
    for value, score in grid:
        if score > best_score + 1e-12:
            best_score, best_value = score, value
    return best_value, grid


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    """CLI entry point for the Task L-a accumulator run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/accumulators.yaml")
    parser.add_argument(
        "--final",
        action="store_true",
        help="n_jobs=1 for the model and a _final tag on every output name",
    )
    parser.add_argument("--rates", type=int, nargs="+", default=None, help="Override the rates")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Override the seeds")
    args = parser.parse_args()

    started = time.perf_counter()
    cfg_path = Path(args.config).resolve()
    root = _project_root(cfg_path)
    cfg = _load_yaml(cfg_path)

    windows_cfg_path = _resolve(root, cfg["windows_config"])
    window_cfg = _load_yaml(windows_cfg_path)
    baseline_cfg_path = _resolve(root, window_cfg["baseline_config"])
    baseline_cfg = _load_yaml(baseline_cfg_path)
    data_cfg_path = _resolve(root, baseline_cfg["data_config"])
    data_config = load_config(data_cfg_path)
    split_cfg_path = _resolve(root, baseline_cfg["split_config"])
    split_cfg = _load_yaml(split_cfg_path)

    # --- settings ---------------------------------------------------------
    rates = [int(r) for r in (args.rates or cfg["rates"])]
    seeds = [int(s) for s in (args.seeds or cfg["seeds"])]
    model = str(cfg["model"])
    model_cfg = build_model_configs([model], baseline_cfg["models"], args.final)[model]
    step_minutes = int(cfg["step_minutes"])
    step_ms = step_minutes * 60_000
    episode_every = int(cfg["episode_every_minutes"])
    cap_minutes = int(cfg["cap_minutes"])
    cap_ms = cap_minutes * MINUTE_MS
    budgets = [int(b) for b in cfg["budgets_minutes"]]
    budgets_ms = [b * MINUTE_MS for b in budgets]
    eps = float(cfg["smoothing_eps"])
    bounds = tuple(cfg["temperature_bounds"])
    n_bins = int(cfg["ece_bins"])
    cal_days = [str(day) for day in cfg["calibration"]["days"]]
    aux_exclude_days = [str(day) for day in cfg["calibration"]["aux_exclude_days"]]
    sens_day = str(cfg["calibration"]["sensitivity_day"])
    h_grid = [float(h) for h in cfg["ewma"]["half_life_minutes"]]
    eps_grid = [float(value) for value in cfg["hmm"]["eps"]]
    tuning_budgets = [int(b) for b in cfg["tuning_budgets_minutes"]]
    tuning_budgets_ms = [b * MINUTE_MS for b in tuning_budgets]
    thresholds = [float(t) for t in cfg["sprt"]["thresholds"]]
    t09_target = float(cfg["t09_target"])
    wilcoxon_budgets = [int(b) for b in cfg["wilcoxon"]["budgets_minutes"]]
    best_at = int(cfg["wilcoxon"]["best_at_minutes"])
    task_o_budgets = [b for b in (10, 30, 60) if b in budgets]
    packets_path = _resolve(root, cfg["packets_parquet"])

    use_src_port = bool(window_cfg.get("use_src_port", True))
    exclude_features = () if use_src_port else ("src_port",)
    categorical_features = [str(c) for c in baseline_cfg["categorical_features"]]
    max_train_rows = int(baseline_cfg["max_train_rows_per_class"])
    drop_d2d = bool(baseline_cfg.get("drop_device_to_device", False))

    # --- flows, label set, chronological splits (as run_windows/accumulate) -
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
    label_set = sorted(
        device for device in all_devices if int(train_counts.get(device, 0)) >= min_train_flows
    )
    if not label_set:
        raise SystemExit("empty label set; check min_train_flows")

    chrono_splits: dict[int, dict[str, pd.DataFrame]] = {}
    for rate in sorted(set(rates) | {reference_rate}):
        splits, _ = chronological_split(get_flows(rate), split_cfg)
        splits, _ = filter_to_label_set(splits, label_set)
        chrono_splits[rate] = splits

    idle_timeout_ms = int(float(data_config.flows["idle_timeout_s"]) * 1000)

    # --- episodes (test grid) --------------------------------------------
    grid_start, grid_len = test_grid_bounds(test_days, step_ms)
    grid_end_ms = (grid_start + grid_len) * step_ms
    cand_ms = _starts_on_grid(grid_start, grid_len, episode_every, step_ms)
    test_rate1 = chrono_splits[reference_rate]["test"]
    avail_rate1 = availability_frame(test_rate1, idle_timeout_ms)
    episodes = build_episodes(cand_ms, _device_times(avail_rate1, "avail_ms"), cap_ms, grid_end_ms)

    # --- calibration episodes (2016-11-21 + 2016-11-22 grid) -------------
    cal_start, cal_len = test_grid_bounds(cal_days, step_ms)
    cal_end_ms = (cal_start + cal_len) * step_ms
    cal_cand_ms = _starts_on_grid(cal_start, cal_len, episode_every, step_ms)
    cal_rate1_frame = get_flows(reference_rate)
    cal_rate1_frame = cal_rate1_frame[
        cal_rate1_frame["day"].isin(cal_days) & cal_rate1_frame["device"].isin(label_set)
    ].reset_index(drop=True)
    cal_avail1 = availability_frame(cal_rate1_frame, idle_timeout_ms)
    cal_episodes = build_episodes(
        cal_cand_ms, _device_times(cal_avail1, "avail_ms"), cap_ms, cal_end_ms
    )

    # --- packet table for the oracle bounds ------------------------------
    packets = pd.read_parquet(
        packets_path, columns=["day", "idx", "ts", "src_device", "dst_device"]
    )
    packets = packets[packets["day"].isin(test_days)].reset_index(drop=True)
    events = packet_events(packets)
    events_ms = np.floor(events["ts"].to_numpy(dtype=float) * 1000.0).astype("int64")
    events_index = episode_flow_index(events["device"].to_numpy(dtype=object), events_ms)
    packets_ms = {device: times for device, (times, _) in events_index.items()}
    event_idx = events["idx"].to_numpy(dtype="int64")
    sampled_ms_by_rate: dict[int, dict[str, np.ndarray]] = {}
    for rate in rates:
        keep = event_idx % int(rate) == 0
        keep_index = episode_flow_index(
            events["device"].to_numpy(dtype=object)[keep], events_ms[keep]
        )
        sampled_ms_by_rate[rate] = {device: times for device, (times, _) in keep_index.items()}

    # --- model fits and accumulators -------------------------------------
    results: dict[int, dict[int, dict[str, Any]]] = {}
    # Seed-0 inputs for the T_0.9 reconciliation (rates 1 and 100 only): the rate-N
    # test frame with both score variants, so the already-fitted model is reused.
    reconcile_rates = [rate for rate in (1, 100) if rate in rates]
    reconcile_inputs: dict[int, dict[str, Any]] = {}
    for rate in rates:
        splits = chrono_splits[rate]
        results[rate] = {}
        for seed in tqdm(seeds, desc=f"rate {rate}", unit="seed"):
            pipeline = fit_model(
                splits["train"],
                label_set,
                model,
                model_cfg,
                categorical_features,
                max_train_rows,
                seed,
                exclude_features=exclude_features,
            )
            aux_train = splits["train"][~splits["train"]["day"].isin(aux_exclude_days)]
            pipeline_aux = fit_model(
                aux_train.reset_index(drop=True),
                label_set,
                model,
                model_cfg,
                categorical_features,
                max_train_rows,
                seed,
                exclude_features=exclude_features,
            )

            # Main tau: auxiliary model on the calibration days 11-21 + 11-22.
            cal_flows = get_flows(rate)
            cal_flows = cal_flows[
                cal_flows["day"].isin(cal_days) & cal_flows["device"].isin(label_set)
            ].reset_index(drop=True)
            X_cal, y_cal = split_xy(cal_flows, label_set, exclude=exclude_features)
            proba_cal = aligned_proba(pipeline_aux, X_cal, label_set)
            y_cal_idx = np.array([label_set.index(str(device)) for device in y_cal])
            tau_main = fit_temperature(smooth(proba_cal, eps), y_cal_idx, bounds)

            # Sensitivity tau: main model on the sensitivity day (as P0-2).
            val_day = splits["val"][splits["val"]["day"] == sens_day].reset_index(drop=True)
            X_val, y_val = split_xy(val_day, label_set, exclude=exclude_features)
            proba_val = aligned_proba(pipeline, X_val, label_set)
            y_val_idx = np.array([label_set.index(str(device)) for device in y_val])
            tau_sens = fit_temperature(smooth(proba_val, eps), y_val_idx, bounds)

            # Test probabilities (main model).
            test_label = splits["test"]
            X_test, y_test = split_xy(test_label, label_set, exclude=exclude_features)
            proba = aligned_proba(pipeline, X_test, label_set)
            y_test_idx = np.array([label_set.index(str(device)) for device in y_test])
            raw = smooth(proba, eps)
            scaled_main = apply_temperature(raw, tau_main)
            scaled_sens = apply_temperature(raw, tau_sens)
            logp_raw = np.log(raw)

            calibration = {
                variant: {"ece": ece(matrix, y_test_idx, n_bins)[0], "nll": nll(matrix, y_test_idx)}
                for variant, matrix in (
                    ("raw", raw),
                    ("tau_main", scaled_main),
                    ("tau_sens", scaled_sens),
                )
            }

            # Tuning on the calibration episodes with the auxiliary probabilities.
            cal_matrix = smooth(proba_cal, eps)
            cal_avail = availability_frame(cal_flows, idle_timeout_ms)
            cal_index = episode_flow_index(
                cal_avail["device"].to_numpy(dtype=object),
                cal_avail["avail_ms"].to_numpy(dtype="int64"),
            )
            cal_scaled = apply_temperature(cal_matrix, tau_main)
            best_h, h_scores = _tune_ewma(
                cal_episodes,
                cal_index,
                cal_matrix,
                np.log(cal_matrix),
                label_set,
                tuning_budgets_ms,
                h_grid,
            )
            best_eps, eps_scores = _tune_hmm(
                cal_episodes, cal_index, cal_scaled, label_set, tuning_budgets_ms, eps_grid
            )

            # Test decisions.
            avail_test = availability_frame(test_label, idle_timeout_ms)
            test_index = episode_flow_index(
                avail_test["device"].to_numpy(dtype=object),
                avail_test["avail_ms"].to_numpy(dtype="int64"),
            )
            if seed == 0 and rate in reconcile_rates:
                reconcile_inputs[rate] = {
                    "test_label": test_label,
                    "avail_test": avail_test,
                    "logp_raw": logp_raw,
                    "logp_scaled": np.log(scaled_sens),
                }
            y_true = episodes["device"].to_numpy(dtype=object)
            # The accumulators key their output by the ms budget; reindex to
            # minutes so the row builders can use the t column directly.
            fbe_ms = fixed_bayes_ewma(
                episodes, test_index, raw, logp_raw, label_set, budgets_ms, best_h
            )
            fbe = {b // MINUTE_MS: value for b, value in fbe_ms.items()}
            hmm_ms = _hmm_predictions(
                episodes, test_index, scaled_main, budgets_ms, best_eps, label_set
            )
            hmm_pred = {b // MINUTE_MS: value for b, value in hmm_ms.items()}
            ff = first_flow(episodes, test_index, raw, label_set, budgets_ms, cap_ms)
            ff["budget_pred"] = {b // MINUTE_MS: v for b, v in ff["budget_pred"].items()}
            ff["budget_time_minutes"] = {
                b // MINUTE_MS: v for b, v in ff["budget_time_minutes"].items()
            }
            spr = sprt_capped(episodes, test_index, logp_raw, label_set, thresholds, cap_minutes)

            scores: dict[str, dict[Any, dict[str, float]]] = {method: {} for method in METHODS}
            per_device: dict[str, dict[Any, dict[str, tuple[float, int]]]] = {
                method: {} for method in METHODS
            }
            none_share: dict[str, dict[Any, dict[str, float]]] = {method: {} for method in METHODS}
            for budget in budgets:
                for method in ("fixed", "bayes", "ewma"):
                    pred = fbe[budget][method]
                    scores[method][budget] = score_labels(y_true, pred, label_set)
                    per_device[method][budget] = per_device_recall(y_true, pred)
                    none_share[method][budget] = _none_share_by_device(y_true, pred)
                scores["hmm"][budget] = score_labels(y_true, hmm_pred[budget], label_set)
                per_device["hmm"][budget] = per_device_recall(y_true, hmm_pred[budget])
                none_share["hmm"][budget] = _none_share_by_device(y_true, hmm_pred[budget])
                ff_pred = ff["budget_pred"][budget]
                scores["first_flow"][budget] = score_labels(y_true, ff_pred, label_set)
                per_device["first_flow"][budget] = per_device_recall(y_true, ff_pred)
                none_share["first_flow"][budget] = _none_share_by_device(y_true, ff_pred)

            first_flow_point = {
                **score_labels(y_true, ff["point_pred"], label_set),
                "mean_time_minutes": float(np.mean(ff["point_time_minutes"])),
                "median_time_minutes": float(np.median(ff["point_time_minutes"])),
                "undecided_share": float(np.mean(ff["point_undecided"])),
                "n_episodes": int(len(y_true)),
            }
            first_flow_point_per_device = _per_device_stats(
                y_true, ff["point_time_minutes"], ff["point_undecided"].astype(float)
            )

            sprt: dict[float, dict[str, Any]] = {}
            for threshold in thresholds:
                pred = spr[threshold]["y_pred"]
                times = spr[threshold]["time_minutes"]
                undecided = spr[threshold]["undecided"]
                sprt[threshold] = {
                    **score_labels(y_true, pred, label_set),
                    "mean_time_minutes": float(np.mean(times)),
                    "median_time_minutes": float(np.median(times)),
                    "undecided_share": float(np.mean(undecided)),
                    "n_episodes": int(len(y_true)),
                    "per_device": per_device_recall(y_true, pred),
                    "per_device_time": _per_device_stats(y_true, times, undecided.astype(float)),
                }

            results[rate][seed] = {
                "tau_main": tau_main,
                "tau_sens": tau_sens,
                "n_test": int(len(y_test_idx)),
                "calibration": calibration,
                "tuning": {
                    "ewma": {"best": best_h, "grid": h_scores},
                    "hmm": {"best": best_eps, "grid": eps_scores},
                },
                "scores": scores,
                "per_device": per_device,
                "none_share": none_share,
                "first_flow_point": first_flow_point,
                "first_flow_point_per_device": first_flow_point_per_device,
                "sprt": sprt,
            }
            tqdm.write(
                f"rate=1:{rate} seed={seed} tau_main={tau_main:.3f} tau_sens={tau_sens:.3f} "
                f"h={best_h:g} eps={best_eps:g} "
                f"fixed(t=10)={scores['fixed'][10]['macro_f1']:.4f} "
                f"first_flow={first_flow_point['macro_f1']:.4f}"
            )

    # --- oracle bounds (per rate, seed-independent) ----------------------
    oracle_by_rate: dict[int, dict[str, Any]] = {}
    for rate in rates:
        avail_label = availability_frame(chrono_splits[rate]["test"], idle_timeout_ms)
        flow_avail = _device_times(avail_label, "avail_ms")
        oracle_by_rate[rate] = oracle_bounds(
            episodes, packets_ms, sampled_ms_by_rate[rate], flow_avail, rate, budgets_ms, cap_ms
        )

    out_tag = final_tag(None, args.final)

    # --- CSVs -------------------------------------------------------------
    summary_rows = _summary_rows(results, rates, seeds, budgets)
    sprt_rows = _sprt_rows(results, rates, seeds, thresholds)
    first_flow_rows = _first_flow_rows(results, rates, seeds, budgets)
    oracle_rows = _oracle_rows(oracle_by_rate, rates, budgets, len(episodes))
    calibration_rows = _calibration_rows(results, rates, seeds)
    tuning_rows = _tuning_rows(results, rates, seeds)
    t09_rows = _t09_rows(results, rates, seeds, budgets, thresholds, t09_target)
    wilcoxon_table = _wilcoxon_table(results, rates, seeds, wilcoxon_budgets, best_at)
    wilcoxon_table += _sprt_matched_wilcoxon_rows(results, rates, seeds, budgets, thresholds)
    per_device_rows = _per_device_rows(results, rates, seeds, budgets, thresholds)
    matched_time_rows = _matched_time_rows(results, rates, seeds, budgets, thresholds)
    t09_reconcile_rows = (
        _t09_reconcile_rows(
            reconcile_inputs,
            test_rate1,
            avail_rate1,
            label_set,
            cand_ms,
            grid_end_ms,
            PHASE0_THRESHOLDS,
            t09_target,
        )
        if reconcile_inputs
        else []
    )

    output = cfg["output"]
    summary_csv = tagged_path(_resolve(root, output["summary_csv"]), out_tag)
    _write_csv(summary_rows, summary_csv)
    _write_csv(sprt_rows, tagged_path(_resolve(root, output["sprt_csv"]), out_tag))
    _write_csv(first_flow_rows, tagged_path(_resolve(root, output["first_flow_csv"]), out_tag))
    _write_csv(oracle_rows, tagged_path(_resolve(root, output["oracle_csv"]), out_tag))
    _write_csv(calibration_rows, tagged_path(_resolve(root, output["calibration_csv"]), out_tag))
    _write_csv(tuning_rows, tagged_path(_resolve(root, output["tuning_csv"]), out_tag))
    _write_csv(t09_rows, tagged_path(_resolve(root, output["t09_csv"]), out_tag))
    _write_csv(wilcoxon_table, tagged_path(_resolve(root, output["wilcoxon_csv"]), out_tag))
    _write_csv(per_device_rows, tagged_path(_resolve(root, output["per_device_csv"]), out_tag))
    _write_csv(matched_time_rows, tagged_path(_resolve(root, output["matched_time_csv"]), out_tag))
    _write_csv(
        t09_reconcile_rows, tagged_path(_resolve(root, output["t09_reconcile_csv"]), out_tag)
    )

    # --- figures ----------------------------------------------------------
    make_figures(
        results,
        oracle_by_rate,
        rates,
        seeds,
        budgets,
        thresholds,
        tagged_path(_resolve(root, output["f1_figure"]), out_tag),
        tagged_path(_resolve(root, output["sprt_figure"]), out_tag),
        tagged_path(_resolve(root, output["oracle_figure"]), out_tag),
        tagged_path(_resolve(root, output["ttd_figure"]), out_tag),
    )

    # --- report -----------------------------------------------------------
    _write_report(
        results,
        oracle_by_rate,
        rates,
        seeds,
        budgets,
        thresholds,
        summary_rows,
        sprt_rows,
        first_flow_rows,
        oracle_rows,
        calibration_rows,
        tuning_rows,
        t09_rows,
        wilcoxon_table,
        matched_time_rows,
        t09_reconcile_rows,
        task_o_budgets,
        best_at,
        len(episodes),
        {
            "model": model,
            "eps": eps,
            "idle_timeout_s": data_config.flows["idle_timeout_s"],
            "cap_minutes": cap_minutes,
            "episode_every": episode_every,
            "test_days": test_days,
            "cal_days": cal_days,
            "sens_day": sens_day,
            "n_packets": int(len(packets)),
            "n_episodes": int(len(episodes)),
        },
        tagged_path(_resolve(root, output["report_md"]), out_tag),
    )

    meta_path = write_run_metadata(
        summary_csv,
        config_paths=[cfg_path, windows_cfg_path, data_cfg_path, baseline_cfg_path, split_cfg_path],
        seeds=seeds,
        extra={
            "final": bool(args.final),
            "model": model,
            "model_n_jobs": model_cfg.get("n_jobs"),
            "rates": rates,
            "budgets_minutes": budgets,
            "cap_minutes": cap_minutes,
            "episode_every_minutes": episode_every,
            "timeout_mode": "fixed",
            "window_rule": "export",
            "n_meters": int(data_config.flows.get("n_meters", 0)),
        },
    )
    print(f"Wrote {meta_path}")
    print(f"elapsed: {time.perf_counter() - started:.1f} s")
    return 0


# --------------------------------------------------------------------------- #
# Row builders
# --------------------------------------------------------------------------- #
def _summary_rows(
    results: dict[int, dict[int, dict[str, Any]]],
    rates: list[int],
    seeds: list[int],
    budgets: list[int],
) -> list[dict[str, Any]]:
    """One row per (rate, seed, method, t) with macro-F1, accuracy, coverage."""
    rows: list[dict[str, Any]] = []
    for rate in rates:
        for seed in seeds:
            n_episodes = int(results[rate][seed]["first_flow_point"]["n_episodes"])
            for method in METHODS:
                for budget in budgets:
                    score = results[rate][seed]["scores"][method][budget]
                    rows.append(
                        {
                            "rate": rate,
                            "seed": seed,
                            "method": method,
                            "t": budget,
                            "macro_f1": score["macro_f1"],
                            "accuracy": score["accuracy"],
                            "coverage": score["coverage"],
                            "n_episodes": n_episodes,
                        }
                    )
    return rows


def _sprt_rows(
    results: dict[int, dict[int, dict[str, Any]]],
    rates: list[int],
    seeds: list[int],
    thresholds: list[float],
) -> list[dict[str, Any]]:
    """One SPRT row per (rate, seed, threshold)."""
    rows: list[dict[str, Any]] = []
    for rate in rates:
        for seed in seeds:
            for threshold in thresholds:
                score = results[rate][seed]["sprt"][threshold]
                rows.append(
                    {
                        "rate": rate,
                        "seed": seed,
                        "threshold": threshold,
                        "macro_f1": score["macro_f1"],
                        "accuracy": score["accuracy"],
                        "mean_time_minutes": score["mean_time_minutes"],
                        "median_time_minutes": score["median_time_minutes"],
                        "undecided_share": score["undecided_share"],
                        "n_episodes": score["n_episodes"],
                    }
                )
    return rows


def _first_flow_rows(
    results: dict[int, dict[int, dict[str, Any]]],
    rates: list[int],
    seeds: list[int],
    budgets: list[int],
) -> list[dict[str, Any]]:
    """First-flow point and per-budget rows."""
    rows: list[dict[str, Any]] = []
    for rate in rates:
        for seed in seeds:
            entry = results[rate][seed]
            point = entry["first_flow_point"]
            rows.append(
                {
                    "rate": rate,
                    "seed": seed,
                    "scope": "point",
                    "t": float("nan"),
                    "macro_f1": point["macro_f1"],
                    "accuracy": point["accuracy"],
                    "mean_time_minutes": point["mean_time_minutes"],
                    "median_time_minutes": point["median_time_minutes"],
                    "undecided_share": point["undecided_share"],
                    "n_episodes": point["n_episodes"],
                }
            )
            for budget in budgets:
                score = entry["scores"]["first_flow"][budget]
                rows.append(
                    {
                        "rate": rate,
                        "seed": seed,
                        "scope": "budget",
                        "t": budget,
                        "macro_f1": score["macro_f1"],
                        "accuracy": score["accuracy"],
                        "mean_time_minutes": float("nan"),
                        "median_time_minutes": float("nan"),
                        "undecided_share": float("nan"),
                        "n_episodes": point["n_episodes"],
                    }
                )
    return rows


def _oracle_rows(
    oracle_by_rate: dict[int, dict[str, Any]],
    rates: list[int],
    budgets: list[int],
    n_episodes: int,
) -> list[dict[str, Any]]:
    """One oracle row per (rate, t) with the coverage bounds and packet times.

    Both a pooled share (over episodes) and a per-device macro share (mean over
    devices of the device's share of episodes) are reported for the packet and
    flow-availability curves; the figures plot the macro versions.
    """
    rows: list[dict[str, Any]] = []
    for rate in rates:
        oracle = oracle_by_rate[rate]
        t_packet = oracle["t_packet_minutes"]
        t_flow = oracle["t_flow_minutes"]
        y_true = oracle["y_true"]
        measured_macro = macro_device_share(
            {b * MINUTE_MS: oracle["measured"][b * MINUTE_MS] for b in budgets}, y_true
        )
        pred_macro = macro_device_share(
            {b * MINUTE_MS: oracle["pred_A"][b * MINUTE_MS] for b in budgets}, y_true
        )
        flow_macro = macro_device_share(
            {b * MINUTE_MS: oracle["flow_available"][b * MINUTE_MS] for b in budgets}, y_true
        )
        for budget in budgets:
            window_ms = budget * MINUTE_MS
            pooled_flow = float(np.mean(oracle["flow_available"][window_ms]))
            rows.append(
                {
                    "rate": rate,
                    "t": budget,
                    "packet_measured": float(np.mean(oracle["measured"][window_ms])),
                    "packet_measured_macro": measured_macro[window_ms],
                    "packet_pred_A": float(np.mean(oracle["pred_A"][window_ms])),
                    "packet_pred_A_macro": pred_macro[window_ms],
                    "flow_available": pooled_flow,
                    "flow_available_pooled": pooled_flow,
                    "flow_available_macro": flow_macro[window_ms],
                    "n_episodes": int(n_episodes),
                    "t_packet_mean_minutes": _nanmean(t_packet),
                    "t_packet_median_minutes": _nanmedian(t_packet),
                    "t_packet_none_share": float(np.mean(np.isnan(t_packet))),
                    "t_flow_mean_minutes": _nanmean(t_flow),
                    "t_flow_median_minutes": _nanmedian(t_flow),
                    "t_flow_none_share": float(np.mean(np.isnan(t_flow))),
                }
            )
    return rows


def _calibration_rows(
    results: dict[int, dict[int, dict[str, Any]]],
    rates: list[int],
    seeds: list[int],
) -> list[dict[str, Any]]:
    """One calibration row per (rate, seed, variant)."""
    rows: list[dict[str, Any]] = []
    for rate in rates:
        for seed in seeds:
            entry = results[rate][seed]
            taus = {
                "raw": float("nan"),
                "tau_main": entry["tau_main"],
                "tau_sens": entry["tau_sens"],
            }
            for variant in ("raw", "tau_main", "tau_sens"):
                cell = entry["calibration"][variant]
                rows.append(
                    {
                        "rate": rate,
                        "seed": seed,
                        "variant": variant,
                        "tau": taus[variant],
                        "ece": cell["ece"],
                        "nll": cell["nll"],
                        "n": entry["n_test"],
                    }
                )
    return rows


def _tuning_rows(
    results: dict[int, dict[int, dict[str, Any]]],
    rates: list[int],
    seeds: list[int],
) -> list[dict[str, Any]]:
    """One row per (rate, seed, method, candidate) with the grid score."""
    rows: list[dict[str, Any]] = []
    for rate in rates:
        for seed in seeds:
            tuning = results[rate][seed]["tuning"]
            for method in ("ewma", "hmm"):
                selected = tuning[method]["best"]
                for value, score in tuning[method]["grid"]:
                    rows.append(
                        {
                            "rate": rate,
                            "seed": seed,
                            "method": method,
                            "candidate": value,
                            "macro_f1_mean": score,
                            "selected": value == selected,
                        }
                    )
    return rows


def _t09_rows(
    results: dict[int, dict[int, dict[str, Any]]],
    rates: list[int],
    seeds: list[int],
    budgets: list[int],
    thresholds: list[float],
    target: float,
) -> list[dict[str, Any]]:
    """Smallest time to reach the target macro-F1 per (rate, method)."""
    rows: list[dict[str, Any]] = []
    for rate in rates:
        for method in METHODS:
            curve = [_seed_mean_f1(results, rate, seeds, method, b) for b in budgets]
            t09 = reached_x(np.asarray(budgets, dtype=float), np.asarray(curve), target)
            rows.append(_t09_row(rate, method, t09))
        times = np.array(
            [
                np.mean([results[rate][s]["sprt"][t]["mean_time_minutes"] for s in seeds])
                for t in thresholds
            ]
        )
        curve = np.array(
            [np.mean([results[rate][s]["sprt"][t]["macro_f1"] for s in seeds]) for t in thresholds]
        )
        env_x, env_y = monotone_envelope(times, curve)
        t09 = reached_x(env_x, env_y, target)
        rows.append(_t09_row(rate, "sprt", t09))
    return rows


def _t09_row(rate: int, method: str, t09: float | None) -> dict[str, Any]:
    """Build one T_0.9 row."""
    return {
        "rate": rate,
        "method": method,
        "t09_minutes": float("nan") if t09 is None else float(t09),
        "reached": t09 is not None,
    }


def _wilcoxon_table(
    results: dict[int, dict[int, dict[str, Any]]],
    rates: list[int],
    seeds: list[int],
    budgets: list[int],
    best_at: int,
) -> list[dict[str, Any]]:
    """Wilcoxon rows: best accumulator vs fixed, and first_flow vs best."""
    rows: list[dict[str, Any]] = []
    for rate in rates:
        best = _best_accumulator(results, rate, seeds, best_at)
        for budget in budgets:
            fixed = _seed_mean_recall(results, rate, seeds, "fixed", budget)
            best_recall = _seed_mean_recall(results, rate, seeds, best, budget)
            first = _seed_mean_recall(results, rate, seeds, "first_flow", budget)
            rows.append(wilcoxon_rows(best_recall, fixed, rate, budget, best, "fixed"))
            rows.append(wilcoxon_rows(first, best_recall, rate, budget, "first_flow", best))
    return rows


def _sprt_matched_wilcoxon_rows(
    results: dict[int, dict[int, dict[str, Any]]],
    rates: list[int],
    seeds: list[int],
    budgets: list[int],
    thresholds: list[float],
    target: float = MATCHED_TIME_TARGET_MINUTES,
) -> list[dict[str, Any]]:
    """Per-device SPRT-vs-fixed Wilcoxon at the SPRT's own mean time.

    For every rate the SPRT threshold whose seed-mean time to decision is
    closest to ``target`` minutes is compared with ``fixed`` at **that same mean
    time**: each device's fixed recall curve is interpolated (linear in
    ``log(t)``) at the SPRT mean time.  This never compares SPRT with
    ``fixed@30`` alone.  Returns Wilcoxon rows (with ``k_improved`` / ``n_tied``).
    """
    rows: list[dict[str, Any]] = []
    for rate in rates:
        means = {
            threshold: float(
                np.mean([results[rate][s]["sprt"][threshold]["mean_time_minutes"] for s in seeds])
            )
            for threshold in thresholds
        }
        threshold = min(thresholds, key=lambda t: abs(means[t] - target))
        m = means[threshold]
        _, _, sprt_recall = _seed_mean_sprt(results, rate, seeds, threshold)
        fixed_curves = {b: _seed_mean_recall(results, rate, seeds, "fixed", b) for b in budgets}
        fixed_at_m: dict[str, tuple[float, int]] = {}
        for device, (_, count) in sprt_recall.items():
            values = [fixed_curves[b].get(device, (float("nan"), 0))[0] for b in budgets]
            value, _ = interp_at_time(budgets, values, m)
            fixed_at_m[device] = (value, count)
        rows.append(
            wilcoxon_rows(sprt_recall, fixed_at_m, rate, m, f"sprt@{threshold:g}", "fixed@matched")
        )
    return rows


def _matched_time_rows(
    results: dict[int, dict[int, dict[str, Any]]],
    rates: list[int],
    seeds: list[int],
    budgets: list[int],
    thresholds: list[float],
) -> list[dict[str, Any]]:
    """SPRT vs every other method, at the SPRT's own mean time to decision.

    One row per (rate, threshold, comparison method).  The method's macro-F1 and
    accuracy at the SPRT mean time ``m`` come from the seed-mean budget curve by
    log-``t`` linear interpolation (``clamped`` flags an ``m`` outside the
    budget grid; the endpoint value is then reported).  ``delta`` is SPRT minus
    the method.
    """
    rows: list[dict[str, Any]] = []
    for rate in rates:
        for threshold in thresholds:
            m = float(
                np.mean([results[rate][s]["sprt"][threshold]["mean_time_minutes"] for s in seeds])
            )
            sprt_f1 = float(
                np.mean([results[rate][s]["sprt"][threshold]["macro_f1"] for s in seeds])
            )
            sprt_acc = float(
                np.mean([results[rate][s]["sprt"][threshold]["accuracy"] for s in seeds])
            )
            for method in METHODS:
                curve_f1 = np.array(
                    [_seed_mean_f1(results, rate, seeds, method, b) for b in budgets]
                )
                curve_acc = np.array(
                    [_seed_mean_acc(results, rate, seeds, method, b) for b in budgets]
                )
                f1_at_m, f1_clamped = interp_at_time(budgets, curve_f1, m)
                acc_at_m, acc_clamped = interp_at_time(budgets, curve_acc, m)
                rows.append(
                    {
                        "rate": rate,
                        "threshold": threshold,
                        "sprt_mean_time": m,
                        "sprt_f1": sprt_f1,
                        "sprt_acc": sprt_acc,
                        "method": method,
                        "f1_at_m": f1_at_m,
                        "acc_at_m": acc_at_m,
                        "delta_f1": sprt_f1 - f1_at_m,
                        "delta_acc": sprt_acc - acc_at_m,
                        "clamped": bool(f1_clamped or acc_clamped),
                    }
                )
    return rows


def _reconcile_row(
    config: dict[str, Any],
    rate: int,
    ref_frame: pd.DataFrame,
    avail_ref: pd.DataFrame,
    entry: dict[str, Any],
    label_set: list[str],
    cand_ms: np.ndarray,
    grid_end_ms: int,
    thresholds: list[float],
    target: float,
) -> dict[str, Any]:
    """Recompute SPRT T_0.9 for one reconciliation setting and rate.

    Reuses the seed-0 model's already-fitted probabilities (``entry`` holds the
    rate-N test frame, its availability frame and both score variants).  The
    episode universe, the SPRT flow time, the cap and the score variant come from
    ``config`` (see :data:`T09_RECONCILE_ROWS`).
    """
    universe_frame = avail_ref if config["universe_col"] == "avail_ms" else ref_frame
    device_times = _device_times(universe_frame, config["universe_col"])
    episodes = build_episodes(
        cand_ms, device_times, int(config["universe_cap_min"]) * MINUTE_MS, grid_end_ms
    )
    logp = entry["logp_raw"] if config["scores"] == "raw" else entry["logp_scaled"]
    rate_frame = (
        entry["test_label"] if config["flow_col"] == "flow_start_ms" else entry["avail_test"]
    )
    index = episode_flow_index(
        rate_frame["device"].to_numpy(dtype=object),
        rate_frame[config["flow_col"]].to_numpy(dtype="int64"),
    )
    sprt = sprt_capped(episodes, index, logp, label_set, thresholds, int(config["cap_min"]))
    y_true = episodes["device"].to_numpy(dtype=object)
    times = np.array([float(np.mean(sprt[t]["time_minutes"])) for t in thresholds])
    f1s = np.array(
        [score_labels(y_true, sprt[t]["y_pred"], label_set)["macro_f1"] for t in thresholds]
    )
    env_x, env_y = monotone_envelope(times, f1s)
    t09 = reached_x(env_x, env_y, target)
    reached = [t for i, t in enumerate(thresholds) if f1s[i] >= target]
    if reached:
        operating = min(reached, key=lambda t: times[thresholds.index(t)])
    else:
        operating = max(thresholds, key=lambda t: f1s[thresholds.index(t)])
    return {
        "row": int(config["row"]),
        "label": str(config["label"]),
        "rate": int(rate),
        "t09_minutes": float("nan") if t09 is None else float(t09),
        "reached": t09 is not None,
        "n_episodes": int(len(episodes)),
        "undecided_share": float(np.mean(sprt[operating]["undecided"])),
        "operating_threshold": float(operating),
    }


def _t09_reconcile_rows(
    reconcile_inputs: dict[int, dict[str, Any]],
    ref_frame: pd.DataFrame,
    avail_ref: pd.DataFrame,
    label_set: list[str],
    cand_ms: np.ndarray,
    grid_end_ms: int,
    thresholds: list[float],
    target: float,
) -> list[dict[str, Any]]:
    """One reconciliation row per (setting, rate), in row-major order."""
    rows: list[dict[str, Any]] = []
    for config in T09_RECONCILE_ROWS:
        for rate, entry in sorted(reconcile_inputs.items()):
            rows.append(
                _reconcile_row(
                    config,
                    rate,
                    ref_frame,
                    avail_ref,
                    entry,
                    label_set,
                    cand_ms,
                    grid_end_ms,
                    thresholds,
                    target,
                )
            )
    return rows


def _per_device_rows(
    results: dict[int, dict[int, dict[str, Any]]],
    rates: list[int],
    seeds: list[int],
    budgets: list[int],
    thresholds: list[float],
) -> list[dict[str, Any]]:
    """Per-device recall (+ time/undecided for first_flow and SPRT)."""
    rows: list[dict[str, Any]] = []
    for rate in rates:
        for method in ("fixed", "bayes", "ewma", "hmm"):
            for budget in budgets:
                recall = _seed_mean_recall(results, rate, seeds, method, budget)
                shares = _seed_mean_none_share(results, rate, seeds, method, budget)
                for device in sorted(recall):
                    rows.append(
                        {
                            "rate": rate,
                            "method": method,
                            "t": budget,
                            "threshold": float("nan"),
                            "device": device,
                            "recall": recall[device][0],
                            "n_episodes": recall[device][1],
                            "median_time_minutes": float(budget),
                            "undecided_share": shares.get(device, float("nan")),
                        }
                    )
        # first_flow point per-device time and undecided share.
        ff_time, ff_undecided = _seed_mean_ff_point(results, rate, seeds)
        ff_recall = _seed_mean_recall(results, rate, seeds, "first_flow", budgets[-1])
        for device in sorted(ff_time):
            rows.append(
                {
                    "rate": rate,
                    "method": "first_flow",
                    "t": float("nan"),
                    "threshold": float("nan"),
                    "device": device,
                    "recall": ff_recall.get(device, (float("nan"), 0))[0],
                    "n_episodes": ff_recall.get(device, (float("nan"), 0))[1],
                    "median_time_minutes": ff_time[device][0],
                    "undecided_share": ff_undecided.get(device, float("nan")),
                }
            )
        # SPRT per device for every threshold.
        for threshold in thresholds:
            times, undecided, recall = _seed_mean_sprt(results, rate, seeds, threshold)
            for device in sorted(times):
                rows.append(
                    {
                        "rate": rate,
                        "method": "sprt",
                        "t": float("nan"),
                        "threshold": threshold,
                        "device": device,
                        "recall": recall.get(device, (float("nan"), 0))[0],
                        "n_episodes": recall.get(device, (float("nan"), 0))[1],
                        "median_time_minutes": times[device][0],
                        "undecided_share": undecided.get(device, float("nan")),
                    }
                )
    return rows


def _seed_mean_none_share(
    results: dict[int, dict[int, dict[str, Any]]], rate: int, seeds: list[int], method: str, t: Any
) -> dict[str, float]:
    """Seed-mean per-device share of ``none`` predictions."""
    collected: dict[str, list[float]] = {}
    for seed in seeds:
        for device, value in results[rate][seed]["none_share"][method][t].items():
            collected.setdefault(device, []).append(value)
    return {device: float(np.mean(values)) for device, values in collected.items()}


def _seed_mean_ff_point(
    results: dict[int, dict[int, dict[str, Any]]], rate: int, seeds: list[int]
) -> tuple[dict[str, tuple[float, float]], dict[str, float]]:
    """Seed-mean first-flow point per-device (median time, undecided share)."""
    times: dict[str, list[float]] = {}
    undecided: dict[str, list[float]] = {}
    for seed in seeds:
        per_device = results[rate][seed]["first_flow_point_per_device"]
        for device, (median_time, share) in per_device.items():
            times.setdefault(device, []).append(median_time)
            undecided.setdefault(device, []).append(share)
    median = {device: (float(np.mean(values)), float("nan")) for device, values in times.items()}
    share = {device: float(np.mean(values)) for device, values in undecided.items()}
    return median, share


def _seed_mean_sprt(
    results: dict[int, dict[int, dict[str, Any]]], rate: int, seeds: list[int], threshold: float
) -> tuple[
    dict[str, tuple[float, float]],
    dict[str, float],
    dict[str, tuple[float, int]],
]:
    """Seed-mean SPRT per-device times, undecided shares and recalls."""
    times: dict[str, list[float]] = {}
    undecided: dict[str, list[float]] = {}
    recall: dict[str, list[float]] = {}
    sizes: dict[str, int] = {}
    for seed in seeds:
        cell = results[rate][seed]["sprt"][threshold]
        for device, (median_time, share) in cell["per_device_time"].items():
            times.setdefault(device, []).append(median_time)
            undecided.setdefault(device, []).append(share)
        for device, (value, count) in cell["per_device"].items():
            recall.setdefault(device, []).append(value)
            sizes[device] = count
    time_rows = {device: (float(np.mean(values)), float("nan")) for device, values in times.items()}
    share_rows = {device: float(np.mean(values)) for device, values in undecided.items()}
    recall_rows = {
        device: (float(np.mean(values)), sizes[device]) for device, values in recall.items()
    }
    return time_rows, share_rows, recall_rows


def _nanmean(values: np.ndarray) -> float:
    """Mean ignoring NaN, or NaN when every value is NaN."""
    finite = values[~np.isnan(values)]
    return float(np.mean(finite)) if finite.size else float("nan")


def _nanmedian(values: np.ndarray) -> float:
    """Median ignoring NaN, or NaN when every value is NaN."""
    finite = values[~np.isnan(values)]
    return float(np.median(finite)) if finite.size else float("nan")


# --------------------------------------------------------------------------- #
# Writers
# --------------------------------------------------------------------------- #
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
# Figures
# --------------------------------------------------------------------------- #
def make_figures(
    results: dict[int, dict[int, dict[str, Any]]],
    oracle_by_rate: dict[int, dict[str, Any]],
    rates: list[int],
    seeds: list[int],
    budgets: list[int],
    thresholds: list[float],
    f1_path: Path,
    sprt_path: Path,
    oracle_path: Path,
    ttd_path: Path,
) -> None:
    """Draw the four Task L-a figures."""
    _plot_f1_vs_t(results, oracle_by_rate, rates, seeds, budgets, f1_path)
    _plot_sprt(results, rates, seeds, budgets, thresholds, sprt_path)
    _plot_oracle(oracle_by_rate, rates, budgets, oracle_path)
    _plot_ttd_per_device(results, rates, seeds, budgets, thresholds, ttd_path)


def _plot_f1_vs_t(
    results: dict[int, dict[int, dict[str, Any]]],
    oracle_by_rate: dict[int, dict[str, Any]],
    rates: list[int],
    seeds: list[int],
    budgets: list[int],
    path: Path,
) -> None:
    """Macro-F1 vs budget t per rate, with the flow-available oracle as a bound."""
    styles = {
        "fixed": dict(color="black", marker="o"),
        "bayes": dict(color="tab:green", marker="^"),
        "ewma": dict(color="tab:purple", marker="s"),
        "hmm": dict(color="tab:red", marker="D"),
        "first_flow": dict(color="tab:orange", marker="v"),
    }
    fig, axes = plt.subplots(1, len(rates), figsize=(5.0 * len(rates), 4.5), squeeze=False)
    for ax, rate in zip(axes[0], rates, strict=True):
        for method in METHODS:
            curve = [_seed_mean_f1(results, rate, seeds, method, b) for b in budgets]
            ax.plot(budgets, curve, label=method.replace("_", " "), linewidth=1.4, **styles[method])
        oracle = oracle_by_rate[rate]
        flow_macro = macro_device_share(
            {b * MINUTE_MS: oracle["flow_available"][b * MINUTE_MS] for b in budgets},
            oracle["y_true"],
        )
        bound = [flow_macro[b * MINUTE_MS] for b in budgets]
        ax.plot(
            budgets,
            bound,
            color="grey",
            linestyle="--",
            linewidth=1.2,
            label="flow available (per-device macro)",
        )
        ax.set_xscale("log")
        ax.set_xticks(budgets)
        ax.set_xticklabels([str(b) for b in budgets], fontsize=7)
        ax.set_xlabel("Budget t (minutes, log scale)")
        ax.set_ylabel("Macro-F1 (missed = wrong)")
        ax.set_title(f"Sampling rate 1:{rate}")
        ax.set_ylim(0.0, 1.02)
        ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    _save(fig, path)


def _plot_sprt(
    results: dict[int, dict[int, dict[str, Any]]],
    rates: list[int],
    seeds: list[int],
    budgets: list[int],
    thresholds: list[float],
    path: Path,
) -> None:
    """Accuracy vs mean time to decision: SPRT curve plus points at each budget."""
    rate_colors = {1: "tab:blue", 10: "tab:orange", 100: "tab:green", 1000: "tab:red"}
    fig, axes = plt.subplots(1, len(rates), figsize=(5.0 * len(rates), 4.5), squeeze=False)
    for ax, rate in zip(axes[0], rates, strict=True):
        color = rate_colors.get(rate, "grey")
        times = [
            float(np.mean([results[rate][s]["sprt"][t]["mean_time_minutes"] for s in seeds]))
            for t in thresholds
        ]
        accuracy = [
            float(np.mean([results[rate][s]["sprt"][t]["accuracy"] for s in seeds]))
            for t in thresholds
        ]
        order = np.argsort(times)
        ax.plot(
            np.asarray(times)[order],
            np.asarray(accuracy)[order],
            marker=".",
            color=color,
            label="SPRT",
        )
        ff_acc = float(np.mean([results[rate][s]["first_flow_point"]["accuracy"] for s in seeds]))
        ff_time = float(
            np.mean([results[rate][s]["first_flow_point"]["mean_time_minutes"] for s in seeds])
        )
        ax.plot(
            [ff_time],
            [ff_acc],
            marker="*",
            markersize=12,
            color="tab:orange",
            linestyle="none",
            label="first flow",
        )
        for method, marker in (("fixed", "o"), ("bayes", "^")):
            xs = [float(b) for b in budgets]
            ys = [
                float(np.mean([results[rate][s]["scores"][method][b]["accuracy"] for s in seeds]))
                for b in budgets
            ]
            ax.plot(xs, ys, marker=marker, linestyle="none", color="grey", alpha=0.7, label=method)
        ax.set_xscale("log")
        ax.set_xlabel("Mean time to decision (minutes, log scale)")
        ax.set_ylabel("Accuracy")
        ax.set_title(f"Sampling rate 1:{rate}")
        ax.set_ylim(0.0, 1.02)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    _save(fig, path)


def _plot_oracle(
    oracle_by_rate: dict[int, dict[str, Any]],
    rates: list[int],
    budgets: list[int],
    path: Path,
) -> None:
    """Oracle coverage bounds vs budget t, one panel per rate.

    The curves are the per-device macro averages (mean over devices of the
    device's share of episodes), as the owner asked for the availability bound;
    the pooled shares stay in ``oracle.csv``.
    """
    fig, axes = plt.subplots(1, len(rates), figsize=(5.0 * len(rates), 4.5), squeeze=False)
    for ax, rate in zip(axes[0], rates, strict=True):
        oracle = oracle_by_rate[rate]
        y_true = oracle["y_true"]
        measured = macro_device_share(
            {b * MINUTE_MS: oracle["measured"][b * MINUTE_MS] for b in budgets}, y_true
        )
        predicted = macro_device_share(
            {b * MINUTE_MS: oracle["pred_A"][b * MINUTE_MS] for b in budgets}, y_true
        )
        flow = macro_device_share(
            {b * MINUTE_MS: oracle["flow_available"][b * MINUTE_MS] for b in budgets}, y_true
        )
        ax.plot(
            budgets,
            [measured[b * MINUTE_MS] for b in budgets],
            marker="o",
            color="tab:blue",
            label="packet measured (per-device macro)",
        )
        ax.plot(
            budgets,
            [predicted[b * MINUTE_MS] for b in budgets],
            marker="s",
            color="tab:cyan",
            label="packet pred A (per-device macro)",
        )
        ax.plot(
            budgets,
            [flow[b * MINUTE_MS] for b in budgets],
            marker="^",
            color="tab:green",
            label="flow available (per-device macro)",
        )
        ax.set_xscale("log")
        ax.set_xticks(budgets)
        ax.set_xticklabels([str(b) for b in budgets], fontsize=7)
        ax.set_xlabel("Budget t (minutes, log scale)")
        ax.set_ylabel("Share of episodes (per-device macro)")
        ax.set_title(f"Sampling rate 1:{rate}")
        ax.set_ylim(0.0, 1.02)
        ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    _save(fig, path)


def _plot_ttd_per_device(
    results: dict[int, dict[int, dict[str, Any]]],
    rates: list[int],
    seeds: list[int],
    budgets: list[int],
    thresholds: list[float],
    path: Path,
) -> None:
    """1:100 per-device median time to decision for first_flow and SPRT."""
    if 100 not in rates:
        return
    rate = 100
    fixed_at_10 = _seed_mean_f1(results, rate, seeds, "fixed", 10)
    chosen = None
    for threshold in thresholds:
        score = float(np.mean([results[rate][s]["sprt"][threshold]["macro_f1"] for s in seeds]))
        if score >= fixed_at_10:
            chosen = threshold
            break
    if chosen is None:
        scores = {
            t: float(np.mean([results[rate][s]["sprt"][t]["macro_f1"] for s in seeds]))
            for t in thresholds
        }
        chosen = max(scores, key=lambda t: scores[t])

    ff_time, _ = _seed_mean_ff_point(results, rate, seeds)
    sprt_time, _, _ = _seed_mean_sprt(results, rate, seeds, chosen)
    devices = sorted(set(ff_time) | set(sprt_time))
    y = np.arange(len(devices))
    ff_values = [ff_time.get(device, (float("nan"), 0))[0] for device in devices]
    sprt_values = [sprt_time.get(device, (float("nan"), 0))[0] for device in devices]

    fig, ax = plt.subplots(figsize=(9, 0.4 * len(devices) + 2))
    ax.barh(y + 0.2, ff_values, height=0.4, color="tab:orange", label="first flow")
    ax.barh(y - 0.2, sprt_values, height=0.4, color="tab:blue", label=f"SPRT (thr={chosen:g})")
    ax.set_yticks(y)
    ax.set_yticklabels(devices, fontsize=8)
    ax.set_xlabel("Median time to decision (minutes)")
    ax.set_title("Per-device time to decision, rate 1:100")
    ax.legend(fontsize=8)
    fig.tight_layout()
    _save(fig, path)


def _save(fig: plt.Figure, path: Path) -> None:
    """Save a figure at dpi 150 and close it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {path}")


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def _write_report(
    results: dict[int, dict[int, dict[str, Any]]],
    oracle_by_rate: dict[int, dict[str, Any]],
    rates: list[int],
    seeds: list[int],
    budgets: list[int],
    thresholds: list[float],
    summary_rows: list[dict[str, Any]],
    sprt_rows: list[dict[str, Any]],
    first_flow_rows: list[dict[str, Any]],
    oracle_rows: list[dict[str, Any]],
    calibration_rows: list[dict[str, Any]],
    tuning_rows: list[dict[str, Any]],
    t09_rows: list[dict[str, Any]],
    wilcoxon_table: list[dict[str, Any]],
    matched_time_rows: list[dict[str, Any]],
    t09_reconcile_rows: list[dict[str, Any]],
    task_o_budgets: list[int],
    best_at: int,
    n_episodes: int,
    meta: dict[str, Any],
    path: Path,
) -> None:
    """Write results/accumulators/report.md (numbers only)."""
    lines: list[str] = [
        "# Task L-a: calibration and accumulators on episodes",
        "",
        "## Setup",
        "",
        f"- Model {meta['model']}, rates "
        + ", ".join(f"1:{r}" for r in rates)
        + f", seeds {seeds}.",
        "- Chronological split; train at the test rate; label set as in Task P0-2.",
        f"- Timing = export rule: a flow is usable at `avail_ms = flow_end_ms + "
        f"{meta['idle_timeout_s']} s`.",
        f"- Episodes: starts every {meta['episode_every']} min on the test grid "
        f"({', '.join(meta['test_days'])}), kept when `s + {meta['cap_minutes']} <= grid end` "
        "and the device has >= 1 1:1 test flow with `avail_ms` in `[s, s + cap)`.  The "
        "episode universe therefore uses 1:1 **availability** times, not starts.",
        f"- Budgets t = {budgets} min; a method at budget t may only use the device's rate-N "
        "flows with `avail_ms` in `[s, s + t)`.",
        f"- Smoothing eps = {meta['eps']}; test episode count = {n_episodes} (seed-independent "
        "universe).",
        f"- Main tau: auxiliary RF trained on the train days minus the calibration days, "
        f"fitted on {meta['cal_days']}.  Sensitivity tau: main model on {meta['sens_day']} "
        "(as P0-2).",
        "- Fixed/Bayes/EWMA/SPRT use raw (smoothed) probabilities; only the HMM uses "
        "tau_main-scaled probabilities (the RF prior is uniform, so the posterior is the "
        "likelihood).",
        "",
        "## Calibration (test flows, 15 bins)",
        "",
        "| rate | seed | variant | tau | ECE | NLL | n |",
        "|---:|---:|---|---:|---:|---:|---:|",
    ]
    for row in calibration_rows:
        lines.append(
            f"| 1:{row['rate']} | {row['seed']} | {row['variant']} | {_fmt(row['tau'])} | "
            f"{_fmt(row['ece'])} | {_fmt(row['nll'])} | {row['n']} |"
        )

    lines += ["", "## Tuning (calibration episodes)", ""]
    for rate in rates:
        for seed in seeds:
            tuning = results[rate][seed]["tuning"]
            lines.append(
                f"- 1:{rate} seed {seed}: h = {tuning['ewma']['best']:g} min, "
                f"eps = {tuning['hmm']['best']:g}"
            )
    lines += [
        "",
        "| rate | seed | method | candidate | macro_f1_mean | selected |",
        "|---:|---:|---|---:|---:|---|",
    ]
    for row in tuning_rows:
        lines.append(
            f"| 1:{row['rate']} | {row['seed']} | {row['method']} | {row['candidate']:g} | "
            f"{_fmt(row['macro_f1_mean'])} | {row['selected']} |"
        )

    lines += ["", "## Summary (macro-F1, mean over seeds)", ""]
    focus = 100 if 100 in rates else rates[-1]
    lines += [
        f"### Rate 1:{focus} (seed-mean macro-F1 per method x t)",
        "",
        "| t | " + " | ".join(METHODS) + " |",
        "|---:|" + "---:|" * len(METHODS),
    ]
    for budget in budgets:
        cells = [_fmt(_seed_mean_f1(results, focus, seeds, m, budget)) for m in METHODS]
        lines.append(f"| {budget} | " + " | ".join(cells) + " |")
    lines += ["", "### Other rates (seed-mean macro-F1, compact)", ""]
    for rate in rates:
        if rate == focus:
            continue
        lines += [
            f"#### 1:{rate}",
            "",
            "| t | " + " | ".join(METHODS) + " |",
            "|---:|" + "---:|" * len(METHODS),
        ]
        for budget in budgets:
            cells = [_fmt(_seed_mean_f1(results, rate, seeds, m, budget)) for m in METHODS]
            lines.append(f"| {budget} | " + " | ".join(cells) + " |")

    lines += ["", "## Summary CSV (all rows)", ""]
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

    lines += [
        "",
        "## SPRT",
        "",
        "| rate | seed | threshold | macro_f1 | accuracy | mean time | median time | "
        "undecided | n |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sprt_rows:
        lines.append(
            f"| 1:{row['rate']} | {row['seed']} | {row['threshold']:g} | {_fmt(row['macro_f1'])} | "
            f"{_fmt(row['accuracy'])} | {_fmt(row['mean_time_minutes'], 3)} | "
            f"{_fmt(row['median_time_minutes'], 3)} | {_fmt(row['undecided_share'], 3)} | "
            f"{row['n_episodes']} |"
        )

    lines += [
        "",
        "## First flow",
        "",
        "| rate | seed | scope | t | macro_f1 | accuracy | mean time | median time | "
        "undecided | n |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in first_flow_rows:
        t_text = "point" if np.isnan(row["t"]) else str(int(row["t"]))
        lines.append(
            f"| 1:{row['rate']} | {row['seed']} | {row['scope']} | {t_text} | "
            f"{_fmt(row['macro_f1'])} | {_fmt(row['accuracy'])} | "
            f"{_fmt(row['mean_time_minutes'], 3)} | {_fmt(row['median_time_minutes'], 3)} | "
            f"{_fmt(row['undecided_share'], 3)} | {row['n_episodes']} |"
        )

    lines += [
        "",
        "## Oracle bounds",
        "",
        "`*_macro` is the per-device macro average (mean over devices of the device's share "
        "of episodes), the version the oracle figure plots; `flow_available_pooled` is the "
        "pooled episode share.",
        "",
        "| rate | t | packet_measured | packet_measured_macro | packet_pred_A | "
        "packet_pred_A_macro | flow_available | flow_available_pooled | flow_available_macro | "
        "n | t_packet_mean | t_packet_median | packet_none | t_flow_mean | t_flow_median | "
        "flow_none |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in oracle_rows:
        lines.append(
            f"| 1:{row['rate']} | {row['t']} | {_fmt(row['packet_measured'])} | "
            f"{_fmt(row['packet_measured_macro'])} | {_fmt(row['packet_pred_A'])} | "
            f"{_fmt(row['packet_pred_A_macro'])} | {_fmt(row['flow_available'])} | "
            f"{_fmt(row['flow_available_pooled'])} | {_fmt(row['flow_available_macro'])} | "
            f"{row['n_episodes']} | "
            f"{_fmt(row['t_packet_mean_minutes'], 3)} | "
            f"{_fmt(row['t_packet_median_minutes'], 3)} | {_fmt(row['t_packet_none_share'], 3)} | "
            f"{_fmt(row['t_flow_mean_minutes'], 3)} | {_fmt(row['t_flow_median_minutes'], 3)} | "
            f"{_fmt(row['t_flow_none_share'], 3)} |"
        )

    lines += [
        "",
        "## T_0.9 (seed-mean F1 curve, log-t interpolation)",
        "",
        "| rate | method | T_0.9 (min) | reached |",
        "|---:|---|---:|---|",
    ]
    for row in t09_rows:
        value = _fmt(row["t09_minutes"], 3) if row["reached"] else "not reached"
        lines.append(f"| 1:{row['rate']} | {row['method']} | {value} | {row['reached']} |")

    lines += [
        "",
        "## Matched mean time (SPRT vs each method at the SPRT mean time)",
        "",
        "For every rate and SPRT threshold, every other method's macro-F1 and accuracy "
        "are read at the SPRT's own seed-mean time `m` (log-`t` interpolation on the "
        "budget grid; `clamped` marks an `m` outside the grid, where the endpoint value "
        "is reported). `delta` = SPRT minus the method.",
        "",
    ]
    for rate in rates:
        lines += [
            f"### Rate 1:{rate}",
            "",
            "| threshold | SPRT m (min) | method | F1 @ m | acc @ m | delta F1 | delta acc | "
            "clamped |",
            "|---:|---:|---|---:|---:|---:|---:|---|",
        ]
        for row in matched_time_rows:
            if row["rate"] != rate:
                continue
            lines.append(
                f"| {row['threshold']:g} | {_fmt(row['sprt_mean_time'], 3)} | {row['method']} | "
                f"{_fmt(row['f1_at_m'])} | {_fmt(row['acc_at_m'])} | {_fmt(row['delta_f1'], 4)} | "
                f"{_fmt(row['delta_acc'], 4)} | {row['clamped']} |"
            )
        lines.append("")

    lines += [
        "",
        "## Wilcoxon signed-rank (per-device recall, paired over devices, seed-mean)",
        "",
        "`k/n` counts the devices with a strictly positive difference `a - b` out of the "
        "paired devices; `n_tied` counts the exact ties. The `fixed@matched` rows compare "
        "SPRT with fixed at the SPRT's own mean time (per-device recall interpolated on "
        "log t), never with `fixed@30` alone.",
        "",
        "| rate | t | method_a | method_b | n_devices | k/n | n_tied | statistic | p_value | "
        "median_diff |",
        "|---:|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in wilcoxon_table:
        ties = int(row.get("n_tied", 0))
        improved = int(row.get("k_improved", 0))
        lines.append(
            f"| 1:{row['rate']} | {row['t']:g} | {row['method_a']} | {row['method_b']} | "
            f"{row['n_devices']} | {improved}/{row['n_devices']} | {ties} | "
            f"{_fmt(row['statistic'], 3)} | {_fmt(row['p_value'], 4)} | "
            f"{_fmt(row['median_difference'], 4)} |"
        )

    lines += [
        "",
        "## Reconciling SPRT T_0.9 with Phase 0",
        "",
        "Seed 0, the Phase 0 threshold grid " + str(PHASE0_THRESHOLDS) + ", rates 1:1 and "
        "1:100. Each row changes exactly one setting relative to the row above it; row 4 is "
        "the Task L setting and must reproduce the Task L SPRT T_0.9. `undecided` is the "
        "share still undecided at the cap for the operating threshold (the fastest "
        "threshold that reaches the target, else the highest-F1 one).",
        "",
        "| row | setting | rate | T_0.9 (min) | reached | n_episodes | undecided at cap | "
        "threshold |",
        "|---:|---|---:|---:|---|---:|---:|---:|",
    ]
    for row in t09_reconcile_rows:
        value = _fmt(row["t09_minutes"], 3) if row["reached"] else "not reached"
        lines.append(
            f"| {row['row']} | {row['label']} | 1:{row['rate']} | {value} | {row['reached']} | "
            f"{row['n_episodes']} | {_fmt(row['undecided_share'], 3)} | "
            f"{row['operating_threshold']:g} |"
        )
    lines += [
        "",
        "One plain sentence per row:",
        "",
    ]
    for config in T09_RECONCILE_ROWS:
        lines.append(f"- Row {config['row']} ({config['label']}): {config['change']}")
    task_l_sprt = {
        row["rate"]: row["t09_minutes"]
        for row in t09_rows
        if row["method"] == "sprt" and row["reached"]
    }
    row4 = {(row["rate"]): row["t09_minutes"] for row in t09_reconcile_rows if row["row"] == 4}
    lines += ["", "Task L SPRT T_0.9 (seed-mean, the value row 4 is checked against):"]
    for rate in sorted(row4):
        reference = task_l_sprt.get(rate, float("nan"))
        reproduced = row4[rate]
        lines.append(
            f"- 1:{rate}: Task L {_fmt(reference, 3)} min, row 4 (seed 0) "
            f"{_fmt(reproduced, 3)} min (diff {_fmt(abs(reference - reproduced), 3)} min)."
        )

    lines += ["", "## Task O condition", ""]
    for rate in rates:
        best = _best_accumulator(results, rate, seeds, best_at)
        lines += [
            f"### 1:{rate} (best accumulator = {best})",
            "",
            "| t | first_flow F1 | best accumulator F1 | difference |",
            "|---:|---:|---:|---:|",
        ]
        for budget in task_o_budgets:
            ff = _seed_mean_f1(results, rate, seeds, "first_flow", budget)
            acc = _seed_mean_f1(results, rate, seeds, best, budget)
            lines.append(f"| {budget} | {_fmt(ff)} | {_fmt(acc)} | {_fmt(ff - acc, 4)} |")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {path}")


if __name__ == "__main__":
    raise SystemExit(main())
