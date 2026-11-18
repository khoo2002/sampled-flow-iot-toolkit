#!/usr/bin/env python3
"""Round 5 (R5-1a): adaptive non-SPRT baselines on the Task L 7-day episodes.

Re-creates the Task L 7-day setup of ``scripts/run_accumulators.py main()``
exactly (same rates, seeds, Random Forest config with its ``n_jobs``, export
timing, episode grid every 10 min, 240-min cap, and the tuned EWMA/HMM
parameters read from ``results/final/accumulators/tuning.csv`` instead of
re-tuning), re-uses the Task L functions by import wherever they exist, and adds
the new rules ``first_k``, ``first_tau`` and the Saidi-style adaptive rule.

Per-episode decisions of every method are dumped to
``data/interim/final/round5/episodes_7day_r<rate>.parquet``; the new-method
summaries go to ``results/final/round5/``.

``--check-only`` runs the acceptance check only: it reproduces the Task L
``summary``/``sprt``/``first_flow`` CSVs, the seed-mean ``t09``/``matched_time``/
``wilcoxon`` CSVs and the Saidi adaptive rows for f = 0.01/0.1/0.5 to abs tol
1e-9 and exits 1 (without writing any result) when a value differs.

The setup glue mirrors ``run_accumulators.main``; the source line numbers quoted
in the comments refer to that file.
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
from iotdrift.data.labels import is_device_to_device, load_device_macs
from iotdrift.data.load import load_flows
from iotdrift.eval.accumulate import availability_frame, test_grid_bounds
from iotdrift.eval.accumulators import (
    MINUTE_MS,
    MISSING_LABEL,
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
from iotdrift.eval.round5 import (
    assemble_dump,
    first_k_episode,
    first_tau_episode,
    sprt_anytime,
)
from iotdrift.eval.saidi import build_signatures, episode_decisions, flow_items
from iotdrift.features.build import split_xy
from iotdrift.models.calibration import apply_temperature, fit_temperature, smooth
from iotdrift.models.train import (
    aligned_proba,
    build_model_configs,
    filter_to_label_set,
    fit_model,
)
from iotdrift.provenance import write_run_metadata
from iotdrift.splits.chrono import chronological_split

TOL = 1e-9
# The Saidi forced-at-budget decision uses a tiny fraction (any overlap).
SAIDI_FORCED_FRACTION = 1e-9


def _load_siblings() -> tuple[ModuleType, ModuleType]:
    """Import scripts/run_accumulators.py and scripts/run_saidi.py (not packages)."""
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import run_accumulators
    import run_saidi

    return run_accumulators, run_saidi


ra, rs = _load_siblings()


# --------------------------------------------------------------------------- #
# Per-episode method helpers
# --------------------------------------------------------------------------- #
def _episode_loop(
    test_index: dict[str, tuple[np.ndarray, np.ndarray]],
    proba: np.ndarray,
    label_set: list[str],
    episodes: pd.DataFrame,
    budgets_ms: list[int],
    cap_ms: int,
    method: str,
    param: Any,
) -> dict[str, Any]:
    """Run one adaptive rule (first_k / first_tau) over every episode of a rate.

    Returns a dump "point": ``method``, ``param``, ``pred`` (the point decision),
    ``time_min`` (decision time) and ``anytime`` (``{budget_minutes: labels}``).
    """
    devices = episodes["device"].to_numpy(dtype=object)
    starts = episodes["start_ms"].to_numpy(dtype="int64")
    n = len(episodes)
    pred = np.empty(n, dtype=object)
    times = np.empty(n, dtype=float)
    anytime = {int(b) // MINUTE_MS: np.empty(n, dtype=object) for b in budgets_ms}
    empty = (np.zeros(0, dtype="int64"), np.zeros(0, dtype="int64"))
    for i in range(n):
        device_times, rows = test_index.get(str(devices[i]), empty)
        if method == "first_k":
            label, time_min, per_budget = first_k_episode(
                device_times, rows, proba, label_set, int(starts[i]), cap_ms, int(param), budgets_ms
            )
        else:
            # ``param`` is tau in minutes; the rule works in milliseconds.
            label, time_min, per_budget = first_tau_episode(
                device_times,
                rows,
                proba,
                label_set,
                int(starts[i]),
                cap_ms,
                int(param) * MINUTE_MS,
                budgets_ms,
            )
        pred[i] = label
        times[i] = time_min
        for budget in budgets_ms:
            anytime[int(budget) // MINUTE_MS][i] = per_budget[int(budget)]
    return {"method": method, "param": param, "pred": pred, "time_min": times, "anytime": anytime}


def _prefix_by_device(
    test_index: dict[str, tuple[np.ndarray, np.ndarray]],
    logp: np.ndarray,
    n_classes: int,
) -> dict[str, np.ndarray]:
    """Per device: prefix sums of ``logp`` in availability order (SPRT scores)."""
    out: dict[str, np.ndarray] = {}
    for device, (_, rows) in test_index.items():
        prefix = np.zeros((len(rows) + 1, n_classes), dtype=float)
        np.cumsum(logp[rows], axis=0, out=prefix[1:])
        out[str(device)] = prefix
    return out


def _sprt_forced(
    test_index: dict[str, tuple[np.ndarray, np.ndarray]],
    prefix_by_device: dict[str, np.ndarray],
    label_set: list[str],
    episodes: pd.DataFrame,
    budgets_ms: list[int],
) -> dict[int, np.ndarray]:
    """Forced-at-budget SPRT labels (threshold-independent), keyed by minutes."""
    devices = episodes["device"].to_numpy(dtype=object)
    starts = episodes["start_ms"].to_numpy(dtype="int64")
    n = len(episodes)
    forced = {int(b) // MINUTE_MS: np.empty(n, dtype=object) for b in budgets_ms}
    empty_times = np.zeros(0, dtype="int64")
    empty_prefix = np.zeros((1, len(label_set)), dtype=float)
    for i in range(n):
        device_times, _ = test_index.get(str(devices[i]), (empty_times, empty_times))
        prefix = prefix_by_device.get(str(devices[i]), empty_prefix)
        labels = sprt_anytime(device_times, prefix, label_set, int(starts[i]), budgets_ms)
        for budget in budgets_ms:
            forced[int(budget) // MINUTE_MS][i] = labels[int(budget)]
    return forced


def _saidi_points(
    episodes: pd.DataFrame,
    test_index: dict[str, tuple[np.ndarray, np.ndarray]],
    test_label: pd.DataFrame,
    signatures: dict[str, frozenset],
    kinds: list[str],
    fractions: list[float],
    budgets_ms: list[int],
    cap_ms: int,
) -> dict[float, dict[str, Any]]:
    """Saidi adaptive decisions and forced-at-budget labels for one rate.

    Reuses the Saidi module (imported through ``run_saidi`` for its item-id
    encoding).  ``fractions`` includes the tiny forced fraction; the extra
    adaptive entry it creates is ignored by the caller.
    """
    items = flow_items(test_label, kinds)
    encoded_sig, encoded_flows = rs._encode(signatures, items)
    decisions = episode_decisions(
        episodes,
        test_index,
        encoded_flows,
        encoded_sig,
        budgets_ms,
        fractions,
        cap_ms,
    )
    out: dict[float, dict[str, Any]] = {}
    for f in fractions:
        if f == SAIDI_FORCED_FRACTION:
            continue
        own_time = decisions["adaptive_time_minutes"][f]
        own_pred = decisions["adaptive_pred"][f]
        anytime: dict[int, np.ndarray] = {}
        for b in budgets_ms:
            b_min = b // MINUTE_MS
            forced_labels = decisions["budget_pred"][b][SAIDI_FORCED_FRACTION]
            anytime[int(b_min)] = np.where(own_time <= b_min, own_pred, forced_labels)
        out[float(f)] = {
            "pred": own_pred,
            "time": own_time,
            "undecided": decisions["adaptive_undecided"][f],
            "anytime": anytime,
        }
    return out


def _adaptive_anytime(
    own_pred: np.ndarray,
    own_time_min: np.ndarray,
    forced: dict[int, np.ndarray],
    budgets: list[int],
) -> dict[int, np.ndarray]:
    """Anytime labels of an adaptive method: own decision once it has stopped.

    For every budget ``b`` the label is the method's own decision when its
    decision time has passed, otherwise the forced decision at ``b`` (the rule
    the capped SPRT and first_flow use at the cap).
    """
    own_pred = np.asarray(own_pred, dtype=object)
    own_time_min = np.asarray(own_time_min, dtype=float)
    out: dict[int, np.ndarray] = {}
    for b in budgets:
        forced_b = np.asarray(forced[int(b)], dtype=object)
        out[int(b)] = np.where(own_time_min <= float(b), own_pred, forced_b)
    return out


def _fixed_budget_points(
    fbe: dict[int, dict[str, np.ndarray]],
    hmm_pred: dict[int, np.ndarray],
    budgets: list[int],
    n_episodes: int,
) -> list[dict[str, Any]]:
    """Dump points for the fixed-budget methods (fixed/bayes/ewma/hmm)."""
    points: list[dict[str, Any]] = []
    for method in ("fixed", "bayes", "ewma"):
        anytime = {b: fbe[b][method] for b in budgets}
        for b in budgets:
            points.append(
                {
                    "method": method,
                    "param": str(b),
                    "pred": fbe[b][method],
                    "time_min": np.full(n_episodes, float(b)),
                    "anytime": anytime,
                }
            )
    hmm_anytime = {b: hmm_pred[b] for b in budgets}
    for b in budgets:
        points.append(
            {
                "method": "hmm",
                "param": str(b),
                "pred": hmm_pred[b],
                "time_min": np.full(n_episodes, float(b)),
                "anytime": hmm_anytime,
            }
        )
    return points


# --------------------------------------------------------------------------- #
# Scoring helpers for the new methods
# --------------------------------------------------------------------------- #
def _point_record(
    pred: np.ndarray,
    times: np.ndarray,
    undecided: np.ndarray,
    y_true: np.ndarray,
    label_set: list[str],
) -> dict[str, Any]:
    """Per-seed summary record of one adaptive method point."""
    score = score_labels(y_true, pred, label_set)
    return {
        "macro_f1": score["macro_f1"],
        "accuracy": score["accuracy"],
        "coverage": score["coverage"],
        "mean_time": float(np.mean(times)),
        "median_time": float(np.median(times)),
        "undecided_share": float(np.mean(undecided)),
        "recall": per_device_recall(y_true, pred),
    }


def _remember(
    new_points: dict[tuple[int, str, str], list[dict[str, Any]]],
    rate: int,
    method: str,
    param: str,
    point: dict[str, Any],
    y_true: np.ndarray,
    label_set: list[str],
    undecided: np.ndarray | None = None,
) -> None:
    """Append one seed's record for a new-method point.

    ``undecided`` is the method's own undecided flag; when omitted the episode
    is undecided exactly when it declared ``"none"`` (first_k / first_tau).
    """
    if undecided is None:
        undecided = np.asarray(point["pred"], dtype=object) == MISSING_LABEL
    record = _point_record(point["pred"], point["time_min"], undecided, y_true, label_set)
    new_points.setdefault((rate, method, param), []).append(record)


def _seed_mean_recall_records(records: list[dict[str, Any]]) -> dict[str, tuple[float, int]]:
    """Seed-mean per-device recall from per-seed records."""
    collected: dict[str, list[float]] = {}
    sizes: dict[str, int] = {}
    for record in records:
        for device, (value, count) in record["recall"].items():
            collected.setdefault(device, []).append(value)
            sizes[device] = count
    return {device: (float(np.mean(v)), sizes[device]) for device, v in collected.items()}


def _param_sort(param: str) -> tuple[int, float, str]:
    """Sort key that orders numeric params (2 before 10) then text."""
    try:
        return (0, float(param), param)
    except ValueError:
        return (1, 0.0, param)


def _new_summary_rows(
    new_points: dict[tuple[int, str, str], list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """One adaptive_7day row per new-method point (rate, method, param)."""
    rows: list[dict[str, Any]] = []
    for rate, method, param in sorted(
        new_points, key=lambda key: (key[0], key[1], _param_sort(key[2]))
    ):
        records = new_points[(rate, method, param)]
        rows.append(
            {
                "rate": rate,
                "method": method,
                "param": param,
                "macro_f1": float(np.mean([r["macro_f1"] for r in records])),
                "accuracy": float(np.mean([r["accuracy"] for r in records])),
                "mean_time_minutes": float(np.mean([r["mean_time"] for r in records])),
                "median_time_minutes": float(np.mean([r["median_time"] for r in records])),
                "undecided_share": float(np.mean([r["undecided_share"] for r in records])),
                "n_episodes": len(records),
            }
        )
    return rows


def _sprt_curve(
    results: dict[int, dict[int, dict[str, Any]]],
    rate: int,
    seeds: list[int],
    thresholds: list[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Seed-mean SPRT (mean time, macro-F1, accuracy) per threshold."""
    times = np.array(
        [
            float(np.mean([results[rate][s]["sprt"][t]["mean_time_minutes"] for s in seeds]))
            for t in thresholds
        ]
    )
    f1 = np.array(
        [
            float(np.mean([results[rate][s]["sprt"][t]["macro_f1"] for s in seeds]))
            for t in thresholds
        ]
    )
    acc = np.array(
        [
            float(np.mean([results[rate][s]["sprt"][t]["accuracy"] for s in seeds]))
            for t in thresholds
        ]
    )
    return times, f1, acc


def _matched_time_rows(
    new_points: dict[tuple[int, str, str], list[dict[str, Any]]],
    results: dict[int, dict[int, dict[str, Any]]],
    rates: list[int],
    seeds: list[int],
    thresholds: list[float],
) -> list[dict[str, Any]]:
    """SPRT read at each new-method point's own seed-mean decision time."""
    rows: list[dict[str, Any]] = []
    for rate in rates:
        curve_t, curve_f1, curve_acc = _sprt_curve(results, rate, seeds, thresholds)
        for r, method, param in sorted(
            new_points, key=lambda key: (key[0], key[1], _param_sort(key[2]))
        ):
            if r != rate:
                continue
            records = new_points[(rate, method, param)]
            m = float(np.mean([r_["mean_time"] for r_ in records]))
            method_f1 = float(np.mean([r_["macro_f1"] for r_ in records]))
            method_acc = float(np.mean([r_["accuracy"] for r_ in records]))
            f1_at, clamp_f1 = interp_at_time(curve_t, curve_f1, m)
            acc_at, clamp_acc = interp_at_time(curve_t, curve_acc, m)
            rows.append(
                {
                    "rate": rate,
                    "method": method,
                    "param": param,
                    "mean_time_minutes": m,
                    "macro_f1": method_f1,
                    "accuracy": method_acc,
                    "sprt_f1_at_m": f1_at,
                    "sprt_acc_at_m": acc_at,
                    "delta_f1": method_f1 - f1_at,
                    "delta_acc": method_acc - acc_at,
                    "clamped": bool(clamp_f1 or clamp_acc),
                }
            )
    return rows


def _matched_wilcoxon_rows(
    new_points: dict[tuple[int, str, str], list[dict[str, Any]]],
    results: dict[int, dict[int, dict[str, Any]]],
    rates: list[int],
    seeds: list[int],
    thresholds: list[float],
) -> list[dict[str, Any]]:
    """Per-device Wilcoxon of each new-method point vs SPRT at matched time."""
    rows: list[dict[str, Any]] = []
    for rate in rates:
        curve_t, _, _ = _sprt_curve(results, rate, seeds, thresholds)
        sprt_recall = [ra._seed_mean_sprt(results, rate, seeds, t)[2] for t in thresholds]
        for r, method, param in sorted(
            new_points, key=lambda key: (key[0], key[1], _param_sort(key[2]))
        ):
            if r != rate:
                continue
            records = new_points[(rate, method, param)]
            m = float(np.mean([r_["mean_time"] for r_ in records]))
            method_recall = _seed_mean_recall_records(records)
            sprt_at: dict[str, tuple[float, int]] = {}
            for device, (_, count) in method_recall.items():
                values = [
                    sprt_recall[i].get(device, (float("nan"), 0))[0] for i in range(len(thresholds))
                ]
                finite = [i for i in range(len(thresholds)) if not np.isnan(values[i])]
                if not finite:
                    continue
                xs = [curve_t[i] for i in finite]
                ys = [values[i] for i in finite]
                value, _ = interp_at_time(xs, ys, m)
                sprt_at[device] = (value, count)
            if method_recall and sprt_at:
                row = wilcoxon_rows(
                    method_recall, sprt_at, rate, m, f"{method}@{param}", "sprt@matched"
                )
                row["method"] = method
                row["param"] = param
                rows.append(row)
    return rows


def _saidi_adaptive_rows(
    saidi_results: dict[int, dict[float, dict[str, Any]]],
    fractions: list[float],
    y_true: np.ndarray,
    label_set: list[str],
) -> list[dict[str, Any]]:
    """adaptive-format Saidi rows (arm main) for the acceptance check."""
    rows: list[dict[str, Any]] = []
    for rate in sorted(saidi_results):
        for f in fractions:
            cell = saidi_results[rate][f]
            score = score_labels(y_true, cell["pred"], label_set)
            rows.append(
                {
                    "arm": "main",
                    "rate": rate,
                    "f": f,
                    "macro_f1": score["macro_f1"],
                    "accuracy": score["accuracy"],
                    "mean_time_min": float(np.mean(cell["time"])),
                    "median_time_min": float(np.median(cell["time"])),
                    "undecided_share": float(np.mean(cell["undecided"])),
                }
            )
    return rows


# --------------------------------------------------------------------------- #
# Acceptance check
# --------------------------------------------------------------------------- #
def _canonical_keys(frame: pd.DataFrame, keys: list[str]) -> pd.Series:
    """String keys so a produced and a reference frame align (NaN -> 'nan')."""
    parts: list[pd.Series] = []
    for key in keys:
        column = frame[key]
        if pd.api.types.is_numeric_dtype(column):
            values = pd.to_numeric(column, errors="coerce").astype(float).round(9)
            parts.append(values.map(lambda v: "nan" if np.isnan(v) else f"{v:.9f}"))
        else:
            parts.append(column.astype(str))
    return pd.concat(parts, axis=1).agg("|".join, axis=1)


def _diff_column(produced: np.ndarray, reference: np.ndarray) -> tuple[float, bool]:
    """Max abs diff and whether a NaN appears on one side only."""
    a = np.asarray(produced, dtype=float)
    b = np.asarray(reference, dtype=float)
    both_nan = np.isnan(a) & np.isnan(b)
    diff = np.abs(a - b)
    diff[both_nan] = 0.0
    mismatch = bool(np.isnan(diff).any())
    finite = diff[~np.isnan(diff)]
    return (float(finite.max()) if finite.size else 0.0), mismatch


def _compare_file(
    name: str,
    produced: pd.DataFrame,
    reference_path: Path,
    keys: list[str],
    value_columns: list[str],
    tol: float,
) -> dict[str, Any]:
    """Compare a produced frame with a reference CSV on shared keys."""
    result: dict[str, Any] = {
        "name": name,
        "rows": 0,
        "max_abs_diff": 0.0,
        "status": "ok",
        "detail": "",
    }
    if not reference_path.exists():
        result["status"] = "missing"
        result["detail"] = str(reference_path)
        return result
    reference = pd.read_csv(reference_path)
    prod_keys = _canonical_keys(produced, keys)
    ref_keys = _canonical_keys(reference, keys)
    merged = produced.assign(_key=prod_keys).merge(
        reference.assign(_key=ref_keys), on="_key", suffixes=("_p", "_r"), how="inner"
    )
    result["rows"] = int(len(merged))
    absent = set(prod_keys) - set(ref_keys)
    details: list[str] = []
    if absent:
        result["status"] = "missing-rows"
        details.append(f"{len(absent)} produced rows absent from {reference_path.name}")
    worst = 0.0
    for column in value_columns:
        value, mismatch = _diff_column(merged[f"{column}_p"], merged[f"{column}_r"])
        if mismatch:
            result["status"] = "mismatch"
            details.append(f"{column}: NaN mismatch")
        worst = max(worst, value)
        if value > tol:
            result["status"] = "mismatch"
            details.append(f"{column}: {value:.3e}")
    result["max_abs_diff"] = worst
    result["detail"] = "; ".join(details)
    return result


def _print_acceptance(checks: list[dict[str, Any]], tol: float) -> bool:
    """Print the per-file max|diff| table; True when every file is within tol."""
    print(f"\nacceptance (abs tol {tol:g})")
    print(f"{'file':<22} {'rows':>8} {'max|diff|':>12}  status")
    ok = True
    for check in checks:
        if check["status"] != "ok":
            ok = False
        diff = f"{check['max_abs_diff']:>12.3e}"
        print(f"{check['name']:<22} {check['rows']:>8} {diff}  {check['status']}")
        if check["detail"]:
            print(f"{'':<22} {check['detail']}")
    return ok


def _acceptance(
    root: Path,
    acc_cfg: dict[str, Any],
    cfg: dict[str, Any],
    results: dict[int, dict[int, dict[str, Any]]],
    saidi_frame: pd.DataFrame,
    rates: list[int],
    seeds: list[int],
    budgets: list[int],
    thresholds: list[float],
    full_grid: bool,
    tol: float,
) -> list[dict[str, Any]]:
    """Reproduce every Task L CSV (and the Saidi adaptive rows) to abs tol."""
    output = acc_cfg["output"]
    checks: list[dict[str, Any]] = []
    summary = pd.DataFrame(ra._summary_rows(results, rates, seeds, budgets))
    checks.append(
        _compare_file(
            "summary.csv",
            summary,
            ra._resolve(root, output["summary_csv"]),
            ["rate", "seed", "method", "t"],
            ["macro_f1", "accuracy", "coverage", "n_episodes"],
            tol,
        )
    )
    sprt = pd.DataFrame(ra._sprt_rows(results, rates, seeds, thresholds))
    checks.append(
        _compare_file(
            "sprt.csv",
            sprt,
            ra._resolve(root, output["sprt_csv"]),
            ["rate", "seed", "threshold"],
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
    first_flow_frame = pd.DataFrame(ra._first_flow_rows(results, rates, seeds, budgets))
    checks.append(
        _compare_file(
            "first_flow.csv",
            first_flow_frame,
            ra._resolve(root, output["first_flow_csv"]),
            ["rate", "seed", "scope", "t"],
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
    checks.append(
        _compare_file(
            "saidi_adaptive.csv",
            saidi_frame,
            ra._resolve(root, cfg["saidi_adaptive_csv"]),
            ["arm", "rate", "f"],
            ["macro_f1", "accuracy", "mean_time_min", "median_time_min", "undecided_share"],
            tol,
        )
    )
    if not full_grid:
        print("acceptance: seed-mean files skipped (partial rate/seed grid)")
        return checks
    t09 = pd.DataFrame(
        ra._t09_rows(results, rates, seeds, budgets, thresholds, float(acc_cfg["t09_target"]))
    )
    checks.append(
        _compare_file(
            "t09.csv",
            t09,
            ra._resolve(root, output["t09_csv"]),
            ["rate", "method"],
            ["t09_minutes", "reached"],
            tol,
        )
    )
    matched = pd.DataFrame(ra._matched_time_rows(results, rates, seeds, budgets, thresholds))
    checks.append(
        _compare_file(
            "matched_time.csv",
            matched,
            ra._resolve(root, output["matched_time_csv"]),
            ["rate", "threshold", "method"],
            [
                "sprt_mean_time",
                "sprt_f1",
                "sprt_acc",
                "f1_at_m",
                "acc_at_m",
                "delta_f1",
                "delta_acc",
            ],
            tol,
        )
    )
    wilcoxon_budgets = [int(b) for b in acc_cfg["wilcoxon"]["budgets_minutes"]]
    best_at = int(acc_cfg["wilcoxon"]["best_at_minutes"])
    wilcoxon_table = ra._wilcoxon_table(results, rates, seeds, wilcoxon_budgets, best_at)
    wilcoxon_table += ra._sprt_matched_wilcoxon_rows(results, rates, seeds, budgets, thresholds)
    checks.append(
        _compare_file(
            "wilcoxon.csv",
            pd.DataFrame(wilcoxon_table),
            ra._resolve(root, output["wilcoxon_csv"]),
            ["rate", "t", "method_a", "method_b"],
            ["n_devices", "statistic", "p_value", "median_difference", "k_improved", "n_tied"],
            tol,
        )
    )
    return checks


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    """CLI entry point for the Round 5 R5-1a episode run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/round5_episodes.yaml")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--rates", type=int, nargs="+", default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    args = parser.parse_args()

    started = time.perf_counter()
    cfg_path = Path(args.config).resolve()
    root = ra._project_root(cfg_path)
    cfg = ra._load_yaml(cfg_path)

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

    # --- Task L settings (run_accumulators.main lines 344-371) ---------------
    cfg_rates = [int(r) for r in acc_cfg["rates"]]
    cfg_seeds = [int(s) for s in acc_cfg["seeds"]]
    rates = [int(r) for r in (args.rates or cfg_rates)]
    seeds = [int(s) for s in (args.seeds or cfg_seeds)]
    full_grid = rates == cfg_rates and seeds == cfg_seeds
    model = str(acc_cfg["model"])
    model_cfg = build_model_configs([model], baseline_cfg["models"])[model]
    step_minutes = int(acc_cfg["step_minutes"])
    step_ms = step_minutes * MINUTE_MS
    episode_every = int(acc_cfg["episode_every_minutes"])
    cap_minutes = int(acc_cfg["cap_minutes"])
    cap_ms = cap_minutes * MINUTE_MS
    budgets = [int(b) for b in acc_cfg["budgets_minutes"]]
    budgets_ms = [b * MINUTE_MS for b in budgets]
    eps = float(acc_cfg["smoothing_eps"])
    bounds = tuple(acc_cfg["temperature_bounds"])
    cal_days = [str(day) for day in acc_cfg["calibration"]["days"]]
    aux_exclude_days = [str(day) for day in acc_cfg["calibration"]["aux_exclude_days"]]
    sens_day = str(acc_cfg["calibration"]["sensitivity_day"])
    thresholds = [float(t) for t in acc_cfg["sprt"]["thresholds"]]

    use_src_port = bool(windows_cfg.get("use_src_port", True))
    exclude_features = () if use_src_port else ("src_port",)
    categorical_features = [str(c) for c in baseline_cfg["categorical_features"]]
    max_train_rows = int(baseline_cfg["max_train_rows_per_class"])
    drop_d2d = bool(baseline_cfg.get("drop_device_to_device", False))

    # --- Round 5 settings ---------------------------------------------------
    first_k_ks = [int(k) for k in cfg["first_k"]]
    first_tau_minutes = [int(t) for t in cfg["first_tau_minutes"]]
    saidi_fractions = [float(f) for f in cfg["saidi_fractions"]]
    saidi_arm = dict(cfg["saidi_arm"])
    output_dir = ra._resolve(root, cfg["output_dir"])
    dump_dir = ra._resolve(root, cfg["dump_dir"])
    dump_prefix = str(cfg["dump_prefix"])

    # --- flows, label set, chronological splits (run_accumulators.main 379-413)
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

    chrono_splits: dict[int, dict[str, pd.DataFrame]] = {}
    for rate in sorted(set(rates) | {reference_rate}):
        splits, _ = chronological_split(get_flows(rate), split_cfg)
        splits, _ = filter_to_label_set(splits, label_set)
        chrono_splits[rate] = splits

    idle_timeout_ms = int(float(data_config.flows["idle_timeout_s"]) * 1000)

    # --- episodes (test grid, export timing; run_accumulators.main 415-421) --
    grid_start, grid_len = test_grid_bounds(test_days, step_ms)
    grid_end_ms = (grid_start + grid_len) * step_ms
    cand_ms = ra._starts_on_grid(grid_start, grid_len, episode_every, step_ms)
    avail_rate1 = availability_frame(chrono_splits[reference_rate]["test"], idle_timeout_ms)
    episodes = build_episodes(
        cand_ms, ra._device_times(avail_rate1, "avail_ms"), cap_ms, grid_end_ms
    )
    y_true = episodes["device"].to_numpy(dtype=object)
    episode_ids = np.arange(len(episodes), dtype="int64")

    # --- tuned EWMA half-life / HMM eps (read from tuning.csv, not re-tuned) --
    tuning_path = ra._resolve(root, acc_cfg["output"]["tuning_csv"])
    if not tuning_path.exists():
        raise SystemExit(f"missing {tuning_path}; run the Task L run first")
    tuning_df = pd.read_csv(tuning_path)
    selected = tuning_df[tuning_df["selected"]]
    tuned = {
        (int(row.rate), int(row.seed), str(row.method)): float(row.candidate)
        for row in selected.itertuples()
    }
    for rate in rates:
        for seed in seeds:
            for method in ("ewma", "hmm"):
                if (rate, seed, method) not in tuned:
                    raise SystemExit(
                        f"tuning.csv: no selected {method} for rate {rate} seed {seed}"
                    )

    # --- Saidi signatures (main arm, rate-1 training split) ------------------
    kinds = [str(k) for k in saidi_arm["kinds"]]
    drop_shared = bool(saidi_arm["drop_shared"])
    signature_rate = int(saidi_arm["signature_rate"])
    signatures = build_signatures(
        chrono_splits[signature_rate]["train"], label_set, kinds, drop_shared
    )
    saidi_fraction_list = [*saidi_fractions, SAIDI_FORCED_FRACTION]

    # --- per-seed models and decisions --------------------------------------
    results: dict[int, dict[int, dict[str, Any]]] = {}
    new_points: dict[tuple[int, str, str], list[dict[str, Any]]] = {}
    dump_frames: dict[int, list[pd.DataFrame]] = {rate: [] for rate in rates}
    saidi_results: dict[int, dict[float, dict[str, Any]]] = {}

    for rate in rates:
        splits = chrono_splits[rate]
        test_label = splits["test"]
        avail_test = availability_frame(test_label, idle_timeout_ms)
        test_index = episode_flow_index(
            avail_test["device"].to_numpy(dtype=object),
            avail_test["avail_ms"].to_numpy(dtype="int64"),
        )
        saidi_results[rate] = _saidi_points(
            episodes,
            test_index,
            test_label,
            signatures,
            kinds,
            saidi_fraction_list,
            budgets_ms,
            cap_ms,
        )
        results[rate] = {}
        for seed in tqdm(seeds, desc=f"rate {rate}", unit="seed"):
            # Main model on the train split, auxiliary model without the cal days
            # (run_accumulators.main lines 464-484).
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
            # Main tau on the calibration days with the auxiliary model
            # (run_accumulators.main lines 486-494).
            cal_flows = get_flows(rate)
            cal_flows = cal_flows[
                cal_flows["day"].isin(cal_days) & cal_flows["device"].isin(label_set)
            ].reset_index(drop=True)
            X_cal, y_cal = split_xy(cal_flows, label_set, exclude=exclude_features)
            proba_cal = aligned_proba(pipeline_aux, X_cal, label_set)
            y_cal_idx = np.array([label_set.index(str(device)) for device in y_cal])
            tau_main = fit_temperature(smooth(proba_cal, eps), y_cal_idx, bounds)
            # Sensitivity tau: main model on 2016-11-22 (run_accumulators 496-501).
            val_day = splits["val"][splits["val"]["day"] == sens_day].reset_index(drop=True)
            X_val, y_val = split_xy(val_day, label_set, exclude=exclude_features)
            proba_val = aligned_proba(pipeline, X_val, label_set)
            y_val_idx = np.array([label_set.index(str(device)) for device in y_val])
            tau_sens = fit_temperature(smooth(proba_val, eps), y_val_idx, bounds)
            # Test probabilities (main model; run_accumulators.main 503-511).
            X_test, y_test = split_xy(test_label, label_set, exclude=exclude_features)
            proba = aligned_proba(pipeline, X_test, label_set)
            y_test_idx = np.array([label_set.index(str(device)) for device in y_test])
            raw = smooth(proba, eps)
            scaled_main = apply_temperature(raw, tau_main)
            logp_raw = np.log(raw)

            # --- decisions (run_accumulators.main lines 522-572) -------------
            best_h = tuned[(rate, seed, "ewma")]
            best_eps = tuned[(rate, seed, "hmm")]
            fbe_ms = fixed_bayes_ewma(
                episodes, test_index, raw, logp_raw, label_set, budgets_ms, best_h
            )
            fbe = {b // MINUTE_MS: value for b, value in fbe_ms.items()}
            hmm_ms = ra._hmm_predictions(
                episodes, test_index, scaled_main, budgets_ms, best_eps, label_set
            )
            hmm_pred = {b // MINUTE_MS: value for b, value in hmm_ms.items()}
            ff = first_flow(episodes, test_index, raw, label_set, budgets_ms, cap_ms)
            ff["budget_pred"] = {b // MINUTE_MS: v for b, v in ff["budget_pred"].items()}
            spr = sprt_capped(episodes, test_index, logp_raw, label_set, thresholds, cap_minutes)

            scores: dict[str, dict[Any, dict[str, float]]] = {m: {} for m in ra.METHODS}
            per_device: dict[str, dict[Any, dict[str, tuple[float, int]]]] = {
                m: {} for m in ra.METHODS
            }
            none_share: dict[str, dict[Any, dict[str, float]]] = {m: {} for m in ra.METHODS}
            for budget in budgets:
                for method in ("fixed", "bayes", "ewma"):
                    pred = fbe[budget][method]
                    scores[method][budget] = score_labels(y_true, pred, label_set)
                    per_device[method][budget] = per_device_recall(y_true, pred)
                    none_share[method][budget] = ra._none_share_by_device(y_true, pred)
                for method, pred in (
                    ("hmm", hmm_pred[budget]),
                    ("first_flow", ff["budget_pred"][budget]),
                ):
                    scores[method][budget] = score_labels(y_true, pred, label_set)
                    per_device[method][budget] = per_device_recall(y_true, pred)
                    none_share[method][budget] = ra._none_share_by_device(y_true, pred)

            first_flow_point = {
                **score_labels(y_true, ff["point_pred"], label_set),
                "mean_time_minutes": float(np.mean(ff["point_time_minutes"])),
                "median_time_minutes": float(np.median(ff["point_time_minutes"])),
                "undecided_share": float(np.mean(ff["point_undecided"])),
                "n_episodes": int(len(y_true)),
            }
            first_flow_point_per_device = ra._per_device_stats(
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
                    "per_device_time": ra._per_device_stats(y_true, times, undecided.astype(float)),
                }

            results[rate][seed] = {
                "tau_main": tau_main,
                "tau_sens": tau_sens,
                "n_test": int(len(y_test_idx)),
                "tuning": {
                    "ewma": {"best": best_h, "grid": []},
                    "hmm": {"best": best_eps, "grid": []},
                },
                "scores": scores,
                "per_device": per_device,
                "none_share": none_share,
                "first_flow_point": first_flow_point,
                "first_flow_point_per_device": first_flow_point_per_device,
                "sprt": sprt,
            }
            tqdm.write(
                f"rate=1:{rate} seed={seed} tau_main={tau_main:.3f} h={best_h:g} "
                f"eps={best_eps:g} first_flow={first_flow_point['macro_f1']:.4f}"
            )

            # --- new methods (R5-1a) -----------------------------------------
            first_k_points: dict[int, dict[str, Any]] = {}
            for k in first_k_ks:
                point = _episode_loop(
                    test_index, raw, label_set, episodes, budgets_ms, cap_ms, "first_k", k
                )
                first_k_points[k] = point
                _remember(new_points, rate, "first_k", str(k), point, y_true, label_set)
            first_tau_points: dict[int, dict[str, Any]] = {}
            for tau in first_tau_minutes:
                point = _episode_loop(
                    test_index, raw, label_set, episodes, budgets_ms, cap_ms, "first_tau", tau
                )
                first_tau_points[tau] = point
                _remember(new_points, rate, "first_tau", str(tau), point, y_true, label_set)
            if seed == seeds[0]:
                for f in saidi_fractions:
                    cell = saidi_results[rate][f]
                    _remember(
                        new_points,
                        rate,
                        "saidi",
                        f"{f:g}",
                        {"pred": cell["pred"], "time_min": cell["time"]},
                        y_true,
                        label_set,
                        undecided=cell["undecided"],
                    )

            # --- per-episode dump (skipped by --check-only) -------------------
            if not args.check_only:
                points_for_dump = _fixed_budget_points(fbe, hmm_pred, budgets, len(episodes))
                points_for_dump.append(
                    {
                        "method": "first_flow",
                        "param": "point",
                        "pred": ff["point_pred"],
                        "time_min": ff["point_time_minutes"],
                        "anytime": _adaptive_anytime(
                            ff["point_pred"], ff["point_time_minutes"], ff["budget_pred"], budgets
                        ),
                    }
                )
                forced = _sprt_forced(
                    test_index,
                    _prefix_by_device(test_index, logp_raw, len(label_set)),
                    label_set,
                    episodes,
                    budgets_ms,
                )
                for threshold in thresholds:
                    points_for_dump.append(
                        {
                            "method": "sprt",
                            "param": f"{threshold:g}",
                            "pred": spr[threshold]["y_pred"],
                            "time_min": spr[threshold]["time_minutes"],
                            "anytime": _adaptive_anytime(
                                spr[threshold]["y_pred"],
                                spr[threshold]["time_minutes"],
                                forced,
                                budgets,
                            ),
                        }
                    )
                points_for_dump.extend(first_k_points.values())
                points_for_dump.extend(first_tau_points.values())
                if seed == seeds[0]:
                    for f in saidi_fractions:
                        cell = saidi_results[rate][f]
                        points_for_dump.append(
                            {
                                "method": "saidi",
                                "param": f"{f:g}",
                                "pred": cell["pred"],
                                "time_min": cell["time"],
                                "anytime": cell["anytime"],
                            }
                        )
                dump_frames[rate].append(
                    assemble_dump(
                        rate,
                        seed,
                        episodes["device"].to_numpy(dtype=object),
                        episode_ids,
                        points_for_dump,
                        budgets,
                    )
                )
        print(f"[timing] rate 1:{rate} done: {time.perf_counter() - started:.1f} s", flush=True)

    # --- acceptance (must pass before anything is written) -------------------
    saidi_frame = pd.DataFrame(
        _saidi_adaptive_rows(saidi_results, saidi_fractions, y_true, label_set)
    )
    checks = _acceptance(
        root, acc_cfg, cfg, results, saidi_frame, rates, seeds, budgets, thresholds, full_grid, TOL
    )
    passed = _print_acceptance(checks, TOL)
    print(f"elapsed: {time.perf_counter() - started:.1f} s")
    if not passed:
        print("acceptance FAILED; nothing written")
        return 1
    if args.check_only:
        print("acceptance passed; --check-only so nothing written")
        return 0

    # --- new-method summaries -----------------------------------------------
    adaptive_rows = _new_summary_rows(new_points)
    adaptive_csv = output_dir / cfg["outputs"]["adaptive_csv"]
    ra._write_csv(adaptive_rows, adaptive_csv)
    ra._write_csv(
        _matched_time_rows(new_points, results, rates, seeds, thresholds),
        output_dir / cfg["outputs"]["matched_time_csv"],
    )
    ra._write_csv(
        _matched_wilcoxon_rows(new_points, results, rates, seeds, thresholds),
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
            acc_cfg_path,
            windows_cfg_path,
            data_cfg_path,
            baseline_cfg_path,
            split_cfg_path,
        ],
        seeds=seeds,
        extra={
            "rates": rates,
            "budgets_minutes": budgets,
            "cap_minutes": cap_minutes,
            "episode_every_minutes": episode_every,
            "first_k": first_k_ks,
            "first_tau_minutes": first_tau_minutes,
            "saidi_fractions": saidi_fractions,
            "window_rule": "export",
            "label_set": label_set,
        },
    )
    print(f"Wrote {meta_path}")
    print(f"elapsed: {time.perf_counter() - started:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
