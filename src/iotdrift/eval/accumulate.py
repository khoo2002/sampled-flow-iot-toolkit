"""Evidence-accumulation decision rules for the P0-2 go/no-go test.

Five rules are compared on the SAME 1:1 test universe (the Round 2 test split
after the session-boundary drop, restricted to the label set):

1. ``fixed``     -- the Round 2 non-overlapping ``H``-minute windows (mean of
                    the raw flow probabilities, scored with ``score_windows``).
2. ``sliding``   -- a decision every minute, mean raw probability over the
                    flows of the device in ``[t - H + 1, t]``.
3. ``bayes``     -- a decision every minute, arg-max of the summed *calibrated*
                    log-probabilities over the same window.
4. ``bayes_raw`` -- the same as ``bayes`` with ``tau = 1`` (smoothing only).
5. ``sprt``      -- sequential stopping from episode starts every 10 minutes.

``device`` is the host key and the ground-truth label; it is **never** a
feature.  Only ``device`` and ``flow_start_ms`` are read from the flow frame.
Flow time uses the start rule (``flow_start_ms``).

The sliding and Bayesian decisions are vectorised with prefix sums over the
minute grid (a rolling-window difference), so there is no Python loop over
minutes.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from iotdrift.eval.windows import score_windows, window_predictions

MISSING_LABEL = "none"
MINUTE_MS = 60_000


# --------------------------------------------------------------------------- #
# Minute grid
# --------------------------------------------------------------------------- #
def minute_bins(df: pd.DataFrame, step_ms: int = MINUTE_MS) -> np.ndarray:
    """Return ``flow_start_ms // step_ms`` for every flow.

    Only ``flow_start_ms`` is read; the device column is never used here.  With
    the default ``step_ms`` the bin is a minute, as the task specifies.
    """
    return (np.asarray(df["flow_start_ms"], dtype="int64") // int(step_ms)).astype("int64")


def test_grid_bounds(test_days: list[str], step_ms: int = MINUTE_MS) -> tuple[int, int]:
    """Return ``(start, length)`` of the grid covering whole test days (UTC).

    ``start`` is the first bin index and ``length`` the number of bins, so the
    grid is ``start .. start + length - 1``.
    """
    first = dt.date.fromisoformat(str(test_days[0]))
    last = dt.date.fromisoformat(str(test_days[-1]))
    start = dt.datetime(first.year, first.month, first.day, tzinfo=dt.UTC)
    end = dt.datetime(last.year, last.month, last.day, tzinfo=dt.UTC) + dt.timedelta(days=1)
    start_bin = (int(start.timestamp() * 1000)) // int(step_ms)
    end_bin = (int(end.timestamp() * 1000)) // int(step_ms)
    return start_bin, end_bin - start_bin


def per_device_minute_totals(
    df: pd.DataFrame,
    values: np.ndarray,
    grid_start: int,
    grid_len: int,
    step_ms: int = MINUTE_MS,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Sum ``values`` onto a per-device grid. Returns ``{device: (counts, sums)}``.

    ``values`` is an ``(n, K)`` matrix aligned with the rows of ``df`` (a raw
    probability matrix or a log-probability matrix).  Rows whose bin falls
    outside the grid are dropped.  ``counts`` is ``[grid_len]`` and ``sums`` is
    ``[grid_len, K]``.  Only ``device`` and ``flow_start_ms`` are read.
    """
    values = np.asarray(values, dtype=float)
    devices = np.asarray(df["device"], dtype=object)
    bins = minute_bins(df, step_ms)
    offsets = bins - int(grid_start)
    inside = (offsets >= 0) & (offsets < int(grid_len))

    uniq, inverse = np.unique(devices, return_inverse=True)
    sums = np.zeros((len(uniq), int(grid_len), values.shape[1]), dtype=float)
    counts = np.zeros((len(uniq), int(grid_len)), dtype=float)
    rows = np.flatnonzero(inside)
    if len(rows):
        np.add.at(sums, (inverse[rows], offsets[rows]), values[rows])
        np.add.at(counts, (inverse[rows], offsets[rows]), 1.0)
    return {str(device): (counts[index], sums[index]) for index, device in enumerate(uniq)}


def per_device_minute_counts(
    df: pd.DataFrame,
    grid_start: int,
    grid_len: int,
    step_ms: int = MINUTE_MS,
) -> dict[str, np.ndarray]:
    """Return ``{device: per-bin flow counts}`` for the 1:1 universe presence."""
    devices = np.asarray(df["device"], dtype=object)
    bins = minute_bins(df, step_ms)
    offsets = bins - int(grid_start)
    inside = (offsets >= 0) & (offsets < int(grid_len))

    uniq, inverse = np.unique(devices, return_inverse=True)
    counts = np.zeros((len(uniq), int(grid_len)), dtype=float)
    rows = np.flatnonzero(inside)
    if len(rows):
        np.add.at(counts, (inverse[rows], offsets[rows]), 1.0)
    return {str(device): counts[index] for index, device in enumerate(uniq)}


def window_sums(values: np.ndarray, horizon: int) -> np.ndarray:
    """Sum ``values`` over the last ``horizon`` bins at every bin.

    ``values`` is ``[grid_len]`` or ``[grid_len, K]``; the result has the same
    shape.  Bins before the grid start contribute nothing.  A prefix-sum
    difference makes this a single vectorised operation.
    """
    horizon = int(horizon)
    prefix = np.concatenate([np.zeros_like(values[:1]), np.cumsum(values, axis=0)], axis=0)
    starts = np.maximum(np.arange(values.shape[0]) - horizon + 1, 0)
    return prefix[1:] - prefix[starts]


def _argmax_labels(scores: np.ndarray, counts: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Class with the highest score per row; ``none`` where there is no flow."""
    scores = np.asarray(scores, dtype=float)
    counts = np.asarray(counts, dtype=float)
    labels = classes[scores.argmax(axis=1)]
    return np.where(counts > 0, labels, MISSING_LABEL).astype(object)


# --------------------------------------------------------------------------- #
# Sliding mean, Bayesian sum and raw Bayesian sum
# --------------------------------------------------------------------------- #
def sliding_bayes_predictions(
    test_df: pd.DataFrame,
    proba: np.ndarray,
    logp: np.ndarray,
    logp_raw: np.ndarray,
    classes: list[str],
    universe_counts: dict[str, np.ndarray],
    grid_start: int,
    grid_len: int,
    horizons: list[int],
    step_ms: int = MINUTE_MS,
) -> dict[str, dict[int, np.ndarray]]:
    """Predict sliding / Bayesian / raw-Bayesian labels per horizon.

    ``test_df`` holds the rate-N test flows in the same row order as ``proba``
    (raw), ``logp`` (calibrated log-probabilities) and ``logp_raw`` (tau = 1).
    ``universe_counts`` maps a device to its per-bin 1:1 flow counts.  A
    decision point is a ``(device, t)`` where the 1:1 universe has a flow in
    ``[t - H + 1, t]``; the prediction is ``none`` when the rate-N flows in that
    window are empty.  Returns ``{"y_true", "sliding", "bayes", "bayes_raw"}``,
    each a ``{horizon: labels}`` dict aligned across the four keys.
    """
    classes_arr = np.asarray([str(cls) for cls in classes], dtype=object)
    raw = per_device_minute_totals(test_df, proba, grid_start, grid_len, step_ms)
    calibrated = per_device_minute_totals(test_df, logp, grid_start, grid_len, step_ms)
    raw_log = per_device_minute_totals(test_df, logp_raw, grid_start, grid_len, step_ms)

    # A universe device may have no rate-N flow at all: fall back to zeros so
    # its decision points are predicted "none".
    empty_counts = np.zeros(int(grid_len))
    empty_sums = np.zeros((int(grid_len), len(classes)))
    missing = (empty_counts, empty_sums)

    result: dict[str, dict[int, np.ndarray]] = {
        "y_true": {},
        "sliding": {},
        "bayes": {},
        "bayes_raw": {},
    }
    devices = sorted(set(raw) | set(universe_counts))
    for horizon in horizons:
        y_true: list[str] = []
        sliding: list[np.ndarray] = []
        bayes: list[np.ndarray] = []
        bayes_raw: list[np.ndarray] = []
        for device in devices:
            universe = universe_counts.get(device)
            if universe is None:
                continue
            decision = window_sums(universe, horizon) > 0
            n_decisions = int(decision.sum())
            if n_decisions == 0:
                continue

            counts = window_sums(raw.get(device, missing)[0], horizon)[decision]
            mean_prob = window_sums(raw.get(device, missing)[1], horizon)[decision]
            cal_sum = window_sums(calibrated.get(device, missing)[1], horizon)[decision]
            raw_sum = window_sums(raw_log.get(device, missing)[1], horizon)[decision]

            # Mean of the raw probabilities; rows without a flow stay at 0 and
            # are overwritten with "none" by _argmax_labels.
            mean = np.zeros_like(mean_prob)
            np.divide(mean_prob, counts[:, None], out=mean, where=counts[:, None] > 0)

            y_true.extend([device] * n_decisions)
            sliding.append(_argmax_labels(mean, counts, classes_arr))
            bayes.append(_argmax_labels(cal_sum, counts, classes_arr))
            bayes_raw.append(_argmax_labels(raw_sum, counts, classes_arr))

        result["y_true"][horizon] = np.asarray(y_true, dtype=object)
        result["sliding"][horizon] = _concat_labels(sliding)
        result["bayes"][horizon] = _concat_labels(bayes)
        result["bayes_raw"][horizon] = _concat_labels(bayes_raw)
    return result


def _concat_labels(parts: list[np.ndarray]) -> np.ndarray:
    """Concatenate per-device label arrays into one object array."""
    if not parts:
        return np.asarray([], dtype=object)
    return np.concatenate(parts).astype(object)


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
def score_decisions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_set: list[str],
) -> dict[str, Any]:
    """Score decision points; ``none`` counts as a wrong prediction.

    Mirrors ``score_windows``: macro-F1 over the label-set classes present in
    the universe, plus coverage, the covered-only macro-F1 and accuracy.
    """
    y_true = np.asarray(y_true, dtype=object)
    y_pred = np.asarray(y_pred, dtype=object)
    n = int(len(y_true))
    classes = sorted(set(y_true.tolist()) & set(label_set))
    macro_f1 = float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0))

    covered = y_pred != MISSING_LABEL
    n_covered = int(covered.sum())
    if n_covered:
        covered_f1 = float(
            f1_score(
                y_true[covered],
                y_pred[covered],
                labels=classes,
                average="macro",
                zero_division=0,
            )
        )
    else:
        covered_f1 = 0.0
    accuracy = float((y_true == y_pred).mean()) if n else 0.0
    return {
        "macro_f1": macro_f1,
        "coverage": n_covered / n if n else 0.0,
        "covered_macro_f1": covered_f1,
        "accuracy": accuracy,
        "n_universe": n,
        "n_covered": n_covered,
    }


def fixed_predictions(
    test_df: pd.DataFrame,
    proba: np.ndarray,
    classes: list[str],
    universe: pd.DataFrame,
    horizon_minutes: int,
) -> dict[str, Any]:
    """Round 2 fixed-window predictions plus accuracy over the universe.

    Calls exactly ``window_predictions(method="mean")`` and ``score_windows``
    as ``run_windows.py`` does, then adds top-1 accuracy on the merged universe
    (a missing window counts as wrong).
    """
    preds = window_predictions(test_df, proba, classes, horizon_minutes, "mean")
    scores = score_windows(universe, preds, classes)
    merged = universe[["device", "bin"]].merge(
        preds[["device", "bin", "pred"]], on=["device", "bin"], how="left"
    )
    merged["pred"] = merged["pred"].fillna(MISSING_LABEL)
    # Rename to the same keys the other methods use, so the report and sanity
    # check treat every method identically.  window_macro_f1 is kept for the
    # direct comparison with results/window_metrics.json.
    return {
        "macro_f1": float(scores["window_macro_f1"]),
        "window_macro_f1": float(scores["window_macro_f1"]),
        "coverage": float(scores["coverage"]),
        "covered_macro_f1": float(scores["covered_macro_f1"]),
        "accuracy": float((merged["device"] == merged["pred"]).mean()) if len(merged) else 0.0,
        "n_universe": int(scores["n_universe"]),
        "n_covered": int(scores["n_covered"]),
        "n_extra": int(scores["n_extra"]),
    }


# --------------------------------------------------------------------------- #
# SPRT
# --------------------------------------------------------------------------- #
def sprt_episode(
    starts_ms: np.ndarray,
    cum_scores: np.ndarray,
    classes: list[str],
    s_ms: int,
    max_minutes: int,
    thresholds: list[float],
) -> dict[float, tuple[str, float, bool]]:
    """Run one SPRT episode and return ``{threshold: (pred, time, stopped)}``.

    ``starts_ms`` are the device's flow start times (ms, sorted) and
    ``cum_scores`` its ``(n + 1, K)`` prefix sums of calibrated log-probs.  A
    threshold stops at the first flow whose top-minus-runner-up score reaches
    it; the time is that flow's start minus ``s_ms``.  Without a stop the
    decision is the full-window arg-max at ``max_minutes`` (``none`` when the
    window holds no flow).
    """
    classes_arr = np.asarray([str(cls) for cls in classes], dtype=object)
    starts_ms = np.asarray(starts_ms, dtype="int64")
    max_ms = int(max_minutes) * MINUTE_MS

    j0 = int(np.searchsorted(starts_ms, s_ms, side="left"))
    j1 = int(np.searchsorted(starts_ms, s_ms + max_ms, side="left"))
    n_flows = j1 - j0

    out: dict[float, tuple[str, float, bool]] = {}
    if n_flows == 0:
        for threshold in thresholds:
            out[float(threshold)] = (MISSING_LABEL, float(max_minutes), False)
        return out

    running = cum_scores[j0 : j1 + 1] - cum_scores[j0]  # (n_flows + 1, K)
    order = np.argsort(running, axis=1)
    rows = np.arange(len(running))
    top = running[rows, order[:, -1]]
    runner_up = running[rows, order[:, -2]]
    gaps = top - runner_up
    argmax_idx = order[:, -1]

    for threshold in thresholds:
        hits = np.flatnonzero(gaps[1:] >= float(threshold))
        if len(hits):
            k = int(hits[0]) + 1  # the k-th flow in the window triggered the stop
            time = (int(starts_ms[j0 + k - 1]) - int(s_ms)) / MINUTE_MS
            pred = str(classes_arr[argmax_idx[k]])
            out[float(threshold)] = (pred, float(time), True)
        else:
            pred = str(classes_arr[argmax_idx[n_flows]])
            out[float(threshold)] = (pred, float(max_minutes), False)
    return out


def sprt_predictions(
    test_df: pd.DataFrame,
    logp: np.ndarray,
    classes: list[str],
    universe_counts: dict[str, np.ndarray],
    grid_start: int,
    grid_len: int,
    episode_every: int,
    max_minutes: int,
    thresholds: list[float],
    step_ms: int = MINUTE_MS,
    time_col: str = "flow_start_ms",
) -> dict[float, dict[str, np.ndarray]]:
    """Run the SPRT over every episode start and return predictions per threshold.

    Starts are every ``episode_every`` bins on the grid, kept only when
    ``s + max_minutes <= grid end`` and the device has at least one 1:1 flow in
    ``[s, s + max_minutes)``.  Returns ``{threshold: {"y_true", "y_pred",
    "times", "stopped"}}``.

    ``time_col`` is the flow time used by the sequential test: ``flow_start_ms``
    for the start rule, ``avail_ms`` for the export rule (the episode universe
    is always defined from the 1:1 flow *starts*).
    """
    classes = [str(cls) for cls in classes]
    logp = np.asarray(logp, dtype=float)

    device_data = _sorted_device_scores(test_df, logp, time_col)

    bins_per_minute = max(1, MINUTE_MS // int(step_ms))
    episode_step = int(episode_every) * bins_per_minute
    window = int(max_minutes) * bins_per_minute
    last_start = int(grid_start) + int(grid_len) - window

    preds: dict[float, list[str]] = {float(t): [] for t in thresholds}
    times: dict[float, list[float]] = {float(t): [] for t in thresholds}
    stopped: dict[float, list[bool]] = {float(t): [] for t in thresholds}
    y_true: list[str] = []

    for device, universe in universe_counts.items():
        starts_ms, cum_scores = device_data.get(
            device, (np.zeros(0, dtype="int64"), np.zeros((1, logp.shape[1])))
        )
        for s in range(int(grid_start), last_start + 1, episode_step):
            offset = s - int(grid_start)
            if float(universe[offset : offset + window].sum()) <= 0:
                continue  # no 1:1 flow in the episode window -> not scorable
            decision = sprt_episode(
                starts_ms, cum_scores, classes, s * int(step_ms), max_minutes, thresholds
            )
            y_true.append(device)
            for threshold in thresholds:
                pred, time, stopped_early = decision[float(threshold)]
                preds[float(threshold)].append(pred)
                times[float(threshold)].append(time)
                stopped[float(threshold)].append(stopped_early)

    return {
        float(threshold): {
            "y_true": np.asarray(y_true, dtype=object),
            "y_pred": np.asarray(preds[float(threshold)], dtype=object),
            "times": np.asarray(times[float(threshold)], dtype=float),
            "stopped": np.asarray(stopped[float(threshold)], dtype=bool),
        }
        for threshold in thresholds
    }


def _sorted_device_scores(
    test_df: pd.DataFrame,
    logp: np.ndarray,
    time_col: str = "flow_start_ms",
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per device: sorted flow times and their prefix sums of ``logp``.

    ``time_col`` selects the time rule: ``flow_start_ms`` (start) or
    ``avail_ms`` (export).
    """
    devices = np.asarray(test_df["device"], dtype=object)
    times_all = np.asarray(test_df[time_col], dtype="int64")
    uniq, inverse = np.unique(devices, return_inverse=True)

    data: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for index, device in enumerate(uniq):
        rows = np.flatnonzero(inverse == index)
        order = rows[np.argsort(times_all[rows], kind="stable")]
        cum = np.zeros((len(order) + 1, logp.shape[1]), dtype=float)
        np.cumsum(logp[order], axis=0, out=cum[1:])
        data[str(device)] = (times_all[order], cum)
    return data


# --------------------------------------------------------------------------- #
# Export rule: a flow is available only once its exporter has closed it
# --------------------------------------------------------------------------- #
def availability_frame(df: pd.DataFrame, idle_timeout_ms: int) -> pd.DataFrame:
    """Return a copy of ``df`` with an ``avail_ms`` column for the export rule.

    A flow only reaches the decision rule after it is closed: its end plus the
    idle timeout the exporter waits before emitting it (the active timeout is
    already inside ``flow_end_ms``).  Row order is preserved, so any aligned
    probability matrix keeps matching the flows.

    The start rule (``flow_start_ms``) is a best case; the export rule is what a
    live Phase 1 deployment using the ``export`` rule would actually see.
    """
    assert {"flow_start_ms", "flow_end_ms"} <= set(df.columns), (
        "export timing needs flow_start_ms and flow_end_ms"
    )
    start = np.asarray(df["flow_start_ms"], dtype="int64")
    end = np.asarray(df["flow_end_ms"], dtype="int64")
    assert np.all(end >= start), "flow_end_ms must be >= flow_start_ms"
    out = df.copy()
    out["avail_ms"] = end + int(idle_timeout_ms)
    return out


# --------------------------------------------------------------------------- #
# Fixed-budget baselines on the SPRT episode universe
# --------------------------------------------------------------------------- #
def _sorted_device_episode_scores(
    test_df: pd.DataFrame,
    proba: np.ndarray,
    logp: np.ndarray,
    time_col: str,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Per device: sorted flow times, prefix sums of ``proba`` and of ``logp``."""
    devices = np.asarray(test_df["device"], dtype=object)
    times_all = np.asarray(test_df[time_col], dtype="int64")
    uniq, inverse = np.unique(devices, return_inverse=True)

    data: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for index, device in enumerate(uniq):
        rows = np.flatnonzero(inverse == index)
        order = rows[np.argsort(times_all[rows], kind="stable")]
        cum_p = np.zeros((len(order) + 1, proba.shape[1]), dtype=float)
        np.cumsum(proba[order], axis=0, out=cum_p[1:])
        cum_l = np.zeros((len(order) + 1, logp.shape[1]), dtype=float)
        np.cumsum(logp[order], axis=0, out=cum_l[1:])
        data[str(device)] = (times_all[order], cum_p, cum_l)
    return data


def episode_predictions(
    test_df: pd.DataFrame,
    proba: np.ndarray,
    logp: np.ndarray,
    classes: list[str],
    universe_counts: dict[str, np.ndarray],
    grid_start: int,
    grid_len: int,
    episode_every: int,
    max_minutes: int,
    horizons: list[int],
    time_col: str = "flow_start_ms",
    step_ms: int = MINUTE_MS,
) -> dict[int, dict[str, np.ndarray]]:
    """Fixed-budget baselines on the same episode universe as the SPRT.

    The episodes are identical to :func:`sprt_predictions` (starts every
    ``episode_every`` minutes, ``s + max_minutes <= grid end`` and at least one
    1:1 flow in ``[s, s + max_minutes)``), but each episode spends a fixed
    budget ``H`` instead of stopping adaptively:

    * ``fixed`` -- arg-max of the mean *raw* probability of the device's
      rate-N flows whose ``time_col`` lies in ``[s, s + H)``;
    * ``bayes`` -- arg-max of the summed *calibrated* log-probabilities over the
      same window.

    ``time_col`` is ``flow_start_ms`` (start rule) or ``avail_ms`` (export
    rule), so the same episodes can be scored under both timings.  The
    prediction is ``none`` when the window holds no flow, and the time to
    decision is ``H`` for every episode.  Returns ``{H: {"y_true", "fixed",
    "bayes", "times"}}``.
    """
    classes_arr = np.asarray([str(cls) for cls in classes], dtype=object)
    proba = np.asarray(proba, dtype=float)
    logp = np.asarray(logp, dtype=float)
    assert len(test_df) == len(proba) == len(logp), "rows/proba/logp must stay aligned"

    device_data = _sorted_device_episode_scores(test_df, proba, logp, time_col)
    empty = (
        np.zeros(0, dtype="int64"),
        np.zeros((1, proba.shape[1])),
        np.zeros((1, logp.shape[1])),
    )

    bins_per_minute = max(1, MINUTE_MS // int(step_ms))
    episode_step = int(episode_every) * bins_per_minute
    window = int(max_minutes) * bins_per_minute
    last_start = int(grid_start) + int(grid_len) - window
    offsets = {int(h): int(h) * MINUTE_MS for h in horizons}

    y_true: list[str] = []
    fixed: dict[int, list[str]] = {int(h): [] for h in horizons}
    bayes: dict[int, list[str]] = {int(h): [] for h in horizons}
    times: dict[int, list[float]] = {int(h): [] for h in horizons}

    for device, universe in universe_counts.items():
        times_ms, cum_proba, cum_logp = device_data.get(device, empty)
        for s in range(int(grid_start), last_start + 1, episode_step):
            offset = s - int(grid_start)
            if float(universe[offset : offset + window].sum()) <= 0:
                continue  # no 1:1 flow in the episode window -> not scorable
            s_ms = s * int(step_ms)
            y_true.append(device)
            for horizon in horizons:
                horizon = int(horizon)
                j0 = int(np.searchsorted(times_ms, s_ms, side="left"))
                j1 = int(np.searchsorted(times_ms, s_ms + offsets[horizon], side="left"))
                n_flows = j1 - j0
                if n_flows == 0:
                    fixed[horizon].append(MISSING_LABEL)
                    bayes[horizon].append(MISSING_LABEL)
                else:
                    mean = (cum_proba[j1] - cum_proba[j0]) / n_flows
                    fixed[horizon].append(str(classes_arr[int(mean.argmax())]))
                    total = cum_logp[j1] - cum_logp[j0]
                    bayes[horizon].append(str(classes_arr[int(total.argmax())]))
                times[horizon].append(float(horizon))

    y_true_arr = np.asarray(y_true, dtype=object)
    return {
        int(h): {
            "y_true": y_true_arr,
            "fixed": np.asarray(fixed[int(h)], dtype=object),
            "bayes": np.asarray(bayes[int(h)], dtype=object),
            "times": np.asarray(times[int(h)], dtype=float),
        }
        for h in horizons
    }


def score_sprt(episode: dict[str, np.ndarray], label_set: list[str]) -> dict[str, Any]:
    """Macro-F1, accuracy, mean time and stopped share for one threshold."""
    y_true = episode["y_true"]
    y_pred = episode["y_pred"]
    classes = sorted(set(y_true.tolist()) & set(label_set))
    macro_f1 = float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0))
    times = episode["times"]
    return {
        "macro_f1": macro_f1,
        "accuracy": float(np.mean(y_true == y_pred)) if len(y_true) else 0.0,
        "mean_time": float(np.mean(times)) if len(times) else float("nan"),
        "share_stopped": float(np.mean(episode["stopped"])) if len(episode["stopped"]) else 0.0,
        "n_episodes": int(len(y_true)),
    }


# --------------------------------------------------------------------------- #
# Time-to-target interpolation
# --------------------------------------------------------------------------- #
def monotone_envelope(xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(xs, ys)`` sorted by x with the running maximum of y."""
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    order = np.argsort(xs)
    xs = xs[order]
    ys = np.maximum.accumulate(ys[order])
    return xs, ys


def reached_x(xs: np.ndarray, ys: np.ndarray, target: float) -> float | None:
    """Smallest x where ``y >= target``, interpolated linearly in ``log(x)``.

    Returns ``None`` ("not reached") when the curve never reaches ``target``.
    """
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    order = np.argsort(xs)
    xs, ys = xs[order], ys[order]
    for i in range(len(xs)):
        if ys[i] >= target:
            if i == 0:
                return float(xs[0])
            x0, x1 = xs[i - 1], xs[i]
            y0, y1 = ys[i - 1], ys[i]
            if y1 == y0:
                return float(x1)
            frac = (target - y0) / (y1 - y0)
            return float(np.exp(np.log(x0) + frac * (np.log(x1) - np.log(x0))))
    return None


def envelope_value(xs: np.ndarray, ys: np.ndarray, x: float) -> float:
    """Value of the monotone envelope at ``x`` (linear in ``log(x)``)."""
    xs, env = monotone_envelope(xs, ys)
    return float(np.interp(np.log(float(x)), np.log(xs), env))


def saving_analysis(
    method_x: np.ndarray,
    method_y: np.ndarray,
    fixed_curve: dict[int, float],
    match_horizons: list[int],
    t09_fixed: float | None,
    target: float,
) -> dict[str, Any]:
    """GO (a) numbers for one method.

    ``method_x``/``method_y`` is the method's (time, F1) curve in minutes: for
    sliding/bayes the times are the horizons, for SPRT the mean decision times.
    Returns the saving at T_0.9 (``None`` unless both sides reach ``target``),
    the per-H savings ``1 - t_M / H`` and their median (NaNs ignored).
    """
    t09_method = reached_x(method_x, method_y, target)
    saving_t09 = None
    if t09_method is not None and t09_fixed is not None:
        saving_t09 = 1.0 - t09_method / t09_fixed

    savings: list[float] = []
    for horizon in match_horizons:
        needed = reached_x(*monotone_envelope(method_x, method_y), fixed_curve[horizon])
        savings.append(float("nan") if needed is None else 1.0 - needed / horizon)
    median = float(np.nanmedian(savings)) if np.any(~np.isnan(savings)) else float("nan")
    return {
        "t09": t09_method,
        "saving_t09": saving_t09,
        "saving_h": savings,
        "median_saving_h": median,
    }


# --------------------------------------------------------------------------- #
# Reliability diagram
# --------------------------------------------------------------------------- #
def occupied_bins(bins: list[dict[str, float]]) -> list[dict[str, float]]:
    """Reliability bins with at least one flow.

    Empty bins have conf/acc 0 by construction (see :func:`ece`), so plotting
    them would draw misleading points at (0, 0); the diagram only keeps bins
    that actually contain flows.
    """
    return [b for b in bins if int(b["count"]) > 0]
