"""Episode accumulators, capped SPRT and oracle coverage bounds (Task L-a).

Every function here is data-agnostic: it takes frames and arrays (device
labels, availability times, an aligned probability matrix) and returns
frames/arrays, never a config object, so Task L-b can reuse the same code on the
long-horizon data.

Timing is the export rule everywhere.  A flow reaches a collector only once its
exporter has closed and emitted it, at ``avail_ms = flow_end_ms +
idle_timeout_ms``; an episode universe is therefore defined by the 1:1 flows'
availability times, not their starts.  A decision at budget ``t`` may only use
flows whose ``avail_ms`` falls in ``[s, s + t)``.

The HMM ``emissions`` are the (smoothed, temperature-scaled) probability rows
used as scaled likelihoods: the Random Forest runs with ``class_weight =
balanced``, so its effective prior is uniform and the posterior is the
likelihood.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import f1_score

from iotdrift.eval.accumulate import sprt_episode

MISSING_LABEL = "none"
MINUTE_MS = 60_000
_EMPTY = np.zeros(0, dtype="int64")


def _logsumexp(values: np.ndarray, axis: int) -> np.ndarray:
    """Numerically stable log-sum-exp along ``axis`` (handles ``-inf`` rows)."""
    peak = np.max(values, axis=axis, keepdims=True)
    peak = np.where(np.isfinite(peak), peak, 0.0)
    return np.squeeze(peak, axis=axis) + np.log(np.sum(np.exp(values - peak), axis=axis))


# --------------------------------------------------------------------------- #
# Episodes
# --------------------------------------------------------------------------- #
def build_episodes(
    starts_ms: np.ndarray,
    device_avail_ms: Mapping[str, np.ndarray],
    cap_ms: int,
    grid_end_ms: int,
) -> pd.DataFrame:
    """All kept episodes on a start grid, one row per device and start.

    Candidate ``starts_ms`` come every ``episode_every`` minutes (the caller
    builds them on the test grid).  A start ``s`` is kept only when

    * the full cap fits before the grid ends: ``s + cap_ms <= grid_end_ms``;
    * the device has at least one 1:1 flow available in ``[s, s + cap_ms)`` -- a
      flow counts once it is exported (``avail_ms``), the export rule.

    ``device_avail_ms`` maps a device to its sorted 1:1 availability times (ms).
    Returns a frame ``[device, start_ms]`` sorted by ``(device, start_ms)``.
    """
    starts_ms = np.asarray(starts_ms, dtype="int64")
    cap_ms = int(cap_ms)
    grid_end_ms = int(grid_end_ms)
    usable = starts_ms[starts_ms + cap_ms <= grid_end_ms]

    rows: list[tuple[str, int]] = []
    for device in sorted(device_avail_ms):
        avail = np.asarray(device_avail_ms[device], dtype="int64")
        for s in usable:
            j0 = int(np.searchsorted(avail, s, side="left"))
            j1 = int(np.searchsorted(avail, s + cap_ms, side="left"))
            if j1 > j0:
                rows.append((str(device), int(s)))
    return pd.DataFrame(rows, columns=["device", "start_ms"])


def episode_flow_index(
    device: np.ndarray,
    times_ms: np.ndarray,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per device: availability times sorted, plus the aligned positional rows.

    ``rows`` indexes the input arrays (and any aligned probability matrix), so a
    caller can gather one device's flows without copying the matrix.  ``times``
    is ascending for ``searchsorted``.
    """
    device = np.asarray(device, dtype=object)
    times_ms = np.asarray(times_ms, dtype="int64")
    uniq, inverse = np.unique(device, return_inverse=True)
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for index, name in enumerate(uniq):
        member = np.flatnonzero(inverse == index)
        order = member[np.argsort(times_ms[member], kind="stable")]
        out[str(name)] = (times_ms[order], order)
    return out


# --------------------------------------------------------------------------- #
# Fixed mean, Bayesian sum, EWMA
# --------------------------------------------------------------------------- #
def fixed_bayes_ewma(
    episodes: pd.DataFrame,
    flow_index: Mapping[str, tuple[np.ndarray, np.ndarray]],
    proba: np.ndarray,
    logp: np.ndarray,
    classes: Sequence[str],
    budgets_ms: Sequence[int],
    half_life_minutes: float,
) -> dict[int, dict[str, np.ndarray]]:
    """Fixed-mean, Bayesian-sum and EWMA decisions for every episode and budget.

    For an episode at ``s`` and budget ``t`` only the device's flows with
    ``avail_ms`` in ``[s, s + t)`` are used:

    * ``fixed`` -- arg-max of the mean raw probability;
    * ``bayes`` -- arg-max of the summed log raw probabilities;
    * ``ewma``  -- arg-max of ``sum_i w_i log p_i`` with the exponential decay
      ``w_i = 2 ** (-(s + t - avail_i) / (h * 60_000))`` (``h`` in minutes).

    An episode whose window holds no flow is predicted ``"none"``.  Returns
    ``{t_ms: {"y_true", "fixed", "bayes", "ewma", "time_minutes"}}``.
    """
    classes_arr = np.asarray([str(c) for c in classes], dtype=object)
    proba = np.asarray(proba, dtype=float)
    logp = np.asarray(logp, dtype=float)
    budgets = [int(b) for b in budgets_ms]
    half_life_ms = float(half_life_minutes) * MINUTE_MS

    devices = episodes["device"].to_numpy(dtype=object)
    starts = episodes["start_ms"].to_numpy(dtype="int64")
    n = len(episodes)

    out: dict[int, dict[str, np.ndarray]] = {
        b: {
            "y_true": devices.copy(),
            "fixed": np.empty(n, dtype=object),
            "bayes": np.empty(n, dtype=object),
            "ewma": np.empty(n, dtype=object),
            "time_minutes": np.full(n, b / MINUTE_MS, dtype=float),
        }
        for b in budgets
    }
    empty: tuple[np.ndarray, np.ndarray] = (_EMPTY, _EMPTY)
    for i in range(n):
        times, rows = flow_index.get(str(devices[i]), empty)
        s = int(starts[i])
        for b in budgets:
            hi = s + b
            j0 = int(np.searchsorted(times, s, side="left"))
            j1 = int(np.searchsorted(times, hi, side="left"))
            if j1 <= j0:
                out[b]["fixed"][i] = MISSING_LABEL
                out[b]["bayes"][i] = MISSING_LABEL
                out[b]["ewma"][i] = MISSING_LABEL
                continue
            sub = rows[j0:j1]
            subset_times = times[j0:j1]
            out[b]["fixed"][i] = str(classes_arr[int(proba[sub].mean(axis=0).argmax())])
            out[b]["bayes"][i] = str(classes_arr[int(logp[sub].sum(axis=0).argmax())])
            weights = np.power(2.0, -(hi - subset_times) / half_life_ms)
            weighted = (weights[:, None] * logp[sub]).sum(axis=0)
            out[b]["ewma"][i] = str(classes_arr[int(weighted.argmax())])
    return out


# --------------------------------------------------------------------------- #
# Hidden Markov filter
# --------------------------------------------------------------------------- #
def hmm_transition(k: int, eps: float, delta_minutes: float) -> np.ndarray:
    """Closed-form HMM transition over ``delta`` minutes for ``k`` states.

    Per minute a state switches to a uniformly chosen other state with
    probability ``eps``, so over ``delta`` minutes

    ``stay = 1/k + (1 - 1/k) * (1 - eps * k / (k - 1)) ** delta``

    and every other entry is ``(1 - stay) / (k - 1)``.  Rows sum to 1, ``delta =
    0`` gives the identity and ``delta -> inf`` the uniform matrix.
    """
    k = int(k)
    if k == 1:
        return np.ones((1, 1))
    lam = 1.0 - float(eps) * k / (k - 1)
    stay = 1.0 / k + (1.0 - 1.0 / k) * lam ** float(delta_minutes)
    other = (1.0 - stay) / (k - 1)
    matrix = np.full((k, k), other)
    np.fill_diagonal(matrix, stay)
    return matrix


def hmm_filter(
    times_ms: np.ndarray,
    emissions: np.ndarray,
    episode_starts_ms: np.ndarray,
    budgets_ms: Sequence[int],
    eps: float,
) -> np.ndarray:
    """Forward HMM filter decisions, one row per episode and budget.

    The hidden state is the true device; ``k = emissions.shape[1]`` states, a
    uniform prior at each episode start and the uniform-switching transition of
    :func:`hmm_transition`.  The emission of a flow is its (smoothed,
    temperature-scaled) probability row, used as a scaled likelihood.  Flows are
    consumed in ``times_ms`` order, propagating by the time since the previous
    event, multiplying by the emission and renormalising (in log space).

    ``times_ms`` and ``emissions`` are aligned and sorted by time.  Returns an
    integer array ``(n_episodes, n_budgets)`` of class indices, ``-1`` where the
    episode window holds no flow (the decision is then ``"none"``).  Propagation
    to ``s + t`` does not change the arg-max under uniform switching, so the
    decision is the last posterior's arg-max.
    """
    times_ms = np.asarray(times_ms, dtype="int64")
    emissions = np.asarray(emissions, dtype=float)
    starts = np.asarray(episode_starts_ms, dtype="int64")
    budgets = sorted(int(b) for b in budgets_ms)
    k = emissions.shape[1]
    max_budget = budgets[-1] if budgets else 0
    log_em = np.log(np.clip(emissions, 1e-300, None))

    out = np.full((len(starts), len(budgets)), -1, dtype=int)
    for i, start in enumerate(starts):
        s = int(start)
        j0 = int(np.searchsorted(times_ms, s, side="left"))
        j1 = int(np.searchsorted(times_ms, s + max_budget, side="left"))
        log_post = np.full(k, -np.log(k), dtype=float)
        prev = s
        j = j0
        for bi, budget in enumerate(budgets):
            hi = s + budget
            while j < j1 and int(times_ms[j]) < hi:
                delta = (int(times_ms[j]) - prev) / MINUTE_MS
                # A zero transition probability (eps = 0) maps to -inf, which
                # logsumexp handles; silence the expected divide-by-zero.
                with np.errstate(divide="ignore"):
                    log_move = np.log(hmm_transition(k, eps, delta))
                log_post = _logsumexp(log_post[:, None] + log_move, axis=0) + log_em[j]
                log_post -= log_post.max()
                prev = int(times_ms[j])
                j += 1
            if j > j0:
                out[i, bi] = int(np.argmax(log_post))
    return out


# --------------------------------------------------------------------------- #
# First flow
# --------------------------------------------------------------------------- #
def first_flow(
    episodes: pd.DataFrame,
    flow_index: Mapping[str, tuple[np.ndarray, np.ndarray]],
    proba: np.ndarray,
    classes: Sequence[str],
    budgets_ms: Sequence[int],
    cap_ms: int,
) -> dict[str, object]:
    """Decide on the first flow available at or after each episode start.

    The point decision uses the first flow with ``avail_ms`` in ``[s, s + cap)``;
    its time to decision is ``avail - s`` (minutes).  Without such a flow the
    prediction is ``"none"``, the time is the cap and the episode is
    ``undecided``.  The per-budget decision is ``"none"`` whenever the first flow
    arrives at or after ``s + t``.

    Returns ``{"y_true", "point_pred", "point_time_minutes", "point_undecided",
    "budget_pred": {t: labels}, "budget_time_minutes": {t: times}}``.
    """
    classes_arr = np.asarray([str(c) for c in classes], dtype=object)
    proba = np.asarray(proba, dtype=float)
    budgets = [int(b) for b in budgets_ms]
    cap_ms = int(cap_ms)

    devices = episodes["device"].to_numpy(dtype=object)
    starts = episodes["start_ms"].to_numpy(dtype="int64")
    n = len(episodes)
    point_pred = np.empty(n, dtype=object)
    point_time = np.empty(n, dtype=float)
    undecided = np.zeros(n, dtype=bool)
    budget_pred = {b: np.empty(n, dtype=object) for b in budgets}
    budget_time = {b: np.full(n, np.nan, dtype=float) for b in budgets}

    empty: tuple[np.ndarray, np.ndarray] = (_EMPTY, _EMPTY)
    for i in range(n):
        times, rows = flow_index.get(str(devices[i]), empty)
        s = int(starts[i])
        j0 = int(np.searchsorted(times, s, side="left"))
        has_flow = j0 < len(times) and int(times[j0]) < s + cap_ms
        if has_flow:
            point_pred[i] = str(classes_arr[int(proba[rows[j0]].argmax())])
            point_time[i] = (int(times[j0]) - s) / MINUTE_MS
            undecided[i] = False
        else:
            point_pred[i] = MISSING_LABEL
            point_time[i] = cap_ms / MINUTE_MS
            undecided[i] = True
        for b in budgets:
            if j0 < len(times) and int(times[j0]) < s + b:
                budget_pred[b][i] = point_pred[i]
                budget_time[b][i] = (int(times[j0]) - s) / MINUTE_MS
            else:
                budget_pred[b][i] = MISSING_LABEL
    return {
        "y_true": devices.copy(),
        "point_pred": point_pred,
        "point_time_minutes": point_time,
        "point_undecided": undecided,
        "budget_pred": budget_pred,
        "budget_time_minutes": budget_time,
    }


# --------------------------------------------------------------------------- #
# Capped SPRT
# --------------------------------------------------------------------------- #
def sprt_capped(
    episodes: pd.DataFrame,
    flow_index: Mapping[str, tuple[np.ndarray, np.ndarray]],
    logp: np.ndarray,
    classes: Sequence[str],
    thresholds: Sequence[float],
    cap_minutes: int,
) -> dict[float, dict[str, np.ndarray]]:
    """SPRT over episodes with a hard cap, one result per threshold.

    Flows are consumed in ``avail_ms`` order; a threshold stops at the first flow
    whose top-minus-runner-up log-probability gap reaches it, and the time to
    decision is that flow's availability minus ``s`` (minutes).  Without a stop
    by the cap the decision is the arg-max at the cap and the episode is
    ``undecided``; an episode with no flow at all is also undecided (prediction
    ``"none"``).  Returns ``{threshold: {"y_true", "y_pred", "time_minutes",
    "undecided"}}``.
    """
    classes_list = [str(c) for c in classes]
    logp = np.asarray(logp, dtype=float)
    thresholds = [float(t) for t in thresholds]
    cap_minutes = int(cap_minutes)

    # Per device: prefix sums of the log probabilities, in availability order.
    prefix_by_device: dict[str, np.ndarray] = {}
    for device, (_, rows) in flow_index.items():
        prefix = np.zeros((len(rows) + 1, logp.shape[1]), dtype=float)
        np.cumsum(logp[rows], axis=0, out=prefix[1:])
        prefix_by_device[device] = prefix

    devices = episodes["device"].to_numpy(dtype=object)
    starts = episodes["start_ms"].to_numpy(dtype="int64")
    n = len(episodes)
    out: dict[float, dict[str, np.ndarray]] = {
        t: {
            "y_true": devices.copy(),
            "y_pred": np.empty(n, dtype=object),
            "time_minutes": np.empty(n, dtype=float),
            "undecided": np.empty(n, dtype=bool),
        }
        for t in thresholds
    }
    empty = (_EMPTY, _EMPTY)
    empty_prefix = np.zeros((1, logp.shape[1]), dtype=float)
    for i in range(n):
        times, _ = flow_index.get(str(devices[i]), empty)
        prefix = prefix_by_device.get(str(devices[i]), empty_prefix)
        decisions = sprt_episode(
            times, prefix, classes_list, int(starts[i]), cap_minutes, thresholds
        )
        for t in thresholds:
            pred, time_minutes, stopped = decisions[t]
            out[t]["y_pred"][i] = pred
            out[t]["time_minutes"][i] = time_minutes
            out[t]["undecided"][i] = not stopped
    return out


# --------------------------------------------------------------------------- #
# Oracle bounds
# --------------------------------------------------------------------------- #
def oracle_bounds(
    episodes: pd.DataFrame,
    packets_ms: Mapping[str, np.ndarray],
    sampled_ms: Mapping[str, np.ndarray],
    flow_avail_ms: Mapping[str, np.ndarray],
    n: int,
    budgets_ms: Sequence[int],
    cap_ms: int,
) -> dict[str, object]:
    """Coverage upper bounds per episode and budget.

    ``packets_ms`` maps a device to the sorted times (ms) of all 1:1 packets it
    is an endpoint of; ``sampled_ms`` the subset kept by 1-in-``n`` sampling;
    ``flow_avail_ms`` the sorted availability times of its rate-``n`` flows.  For
    every budget ``t`` it returns, per episode, whether a sampled packet is
    present, the predicted packet coverage ``1 - (1 - 1/n) ** #{1:1 packets in
    [s, s+t)}``, whether an available flow is present, and the 1:1 packet count
    of the window.  It also returns the time to the first sampled packet and to
    the first available flow within the cap (minutes, NaN when there is none).
    These bound the coverage any method can reach at that budget.
    """
    budgets = [int(b) for b in budgets_ms]
    cap_ms = int(cap_ms)
    devices = episodes["device"].to_numpy(dtype=object)
    starts = episodes["start_ms"].to_numpy(dtype="int64")
    m = len(episodes)

    measured = {b: np.zeros(m, dtype=bool) for b in budgets}
    predicted_a = {b: np.zeros(m, dtype=float) for b in budgets}
    flow_available = {b: np.zeros(m, dtype=bool) for b in budgets}
    counts = {b: np.zeros(m, dtype=np.int64) for b in budgets}
    t_packet = np.full(m, np.nan, dtype=float)
    t_flow = np.full(m, np.nan, dtype=float)
    keep_prob = 1.0 - 1.0 / float(n)

    for i in range(m):
        device = str(devices[i])
        s = int(starts[i])
        packets = np.asarray(packets_ms.get(device, _EMPTY), dtype="int64")
        sampled = np.asarray(sampled_ms.get(device, _EMPTY), dtype="int64")
        flows = np.asarray(flow_avail_ms.get(device, _EMPTY), dtype="int64")

        first = int(np.searchsorted(sampled, s, side="left"))
        if first < len(sampled) and int(sampled[first]) < s + cap_ms:
            t_packet[i] = (int(sampled[first]) - s) / MINUTE_MS
        first = int(np.searchsorted(flows, s, side="left"))
        if first < len(flows) and int(flows[first]) < s + cap_ms:
            t_flow[i] = (int(flows[first]) - s) / MINUTE_MS

        for b in budgets:
            hi = s + b
            c0 = int(np.searchsorted(packets, s, side="left"))
            c1 = int(np.searchsorted(packets, hi, side="left"))
            counts[b][i] = c1 - c0
            predicted_a[b][i] = 1.0 - keep_prob ** (c1 - c0)
            k0 = int(np.searchsorted(sampled, s, side="left"))
            k1 = int(np.searchsorted(sampled, hi, side="left"))
            measured[b][i] = k1 > k0
            f0 = int(np.searchsorted(flows, s, side="left"))
            f1 = int(np.searchsorted(flows, hi, side="left"))
            flow_available[b][i] = f1 > f0

    return {
        "y_true": devices.copy(),
        "n": int(n),
        "measured": measured,
        "pred_A": predicted_a,
        "flow_available": flow_available,
        "count": counts,
        "t_packet_minutes": t_packet,
        "t_flow_minutes": t_flow,
    }


# --------------------------------------------------------------------------- #
# Matched-time interpolation
# --------------------------------------------------------------------------- #
def interp_at_time(
    budgets: Sequence[float],
    values: Sequence[float],
    m: float,
) -> tuple[float, bool]:
    """Interpolate a metric at time ``m``, linear in ``log(t)``.

    ``budgets`` is the (positive) budget grid and ``values`` the aligned metric
    values (seed-mean curves, or one device's recall curve).  It is the same
    log-time interpolation :func:`iotdrift.eval.accumulate.reached_x` uses, so a
    matched-time comparison sits on the same curve shape as the T_0.9 numbers.

    Returns ``(value, clamped)``: ``clamped`` is True when ``m`` lies outside
    ``[budgets[0], budgets[-1]]`` and the nearest endpoint value is returned
    instead of an extrapolation.  At an interior grid point the exact value is
    returned with ``clamped=False``.
    """
    budgets_arr = np.asarray(budgets, dtype=float)
    values_arr = np.asarray(values, dtype=float)
    if budgets_arr.size == 0:
        raise ValueError("budgets must not be empty")
    if budgets_arr.size != values_arr.size:
        raise ValueError("budgets and values must have the same length")
    order = np.argsort(budgets_arr)
    budgets_arr = budgets_arr[order]
    values_arr = values_arr[order]
    m = float(m)
    if m <= budgets_arr[0]:
        return float(values_arr[0]), bool(m < budgets_arr[0])
    if m >= budgets_arr[-1]:
        return float(values_arr[-1]), bool(m > budgets_arr[-1])
    value = float(np.interp(np.log(m), np.log(budgets_arr), values_arr))
    return value, False


def macro_device_share(
    per_budget: Mapping[int, np.ndarray],
    y_true: np.ndarray,
) -> dict[int, float]:
    """Macro average over devices of a per-episode share, per budget.

    ``per_budget`` maps a budget (ms) to a per-episode array (a 0/1 flag or a
    probability); ``y_true`` holds the episode device labels.  For every budget
    the per-device mean is taken first and the device means are then averaged,
    so a device with many episodes does not dominate (the per-device macro
    average the owner asked for).  Returns ``{budget: macro_share}``.
    """
    y_true = np.asarray(y_true, dtype=object)
    devices = np.unique(y_true)
    out: dict[int, float] = {}
    for budget, values in per_budget.items():
        values = np.asarray(values, dtype=float)
        shares = [float(values[y_true == device].mean()) for device in devices]
        out[int(budget)] = float(np.mean(shares)) if shares else float("nan")
    return out


# --------------------------------------------------------------------------- #
# Scoring and statistics
# --------------------------------------------------------------------------- #
def score_labels(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_set: Sequence[str],
) -> dict[str, float]:
    """Macro-F1 over the label-set classes present, accuracy and coverage.

    ``"none"`` is never a class of its own; a missed episode only lowers recall.
    Coverage is the share of episodes with a non-``none`` prediction.
    """
    y_true = np.asarray(y_true, dtype=object)
    y_pred = np.asarray(y_pred, dtype=object)
    count = len(y_true)
    classes = sorted(set(y_true.tolist()) & {str(c) for c in label_set})
    macro_f1 = float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0))
    accuracy = float((y_true == y_pred).mean()) if count else 0.0
    coverage = float((y_pred != MISSING_LABEL).mean()) if count else 0.0
    return {"macro_f1": macro_f1, "accuracy": accuracy, "coverage": coverage}


def per_device_recall(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, tuple[float, int]]:
    """Recall per true device, plus the episode count.

    Recall is the share of the device's episodes whose prediction equals the
    device; a ``"none"`` or any other label counts as wrong.
    """
    y_true = np.asarray(y_true, dtype=object)
    y_pred = np.asarray(y_pred, dtype=object)
    out: dict[str, tuple[float, int]] = {}
    uniq, inverse = np.unique(y_true, return_inverse=True)
    for index, name in enumerate(uniq):
        mask = inverse == index
        out[str(name)] = (float((y_pred[mask] == name).mean()), int(mask.sum()))
    return out


def wilcoxon_rows(
    recalls_a: Mapping[str, tuple[float, int]],
    recalls_b: Mapping[str, tuple[float, int]],
    rate: int,
    t: float,
    method_a: str,
    method_b: str,
    zero_method: str = "wilcox",
) -> dict[str, object]:
    """Paired Wilcoxon signed-rank row for two methods' per-device recalls.

    Pairs over the devices present in both mappings (the caller passes seed-mean
    recalls).  Returns ``rate``, ``t``, the method names, the number of paired
    devices, the two-sided statistic and p-value, the median difference
    (``a - b``), plus the small-n counts ``k_improved`` (devices whose
    ``a - b`` is strictly positive) and ``n_tied`` (devices whose difference is
    exactly zero).  The statistic and p-value are NaN when there is no pair or
    every difference is zero.
    """
    devices = sorted(set(recalls_a) & set(recalls_b))
    values_a = np.array([recalls_a[d][0] for d in devices], dtype=float)
    values_b = np.array([recalls_b[d][0] for d in devices], dtype=float)
    diff = values_a - values_b
    statistic = float("nan")
    p_value = float("nan")
    if len(devices) > 0 and np.any(diff != 0.0):
        result = wilcoxon(values_a, values_b, zero_method=zero_method, alternative="two-sided")
        statistic = float(result.statistic)
        p_value = float(result.pvalue)
    median = float(np.median(diff)) if len(devices) else float("nan")
    # Paired bootstrap 95 % CI of the median difference (devices are the resampling unit; fixed seed).
    ci_lo = ci_hi = float("nan")
    if len(devices) >= 2:
        draws = np.random.default_rng(0).integers(0, len(devices), size=(10_000, len(devices)))
        boot = np.median(diff[draws], axis=1)
        ci_lo, ci_hi = (float(v) for v in np.percentile(boot, [2.5, 97.5]))
    k_improved = int(np.count_nonzero(diff > 0.0)) if len(devices) else 0
    n_tied = int(np.count_nonzero(diff == 0.0)) if len(devices) else 0
    return {
        "rate": int(rate),
        "t": float(t),
        "method_a": method_a,
        "method_b": method_b,
        "n_devices": int(len(devices)),
        "statistic": statistic,
        "p_value": p_value,
        "median_difference": median,
        "k_improved": k_improved,
        "n_tied": n_tied,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
    }
