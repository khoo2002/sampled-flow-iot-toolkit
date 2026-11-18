"""Round 5 (R5-1a): adaptive non-SPRT decision rules on the Task L episodes.

Pure helpers on arrays (a device sorted flow times and the aligned probability
rows) plus a small frame builder for the per-episode dump.  Three new rules
join the Task L set:

* ``first_k``  -- decide at the k-th sampled flow of the episode (flows ordered
                 by their export/availability time), majority vote of the
                 per-flow arg-max labels; a tie goes to the tied label with the
                 highest mean probability over those flows.  Fewer than k flows
                 before the cap -> vote on the flows seen and decide at the cap;
                 no flow at all -> ``"none"`` at the cap.
* ``first_tau`` -- at (first-flow time + tau) minutes, capped at the cap, take
                 the ``fixed`` mean-probability decision over all flows from the
                 episode start to that time; no flow -> ``"none"`` at the cap.
* ``sprt_anytime`` -- the forced-at-budget decision of the capped SPRT (the
                 arg-max of its accumulated log-probability score at the
                 budget), used as the anytime column of an episode that has not
                 stopped yet.

Every rule returns its own point decision (used as ``pred_final``) together with
an anytime column per budget: the rule own decision once its decision time has
passed, otherwise what it would declare if forced at that budget.  This is the
same anytime definition the AUC table uses.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

MISSING_LABEL = "none"
MINUTE_MS = 60_000


def _window(times: np.ndarray, start_ms: int, hi_ms: int) -> tuple[int, int]:
    """Half-open ``[start_ms, hi_ms)`` slice into a sorted ``times`` array."""
    return (
        int(np.searchsorted(times, start_ms, side="left")),
        int(np.searchsorted(times, hi_ms, side="left")),
    )


def _mean_prob_label(probs: np.ndarray, classes_arr: np.ndarray) -> str:
    """Arg-max of the mean raw probability (the Task L ``fixed`` rule)."""
    mean = np.asarray(probs, dtype=float).mean(axis=0)
    return str(classes_arr[int(mean.argmax())])


def majority_label(
    class_indices: np.ndarray,
    probs: np.ndarray,
    classes_arr: np.ndarray,
) -> str:
    """Majority vote of per-flow arg-max labels, ties by highest mean probability.

    ``class_indices`` are the per-flow arg-max class indices of the flows used
    and ``probs`` the aligned ``(n_flows, K)`` probability rows.  A tie in the
    vote counts is broken by the tied label with the highest mean probability
    over the same flows (a remaining tie keeps the smaller class index).
    """
    class_indices = np.asarray(class_indices, dtype=int)
    probs = np.asarray(probs, dtype=float)
    counts = np.bincount(class_indices, minlength=len(classes_arr))
    tied = np.flatnonzero(counts == counts.max())
    if len(tied) == 1:
        return str(classes_arr[int(tied[0])])
    means = probs[:, tied].mean(axis=0)
    return str(classes_arr[int(tied[int(means.argmax())])])


def first_k_episode(
    times: np.ndarray,
    rows: np.ndarray,
    proba: np.ndarray,
    classes: Sequence[str],
    start_ms: int,
    cap_ms: int,
    k: int,
    budgets_ms: Sequence[int],
) -> tuple[str, float, dict[int, str]]:
    """One episode first_k point decision, time and per-budget anytime labels.

    ``times``/``rows`` are the device sorted availability times and the aligned
    positional rows into ``proba`` (the layout :func:`episode_flow_index`
    returns).  Returns ``(point_label, point_time_minutes, {budget_ms: label})``.
    """
    times = np.asarray(times, dtype="int64")
    proba = np.asarray(proba, dtype=float)
    classes_arr = np.asarray([str(c) for c in classes], dtype=object)
    s = int(start_ms)
    cap_ms = int(cap_ms)
    k = int(k)
    budgets = [int(b) for b in budgets_ms]

    j0, j_cap = _window(times, s, s + cap_ms)
    n_cap = j_cap - j0
    if n_cap == 0:
        # No flow at all: "none" at the cap, and "none" at every budget.
        return MISSING_LABEL, cap_ms / MINUTE_MS, {b: MISSING_LABEL for b in budgets}

    used = min(k, n_cap)
    sub = rows[j0 : j0 + used]
    point = majority_label(proba[sub].argmax(axis=1), proba[sub], classes_arr)
    # The k-th flow decides when it arrives; with fewer than k flows the vote is
    # taken on the flows seen and the episode decides at the cap.
    point_ms = int(times[j0 + k - 1]) - s if n_cap >= k else cap_ms

    anytime: dict[int, str] = {}
    for budget in budgets:
        if point_ms <= budget:
            anytime[budget] = point  # its own decision once the decision time passed
            continue
        a0, a1 = _window(times, s, s + budget)
        if a1 <= a0:
            anytime[budget] = MISSING_LABEL  # forced at the budget with no flow seen
        else:
            u = min(k, a1 - a0)
            sub_b = rows[a0 : a0 + u]
            anytime[budget] = majority_label(proba[sub_b].argmax(axis=1), proba[sub_b], classes_arr)
    return point, point_ms / MINUTE_MS, anytime


def first_tau_episode(
    times: np.ndarray,
    rows: np.ndarray,
    proba: np.ndarray,
    classes: Sequence[str],
    start_ms: int,
    cap_ms: int,
    tau_ms: int,
    budgets_ms: Sequence[int],
) -> tuple[str, float, dict[int, str]]:
    """One episode first_tau point decision, time and per-budget anytime labels.

    The decision window is ``[s, s + t)`` with ``t = min(first-flow time + tau,
    cap)``; the label is the ``fixed`` mean-probability decision over that
    window.  A tau that would push ``t`` past the cap is clamped to the cap.
    """
    times = np.asarray(times, dtype="int64")
    proba = np.asarray(proba, dtype=float)
    classes_arr = np.asarray([str(c) for c in classes], dtype=object)
    s = int(start_ms)
    cap_ms = int(cap_ms)
    tau_ms = int(tau_ms)
    budgets = [int(b) for b in budgets_ms]

    j0, j_cap = _window(times, s, s + cap_ms)
    if j_cap <= j0:
        return MISSING_LABEL, cap_ms / MINUTE_MS, {b: MISSING_LABEL for b in budgets}

    point_ms = min(int(times[j0]) - s + tau_ms, cap_ms)
    p0, p1 = _window(times, s, s + point_ms)
    point = _mean_prob_label(proba[rows[p0:p1]], classes_arr)

    anytime: dict[int, str] = {}
    for budget in budgets:
        if point_ms <= budget:
            anytime[budget] = point
            continue
        a0, a1 = _window(times, s, s + budget)
        anytime[budget] = (
            MISSING_LABEL if a1 <= a0 else _mean_prob_label(proba[rows[a0:a1]], classes_arr)
        )
    return point, point_ms / MINUTE_MS, anytime


def sprt_anytime(
    times: np.ndarray,
    prefix: np.ndarray,
    classes: Sequence[str],
    start_ms: int,
    budgets_ms: Sequence[int],
) -> dict[int, str]:
    """Forced SPRT decision at a budget: arg-max of the accumulated log-prob score.

    ``prefix`` is the device ``(n + 1, K)`` cumulative sum of ``logp`` aligned
    with ``times``.  For a budget ``b`` the score is the sum over the flows with
    ``avail_ms`` in ``[s, s + b)``; the label is its arg-max, ``"none"`` when the
    window holds no flow (the same rule the capped SPRT uses at the cap).
    """
    times = np.asarray(times, dtype="int64")
    prefix = np.asarray(prefix, dtype=float)
    classes_arr = np.asarray([str(c) for c in classes], dtype=object)
    s = int(start_ms)
    out: dict[int, str] = {}
    for budget in budgets_ms:
        budget = int(budget)
        a0, a1 = _window(times, s, s + budget)
        if a1 <= a0:
            out[budget] = MISSING_LABEL
        else:
            total = prefix[a1] - prefix[a0]
            out[budget] = str(classes_arr[int(total.argmax())])
    return out


def assemble_dump(
    rate: int,
    seed: int,
    devices: np.ndarray,
    episode_ids: np.ndarray,
    points: Sequence[Mapping[str, Any]],
    budgets_minutes: Sequence[int],
) -> pd.DataFrame:
    """Build the per-episode dump frame for one rate and seed.

    ``points`` is one mapping per method point with ``method``, ``param``,
    ``time_min`` (array), ``pred`` (array) and ``anytime`` (``{budget: array}``).
    Every episode keeps one row per point; the anytime decision at budget ``b``
    lands in the ``pred_at_<b>`` column.
    """
    budgets = [int(b) for b in budgets_minutes]
    columns = [
        "rate",
        "seed",
        "episode_id",
        "device",
        "method",
        "param",
        "decision_time_min",
        "pred_final",
        *[f"pred_at_{b}" for b in budgets],
    ]
    devices = np.asarray(devices, dtype=object)
    episode_ids = np.asarray(episode_ids, dtype="int64")
    n_episodes = len(devices)
    method_blocks: list[np.ndarray] = []
    param_blocks: list[np.ndarray] = []
    pred_blocks: list[np.ndarray] = []
    time_blocks: list[np.ndarray] = []
    anytime_blocks: dict[int, list[np.ndarray]] = {b: [] for b in budgets}
    for point in points:
        n = len(point["pred"])
        if n != n_episodes:
            raise ValueError("every point must cover every episode")
        method_blocks.append(np.full(n, str(point["method"]), dtype=object))
        param_blocks.append(np.full(n, str(point["param"]), dtype=object))
        pred_blocks.append(np.asarray(point["pred"], dtype=object))
        time_blocks.append(np.asarray(point["time_min"], dtype=float))
        for budget in budgets:
            anytime_blocks[budget].append(np.asarray(point["anytime"][budget], dtype=object))
    n_rows = n_episodes * len(points)
    frame = pd.DataFrame(
        {
            "rate": np.full(n_rows, int(rate), dtype="int64"),
            "seed": np.full(n_rows, int(seed), dtype="int64"),
            "episode_id": np.tile(episode_ids, len(points)),
            "device": np.tile(devices, len(points)),
            "method": np.concatenate(method_blocks),
            "param": np.concatenate(param_blocks),
            "decision_time_min": np.concatenate(time_blocks),
            "pred_final": np.concatenate(pred_blocks),
        }
    )
    for budget in budgets:
        frame[f"pred_at_{budget}"] = np.concatenate(anytime_blocks[budget])
    return frame[columns]
