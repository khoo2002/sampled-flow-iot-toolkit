"""Tests for the Task L-a episode accumulators (synthetic data only)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from iotdrift.eval.accumulators import (
    build_episodes,
    episode_flow_index,
    first_flow,
    fixed_bayes_ewma,
    hmm_filter,
    hmm_transition,
    interp_at_time,
    macro_device_share,
    oracle_bounds,
    per_device_recall,
    sprt_capped,
    wilcoxon_rows,
)

MINUTE_MS = 60_000


def _softmax(values: np.ndarray) -> np.ndarray:
    """Row-wise softmax."""
    shifted = values - values.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


# --------------------------------------------------------------------------- #
# HMM
# --------------------------------------------------------------------------- #
def test_hmm_transition_closed_form() -> None:
    """Rows sum to 1; delta = 0 is the identity; delta -> inf is uniform."""
    identity = hmm_transition(3, 0.1, 0.0)
    np.testing.assert_allclose(identity, np.eye(3))

    for delta in (0.0, 0.5, 3.0, 100.0):
        matrix = hmm_transition(4, 1e-3, delta)
        np.testing.assert_allclose(matrix.sum(axis=1), 1.0)

    uniform = hmm_transition(4, 1e-3, 1e7)
    np.testing.assert_allclose(uniform, np.full((4, 4), 0.25), atol=1e-9)


def test_hmm_filter_with_zero_eps_is_the_bayes_sum() -> None:
    """eps = 0 freezes the state, so the decision is argmax of the summed log p."""
    rng = np.random.default_rng(0)
    times = np.array([MINUTE_MS // 2, 3 * MINUTE_MS // 2, 5 * MINUTE_MS // 2])
    emissions = _softmax(rng.normal(size=(3, 4)))
    starts = np.array([0])
    budgets = [MINUTE_MS, 2 * MINUTE_MS, 4 * MINUTE_MS]

    decisions = hmm_filter(times, emissions, starts, budgets, eps=0.0)

    log_em = np.log(emissions)
    for bi, budget in enumerate(budgets):
        window = times < budget
        if not window.any():
            assert decisions[0, bi] == -1
        else:
            expected = int(log_em[window].sum(axis=0).argmax())
            assert decisions[0, bi] == expected


# --------------------------------------------------------------------------- #
# EWMA
# --------------------------------------------------------------------------- #
def test_ewma_with_large_half_life_equals_bayes() -> None:
    """h -> inf makes every weight 1, so EWMA is the Bayesian sum."""
    rng = np.random.default_rng(1)
    frame = pd.DataFrame({"device": ["A", "A", "B"], "avail_ms": [0, MINUTE_MS, 2 * MINUTE_MS]})
    index = episode_flow_index(frame["device"].to_numpy(), frame["avail_ms"].to_numpy())
    proba = _softmax(rng.normal(size=(3, 3)))
    logp = np.log(proba)
    episodes = pd.DataFrame({"device": ["A", "B"], "start_ms": [0, 0]})

    out = fixed_bayes_ewma(episodes, index, proba, logp, ["A", "B", "C"], [MINUTE_MS], 1e9)

    np.testing.assert_array_equal(out[MINUTE_MS]["ewma"], out[MINUTE_MS]["bayes"])


# --------------------------------------------------------------------------- #
# First flow
# --------------------------------------------------------------------------- #
def test_first_flow_picks_the_first_and_respects_the_budget() -> None:
    """The first available flow decides; a late one is 'none' under a small budget."""
    frame = pd.DataFrame({"device": ["A", "A", "B"], "avail_ms": [30_000, 90_000, 10_000]})
    index = episode_flow_index(frame["device"].to_numpy(), frame["avail_ms"].to_numpy())
    proba = np.array([[0.9, 0.1], [0.2, 0.8], [0.3, 0.7]])
    episodes = pd.DataFrame({"device": ["A", "B"], "start_ms": [0, 0]})

    out = first_flow(episodes, index, proba, ["A", "B"], [30_000, MINUTE_MS], 60_000)

    # A's first flow is at 0.5 min: inside the 1-min budget but not the 0.5-min one.
    assert out["point_pred"][0] == "A"
    assert out["point_time_minutes"][0] == pytest.approx(0.5)
    assert out["budget_pred"][30_000][0] == "none"
    assert out["budget_pred"][MINUTE_MS][0] == "A"
    # B's flow is at 10 s, so it decides under the smallest budget.
    assert out["budget_pred"][30_000][1] == "B"


def test_first_flow_none_after_the_cap() -> None:
    """No flow before the cap -> 'none', time = cap and undecided."""
    index = {"A": (np.zeros(0, dtype="int64"), np.zeros(0, dtype="int64"))}
    proba = np.zeros((0, 2))
    episodes = pd.DataFrame({"device": ["A"], "start_ms": [0]})

    out = first_flow(episodes, index, proba, ["A", "B"], [MINUTE_MS], 3 * MINUTE_MS)

    assert out["point_pred"][0] == "none"
    assert out["point_time_minutes"][0] == pytest.approx(3.0)
    assert bool(out["point_undecided"][0]) is True
    assert out["budget_pred"][MINUTE_MS][0] == "none"


# --------------------------------------------------------------------------- #
# SPRT
# --------------------------------------------------------------------------- #
def test_sprt_capped_stops_and_marks_undecided() -> None:
    """A reachable threshold stops at the right flow; an unreachable one is undecided."""
    frame = pd.DataFrame({"device": ["A", "A"], "avail_ms": [MINUTE_MS, 2 * MINUTE_MS]})
    index = episode_flow_index(frame["device"].to_numpy(), frame["avail_ms"].to_numpy())
    logp = np.log(np.array([[0.6, 0.4], [0.2, 0.8]]))
    episodes = pd.DataFrame({"device": ["A"], "start_ms": [0]})

    out = sprt_capped(episodes, index, logp, ["A", "B"], [0.3, 20.0], 5)

    # gap after flow 1 is log(0.6/0.4) = 0.405 >= 0.3 -> stop at the first flow.
    assert out[0.3]["y_pred"][0] == "A"
    assert out[0.3]["time_minutes"][0] == pytest.approx(1.0)
    assert bool(out[0.3]["undecided"][0]) is False
    # 20 is never reached: the decision is the argmax at the cap and undecided.
    assert out[20.0]["y_pred"][0] == "B"
    assert out[20.0]["time_minutes"][0] == pytest.approx(5.0)
    assert bool(out[20.0]["undecided"][0]) is True


# --------------------------------------------------------------------------- #
# Episodes
# --------------------------------------------------------------------------- #
def test_build_episodes_respects_cap_and_availability() -> None:
    """Starts need a 1:1 flow in [s, s+cap) and the cap must fit before the grid end."""
    device_avail = {
        "A": np.array([10 * MINUTE_MS]),
        "B": np.array([1000 * MINUTE_MS]),
        "C": np.array([55 * MINUTE_MS]),
    }
    starts = np.arange(0, 100, 10) * MINUTE_MS
    episodes = build_episodes(starts, device_avail, 60 * MINUTE_MS, 100 * MINUTE_MS)

    by_device = {
        device: sorted(int(s) // MINUTE_MS for s in group["start_ms"])
        for device, group in episodes.groupby("device")
    }
    assert by_device["A"] == [0, 10]
    assert by_device["C"] == [0, 10, 20, 30, 40]
    assert "B" not in by_device  # never available in a kept window
    # The start at 50 min is dropped: 50 + 60 > 100.
    assert max(by_device["C"]) == 40


# --------------------------------------------------------------------------- #
# Oracle
# --------------------------------------------------------------------------- #
def test_oracle_packet_pred_a_closed_form() -> None:
    """pred_A = 1 - (1 - 1/n)^count for a small hand case."""
    episodes = pd.DataFrame({"device": ["A"], "start_ms": [0]})
    packets = {"A": np.array([1_000, 2_000, 3_000, 10 * MINUTE_MS])}
    sampled = {"A": np.array([2_000])}
    flows = {"A": np.array([5 * MINUTE_MS])}

    out = oracle_bounds(episodes, packets, sampled, flows, 100, [MINUTE_MS], 10 * MINUTE_MS)

    # Three packets inside [0, 60 s); 1 - 0.99**3.
    assert out["pred_A"][MINUTE_MS][0] == pytest.approx(1.0 - 0.99**3)
    assert bool(out["measured"][MINUTE_MS][0]) is True
    assert bool(out["flow_available"][MINUTE_MS][0]) is False
    assert out["count"][MINUTE_MS][0] == 3
    assert out["t_packet_minutes"][0] == pytest.approx(2.0 / 60.0)
    assert out["t_flow_minutes"][0] == pytest.approx(5.0)


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def test_per_device_recall_and_wilcoxon() -> None:
    """Recall is exact-match per device; the Wilcoxon row pairs over devices."""
    y_true = np.array(["A", "A", "B", "B"], dtype=object)
    y_pred = np.array(["A", "B", "B", "B"], dtype=object)
    recalls = per_device_recall(y_true, y_pred)
    assert recalls["A"] == (0.5, 2)
    assert recalls["B"] == (1.0, 2)

    other = {"A": (0.0, 2), "B": (1.0, 2)}
    row = wilcoxon_rows(recalls, other, rate=100, t=10, method_a="bayes", method_b="fixed")
    assert row["n_devices"] == 2
    assert row["median_difference"] == pytest.approx(0.25)


def test_wilcoxon_counts_improved_and_ties() -> None:
    """k_improved counts strictly positive differences; exact ties are not counted."""
    a = {"A": (0.5, 1), "B": (0.5, 1), "C": (0.5, 1)}
    b = {"A": (0.4, 1), "B": (0.5, 1), "C": (0.6, 1)}
    row = wilcoxon_rows(a, b, rate=1, t=30, method_a="sprt@5", method_b="fixed@matched")
    assert row["n_devices"] == 3
    assert row["k_improved"] == 1
    assert row["n_tied"] == 1
    assert row["median_difference"] == pytest.approx(0.0)


# --------------------------------------------------------------------------- #
# Matched-time interpolation
# --------------------------------------------------------------------------- #
def test_interp_at_time_inside_at_grid_and_clamped() -> None:
    """Log-t interpolation inside the grid, exact at a grid point, clamped outside."""
    budgets = [1, 10, 100]
    values = [0.0, 1.0, 2.0]

    # Inside a grid cell: half-way in log space between 1 and 100 is 10.
    value, clamped = interp_at_time([1, 100], [0.0, 2.0], 10.0)
    assert clamped is False
    assert value == pytest.approx(1.0)

    # At a grid point the exact value is returned, not flagged.
    for grid, expected in zip(budgets, values, strict=True):
        value, clamped = interp_at_time(budgets, values, grid)
        assert clamped is False
        assert value == pytest.approx(expected)

    # Outside the grid the nearest endpoint is returned and the row is flagged.
    low, low_clamped = interp_at_time(budgets, values, 0.5)
    high, high_clamped = interp_at_time(budgets, values, 1000.0)
    assert (low, low_clamped) == (0.0, True)
    assert (high, high_clamped) == (2.0, True)


# --------------------------------------------------------------------------- #
# Per-device macro share
# --------------------------------------------------------------------------- #
def test_macro_device_share_differs_from_the_pooled_share() -> None:
    """The macro average weights every device equally, the pooled share does not."""
    y_true = np.array(["A", "A", "A", "B"], dtype=object)
    flags = {MINUTE_MS: np.array([1.0, 1.0, 1.0, 0.0])}
    macro = macro_device_share(flags, y_true)
    pooled = float(np.mean(flags[MINUTE_MS]))
    # A is always covered, B never: macro = 0.5 while pooled = 0.75.
    assert macro[MINUTE_MS] == pytest.approx(0.5)
    assert pooled == pytest.approx(0.75)
    assert macro[MINUTE_MS] != pytest.approx(pooled)
