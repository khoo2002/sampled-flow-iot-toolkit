"""Tests for the Round 5 adaptive rules (synthetic data only)."""

from __future__ import annotations

import numpy as np
import pytest

from iotdrift.eval.round5 import (
    assemble_dump,
    first_k_episode,
    first_tau_episode,
    majority_label,
    sprt_anytime,
)

MINUTE_MS = 60_000
CLASSES = ["A", "B", "C"]


# --------------------------------------------------------------------------- #
# first_k
# --------------------------------------------------------------------------- #
def test_first_k_tie_broken_by_mean_probability() -> None:
    """A 1-1 vote tie goes to the tied label with the higher mean probability."""
    times = np.array([1 * MINUTE_MS, 2 * MINUTE_MS], dtype="int64")
    rows = np.array([0, 1], dtype="int64")
    # Flow 1 votes A, flow 2 votes B: the counts tie at 1-1.
    proba = np.array([[0.55, 0.45, 0.0], [0.20, 0.80, 0.0]])

    point, time_min, _ = first_k_episode(
        times, rows, proba, CLASSES, 0, 10 * MINUTE_MS, 2, [5 * MINUTE_MS]
    )
    # mean p(B) = 0.625 > mean p(A) = 0.375, so B wins the tie.
    assert point == "B"
    assert time_min == pytest.approx(2.0)

    # The same shape but with A holding the higher mean probability.
    proba_a = np.array([[0.90, 0.10, 0.0], [0.45, 0.55, 0.0]])
    point_a, _, _ = first_k_episode(
        times, rows, proba_a, CLASSES, 0, 10 * MINUTE_MS, 2, [5 * MINUTE_MS]
    )
    assert point_a == "A"


def test_majority_label_three_way_tie() -> None:
    """A three-way tie keeps the class with the highest mean probability."""
    class_indices = np.array([0, 1, 2], dtype=int)
    probs = np.array([[0.3, 0.3, 0.4], [0.3, 0.3, 0.4], [0.3, 0.3, 0.4]])
    classes_arr = np.asarray(CLASSES, dtype=object)
    assert majority_label(class_indices, probs, classes_arr) == "C"


def test_first_k_fewer_than_k_flows_decides_at_the_cap() -> None:
    """Fewer than k flows: vote on the flows seen and decide at the cap."""
    times = np.array([1 * MINUTE_MS, 2 * MINUTE_MS], dtype="int64")
    rows = np.array([0, 1], dtype="int64")
    proba = np.array([[0.1, 0.1, 0.8], [0.1, 0.2, 0.7]])

    point, time_min, anytime = first_k_episode(
        times, rows, proba, CLASSES, 0, 10 * MINUTE_MS, 5, [5 * MINUTE_MS]
    )
    assert point == "C"
    assert time_min == pytest.approx(10.0)  # decided at the cap
    # A budget before the cap still sees the flows and votes the same way.
    assert anytime[5 * MINUTE_MS] == "C"


def test_first_k_no_flow_is_none_at_the_cap() -> None:
    """No flow at all -> 'none' with decision time = cap at every budget."""
    times = np.zeros(0, dtype="int64")
    rows = np.zeros(0, dtype="int64")
    proba = np.zeros((0, 3))
    point, time_min, anytime = first_k_episode(
        times, rows, proba, CLASSES, 0, 10 * MINUTE_MS, 3, [5 * MINUTE_MS]
    )
    assert point == "none"
    assert time_min == pytest.approx(10.0)
    assert anytime[5 * MINUTE_MS] == "none"


# --------------------------------------------------------------------------- #
# first_tau
# --------------------------------------------------------------------------- #
def test_first_tau_caps_a_late_tau_at_the_cap() -> None:
    """tau beyond the cap: the window runs to the cap and the time is the cap."""
    times = np.array([2 * MINUTE_MS, 7 * MINUTE_MS], dtype="int64")
    rows = np.array([0, 1], dtype="int64")
    # Flow 1 votes A, flow 7 votes B.  With tau = 20 the window is capped at 10
    # min, so both flows are in and B (higher mean) wins.
    proba = np.array([[0.6, 0.4, 0.0], [0.1, 0.9, 0.0]])

    point, time_min, anytime = first_tau_episode(
        times, rows, proba, CLASSES, 0, 10 * MINUTE_MS, 20 * MINUTE_MS, [5 * MINUTE_MS]
    )
    assert point == "B"
    assert time_min == pytest.approx(10.0)
    # Forced at 5 min only flow 1 is seen, so the anytime label is A.
    assert anytime[5 * MINUTE_MS] == "A"


def test_first_tau_no_flow_is_none_at_the_cap() -> None:
    """No flow -> 'none' at the cap."""
    times = np.zeros(0, dtype="int64")
    rows = np.zeros(0, dtype="int64")
    proba = np.zeros((0, 3))
    point, time_min, _ = first_tau_episode(
        times, rows, proba, CLASSES, 0, 10 * MINUTE_MS, 2 * MINUTE_MS, [5 * MINUTE_MS]
    )
    assert point == "none"
    assert time_min == pytest.approx(10.0)


# --------------------------------------------------------------------------- #
# Anytime columns of an adaptive method
# --------------------------------------------------------------------------- #
def test_first_k_anytime_before_and_after_the_decision_time() -> None:
    """Forced at a budget before the decision, the own decision after it."""
    times = np.array([1 * MINUTE_MS, 2 * MINUTE_MS, 3 * MINUTE_MS], dtype="int64")
    rows = np.array([0, 1, 2], dtype="int64")
    proba = np.array([[0.9, 0.1, 0.0], [0.1, 0.9, 0.0], [0.2, 0.8, 0.0]])

    point, time_min, anytime = first_k_episode(
        times, rows, proba, CLASSES, 0, 10 * MINUTE_MS, 3, [2 * MINUTE_MS, 5 * MINUTE_MS]
    )
    assert time_min == pytest.approx(3.0)
    assert point == "B"  # majority A, B, B
    # At 2 min only flow 1 has arrived (first_k sees the flows in [s, s + b)).
    assert anytime[2 * MINUTE_MS] == "A"
    # At 5 min the decision time has passed, so the own decision is kept.
    assert anytime[5 * MINUTE_MS] == "B"


# --------------------------------------------------------------------------- #
# SPRT forced decision
# --------------------------------------------------------------------------- #
def test_sprt_anytime_is_argmax_of_the_accumulated_score() -> None:
    """Forced labels are the arg-max of the summed log-probabilities per budget."""
    times = np.array([1 * MINUTE_MS, 2 * MINUTE_MS], dtype="int64")
    logp = np.log(np.array([[0.6, 0.4, 1e-6], [0.2, 0.8, 1e-6]]))
    prefix = np.zeros((3, 3))
    np.cumsum(logp, axis=0, out=prefix[1:])

    out = sprt_anytime(times, prefix, CLASSES, 0, [1 * MINUTE_MS, 3 * MINUTE_MS])
    # At exactly 1 min the window [s, s + b) is empty (strict).
    assert out[1 * MINUTE_MS] == "none"
    # At 3 min both flows are summed: A = log 0.6 + log 0.2 < B.
    assert out[3 * MINUTE_MS] == "B"


# --------------------------------------------------------------------------- #
# Dump schema
# --------------------------------------------------------------------------- #
def test_assemble_dump_schema() -> None:
    """The dump frame has one row per episode and point and the anytime columns."""
    devices = np.array(["dev_a", "dev_b"], dtype=object)
    episode_ids = np.array([0, 1], dtype="int64")
    points = [
        {
            "method": "fixed",
            "param": "5",
            "pred": np.array(["dev_a", "none"], dtype=object),
            "time_min": np.array([5.0, 5.0]),
            "anytime": {
                1: np.array(["dev_a", "none"], dtype=object),
                5: np.array(["dev_a", "dev_b"], dtype=object),
            },
        }
    ]

    frame = assemble_dump(7, 0, devices, episode_ids, points, [1, 5])

    assert list(frame.columns) == [
        "rate",
        "seed",
        "episode_id",
        "device",
        "method",
        "param",
        "decision_time_min",
        "pred_final",
        "pred_at_1",
        "pred_at_5",
    ]
    assert frame["rate"].tolist() == [7, 7]
    assert frame["pred_final"].tolist() == ["dev_a", "none"]
    assert frame["pred_at_5"].tolist() == ["dev_a", "dev_b"]
    assert frame["decision_time_min"].tolist() == [5.0, 5.0]
