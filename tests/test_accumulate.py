"""Tests for the evidence-accumulation accumulators (small synthetic data only)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from iotdrift.eval.accumulate import (
    availability_frame,
    episode_predictions,
    monotone_envelope,
    occupied_bins,
    per_device_minute_totals,
    reached_x,
    sliding_bayes_predictions,
    sprt_episode,
)
from iotdrift.models.calibration import apply_temperature, ece, fit_temperature, smooth

MINUTE_MS = 60_000


def _flows(records: list[tuple[str, int]]) -> pd.DataFrame:
    """Build a flow frame with the two columns the accumulators read."""
    return pd.DataFrame(
        {
            "device": [device for device, _ in records],
            "flow_start_ms": [start for _, start in records],
        }
    )


def _softmax(values: np.ndarray) -> np.ndarray:
    """Row-wise softmax."""
    shifted = values - values.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #
def test_smooth_removes_zeros_and_keeps_rows_normalised() -> None:
    """Smoothing never leaves a zero and each row still sums to 1."""
    p = np.array([[0.0, 1.0], [0.5, 0.5], [0.25, 0.75]])
    smoothed = smooth(p, 1e-3)
    assert np.all(smoothed > 0.0)
    assert np.allclose(smoothed.sum(axis=1), 1.0)


def test_apply_temperature_one_is_identity_on_smoothed_rows() -> None:
    """tau = 1 leaves any strictly positive row unchanged."""
    p = smooth(np.array([[0.0, 1.0], [0.9, 0.1]]), 1e-3)
    assert np.allclose(apply_temperature(p, 1.0), p)


def test_fit_temperature_recovers_a_known_temperature() -> None:
    """Labels drawn from softmax(z) and raw probs softmax(2 z) recover tau = 2."""
    rng = np.random.default_rng(0)
    true_tau = 2.0
    n, k = 40_000, 5
    z = rng.normal(size=(n, k))
    q = _softmax(z)
    y_idx = (q.cumsum(axis=1) < rng.random((n, 1))).sum(axis=1)
    raw = _softmax(z * true_tau)

    fitted = fit_temperature(smooth(raw, 1e-6), y_idx, (0.05, 20.0))

    assert abs(fitted - true_tau) / true_tau < 0.10


def test_ece_is_zero_for_a_perfectly_calibrated_bin() -> None:
    """Four of five rows correct at confidence 0.8 -> ECE 0."""
    p = np.array([[0.8, 0.2]] * 5)
    y_idx = np.array([0, 0, 0, 0, 1])
    value, bins = ece(p, y_idx, 10)
    assert value == pytest.approx(0.0)
    occupied = [b for b in bins if b["count"]]
    assert len(occupied) == 1
    assert occupied[0]["conf"] == pytest.approx(0.8)
    assert occupied[0]["acc"] == pytest.approx(0.8)
    assert occupied[0]["count"] == 5


def test_ece_hand_computed_case() -> None:
    """Confidence 0.7 but accuracy 0.5 -> ECE = |0.5 - 0.7| = 0.2."""
    p = np.array([[0.7, 0.3]] * 4)
    y_idx = np.array([0, 0, 1, 1])
    value, bins = ece(p, y_idx, 10)
    assert value == pytest.approx(0.2)
    occupied = [b for b in bins if b["count"]]
    assert len(occupied) == 1
    assert occupied[0]["count"] == 4
    assert occupied[0]["conf"] == pytest.approx(0.7)
    assert occupied[0]["acc"] == pytest.approx(0.5)


# --------------------------------------------------------------------------- #
# Sliding mean and Bayesian sum
# --------------------------------------------------------------------------- #
def test_sliding_mean_matches_a_hand_computation() -> None:
    """A single device, two flows, H = 3: the decisions follow the hand mean."""
    frame = _flows([("A", 0), ("A", 2 * MINUTE_MS)])
    proba = np.array([[0.8, 0.2], [0.4, 0.6]])
    universe_counts = {"A": np.array([1.0, 0.0, 1.0, 0.0, 0.0, 0.0])}

    out = sliding_bayes_predictions(
        frame, proba, np.log(proba), np.log(proba), ["A", "B"], universe_counts, 0, 6, [3]
    )

    # Decisions at t = 0..4; the window mean flips to B only after the second flow.
    assert list(out["sliding"][3]) == ["A", "A", "A", "B", "B"]
    assert list(out["y_true"][3]) == ["A"] * 5


def test_empty_horizon_gives_none() -> None:
    """A universe device with no rate-N flow is predicted 'none' everywhere."""
    frame = _flows([]).astype({"device": object, "flow_start_ms": "int64"})
    universe_counts = {"A": np.array([1.0, 0.0, 0.0, 0.0])}

    out = sliding_bayes_predictions(
        frame,
        np.zeros((0, 2)),
        np.zeros((0, 2)),
        np.zeros((0, 2)),
        ["A", "B"],
        universe_counts,
        0,
        4,
        [1],
    )

    assert list(out["sliding"][1]) == ["none"]
    assert list(out["bayes"][1]) == ["none"]


def test_bayes_disagrees_with_the_mean_where_the_hand_case_says_so() -> None:
    """A hand case where the mean-argmax is A but the log-sum-argmax is B."""
    frame = _flows([("A", 0), ("A", MINUTE_MS)])
    proba = np.array([[0.60, 0.35, 0.05], [0.30, 0.52, 0.18]])
    universe_counts = {"A": np.array([1.0, 1.0, 0.0, 0.0, 0.0])}

    out = sliding_bayes_predictions(
        frame, proba, np.log(proba), np.log(proba), ["A", "B", "C"], universe_counts, 0, 5, [2]
    )

    # At t = 1 both flows are in the window: mean -> A (0.45 > 0.435), log-sum -> B.
    assert out["sliding"][2][1] == "A"
    assert out["bayes"][2][1] == "B"


# --------------------------------------------------------------------------- #
# SPRT
# --------------------------------------------------------------------------- #
def _cum_logs(proba: np.ndarray) -> np.ndarray:
    """Prefix sums of the row log-probabilities, with a leading zero row."""
    cum = np.zeros((len(proba) + 1, proba.shape[1]))
    np.cumsum(np.log(proba), axis=0, out=cum[1:])
    return cum


def test_sprt_stops_at_the_right_flow_and_time() -> None:
    """The first flow whose top-runner gap reaches the threshold wins."""
    starts = np.array([MINUTE_MS, 2 * MINUTE_MS, 3 * MINUTE_MS])
    proba = np.array([[0.6, 0.4], [0.2, 0.8], [0.3, 0.7]])
    decisions = sprt_episode(starts, _cum_logs(proba), ["A", "B"], 0, 60, [0.3, 1.5, 5.0])

    assert decisions[0.3] == ("A", 1.0, True)
    assert decisions[1.5] == ("B", 3.0, True)


def test_sprt_falls_back_to_the_full_window_argmax() -> None:
    """A threshold that is never reached decides at 60 minutes without stopping."""
    starts = np.array([MINUTE_MS, 2 * MINUTE_MS, 3 * MINUTE_MS])
    proba = np.array([[0.6, 0.4], [0.2, 0.8], [0.3, 0.7]])
    decisions = sprt_episode(starts, _cum_logs(proba), ["A", "B"], 0, 60, [5.0])

    assert decisions[5.0] == ("B", 60.0, False)


def test_sprt_without_flows_is_none() -> None:
    """An episode window with no flow gives 'none' at the full horizon."""
    decisions = sprt_episode(
        np.array([], dtype="int64"), np.zeros((1, 2)), ["A", "B"], 0, 60, [1.0]
    )
    assert decisions[1.0] == ("none", 60.0, False)


# --------------------------------------------------------------------------- #
# Fixed-budget episode baselines and the export timing
# --------------------------------------------------------------------------- #
def test_fixed_episode_uses_the_window_and_excludes_the_edge() -> None:
    """Flows inside [s, s+H) decide; the flow exactly at s+H does not."""
    # One episode start at s = 0 (1:1 universe flow at minute 0, 60-bin grid).
    frame = _flows([("A", 0), ("A", 1 * MINUTE_MS)])
    proba = np.array([[0.9, 0.1], [0.05, 0.95]])
    universe = {"A": np.concatenate([[1.0], np.zeros(59)])}

    out = episode_predictions(
        frame, proba, np.log(proba), ["A", "B"], universe, 0, 60, 10, 60, [1, 2]
    )

    # H = 1: window [0, 1) holds only the first flow (the one at s+H is out).
    assert list(out[1]["fixed"]) == ["A"]
    # H = 2: window [0, 2) holds both, the mean flips to B.
    assert list(out[2]["fixed"]) == ["B"]
    assert list(out[1]["y_true"]) == ["A"]


def test_fixed_episode_empty_window_gives_none() -> None:
    """A universe device with no rate-N flow is predicted 'none'."""
    frame = _flows([("A", 0)])
    proba = np.array([[0.99, 0.01]])
    universe = {
        "A": np.concatenate([[1.0], np.zeros(59)]),
        "B": np.concatenate([[1.0], np.zeros(59)]),
    }

    out = episode_predictions(frame, proba, np.log(proba), ["A", "B"], universe, 0, 60, 10, 60, [1])

    assert list(out[1]["fixed"]) == ["A", "none"]
    assert list(out[1]["bayes"]) == ["A", "none"]


def test_export_timing_moves_a_flow_past_the_budget() -> None:
    """A flow available only after s+H is not used under the export rule."""
    frame = pd.DataFrame({"device": ["A"], "flow_start_ms": [0], "flow_end_ms": [0]})
    avail = availability_frame(frame, 120_000)  # 120 s idle -> available at minute 2
    proba = np.array([[0.9, 0.1]])
    universe = {"A": np.concatenate([[1.0], np.zeros(59)])}

    start = episode_predictions(
        frame, proba, np.log(proba), ["A", "B"], universe, 0, 60, 10, 60, [1]
    )
    export = episode_predictions(
        avail, proba, np.log(proba), ["A", "B"], universe, 0, 60, 10, 60, [1], "avail_ms"
    )

    assert list(start[1]["fixed"]) == ["A"]  # start rule: inside [0, 1)
    assert list(export[1]["fixed"]) == ["none"]  # export rule: available at minute 2


def test_availability_frame_rejects_end_before_start() -> None:
    """An impossible flow (end before start) is rejected loudly."""
    frame = pd.DataFrame({"flow_start_ms": [10], "flow_end_ms": [5]})
    with pytest.raises(AssertionError):
        availability_frame(frame, 0)


def test_occupied_bins_drops_empty_bins() -> None:
    """Empty reliability bins are dropped before plotting."""
    bins = [{"conf": 0.0, "acc": 0.0, "count": 0}, {"conf": 0.5, "acc": 0.4, "count": 3}]
    kept = occupied_bins(bins)
    assert len(kept) == 1
    assert kept[0]["count"] == 3


# --------------------------------------------------------------------------- #
# Interpolation
# --------------------------------------------------------------------------- #
def test_monotone_envelope_takes_the_running_maximum() -> None:
    """The envelope sorts by x and replaces dips with the running maximum."""
    xs, env = monotone_envelope([3.0, 1.0, 2.0], [0.5, 0.9, 0.6])
    assert list(xs) == [1.0, 2.0, 3.0]
    assert list(env) == [0.9, 0.9, 0.9]


def test_reached_x_interpolates_in_log_x() -> None:
    """Between (2, 0.8) and (4, 0.95), y = 0.9 sits at x = 2**(5/3)."""
    x = reached_x([1, 2, 4], [0.5, 0.8, 0.95], 0.9)
    assert x == pytest.approx(2 ** (5 / 3))
    assert reached_x([1, 2, 4], [0.1, 0.2, 0.3], 0.9) is None


# --------------------------------------------------------------------------- #
# Guard: no feature columns are read
# --------------------------------------------------------------------------- #
def test_accumulators_only_read_device_and_flow_start_ms() -> None:
    """Extra feature columns do not change the minute totals."""
    values = np.array([[0.6, 0.4], [0.2, 0.8]])
    frame = _flows([("A", 0), ("A", MINUTE_MS)])
    noisy = frame.assign(src_port=[1234, 5678], packets=[1.0, 2.0], day=["x", "y"])

    with_features = per_device_minute_totals(noisy, values, 0, 4)
    bare = per_device_minute_totals(frame, values, 0, 4)

    np.testing.assert_allclose(with_features["A"][0], bare["A"][0])
    np.testing.assert_allclose(with_features["A"][1], bare["A"][1])
    # The totals only map device -> (counts, sums); no feature survives.
    assert len(with_features["A"]) == 2
