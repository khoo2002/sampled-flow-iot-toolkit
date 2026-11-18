"""Tests for the fixed-universe window evaluation (synthetic frames only)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from iotdrift.eval.windows import (
    idle_timeout_ms_for,
    reference_universe,
    score_windows,
    window_keys,
    window_predictions,
)
from iotdrift.features.build import split_xy

BIN_MS = 600_000  # 10 minutes in milliseconds
CLASSES = ["A", "B"]


def _flows(records: list[tuple[str, int]]) -> pd.DataFrame:
    """Build a flow frame with just the two columns windowing reads."""
    return pd.DataFrame(
        {
            "device": [device for device, _ in records],
            "flow_start_ms": [start for _, start in records],
        }
    )


def _one_hot(devices: list[str]) -> np.ndarray:
    """Return a one-hot probability matrix in ``CLASSES`` order for devices."""
    matrix = np.zeros((len(devices), len(CLASSES)))
    for row, device in enumerate(devices):
        for index in range(len(CLASSES)):
            matrix[row, index] = 0.9 if index == CLASSES.index(device) else 0.1
    return matrix


def test_universe_is_identical_across_rates() -> None:
    """A sparser rate is scored on the SAME universe; lost windows become misses."""
    rate1 = _flows(
        [
            ("A", 1 * 60_000),  # bin 0
            ("A", 12 * 60_000),  # bin 1
            ("A", 25 * 60_000),  # bin 2
            ("B", 5 * 60_000),  # bin 0
            ("B", 40 * 60_000),  # bin 4
        ]
    )
    # Rate 1000 keeps only some flows; A's bin-1 window disappears entirely.
    rate1000 = _flows(
        [
            ("A", 1 * 60_000),
            ("A", 25 * 60_000),
            ("B", 5 * 60_000),
        ]
    )

    universe = reference_universe(rate1, 10, CLASSES)
    assert len(universe) == 5

    preds1 = window_predictions(rate1, _one_hot(list(rate1["device"])), CLASSES, 10, "mean")
    preds1000 = window_predictions(
        rate1000, _one_hot(list(rate1000["device"])), CLASSES, 10, "mean"
    )
    score1 = score_windows(universe, preds1, CLASSES)
    score1000 = score_windows(universe, preds1000, CLASSES)

    # Same universe, so the scored row set is identical; only coverage differs.
    assert score1["n_universe"] == score1000["n_universe"] == 5
    assert set(score1["per_device_coverage"]) == set(score1000["per_device_coverage"])
    assert score1["coverage"] == pytest.approx(1.0)
    assert score1000["coverage"] == pytest.approx(3 / 5)
    assert score1000["window_macro_f1"] < score1["window_macro_f1"]


def test_empty_window_counts_as_wrong() -> None:
    """One universe window has no prediction; exact macro-F1, coverage and covered F1."""
    universe = pd.DataFrame({"device": ["A", "A", "B", "B"], "bin": [0, 1, 0, 1]})
    preds = pd.DataFrame(
        {"device": ["A", "B", "B"], "bin": [0, 0, 1], "pred": ["A", "B", "B"], "n_flows": [1, 1, 1]}
    )

    score = score_windows(universe, preds, CLASSES)

    # A: TP=1, FN=1 -> F1 = 0.6667 (the empty A window is a miss); B: F1 = 1.0.
    assert score["window_macro_f1"] == pytest.approx((2 / 3 + 1.0) / 2)
    assert score["coverage"] == pytest.approx(0.75)
    assert score["covered_macro_f1"] == pytest.approx(1.0)
    assert score["n_universe"] == 4
    assert score["n_covered"] == 3
    assert score["n_extra"] == 0


def test_mean_and_vote_agree_on_unambiguous_window() -> None:
    """When every flow votes for the same class, mean and vote give that class."""
    frame = _flows([("A", 1_000), ("A", 2_000)])
    proba = np.array([[0.9, 0.1], [0.8, 0.2]])

    mean = window_predictions(frame, proba, CLASSES, 10, "mean")
    vote = window_predictions(frame, proba, CLASSES, 10, "vote")

    assert list(mean.columns) == ["device", "bin", "pred", "n_flows"]
    assert mean.loc[0, "pred"] == "A"
    assert vote.loc[0, "pred"] == "A"
    assert int(mean.loc[0, "n_flows"]) == 2


def test_vote_tie_broken_by_mean_probability() -> None:
    """A 1-1 flow vote is broken in favour of the higher mean probability."""
    frame = _flows([("A", 1_000), ("A", 2_000)])
    # Flow 1 votes A, flow 2 votes B (1-1), but the mean probability favours A.
    proba = np.array([[0.60, 0.40], [0.45, 0.55]])

    vote = window_predictions(frame, proba, CLASSES, 10, "vote")

    assert vote.loc[0, "pred"] == "A"


def test_unknown_aggregation_method_raises() -> None:
    """Any method other than mean/vote is rejected."""
    frame = _flows([("A", 1_000)])
    with pytest.raises(ValueError, match="median"):
        window_predictions(frame, np.array([[0.9, 0.1]]), CLASSES, 10, "median")


def test_n_extra_counts_predicted_windows_outside_universe() -> None:
    """A predicted window not in the universe is dropped and counted."""
    universe = pd.DataFrame({"device": ["A"], "bin": [0]})
    preds = pd.DataFrame(
        {"device": ["A", "B", "B"], "bin": [0, 5, 6], "pred": ["A", "B", "B"], "n_flows": [1, 1, 1]}
    )

    score = score_windows(universe, preds, CLASSES)

    assert score["n_universe"] == 1
    assert score["n_extra"] == 2
    assert score["coverage"] == pytest.approx(1.0)


def test_window_keys_matches_manual_binning() -> None:
    """window_keys reads only device and flow_start_ms and bins as expected."""
    frame = _flows([("A", 0), ("B", BIN_MS - 1), ("A", BIN_MS)])
    keys = window_keys(frame, 10)
    assert list(keys.columns) == ["device", "bin", "_row"]
    assert list(keys["bin"]) == [0, 0, 1]


def test_window_keys_start_keeps_old_bins_and_order() -> None:
    """The start rule is today's behaviour: one row per flow, in input order."""
    frame = _flows([("A", 0), ("B", BIN_MS - 1), ("A", BIN_MS), ("B", 3 * BIN_MS + 5)])
    keys = window_keys(frame, 10)

    assert list(keys["device"]) == ["A", "B", "A", "B"]
    assert list(keys["bin"]) == [0, 0, 1, 3]
    assert list(keys["_row"]) == [0, 1, 2, 3]


def _flow_frame(
    records: list[tuple[str, int, int, int]],
) -> pd.DataFrame:
    """Build a flow frame with the four columns the export/span rules read."""
    return pd.DataFrame(
        {
            "device": [record[0] for record in records],
            "flow_start_ms": [record[1] for record in records],
            "flow_end_ms": [record[2] for record in records],
            "expiration_id": [record[3] for record in records],
        }
    )


def test_window_keys_export_uses_end_plus_idle_only_for_idle_expiry() -> None:
    """Idle expiry lands in the end+idle bin; active and end-of-file use the end."""
    frame = _flow_frame(
        [
            ("A", 0, 599_999, 0),  # idle: 599_999 + 60_000 -> bin 1
            ("A", 0, 60_000, 1),  # active: bin 0
            ("A", 0, 1_200_000, -1),  # end of file: bin 2
        ]
    )

    keys = window_keys(frame, 10, rule="export", idle_timeout_ms=60_000)

    assert list(keys["bin"]) == [1, 0, 2]
    assert list(keys["_row"]) == [0, 1, 2]


def test_window_keys_export_needs_idle_timeout() -> None:
    """The export rule cannot be applied without the idle timeout."""
    frame = _flow_frame([("A", 0, 1_000, 0)])
    with pytest.raises(ValueError, match="idle_timeout_ms"):
        window_keys(frame, 10, rule="export")


def test_window_keys_unknown_rule_raises() -> None:
    """A typo in the rule fails loudly."""
    with pytest.raises(ValueError, match="bogus"):
        window_keys(_flows([("A", 0)]), 10, rule="bogus")


def test_window_keys_span_covers_every_bin() -> None:
    """A flow covering three bins gives three rows that share its row index."""
    frame = _flow_frame([("A", 30_000, 2 * BIN_MS + 10, 1)])

    keys = window_keys(frame, 10, rule="span")

    assert list(keys["bin"]) == [0, 1, 2]
    assert list(keys["_row"]) == [0, 0, 0]


def test_window_predictions_span_adds_probabilities_to_every_bin() -> None:
    """Under span a flow contributes its probabilities to each window it spans."""
    frame = _flow_frame([("A", 30_000, 2 * BIN_MS + 10, 1)])

    preds = window_predictions(frame, _one_hot(["A"]), CLASSES, 10, "mean", rule="span")

    assert list(preds["bin"]) == [0, 1, 2]
    assert list(preds["pred"]) == ["A", "A", "A"]
    assert list(preds["n_flows"]) == [1, 1, 1]


def test_reference_universe_export_and_span() -> None:
    """The 1:1 universe is built under the same rule as the scored flows."""
    frame = _flow_frame(
        [
            ("A", 30_000, 30_000, 1),  # bin 0 only
            ("A", 30_000, 2 * BIN_MS + 10, 1),  # bin 0 to bin 2
        ]
    )

    assert list(reference_universe(frame, 10, CLASSES)["bin"]) == [0]
    export = reference_universe(frame, 10, CLASSES, rule="export", idle_timeout_ms=0)
    assert list(export["bin"]) == [0, 2]
    span = reference_universe(frame, 10, CLASSES, rule="span")
    assert list(span["bin"]) == [0, 1, 2]


def test_idle_timeout_ms_for_fixed_and_scaled() -> None:
    """The idle timeout is the rate's scaled value (capped), or the base one."""
    flows_cfg = {
        "idle_timeout_s": 120,
        "active_timeout_s": 1800,
        "idle_timeout_cap_s": 3600,
        "active_timeout_cap_s": 7200,
    }

    assert idle_timeout_ms_for(flows_cfg, 1, "fixed") == 120_000
    assert idle_timeout_ms_for(flows_cfg, 1000, "fixed") == 120_000
    assert idle_timeout_ms_for(flows_cfg, 10, "scaled") == 1_200_000
    assert idle_timeout_ms_for(flows_cfg, 1000, "scaled") == 3_600_000


def test_split_xy_exclude_drops_src_port() -> None:
    """The exclude parameter removes src_port from X but keeps it by default."""
    frame = pd.DataFrame(
        {
            "device": ["A", "B"],
            "src_port": [40000, 40001],
            "dst_port": [443, 53],
            "packets": [1.0, 2.0],
        }
    )

    X_default, _ = split_xy(frame, CLASSES)
    X_excluded, _ = split_xy(frame, CLASSES, exclude=["src_port"])

    assert "src_port" in X_default.columns
    assert "src_port" not in X_excluded.columns
    assert "dst_port" in X_excluded.columns
