"""Tests for the coverage theory (small hand-built frames, no pcaps)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from iotdrift.eval.windows import reference_universe, score_windows
from iotdrift.theory.coverage import (
    attach_sampling_flags,
    flow_coverage,
    packet_events,
    pred_a,
    pred_a_coverage,
    pred_b,
    tstar_from_grid,
    universe_packet_frame,
)


def _packets(records: list[tuple[str, int, float, str | None, str | None]]) -> pd.DataFrame:
    """Build a packet table from (day, idx, ts, src_device, dst_device) tuples."""
    return pd.DataFrame(
        {
            "day": [record[0] for record in records],
            "idx": [record[1] for record in records],
            "ts": [record[2] for record in records],
            "src_device": [record[3] for record in records],
            "dst_device": [record[4] for record in records],
        }
    )


def test_pred_a_matches_the_hand_binomial() -> None:
    """A on n_w = [0, 1, 3] with N = 2 is the mean of [0, 0.5, 0.875]."""
    n_w = np.array([0, 1, 3])
    assert pred_a(n_w, 2).tolist() == pytest.approx([0.0, 0.5, 0.875])
    assert pred_a_coverage(n_w, 2) == pytest.approx(np.mean([0.0, 0.5, 0.875]))


def test_pred_b_formula_on_a_known_lambda() -> None:
    """B is 1 - exp(-lambda * T * 60 / N) for a known lambda."""
    lam = 0.02  # packet events per second
    assert pred_b(lam, 10, 100) == pytest.approx(1.0 - np.exp(-lam * 10 * 60 / 100))


def test_systematic_packet_coverage_hand_count() -> None:
    """A toy stream's systematic coverage matches the hand count."""
    # Ten packets, one per minute, all from device A, in a single day.
    records = [("d1", i, float(i * 60), "A", None) for i in range(10)]
    packets = _packets(records)
    events = attach_sampling_flags(packet_events(packets), len(packets), [2], seed=0)

    # T = 1 min -> packet idx i lives in bin i; the universe holds bins 0..3.
    universe = pd.DataFrame({"device": ["A"] * 4, "bin": [0, 1, 2, 3]})
    merged = universe_packet_frame(events, universe, 1, [2])

    # idx % 2 == 0 keeps packets 0, 2, 4, 6, 8 -> bins 0 and 2 -> 2 of 4 windows.
    assert merged["n_w"].tolist() == [1, 1, 1, 1]
    assert merged["sys2"].mean() == pytest.approx(0.5)
    assert merged["pred_A_2"].mean() == pytest.approx(0.5)


def test_either_endpoint_attribution() -> None:
    """A d2d packet counts for both devices; a self packet counts once."""
    records = [
        ("d1", 0, 0.0, "A", "B"),  # device-to-device
        ("d1", 1, 1.0, "A", None),  # A to a non-IoT host
        ("d1", 2, 2.0, "A", "A"),  # A to itself
    ]
    events = packet_events(_packets(records))
    device_a = events[events["device"] == "A"]
    device_b = events[events["device"] == "B"]

    assert len(device_a) == 3  # every packet counts for A
    assert len(device_b) == 1  # only the d2d packet counts for B
    assert device_a["is_d2d"].tolist() == [True, False, True]
    assert device_b["is_d2d"].tolist() == [True]
    # The self packet is a single event, not two.
    assert int((events["_pkt"] == 2).sum()) == 1


def test_flow_coverage_matches_score_windows() -> None:
    """The flow-level coverage equals score_windows' coverage on a toy universe."""
    classes = ["A", "B"]
    rate1 = pd.DataFrame(
        {"device": ["A", "A", "B"], "flow_start_ms": [60_000, 12 * 60_000, 5 * 60_000]}
    )
    universe = reference_universe(rate1, 10, classes)

    # A rate-N flow covers A's first window and B's window, but not A's second.
    preds = pd.DataFrame({"device": ["A", "B"], "bin": [0, 0], "pred": ["A", "B"]})
    expected = score_windows(universe, preds, classes)["coverage"]

    assert flow_coverage(universe, preds) == pytest.approx(expected)
    assert expected == pytest.approx(2 / 3)


def test_tstar_interpolation_and_flags() -> None:
    """T* interpolates in log T and reports the reached/<=1/not-reached flags."""
    grid = [1, 2, 4, 8, 16]
    value, flag = tstar_from_grid(grid, [0.2, 0.4, 0.5, 0.95, 0.99], 0.9)
    expected = np.exp(np.log(4) + (0.9 - 0.5) / (0.95 - 0.5) * (np.log(8) - np.log(4)))
    assert flag == "reached"
    assert value == pytest.approx(expected)

    assert tstar_from_grid(grid, [0.95, 0.96, 0.97, 0.98, 0.99], 0.9) == (1.0, "<=1")

    value, flag = tstar_from_grid(grid, [0.1, 0.2, 0.3, 0.4, 0.5], 0.9)
    assert flag == "not_reached"
    assert np.isnan(value)
