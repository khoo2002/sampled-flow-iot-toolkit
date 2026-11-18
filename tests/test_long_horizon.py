"""Tests for the long-horizon helper functions (Task I)."""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from iotdrift.eval.long_horizon_report import (
    RANDOM_HORIZON,
    SUMMARY_COLUMNS,
    build_aut_rows,
    horizon_days,
    summary_row,
)
from iotdrift.eval.windows import restrict_universe


def _week(start: dt.date, length: int = 7) -> list[dt.date]:
    """Return ``length`` consecutive days from ``start``."""
    return [start + dt.timedelta(days=index) for index in range(length)]


def test_horizon_days_is_middle_of_the_week() -> None:
    """7-day weeks sit at their fourth day; the +1 week is 34 days out."""
    train_end = dt.date(2016, 11, 23)

    assert horizon_days(train_end, _week(dt.date(2016, 12, 24))) == pytest.approx(34.0)
    assert horizon_days(train_end, _week(dt.date(2016, 11, 24))) == pytest.approx(4.0)
    assert horizon_days(train_end, [dt.date(2016, 11, 27)]) == pytest.approx(4.0)


def test_horizon_days_empty_raises() -> None:
    """A horizon needs at least one day."""
    with pytest.raises(ValueError):
        horizon_days(dt.date(2016, 11, 23), [])


def test_restrict_universe_keeps_only_scored_devices() -> None:
    """The reference universe is cut down to the scored device set."""
    universe = pd.DataFrame({"device": ["A", "A", "B", "C"], "bin": [0, 1, 0, 0]})

    restricted = restrict_universe(universe, ["A", "C"])

    assert list(restricted["device"]) == ["A", "A", "C"]
    assert list(restricted["bin"]) == [0, 1, 0]
    assert list(restricted.columns) == ["device", "bin"]


def test_summary_row_has_every_column_and_the_values() -> None:
    """summary_row is a pure function returning the fixed column set."""
    row = summary_row(
        model="random_forest",
        rate=1,
        horizon="test_p1",
        days_after_train=34.0,
        device_set="per_horizon",
        n_devices=8,
        n_seeds=3,
        window_macro_f1=(0.5, 0.1),
        covered_macro_f1=(0.7, 0.05),
        coverage=0.6,
        flow_macro_f1=(0.4, 0.02),
        n_universe=100,
        n_covered=60,
        n_extra=2,
        use_src_port=False,
        timeout_mode="scaled",
        drop_device_to_device=True,
    )

    assert list(row.keys()) == SUMMARY_COLUMNS
    assert row["window_macro_f1_mean"] == pytest.approx(0.5)
    assert row["window_macro_f1_std"] == pytest.approx(0.1)
    assert row["covered_macro_f1_mean"] == pytest.approx(0.7)
    assert row["coverage"] == pytest.approx(0.6)
    assert row["n_seeds"] == 3
    assert row["use_src_port"] is False
    assert row["timeout_mode"] == "scaled"


def test_random_summary_row_leaves_window_metrics_missing() -> None:
    """A random-split row fills only the flow metrics."""
    row = summary_row(
        model="lightgbm",
        rate=1,
        horizon=RANDOM_HORIZON,
        days_after_train=4.0,
        device_set="per_horizon",
        n_devices=14,
        n_seeds=3,
        flow_macro_f1=(0.9, 0.01),
    )

    assert pd.isna(row["window_macro_f1_mean"])
    assert pd.isna(row["coverage"])
    assert row["flow_macro_f1_mean"] == pytest.approx(0.9)


def test_build_aut_rows_uses_test_horizons_only() -> None:
    """AUT ignores +0 and reduces a straight 0.8..0.2 curve to 0.5."""
    rows = [
        summary_row(
            model="random_forest",
            rate=1,
            horizon=horizon,
            days_after_train=days,
            device_set="per_horizon",
            n_devices=8,
            n_seeds=1,
            window_macro_f1=(value, 0.0),
            covered_macro_f1=(value, 0.0),
            coverage=0.5,
        )
        for horizon, days, value in [
            ("plus0", 4.0, 1.0),
            ("test_p1", 34.0, 0.8),
            ("test_p2", 63.0, 0.6),
            ("test_p4", 122.0, 0.4),
            ("test_latest", 138.0, 0.2),
        ]
    ]

    aut_rows = build_aut_rows(rows, ["test_p1", "test_p2", "test_p4", "test_latest"])

    assert len(aut_rows) == 1
    assert aut_rows[0]["n_horizons"] == 4
    assert aut_rows[0]["aut_equal"] == pytest.approx(0.5)
    assert aut_rows[0]["aut_equal_covered"] == pytest.approx(0.5)
