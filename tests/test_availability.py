"""Tests for the availability matrix and design search (synthetic data only)."""

from __future__ import annotations

import datetime as dt
import itertools
from pathlib import Path

import pandas as pd

from iotdrift.data.availability import (
    availability_matrix,
    candidate_weeks,
    load_coverage,
    propose_design,
    train_devices,
    week_devices,
)


def _date(value: str) -> dt.date:
    """Parse an ISO date string."""
    return dt.date.fromisoformat(value)


def _range(start: str, end: str) -> list[str]:
    """ISO date strings for every day from ``start`` to ``end`` inclusive."""
    first, last = _date(start), _date(end)
    return [(first + dt.timedelta(days=i)).isoformat() for i in range((last - first).days + 1)]


def _presence(device_days: dict[str, list[str]], start: str, end: str) -> pd.DataFrame:
    """Build a boolean presence frame over every day from ``start`` to ``end``."""
    first, last = _date(start), _date(end)
    days = [first + dt.timedelta(days=i) for i in range((last - first).days + 1)]
    frame = pd.DataFrame(False, index=sorted(device_days), columns=days)
    for device, dates in device_days.items():
        for value in dates:
            frame.loc[device, _date(value)] = True
    return frame


def _coverage_csv(tmp_path: Path, rows: list[tuple[str, str, int]]) -> Path:
    """Write a tiny ``device,day,packets`` CSV and return its path."""
    path = tmp_path / "coverage.csv"
    body = "".join(f"{device},{day},{packets}\n" for device, day, packets in rows)
    path.write_text("device,day,packets\n" + body, encoding="utf-8")
    return path


def test_load_coverage_drops_bogus_days(tmp_path: Path) -> None:
    """The bad 1970 timestamp row is filtered out and the day column is typed."""
    path = _coverage_csv(
        tmp_path,
        [
            ("A", "1970-07-14", 5),
            ("A", "2016-09-22", 200),
            ("A", "2016-09-23", 0),
        ],
    )

    frame = load_coverage(path, "2016-09-22")

    assert list(frame["day"]) == [_date("2016-09-22"), _date("2016-09-23")]
    assert list(frame["packets"]) == [200, 0]


def test_matrix_fills_missing_days_with_zero(tmp_path: Path) -> None:
    """Every calendar day from the first to the last valid day is a column."""
    path = _coverage_csv(
        tmp_path,
        [
            ("A", "2016-09-22", 150),
            ("A", "2016-09-25", 300),
            ("B", "2016-09-23", 50),
        ],
    )
    coverage = load_coverage(path, "2016-09-22")

    matrix = availability_matrix(coverage, min_packets=100)

    assert list(matrix.index) == ["A", "B"]
    assert list(matrix.columns) == [_date(f"2016-09-{day}") for day in range(22, 26)]
    assert matrix.loc["A", _date("2016-09-24")] == 0  # gap -> 0 packets
    assert matrix.loc["A", _date("2016-09-22")] == 150
    assert matrix.loc["B", _date("2016-09-25")] == 0  # missing device/day -> 0


def test_train_devices_threshold() -> None:
    """Only devices present on at least ``min_days`` days of the month count."""
    frame = _presence(
        {"A": ["2016-11-01", "2016-11-02", "2016-11-03"], "B": ["2016-11-01"]},
        "2016-11-01",
        "2016-11-05",
    )

    assert train_devices(frame, "2016-11", 2) == ["A"]
    assert train_devices(frame, "2016-11", 1) == ["A", "B"]


def test_week_devices_min_week_days() -> None:
    """A device counts for the week only when present on enough of its days."""
    frame = _presence(
        {
            "A": ["2016-12-05", "2016-12-06", "2016-12-07", "2016-12-08", "2016-12-09"],
            "B": ["2016-12-05"],
        },
        "2016-12-05",
        "2016-12-11",
    )

    assert week_devices(frame, _date("2016-12-05"), 7, 5) == {"A"}
    assert week_devices(frame, _date("2016-12-05"), 7, 1) == {"A", "B"}


def test_candidate_weeks_stay_after_month_and_inside_capture() -> None:
    """No candidate starts inside the training month or runs past the last day."""
    frame = _presence({"A": ["2016-11-01"]}, "2016-10-01", "2017-01-31")

    starts = candidate_weeks(frame, _date("2016-12-15"), 21, 7, _date("2016-12-01"))

    assert starts  # the window is inside the capture, so it is not empty
    assert min(starts) == _date("2016-12-01")  # earliest allowed day, never 2016-11
    assert all(start >= _date("2016-12-01") for start in starts)
    assert all(start + dt.timedelta(days=6) <= _date("2017-01-31") for start in starts)


def test_propose_design_prefers_joint_over_greedy() -> None:
    """The joint search beats picking the best week per horizon independently."""
    # X and C overlap in some weeks; A/B, D/E only appear in one week each.
    device_days = {
        "X": _range("2016-11-01", "2016-11-07") + _range("2016-12-08", "2017-02-01"),
        "A": _range("2016-11-01", "2016-11-07") + _range("2016-12-08", "2016-12-14"),
        "B": _range("2016-11-01", "2016-11-07") + _range("2016-12-08", "2016-12-14"),
        "C": _range("2016-11-01", "2016-11-07")
        + _range("2016-12-15", "2016-12-21")
        + _range("2017-01-08", "2017-01-14")
        + _range("2017-01-26", "2017-02-01"),
        "D": _range("2016-11-01", "2016-11-07") + _range("2017-01-15", "2017-01-21"),
        "E": _range("2016-11-01", "2016-11-07") + _range("2017-01-15", "2017-01-21"),
    }
    frame = _presence(device_days, "2016-11-01", "2017-02-01")
    cfg = {
        "horizons_months": [1, 2],
        "week_days": 7,
        "min_week_days": 7,
        "min_train_days": 1,
        "search_radius_days": 10,
        "latest_lookback_days": 10,
        "top_k_per_horizon": 5,
    }

    result = propose_design(frame, "2016-11", cfg)

    # Greedy would take +1 -> 3 devices, +2 -> 3 devices, whose intersection is
    # only {X}; the joint search instead takes two 2-device weeks sharing {X,C}.
    greedy = set.intersection(
        *(set(result["best_alone"][label]["devices"]) for label in result["best_alone"])
    )
    assert len(greedy) == 1
    assert result["n_survivors"] == 2
    assert result["survivors"] == ["C", "X"]
    assert result["best_alone"]["+1"]["n_devices"] == 3
    assert result["best_alone"]["+2"]["n_devices"] == 3
    assert result["weeks"]["+1"]["start"] == _date("2016-12-15")
    assert result["weeks"]["+2"]["start"] == _date("2017-01-08")
    starts = [week["start"] for week in result["weeks"].values()]
    assert all(abs((a - b).days) >= 7 for a, b in itertools.combinations(starts, 2))


def test_overlapping_weeks_are_rejected() -> None:
    """When every week holding the device overlaps, no combo can survive."""
    # X is only present in a 10-day window, so any three X-carrying weeks overlap.
    frame = _presence(
        {"X": _range("2016-11-05", "2016-11-10") + _range("2016-12-26", "2017-01-04")},
        "2016-10-01",
        "2017-01-14",
    )
    cfg = {
        "horizons_months": [1, 2],
        "week_days": 7,
        "min_week_days": 5,
        "min_train_days": 1,
        "search_radius_days": 20,
        "latest_lookback_days": 30,
        "top_k_per_horizon": 5,
    }

    result = propose_design(frame, "2016-11", cfg)

    assert result["n_survivors"] == 0
    starts = [week["start"] for week in result["weeks"].values() if week is not None]
    assert all(abs((a - b).days) >= 7 for a, b in itertools.combinations(starts, 2))
