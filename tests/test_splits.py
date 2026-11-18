"""Tests for the chronological split and conversation session ids."""

from __future__ import annotations

import pandas as pd
import pytest

from iotdrift.splits.chrono import chronological_split
from iotdrift.splits.groups import conversation_key, session_id
from iotdrift.splits.random_split import random_split

SPLIT_CFG = {
    "train_days": ["2016-11-18", "2016-11-19"],
    "val_days": ["2016-11-22"],
    "test_days": ["2016-11-23"],
    "boundary_policy": "drop",
    "session_gap_s": 600,
}

FIVE_MINUTES_MS = 5 * 60 * 1000
ONE_DAY_MS = 24 * 60 * 60 * 1000


def _flow(
    device: str,
    day: str,
    src_ip: str,
    dst_ip: str,
    src_port: int,
    dst_port: int,
    protocol: int = 6,
    start_ms: int = 1000,
    end_ms: int | None = None,
) -> dict:
    """Return one synthetic flow row with the columns the split uses."""
    return {
        "device": device,
        "day": day,
        "flow_start_ms": start_ms,
        "flow_end_ms": start_ms + 1000 if end_ms is None else end_ms,
        "id_src_ip": src_ip,
        "id_dst_ip": dst_ip,
        "src_port": src_port,
        "dst_port": dst_port,
        "protocol": protocol,
    }


def test_chronological_split_by_day() -> None:
    rows = [
        _flow("a", "2016-11-18", "10.0.0.1", "8.8.8.8", 101, 443),
        _flow("a", "2016-11-19", "10.0.0.1", "8.8.8.8", 102, 443),
        _flow("a", "2016-11-22", "10.0.0.1", "8.8.8.8", 103, 443),
        _flow("a", "2016-11-23", "10.0.0.1", "8.8.8.8", 104, 443),
    ]
    frame = pd.DataFrame(rows)

    splits, counts = chronological_split(frame, SPLIT_CFG)

    assert list(splits["train"]["day"]) == ["2016-11-18", "2016-11-19"]
    assert list(splits["val"]["day"]) == ["2016-11-22"]
    assert list(splits["test"]["day"]) == ["2016-11-23"]
    assert counts["train"]["before"] == 2
    assert counts["val"]["before"] == 1
    assert counts["test"]["before"] == 1


def test_session_five_minutes_apart_crossing_to_test_is_dropped() -> None:
    rows = [
        _flow("a", "2016-11-18", "10.0.0.1", "8.8.8.8", 100, 443, start_ms=1_000_000),
        _flow(
            "a",
            "2016-11-23",
            "10.0.0.1",
            "8.8.8.8",
            100,
            443,
            start_ms=1_000_000 + FIVE_MINUTES_MS,
        ),
    ]
    frame = pd.DataFrame(rows)

    splits, counts = chronological_split(frame, SPLIT_CFG)

    assert counts["test"]["before"] == 1
    assert counts["test"]["after"] == 0
    assert counts["test"]["dropped"] == 1
    assert counts["sessions_spanning_boundary"] == 1


def test_session_one_day_apart_crossing_to_test_is_kept() -> None:
    rows = [
        _flow("a", "2016-11-18", "10.0.0.1", "8.8.8.8", 100, 443, start_ms=1_000_000),
        _flow(
            "a",
            "2016-11-23",
            "10.0.0.1",
            "8.8.8.8",
            100,
            443,
            start_ms=1_000_000 + ONE_DAY_MS,
        ),
    ]
    frame = pd.DataFrame(rows)

    splits, counts = chronological_split(frame, SPLIT_CFG)

    assert counts["test"]["before"] == 1
    assert counts["test"]["after"] == 1
    assert counts["test"]["dropped"] == 0
    assert counts["sessions_spanning_boundary"] == 0


def test_session_crossing_kept_with_keep_policy() -> None:
    cfg = {**SPLIT_CFG, "boundary_policy": "keep"}
    rows = [
        _flow("a", "2016-11-18", "10.0.0.1", "8.8.8.8", 100, 443, start_ms=1_000_000),
        _flow(
            "a",
            "2016-11-23",
            "10.0.0.1",
            "8.8.8.8",
            100,
            443,
            start_ms=1_000_000 + FIVE_MINUTES_MS,
        ),
    ]
    frame = pd.DataFrame(rows)

    splits, counts = chronological_split(frame, cfg)

    assert counts["test"]["before"] == 1
    assert counts["test"]["after"] == 1
    assert counts["test"]["dropped"] == 0


def test_train_rows_never_dropped() -> None:
    rows = [
        _flow("a", "2016-11-18", "10.0.0.1", "8.8.8.8", 100, 443, start_ms=1_000_000),
        _flow(
            "a",
            "2016-11-22",
            "10.0.0.1",
            "8.8.8.8",
            100,
            443,
            start_ms=1_000_000 + FIVE_MINUTES_MS,
        ),
        _flow(
            "a",
            "2016-11-23",
            "10.0.0.1",
            "8.8.8.8",
            100,
            443,
            start_ms=1_000_000 + 2 * FIVE_MINUTES_MS,
        ),
    ]
    frame = pd.DataFrame(rows)

    splits, counts = chronological_split(frame, SPLIT_CFG)

    assert counts["train"]["before"] == 1
    assert counts["train"]["after"] == 1
    assert counts["train"]["dropped"] == 0
    assert counts["val"]["dropped"] == 1
    assert counts["test"]["dropped"] == 1
    assert counts["sessions_spanning_boundary"] == 1


def test_overlapping_flows_stay_in_one_session() -> None:
    rows = [
        _flow("a", "2016-11-18", "10.0.0.1", "8.8.8.8", 100, 443, start_ms=1000, end_ms=5000),
        _flow("a", "2016-11-18", "10.0.0.1", "8.8.8.8", 100, 443, start_ms=4000, end_ms=8000),
    ]
    frame = pd.DataFrame(rows)

    ids = session_id(frame, gap_s=600)

    assert ids.iloc[0] == ids.iloc[1]


def test_timestamp_order_assertion_fires() -> None:
    rows = [
        _flow("a", "2016-11-18", "10.0.0.1", "8.8.8.8", 100, 443, start_ms=5000),
        _flow("a", "2016-11-23", "10.0.0.9", "9.9.9.9", 200, 53, start_ms=1000),
    ]
    frame = pd.DataFrame(rows)

    with pytest.raises(AssertionError):
        chronological_split(frame, SPLIT_CFG)


def test_conversation_key_normalises_direction_and_ignores_day() -> None:
    forward = pd.DataFrame(
        [
            _flow("a", "2016-11-18", "10.0.0.1", "8.8.8.8", 1234, 443),
            _flow("a", "2016-11-23", "8.8.8.8", "10.0.0.1", 443, 1234),
        ]
    )
    keys = conversation_key(forward)
    assert keys.iloc[0] == keys.iloc[1]
    assert len(keys.iloc[0]) == 16


def test_chronological_split_with_empty_val_list() -> None:
    """An empty val day list leaves val empty instead of failing."""
    cfg = {**SPLIT_CFG, "val_days": []}
    rows = [
        _flow("a", "2016-11-18", "10.0.0.1", "8.8.8.8", 101, 443),
        _flow("a", "2016-11-19", "10.0.0.1", "8.8.8.8", 102, 443),
        _flow("a", "2016-11-23", "10.0.0.1", "8.8.8.8", 103, 443),
    ]
    frame = pd.DataFrame(rows)

    splits, counts = chronological_split(frame, cfg)

    assert splits["val"].empty
    assert counts["val"]["before"] == 0
    assert list(splits["train"]["day"]) == ["2016-11-18", "2016-11-19"]
    assert list(splits["test"]["day"]) == ["2016-11-23"]


def test_random_split_with_zero_val_returns_empty_val() -> None:
    """A zero val fraction is allowed; the val frame comes back empty."""
    rows = [
        _flow("a" if index % 2 == 0 else "b", "2016-11-18", "10.0.0.1", "8.8.8.8", 100 + index, 443)
        for index in range(20)
    ]
    frame = pd.DataFrame(rows)

    splits = random_split(frame, {"train": 0.77, "val": 0.0, "test": 0.23}, seed=0)

    assert splits["val"].empty
    assert len(splits["train"]) + len(splits["test"]) == len(frame)
