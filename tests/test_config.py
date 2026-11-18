"""Tests for the config loader, including the long-horizon section."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

from iotdrift.config import load_config


def _write_config(tmp_path: Path, extra: str) -> Path:
    """Write a minimal data.yaml with ``extra`` appended, and return its path."""
    configs = tmp_path / "configs"
    configs.mkdir()
    path = configs / "data.yaml"
    path.write_text(
        'window:\n  start: "2016-11-18"\n  days: 7\n' + extra,
        encoding="utf-8",
    )
    return path


def test_long_horizon_is_none_when_absent(tmp_path: Path) -> None:
    """Minimal configs (no long_horizon section) still load."""
    config = load_config(_write_config(tmp_path, ""))

    assert config.long_horizon is None


def test_long_horizon_periods_and_paths(tmp_path: Path) -> None:
    """Periods expand to dates and the output paths resolve against the root."""
    extra = (
        "long_horizon:\n"
        "  periods:\n"
        "    train:\n"
        '      start: "2016-11-01"\n'
        "      days: 3\n"
        "    test_p1:\n"
        '      start: "2016-12-24"\n'
        "      days: 2\n"
        '  per_device_dir: "data/long/per_device"\n'
        '  merged_days_dir: "data/long/days"\n'
        '  flows_out_dir: "data/flows_long"\n'
        '  summary_json: "data/long/summary.json"\n'
    )
    config = load_config(_write_config(tmp_path, extra))
    long_horizon = config.long_horizon

    assert long_horizon is not None
    assert long_horizon.periods["train"] == [
        dt.date(2016, 11, 1),
        dt.date(2016, 11, 2),
        dt.date(2016, 11, 3),
    ]
    assert long_horizon.periods["test_p1"] == [dt.date(2016, 12, 24), dt.date(2016, 12, 25)]

    # all_days() sorts and deduplicates across the periods.
    assert long_horizon.all_days()[0] == dt.date(2016, 11, 1)
    assert long_horizon.all_days()[-1] == dt.date(2016, 12, 25)
    assert len(long_horizon.all_days()) == 5

    # period_of() finds the containing period, or None for a gap day.
    assert long_horizon.period_of(dt.date(2016, 12, 24)) == "test_p1"
    assert long_horizon.period_of(dt.date(2016, 11, 2)) == "train"
    assert long_horizon.period_of(dt.date(2016, 12, 1)) is None

    # Paths resolve relative to the project root (the config parent parent).
    root = tmp_path.resolve()
    assert long_horizon.per_device_dir == root / "data/long/per_device"
    assert long_horizon.merged_days_dir == root / "data/long/days"
    assert long_horizon.flows_out_dir == root / "data/flows_long"
    assert long_horizon.summary_json == root / "data/long/summary.json"
