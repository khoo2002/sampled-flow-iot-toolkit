"""Tests for the Task L-b long-horizon episode grid (synthetic data only).

``run_accumulators_long.horizon_episode_grid`` builds exactly one horizon's
episode start grid.  It must cover that horizon's days and nothing else: no
candidate start before the first day, and every kept episode (start + cap) ends
no later than the end of the last day.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np

from iotdrift.eval.accumulators import build_episodes

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
MINUTE_MS = 60_000
DAY_MS = 86_400_000


def _load_script() -> ModuleType:
    """Import scripts/run_accumulators_long.py without turning scripts into a package."""
    spec = importlib.util.spec_from_file_location(
        "run_accumulators_long_under_test",
        _PROJECT_ROOT / "scripts" / "run_accumulators_long.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = _load_script()


def _week(start: str) -> tuple[list[str], int, int]:
    """Return a 7-day horizon and its first-day/after-last-day (ms) bounds."""
    first = dt.date.fromisoformat(start)
    days = [(first + dt.timedelta(days=index)).isoformat() for index in range(7)]
    first_ms = int(
        dt.datetime(first.year, first.month, first.day, tzinfo=dt.UTC).timestamp() * 1000
    )
    last_ms = (
        int(dt.datetime(first.year, first.month, first.day, tzinfo=dt.UTC).timestamp() * 1000)
        + 7 * DAY_MS
    )
    return days, first_ms, last_ms


def test_horizon_grid_covers_exactly_its_days() -> None:
    """The candidate starts run over this horizon's 7 days only, every 10 min."""
    days, first_ms, last_ms = _week("2017-01-22")
    starts, grid_end_ms = script.horizon_episode_grid(days, MINUTE_MS, 10)

    assert int(starts.min()) == first_ms
    assert int(starts.max()) < last_ms
    assert int(grid_end_ms) == last_ms
    assert bool(np.all(starts >= first_ms))
    assert bool(np.all(starts % (10 * MINUTE_MS) == 0))


def test_horizon_grids_differ_between_horizons() -> None:
    """A different horizon produces a grid over its own days, not another's."""
    days_a, first_a, last_a = _week("2016-12-24")
    days_b, first_b, last_b = _week("2017-03-22")
    starts_a, end_a = script.horizon_episode_grid(days_a, MINUTE_MS, 10)
    starts_b, end_b = script.horizon_episode_grid(days_b, MINUTE_MS, 10)

    assert int(starts_a.min()) == first_a
    assert int(starts_b.min()) == first_b
    assert int(end_a) == last_a
    assert int(end_b) == last_b
    # The two grids do not overlap: each covers only its own week.
    assert int(starts_a.max()) < int(starts_b.min())
    assert int(starts_b.max()) > int(end_a)


def test_episodes_never_leave_the_horizon_days() -> None:
    """Every kept episode starts at/after the first day and ends by the last day."""
    days, first_ms, last_ms = _week("2016-12-24")
    cap_ms = 240 * MINUTE_MS
    starts, grid_end_ms = script.horizon_episode_grid(days, MINUTE_MS, 10)

    # A device with a 1:1 flow available every 10 min across the whole horizon.
    avail = np.arange(first_ms, last_ms, 10 * MINUTE_MS, dtype="int64")
    episodes = build_episodes(starts, {"A": avail}, cap_ms, grid_end_ms)

    assert len(episodes) > 0
    start_ms = episodes["start_ms"].to_numpy()
    assert int(start_ms.min()) >= first_ms
    assert bool(np.all(start_ms + cap_ms <= last_ms))
    # The cap must fit inside the horizon: the last kept start is exactly the
    # latest 10-min point whose 240-min episode still ends by the last day.
    assert int(start_ms.max()) == last_ms - cap_ms
