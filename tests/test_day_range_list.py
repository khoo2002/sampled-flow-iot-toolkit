"""run_long_horizon._day_range: a day list works as well as {start, end} (D-IoT train gap)."""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_long_horizon as lh  # noqa: E402


def test_start_end_unchanged() -> None:
    days = lh._day_range({"start": "2016-11-01", "end": "2016-11-03"})
    assert days == [dt.date(2016, 11, 1), dt.date(2016, 11, 2), dt.date(2016, 11, 3)]


def test_list_with_gap() -> None:
    days = lh._day_range(["2023-08-01", "2023-08-09"])
    assert days == [dt.date(2023, 8, 1), dt.date(2023, 8, 9)]
