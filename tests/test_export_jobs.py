"""Tests for the export_flows parallel helpers (pure; no NFStream run).

These cover the two pieces the ``--jobs`` change relies on: the atomic parquet
write that never leaves a half-written file at the final path, and the
``(day, rate)`` log upsert when job summaries arrive in arbitrary order.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_export_script():
    """Import scripts/export_flows.py without turning scripts/ into a package."""
    spec = importlib.util.spec_from_file_location(
        "export_flows_under_test", _PROJECT_ROOT / "scripts" / "export_flows.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = _load_export_script()


def _summary(day: str, rate: int, flows_total: int) -> dict:
    """Build a complete export-log summary dict for a (day, rate) job."""
    return {
        "day": day,
        "rate": rate,
        "packets_in": 1000,
        "packets_kept": 1000 // rate,
        "flows_total": flows_total,
        "flows_labelled": flows_total,
        "flows_dropped": 0,
        "both_ends_device": 0,
        "seconds": 1.5,
    }


def _keyed(log: pd.DataFrame) -> list[tuple[str, int, int]]:
    """Return the log as sorted (day, rate, flows_total) tuples."""
    return sorted(
        (row["day"], int(row["rate"]), int(row["flows_total"])) for _, row in log.iterrows()
    )


def test_atomic_write_parquet_round_trips(tmp_path: Path) -> None:
    """The frame is readable from the final path after an atomic write."""
    frame = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    out = tmp_path / "nested" / "flows.parquet"

    script._atomic_write_parquet(frame, out)

    assert out.exists()
    pd.testing.assert_frame_equal(pd.read_parquet(out), frame)


def test_atomic_write_parquet_leaves_no_temp_files(tmp_path: Path) -> None:
    """Only the final parquet remains; the temp file is gone."""
    out = tmp_path / "flows.parquet"

    script._atomic_write_parquet(pd.DataFrame({"a": [1]}), out)

    assert [path.name for path in tmp_path.iterdir()] == ["flows.parquet"]


def test_atomic_write_parquet_replaces_previous_content(tmp_path: Path) -> None:
    """A second write fully replaces the first, never appending to it."""
    out = tmp_path / "flows.parquet"

    script._atomic_write_parquet(pd.DataFrame({"a": [1, 2, 3]}), out)
    script._atomic_write_parquet(pd.DataFrame({"a": [9]}), out)

    assert pd.read_parquet(out)["a"].tolist() == [9]


def test_upsert_log_completion_order_is_irrelevant(tmp_path: Path) -> None:
    """Folding summaries in any order yields the same log, row order aside."""
    summaries = [
        _summary("2016-11-18", 1000, 557),
        _summary("2016-11-19", 1000, 516),
        _summary("2016-11-18", 1, 34723),
        _summary("2016-11-19", 1, 33901),
    ]

    def fold(order: list[int]) -> pd.DataFrame:
        log = script._load_log(tmp_path / "missing.csv")
        for index in order:
            log = script._upsert_log(log, summaries[index])
        return log

    forward = fold([0, 1, 2, 3])
    shuffled = fold([2, 0, 3, 1])

    assert len(forward) == len(summaries)
    assert len(shuffled) == len(summaries)
    assert _keyed(forward) == _keyed(shuffled)


def test_upsert_log_replaces_the_row_for_a_day_rate(tmp_path: Path) -> None:
    """A repeated (day, rate) upsert keeps a single row with the newest values."""
    log = script._load_log(tmp_path / "missing.csv")

    log = script._upsert_log(log, _summary("2016-11-18", 1000, 557))
    log = script._upsert_log(log, _summary("2016-11-18", 1000, 999))

    assert len(log) == 1
    assert int(log.iloc[0]["flows_total"]) == 999


def test_load_log_backfills_missing_seconds_column(tmp_path: Path) -> None:
    """Round 1 logs without a ``seconds`` column still load and rewrite."""
    path = tmp_path / "export_log.csv"
    path.write_text("day,rate,packets_in\n2016-11-18,1,10\n", encoding="utf-8")

    log = script._load_log(path)

    assert list(log.columns) == script.LOG_COLUMNS
    assert pd.isna(log.iloc[0]["seconds"])


def test_maybe_copy_fixed_rate1_skips_non_rate1_and_forced(tmp_path: Path) -> None:
    """The fixed-parquet shortcut only fires for scaled mode at rate 1."""
    config = SimpleNamespace(flows={"out_dir": str(tmp_path)})
    out = tmp_path / "rate1.parquet"

    assert script._maybe_copy_fixed_rate1("2016-11-18", 10, out, config, False) is None
    assert script._maybe_copy_fixed_rate1("2016-11-18", 1, out, config, True) is None
