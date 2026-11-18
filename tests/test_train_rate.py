"""Tests for the Task M-a train-rate arm (synthetic frames only)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from iotdrift.eval.report import final_tag, rule_tag, tagged_path, train_tag

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    """Import a scripts/*.py module without turning scripts/ into a package."""
    spec = importlib.util.spec_from_file_location(
        f"{name}_under_test", _PROJECT_ROOT / "scripts" / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


windows = _load_script("run_windows")
long_horizon = _load_script("run_long_horizon")
report = _load_script("train_rate_report")


def _splits() -> dict[int, dict[str, pd.DataFrame]]:
    """Two rates whose training splits are tagged by their rate."""
    return {
        1: {"train": pd.DataFrame({"rate": [1, 1]})},
        100: {"train": pd.DataFrame({"rate": [100]})},
    }


def test_select_train_windows_rate1_when_train_rate_is_1() -> None:
    """train_rate == '1' returns the RATE-1 training split, whatever the rate."""
    out = windows.select_train(_splits(), 100, "1")

    assert list(out["rate"]) == [1, 1]


def test_select_train_windows_same_rate_by_default() -> None:
    """train_rate == 'same' returns this rate's own training split."""
    out = windows.select_train(_splits(), 100, "same")

    assert list(out["rate"]) == [100]


def test_select_train_long_horizon_rate1_when_train_rate_is_1() -> None:
    """The long-horizon helper picks rate 1 under train_rate == '1'."""
    assert list(long_horizon.select_train(_splits(), 100, "1")["rate"]) == [1, 1]
    assert list(long_horizon.select_train(_splits(), 100, "same")["rate"]) == [100]


def test_train_tag_composes_as_documented() -> None:
    """The order is <tag>[_final][_train1][_<rule>]."""
    tag = train_tag("1", final_tag(None, False))  # None -> "train1"
    tag = rule_tag("export", tag)

    assert tag == "train1_export"
    assert tagged_path("results/window_summary.csv", tag) == Path(
        "results/window_summary_train1_export.csv"
    )
    assert (
        rule_tag("export", train_tag("1", final_tag("smoke", True))) == "smoke_final_train1_export"
    )


def test_train_tag_same_and_start_add_nothing() -> None:
    """The default same arm and the start rule keep today's file names."""
    assert train_tag("same", None) is None
    assert train_tag("same", "smoke") == "smoke"
    assert rule_tag("start", train_tag("same", None)) is None


def _row(**overrides: Any) -> dict[str, Any]:
    """A minimal window-summary row with the metric columns the report reads."""
    row: dict[str, Any] = {
        "model": "random_forest",
        "rate": 100,
        "bin_minutes": 10,
        "window_macro_f1_mean": 0.40,
        "coverage": 0.50,
        "covered_macro_f1_mean": 0.60,
        "flow_macro_f1_mean": 0.70,
    }
    row.update(overrides)
    return row


def test_build_summary_rows_delta_is_train1_minus_same() -> None:
    """Each delta is train1 - same for the matching (model, rate, bin)."""
    frames = {
        "window": {
            "same": pd.DataFrame([_row()]),
            "train1": pd.DataFrame(
                [_row(window_macro_f1_mean=0.55, coverage=0.45, flow_macro_f1_mean=0.72)]
            ),
        },
        "long_horizon": {"same": None, "train1": None},
    }
    rows = report.build_summary_rows(frames)

    assert len(rows) == 1
    row = rows[0]
    assert row["dataset"] == "window"
    assert row["d_window_f1"] == pytest.approx(0.15)
    assert row["d_coverage"] == pytest.approx(-0.05)
    assert row["d_covered_f1"] == pytest.approx(0.0)
    assert row["d_flow_f1"] == pytest.approx(0.02)


def test_missing_inputs_render_missing_text_without_raising(tmp_path: Path) -> None:
    """A missing arm is written as "missing: <path>" and no exception is raised."""
    paths = {
        "window": {"same": tmp_path / "a.csv", "train1": tmp_path / "b.csv"},
        "long_horizon": {"same": tmp_path / "c.csv", "train1": tmp_path / "d.csv"},
    }
    frames = {
        "window": {"same": None, "train1": None},
        "long_horizon": {"same": tmp_path / "c.csv", "train1": None},
    }
    text = report.render_report(frames, paths, [])

    assert f"missing: {tmp_path / 'a.csv'}" in text
    assert f"missing: {tmp_path / 'd.csv'}" in text
    assert f"missing: {tmp_path / 'c.csv'}" not in text
