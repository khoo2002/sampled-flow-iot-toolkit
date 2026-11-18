"""Tests for the Task H ablation runner helpers and the delta table."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from iotdrift.config import PROJECT_ROOT
from iotdrift.eval.ablation_report import command_for, delta_table, metric_label, runs_needed

BASE_FLAGS = {"use_src_port": True, "timeout_mode": "fixed", "drop_device_to_device": False}


def _row(
    model: str,
    rate: int,
    bin_minutes: int,
    window_f1: float,
    coverage: float,
    flow_f1: float,
) -> dict[str, Any]:
    """Build one window-summary row with the columns ``delta_table`` reads."""
    return {
        "model": model,
        "rate": rate,
        "bin_minutes": bin_minutes,
        "window_macro_f1_mean": window_f1,
        "coverage": coverage,
        "flow_macro_f1_mean": flow_f1,
    }


def _frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Build a summary frame from rows."""
    return pd.DataFrame(rows)


def test_command_for_main_has_no_tag() -> None:
    """The main setting runs the base config with the main flags and no tag."""
    command = command_for(BASE_FLAGS, "configs/windows.yaml", None, python="/usr/bin/python")

    assert command == [
        "/usr/bin/python",
        str(PROJECT_ROOT / "scripts" / "run_windows.py"),
        "--config",
        "configs/windows.yaml",
        "--timeout-mode",
        "fixed",
    ]


def test_command_for_no_src_port_variant() -> None:
    """use_src_port=false becomes --no-src-port plus the tag."""
    flags = {**BASE_FLAGS, "use_src_port": False}
    command = command_for(flags, "configs/windows.yaml", "no-src-port", python="py")

    assert "--no-src-port" in command
    assert command[-2:] == ["--tag", "no-src-port"]


def test_command_for_scaled_timeouts_variant() -> None:
    """timeout_mode=scaled is passed through with the scaled-timeouts tag."""
    flags = {**BASE_FLAGS, "timeout_mode": "scaled"}
    command = command_for(flags, "configs/windows.yaml", "scaled-timeouts", python="py")

    assert command[command.index("--timeout-mode") + 1] == "scaled"
    assert command[-2:] == ["--tag", "scaled-timeouts"]


def test_command_for_d2d_variant() -> None:
    """drop_device_to_device=true becomes --drop-device-to-device plus the tag."""
    flags = {**BASE_FLAGS, "drop_device_to_device": True}
    command = command_for(flags, "configs/windows.yaml", "d2d-dropped", python="py")

    assert "--drop-device-to-device" in command
    assert command[-2:] == ["--tag", "d2d-dropped"]


def test_runs_needed_skips_existing(tmp_path: Path) -> None:
    """A setting whose tagged CSV exists is skipped unless --force is set."""
    existing = tmp_path / "window_summary_no-src-port.csv"
    existing.write_text("x\n", encoding="utf-8")
    paths = {"main": tmp_path / "window_summary.csv", "no-src-port": existing}

    assert runs_needed(["main", "no-src-port"], paths) == ["main"]
    assert runs_needed(["main", "no-src-port"], paths, force=True) == ["main", "no-src-port"]


def test_delta_table_on_two_frames() -> None:
    """The delta table holds main, the variant and variant-minus-main."""
    main = _frame(
        [
            _row("random_forest", 1, 10, 0.90, 1.0, 0.80),
            _row("random_forest", 10, 10, 0.50, 0.60, 0.40),
        ]
    )
    variant = _frame(
        [
            _row("random_forest", 1, 10, 0.80, 0.95, 0.70),
            _row("random_forest", 10, 10, 0.55, 0.50, 0.45),
        ]
    )

    table = delta_table({"main": main, "no-src-port": variant}, "window_macro_f1_mean", 10)

    assert list(table.columns) == ["rate", "model", "main", "no-src-port", "delta_no-src-port"]
    assert list(table["rate"]) == [1, 10]
    assert table.loc[0, "main"] == pytest.approx(0.90)
    assert table.loc[0, "no-src-port"] == pytest.approx(0.80)
    assert table.loc[0, "delta_no-src-port"] == pytest.approx(-0.10)
    assert table.loc[1, "delta_no-src-port"] == pytest.approx(0.05)


def test_delta_table_coverage_metric() -> None:
    """The same helper builds the coverage table with correct deltas."""
    main = _frame([_row("lightgbm", 100, 10, 0.7, 0.55, 0.5)])
    variant = _frame([_row("lightgbm", 100, 10, 0.6, 0.20, 0.4)])

    table = delta_table({"main": main, "scaled-timeouts": variant}, "coverage", 10)

    assert table.loc[0, "delta_scaled-timeouts"] == pytest.approx(-0.35)


def test_metric_label_maps_known_columns() -> None:
    """The y-axis labels replace the raw column names the callers pass in."""
    assert metric_label("window_macro_f1_mean") == "Window macro-F1 (missed = wrong)"
    assert metric_label("covered_macro_f1_mean") == "Covered-window macro-F1"
    assert metric_label("coverage") == "Coverage"
    assert metric_label("coverage_mean") == "Coverage"
    assert metric_label("flow_macro_f1_mean") == "Flow-level macro-F1"


def test_metric_label_falls_back_to_the_raw_name() -> None:
    """An unknown metric column keeps its raw name as the label."""
    assert metric_label("some_unmapped_metric") == "some_unmapped_metric"
