"""Tests for the Task J-c window-rule report (synthetic frames; no runs)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_rules_script():
    """Import scripts/rules_report.py without turning scripts/ into a package."""
    spec = importlib.util.spec_from_file_location(
        "rules_report_under_test", _PROJECT_ROOT / "scripts" / "rules_report.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = _load_rules_script()


def _row(
    model: str,
    rate: int,
    bin_minutes: int,
    window: float,
    coverage: float,
    covered: float,
) -> dict[str, Any]:
    """Build one minimal window-summary row."""
    return {
        "model": model,
        "rate": rate,
        "bin_minutes": bin_minutes,
        "window_macro_f1_mean": window,
        "coverage": coverage,
        "covered_macro_f1_mean": covered,
        "n_universe": 10,
    }


def _frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Build a window-summary frame from rows."""
    return pd.DataFrame(rows)


def test_build_summary_rows_is_export_minus_start() -> None:
    """Every export delta is export - start, and the start deltas are zero."""
    start = _frame([_row("random_forest", 10, 10, 0.90, 0.80, 0.70)])
    export = _frame([_row("random_forest", 10, 10, 0.92, 0.75, 0.72)])
    rows = script.build_summary_rows({"fixed": {"start": start, "export": export, "span": None}})

    by_rule = {row["rule"]: row for row in rows}
    assert set(by_rule) == {"start", "export"}
    assert by_rule["start"]["d_window_f1"] == 0.0
    assert by_rule["start"]["d_coverage"] == 0.0
    assert by_rule["export"]["d_window_f1"] == pytest.approx(0.02)
    assert by_rule["export"]["d_coverage"] == pytest.approx(-0.05)
    assert by_rule["export"]["d_covered_f1"] == pytest.approx(0.02)


def test_delta_value_reads_the_start_row() -> None:
    """delta_value is rule minus start for the matching (model, rate, bin)."""
    frames = {
        "start": _frame([_row("lightgbm", 100, 10, 0.50, 0.60, 0.40)]),
        "span": _frame([_row("lightgbm", 100, 10, 0.55, 0.62, 0.45)]),
    }

    assert script.delta_value(
        frames, "span", "lightgbm", 100, 10, "window_macro_f1_mean"
    ) == pytest.approx(0.05)
    assert script.delta_value(frames, "span", "lightgbm", 100, 10, "coverage") == pytest.approx(
        0.02
    )
    assert script.delta_value(
        frames, "start", "lightgbm", 100, 10, "window_macro_f1_mean"
    ) == pytest.approx(0.0)
    assert script.delta_value(frames, "span", "lightgbm", 1, 10, "coverage") is None


def test_p01_section_marks_pass_and_fail_on_the_bar() -> None:
    """A rule passes when MAE(A,flow) <= the bar and fails when it is above."""
    p01 = {
        "rules": {
            "start": {
                "mae_A_packet": 0.03,
                "mae_A_flow": 0.09,
                "mae_A_flow_ge20": 0.04,
                "n_devices_ge20": 13,
            },
            "export": {
                "mae_A_packet": 0.02,
                "mae_A_flow": 0.12,
                "mae_A_flow_ge20": 0.07,
                "n_devices_ge20": 13,
            },
        }
    }
    text = "\n".join(
        script.render_p01_section(p01, Path("results/theory/coverage_rules.json"), 0.10)
    )

    start_line = next(line for line in text.splitlines() if line.startswith("| start "))
    export_line = next(line for line in text.splitlines() if line.startswith("| export "))
    assert "| yes |" in start_line
    assert "| no |" in export_line


def test_missing_inputs_render_missing_text_without_raising(tmp_path: Path) -> None:
    """A missing CSV becomes a "missing: <path>" line and no exception."""
    missing = tmp_path / "window_summary_export.csv"
    frames: dict[str, pd.DataFrame | None] = {"start": None, "export": None, "span": None}
    paths = {"start": missing, "export": missing, "span": missing}

    assert script.read_optional_csv(missing) is None
    text = "\n".join(script.render_rule_section(frames, paths, 10, "Fixed timeouts"))
    assert f"missing: {missing}" in text


def test_missing_determinism_render() -> None:
    """A missing determinism file still renders the section with the link."""
    text = "\n".join(script.render_determinism_section(None, Path("results/determinism.md")))

    assert "[results/determinism.md](determinism.md)" in text
    assert "missing: results/determinism.md" in text


def test_copy_determinism_summary_prefers_conclusion_bullets() -> None:
    """The bullets under a Conclusion heading are copied."""
    text = (
        "# D\n\n"
        "## NFStream export\n\n"
        "| rate | n |\n|---:|---:|\n| 1:1 | 1 |\n\n"
        "## Conclusion\n\n"
        "- reproducible at n_meters=1: True.\n"
        "- extra detail.\n"
    )
    assert script.copy_determinism_summary(text) == [
        "- reproducible at n_meters=1: True.",
        "- extra detail.",
    ]


def test_copy_determinism_summary_falls_back_to_the_table() -> None:
    """Without Summary/Conclusion bullets the n_meters table is copied."""
    text = (
        "# D\n\n"
        "## Export\n\n"
        "### n_meters=0 vs n_meters=1 (same rate, repeat 0)\n\n"
        "| rate | identical |\n|---:|---|\n| 1:1 | True |\n\n"
        "### later\n"
    )
    assert script.copy_determinism_summary(text) == [
        "| rate | identical |",
        "|---:|---|",
        "| 1:1 | True |",
    ]
