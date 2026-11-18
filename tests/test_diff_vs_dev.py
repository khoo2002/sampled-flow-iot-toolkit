"""Tests for the dev-vs-final headline diff (synthetic tables only)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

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


diff = _load_script("diff_vs_dev")


def test_match_rows_uses_filter_and_tolerance() -> None:
    """A float filter matches within 1e-9; a second filter narrows the rows."""
    frame = pd.DataFrame({"rate": [1, 10, 100], "f": [0.01, 0.02, 0.01], "v": [1.0, 2.0, 3.0]})

    rows = diff.match_rows(frame, {"f": 0.01})
    assert list(rows["v"]) == [1.0, 3.0]

    narrowed = diff.match_rows(frame, {"f": 0.01, "rate": 100})
    assert list(narrowed["v"]) == [3.0]


def test_match_rows_unknown_column_is_error() -> None:
    """A mis-specified filter column must raise instead of matching everything."""
    frame = pd.DataFrame({"rate": [1], "v": [1.0]})
    with pytest.raises(diff.DiffError):
        diff.match_rows(frame, {"missing": 1})


def test_single_returns_the_one_row() -> None:
    """agg=single returns the single matching cell."""
    frame = pd.DataFrame({"rate": [1, 2], "v": [1.5, 2.5]})
    entry = {"key": "k", "filter": {"rate": 2}, "column": "v", "agg": "single"}
    assert diff.scalar_from_frame(frame, entry) == 2.5


def test_single_errors_on_zero_rows() -> None:
    """agg=single errors when no row matches."""
    frame = pd.DataFrame({"rate": [1], "v": [1.0]})
    entry = {"key": "k", "filter": {"rate": 99}, "column": "v", "agg": "single"}
    with pytest.raises(diff.DiffError):
        diff.scalar_from_frame(frame, entry)


def test_single_errors_on_two_rows() -> None:
    """agg=single errors when more than one row matches."""
    frame = pd.DataFrame({"rate": [1, 1], "v": [1.0, 2.0]})
    entry = {"key": "k", "filter": {"rate": 1}, "column": "v", "agg": "single"}
    with pytest.raises(diff.DiffError):
        diff.scalar_from_frame(frame, entry)


def test_mean_agg_averages_rows() -> None:
    """agg=mean averages the matching column."""
    frame = pd.DataFrame({"rate": [1, 1], "v": [1.0, 3.0]})
    entry = {"key": "k", "filter": {"rate": 1}, "column": "v", "agg": "mean"}
    assert diff.scalar_from_frame(frame, entry) == 2.0


def test_flag_rules_for_each_unit() -> None:
    """Each unit has the documented flag rule (thresholds, count, p decision)."""
    assert diff.flag_value("f1", 0.70, 0.72) is True
    assert diff.flag_value("f1", 0.70, 0.705) is False
    assert diff.flag_value("share", 0.60, 0.58) is True
    assert diff.flag_value("min", 10.0, 12.0) is True
    assert diff.flag_value("min", 10.0, 10.5) is False
    assert diff.flag_value("count", 3, 3) is False
    assert diff.flag_value("count", 3, 2) is True
    assert diff.flag_value("p", 0.30, 0.20) is False
    assert diff.flag_value("p", 0.017, 0.06) is True
    assert diff.flag_value("f1", None, 0.9) is False


def test_p_value_decision_flip_is_flagged(tmp_path: Path) -> None:
    """A change across the 0.05 line flags the row; the same side does not."""
    dev = tmp_path / "dev"
    final = tmp_path / "final"
    dev.mkdir()
    final.mkdir()
    entry = {
        "key": "p",
        "claim": "C4",
        "description": "d",
        "path": "wilcoxon.csv",
        "filter": {"rate": 100},
        "column": "p_value",
        "agg": "single",
        "unit": "p",
        "rule": "export",
    }
    pd.DataFrame({"rate": [100], "p_value": [0.017]}).to_csv(dev / "wilcoxon.csv", index=False)
    pd.DataFrame({"rate": [100], "p_value": [0.06]}).to_csv(final / "wilcoxon.csv", index=False)

    rows = diff.build_rows(
        [entry],
        diff.Roots(dev, dev, [], "packets"),
        diff.Roots(final, final, [], "packets"),
    )
    assert rows[0]["flag"] == "FLAG"


def test_missing_final_is_pending(tmp_path: Path) -> None:
    """A file that the final run has not written yet yields a pending value."""
    dev = tmp_path / "dev"
    final = tmp_path / "final"
    dev.mkdir()
    final.mkdir()
    pd.DataFrame({"model": ["random_forest"], "v": [0.5]}).to_csv(dev / "summary.csv", index=False)
    entry = {
        "key": "k",
        "claim": "C1",
        "description": "d",
        "path": "summary.csv",
        "filter": {"model": "random_forest"},
        "column": "v",
        "agg": "single",
        "unit": "f1",
        "rule": "export",
    }

    rows = diff.build_rows(
        [entry],
        diff.Roots(dev, dev, [], "packets"),
        diff.Roots(final, final, [], "packets"),
    )
    assert rows[0]["dev"] == 0.5
    assert rows[0]["final"] is None
    assert diff.format_value(rows[0]["final"], "f1") == "pending"


def test_md_regex_extractor(tmp_path: Path) -> None:
    """A markdown boolean group maps to 1/0; a non-match is pending (None)."""
    report = tmp_path / "determinism.md"
    report.write_text("| n_jobs | repeats |\n| 1 | True |\n", encoding="utf-8")
    entry = {"regex": r"(?m)^\|\s*1\s*\|\s*(True|False)\s*\|"}

    assert diff.md_regex_value(report, entry) == 1.0
    assert diff.md_regex_value(report, {"regex": r"no group (\d+)"}) is None


def test_hash_identical_extractor() -> None:
    """hash_identical is 1 when the filtered hashes agree and 0 otherwise."""
    frame = pd.DataFrame({"cell": ["x", "x", "y", "y"], "hash": ["a", "a", "b", "c"]})
    assert diff.hash_identical_value(frame, {"filter": {"cell": "x"}, "column": "hash"}) == 1.0
    assert diff.hash_identical_value(frame, {"filter": {"cell": "y"}, "column": "hash"}) == 0.0


def test_delta_entry_subtracts_base_filter() -> None:
    """A type=delta entry returns value - base for the two filtered rows."""
    frame = pd.DataFrame(
        {"setting": ["main", "no-src-port"], "window_macro_f1_mean": [0.739, 0.730]}
    )
    entry = {
        "key": "d",
        "filter": {"setting": "no-src-port"},
        "base_filter": {"setting": "main"},
        "column": "window_macro_f1_mean",
    }
    assert diff.delta_value(frame, entry) == pytest.approx(0.730 - 0.739)
