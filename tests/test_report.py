"""Tests for output path helpers used by the baseline report."""

from __future__ import annotations

from pathlib import Path

from iotdrift.eval.report import tagged_path


def test_tagged_path_inserts_tag_before_suffix() -> None:
    assert tagged_path("results/baseline_summary.csv", "d2d-dropped") == Path(
        "results/baseline_summary_d2d-dropped.csv"
    )
    assert tagged_path("results/figures/macro_f1_vs_rate.png", "d2d-dropped") == Path(
        "results/figures/macro_f1_vs_rate_d2d-dropped.png"
    )


def test_tagged_path_without_tag_is_unchanged() -> None:
    assert tagged_path("results/baseline_summary.csv", None) == Path("results/baseline_summary.csv")
    assert tagged_path("results/baseline_summary.csv", "") == Path("results/baseline_summary.csv")
