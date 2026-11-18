"""Tests for the Bernoulli vs systematic sensitivity report (synthetic tables)."""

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


report = _load_script("bernoulli_report")


def _window_frame(f1: float, coverage: float) -> pd.DataFrame:
    """One RF 1:100, T = 10 window row with the three reported metrics."""
    return pd.DataFrame(
        {
            "model": ["random_forest"],
            "rate": [100],
            "bin_minutes": [10],
            "window_macro_f1_mean": [f1],
            "coverage": [coverage],
            "covered_macro_f1_mean": [f1],
        }
    )


def _roots(tmp_path: Path) -> tuple[Path, Path]:
    """Two empty root directories (systematic, Bernoulli)."""
    systematic = tmp_path / "sys"
    bernoulli = tmp_path / "bern"
    systematic.mkdir()
    bernoulli.mkdir()
    return systematic, bernoulli


def _find(rows, key):
    """The one row with ``key``."""
    return next(row for row in rows if row.key == key)


def test_window_delta_and_flag(tmp_path: Path) -> None:
    """A 0.02 F1 change flags; a 0.005 coverage change does not."""
    systematic, bernoulli = _roots(tmp_path)
    _window_frame(0.70, 0.600).to_csv(systematic / report.WINDOW_FILE, index=False)
    _window_frame(0.72, 0.605).to_csv(bernoulli / report.WINDOW_FILE, index=False)

    rows = report.window_rows(systematic, bernoulli)
    f1_row = _find(rows, "window/random_forest/100/10/window_macro_f1_mean")
    assert f1_row.systematic == pytest.approx(0.70)
    assert f1_row.bernoulli == pytest.approx(0.72)
    assert f1_row.delta == pytest.approx(0.02)
    assert f1_row.flag is True

    coverage_row = _find(rows, "window/random_forest/100/10/coverage")
    assert coverage_row.delta == pytest.approx(0.005)
    assert coverage_row.flag is False


def test_window_rows_pending_when_file_missing(tmp_path: Path) -> None:
    """A missing window file yields pending rows, not a crash."""
    systematic, bernoulli = _roots(tmp_path)
    rows = report.window_rows(systematic, bernoulli)
    assert rows  # one row per model x rate x T x metric, all pending
    assert all(row.systematic is None and row.bernoulli is None for row in rows)
    assert report.diff.format_value(rows[0].systematic, rows[0].unit) == "pending"


def test_packet_mae_uses_systematic_bernoulli_mask(tmp_path: Path) -> None:
    """The packet-level Bernoulli value comes from the systematic run's column.

    The Bernoulli root holds a deliberately different measured_bernoulli; the
    reported Bernoulli MAE must still be the one computed from the systematic
    run's coverage_fit.csv.
    """
    systematic, bernoulli = _roots(tmp_path)
    for root, bernoulli_mask in ((systematic, 0.55), (bernoulli, 0.00)):
        (root / "theory").mkdir()
        pd.DataFrame(
            {
                "device": ["DeviceA"],
                "N": [100],
                "T": [1],
                "pred_A": [0.50],
                "measured_packet": [0.40],
                "measured_bernoulli": [bernoulli_mask],
                "measured_flow": [0.30],
            }
        ).to_csv(root / "theory" / "coverage_fit.csv", index=False)

    row = _find(report.theory_rows(systematic, bernoulli), "theory/mae_A_packet")
    assert row.systematic == pytest.approx(0.10)  # |0.50 - 0.40|
    assert row.bernoulli == pytest.approx(0.05)  # |0.50 - 0.55| from the systematic root
    assert row.delta == pytest.approx(-0.05)


def test_flow_mae_uses_each_root(tmp_path: Path) -> None:
    """The export-rule flow MAE reads coverage_fit_export.csv from each root."""
    systematic, bernoulli = _roots(tmp_path)
    for root, flow in ((systematic, 0.30), (bernoulli, 0.40)):
        (root / "theory").mkdir()
        pd.DataFrame(
            {
                "device": ["DeviceA"],
                "N": [100],
                "T": [1],
                "pred_A": [0.50],
                "measured_packet": [0.40],
                "measured_bernoulli": [0.50],
                "measured_flow": [flow],
            }
        ).to_csv(root / "theory" / "coverage_fit_export.csv", index=False)

    row = _find(report.theory_rows(systematic, bernoulli), "theory/mae_A_flow_export")
    assert row.systematic == pytest.approx(0.20)
    assert row.bernoulli == pytest.approx(0.10)
    assert row.delta == pytest.approx(-0.10)
    assert row.flag is True  # 0.10 > 0.01


def _tstar_grid_frame() -> pd.DataFrame:
    """A six-point ALL curve whose measured_bernoulli crosses 0.9 in T = 10..30."""
    return pd.DataFrame(
        {
            "device": ["ALL"] * 6,
            "N": [100] * 6,
            "T": [1, 2, 5, 10, 30, 60],
            "pred_A": [0.0] * 6,
            "measured_packet": [0.0] * 6,
            "measured_bernoulli": [0.10, 0.20, 0.30, 0.40, 0.95, 0.99],
            "measured_flow": [0.0] * 6,
        }
    )


def test_bernoulli_mask_tstar_brackets_the_crossing() -> None:
    """T* from the Bernoulli-mask column is interpolated between T = 10 and 30."""
    value = report._bernoulli_mask_tstar(_tstar_grid_frame(), 100)
    assert value is not None
    assert 10.0 < value < 30.0


def test_bernoulli_mask_tstar_not_reached_is_none() -> None:
    """A curve that never reaches the target yields None (pending), not NaN."""
    frame = _tstar_grid_frame()
    frame["measured_bernoulli"] = 0.5
    assert report._bernoulli_mask_tstar(frame, 100) is None


def test_tstar_row_compares_the_two_masks(tmp_path: Path) -> None:
    """The measured-packet T* row pairs tstar.csv (systematic) with the mask curve."""
    systematic, bernoulli = _roots(tmp_path)
    (systematic / "theory").mkdir()
    (bernoulli / "theory").mkdir()
    _tstar_grid_frame().to_csv(systematic / "theory" / "coverage_fit.csv", index=False)
    pd.DataFrame(
        {
            "device": ["ALL"],
            "N": [100],
            "method": ["measured_packet"],
            "tstar_minutes": [20.0],
            "reached": [True],
            "flag": ["reached"],
        }
    ).to_csv(systematic / "theory" / "tstar.csv", index=False)

    row = _find(report.theory_rows(systematic, bernoulli), "theory/tstar/measured_packet/100")
    assert row.systematic == pytest.approx(20.0)
    assert row.bernoulli == pytest.approx(report._bernoulli_mask_tstar(_tstar_grid_frame(), 100))
    assert row.flag is True  # the Bernoulli-mask T* is far from 20 min


def test_accumulator_rows_t09_and_sprt(tmp_path: Path) -> None:
    """T_0.9 is read per method/rate and SPRT F1/time are seed-averaged."""
    systematic, bernoulli = _roots(tmp_path)
    for root, sprt_time, low in (
        (systematic, 20.0, "round5/sprt_low/t09.csv"),
        (bernoulli, 25.0, "sprt_low/t09.csv"),
    ):
        (root / "accumulators").mkdir()
        # The SPRT T_0.9 comes from the extended-threshold run (0.02-0.3 added), not from accumulators/t09.csv.
        (root / low).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"rate": [100], "method": ["sprt"], "t09_minutes": [sprt_time], "reached": [True]}).to_csv(root / low, index=False)
        pd.DataFrame(
            {
                "rate": [100, 100],
                "method": ["sprt", "fixed"],
                "t09_minutes": [sprt_time, 90.0],
                "reached": [True, True],
            }
        ).to_csv(root / "accumulators" / "t09.csv", index=False)
        pd.DataFrame(
            {
                "rate": [100, 100, 100, 100],
                "seed": [0, 1, 0, 1],
                "threshold": [5.0, 5.0, 5.0, 5.0],
                "macro_f1": [0.90, 0.94, 0.90, 0.94],
                "mean_time_minutes": [sprt_time, sprt_time, sprt_time, sprt_time],
            }
        ).to_csv(root / "accumulators" / "sprt.csv", index=False)

    rows = report.accumulator_rows(systematic, bernoulli)
    sprt_row = _find(rows, "acc/t09/sprt/100")
    assert sprt_row.delta == pytest.approx(5.0)
    assert sprt_row.flag is True  # > 1 min

    f1_row = _find(rows, "acc/sprt/macro_f1/5")
    assert f1_row.systematic == pytest.approx(0.92)  # seed mean
    assert f1_row.delta == pytest.approx(0.0)

    time_row = _find(rows, "acc/sprt/time/5")
    assert time_row.systematic == pytest.approx(20.0)
    assert time_row.bernoulli == pytest.approx(25.0)


def test_summary_csv_and_markdown(tmp_path: Path) -> None:
    """The summary CSV is flat/formatted and the markdown carries the sections."""
    rows = [
        report.Row("window", "k", "a description", "f1", 0.70, 0.72, 0.02, True),
        report.Row("theory", "t", "other", "min", None, None, None, False),
    ]
    out = tmp_path / "summary.csv"
    report.write_summary(rows, out)
    text = out.read_text(encoding="utf-8")
    assert "systematic,bernoulli,delta,flag" in text
    assert "FLAG" in text
    assert "pending" in text

    md = report.render_markdown(
        rows, {"systematic_root": "results/final", "bernoulli_root": "results/final/bernoulli"}
    )
    assert "How much each headline number moves" in md
    assert "Paper headlines" in md
    assert "Bernoulli" in md
