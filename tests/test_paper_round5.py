"""Tests for the Round 5 paper package (captions, scripts/paper_round5.py helpers)."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "scripts"))
import paper_round5 as pr  # noqa: E402

FIG_DIR = _ROOT / "paper" / "figures"


def test_every_figure_has_a_caption_stub_with_its_setup() -> None:
    """Each paper figure has a '## ... - <name>' stub whose first line names its setup."""
    text = (FIG_DIR / "captions.md").read_text(encoding="utf-8")
    stubs = dict(re.findall(r"^## .+? - (\S+)\n(.+)$", text, flags=re.MULTILINE))
    names = {path.stem for path in FIG_DIR.glob("*.png")}
    assert names, "no figures built"
    for name in sorted(names):
        assert name in stubs, f"{name} has no caption stub"
        assert stubs[name].startswith("Setup:"), f"{name}: stub must start with 'Setup:'"
        assert re.search(r"7-day|long-horizon|packet level", stubs[name]), name


def test_style_save_writes_pdf_and_png_under_the_given_name(tmp_path: Path) -> None:
    """Since 93b1404 the figure functions take their output name; ``captured`` no longer exists."""
    assert not hasattr(pr, "captured")
    fig = plt.figure()
    paths = pr.style.save(fig, "x", tmp_path)
    assert sorted(path.name for path in paths) == ["x.pdf", "x.png"]
    assert all(path.is_file() for path in paths)


def test_sweep_from_7day_relabels_only_the_sweep(tmp_path: Path) -> None:
    (tmp_path / "round5" / "sweep7").mkdir(parents=True)
    pd.DataFrame({"horizon": ["7day"], "F1": [0.5]}).to_csv(
        tmp_path / "round5" / "sweep7" / "summary.csv", index=False
    )
    pd.DataFrame({"horizon": ["7day"]}).to_csv(tmp_path / "other.csv", index=False)
    sources: list[str] = []
    with pr.sweep_from_7day(tmp_path):
        sweep = pr.pf._read_csv(tmp_path, "sweep/summary.csv", sources)
        other = pr.pf._read_csv(tmp_path, "other.csv", sources)
    assert sweep["horizon"].tolist() == ["plus0"]
    assert other["horizon"].tolist() == ["7day"]
    assert any("sweep7" in s for s in sources)


def test_t_threshold_table_marks_upper_bounds(tmp_path: Path) -> None:
    rows = []
    for rate in pr.RATES:
        for target in (0.9, 0.8):
            rows.append(
                {
                    "rate": rate,
                    "method": "sprt",
                    "rule": "envelope",
                    "target": target,
                    "t_minutes": 20.0 if rate < 1000 else float("nan"),
                    "reached": rate < 1000,
                    "at_first_point": rate == 100,
                }
            )
    (tmp_path / "round5").mkdir()
    pd.DataFrame(rows).to_csv(tmp_path / "round5" / "t_thresholds_7day.csv", index=False)
    pr.table_t_thresholds(tmp_path, tmp_path / "tables")
    table = pd.read_csv(tmp_path / "tables" / "table_t_thresholds.csv", dtype=str)
    row = table.iloc[0]
    assert row["T9 1:100"] == "<= 20.0"
    assert row["T9 1:10"] == "20.0"
    assert row["T9 1:1000"] == "--"
    assert "$\\le$" in (tmp_path / "tables" / "table_t_thresholds.tex").read_text()


def test_saidi_ports_arm_replaces_only_the_saidi_input(tmp_path: Path) -> None:
    (tmp_path / "round5" / "saidi_services").mkdir(parents=True)
    pd.DataFrame(
        {"arm": ["main", "ports"], "rate": [1, 1], "f": [0.01, 0.01], "macro_f1": [0.8, 0.9]}
    ).to_csv(tmp_path / "round5" / "saidi_services" / "adaptive.csv", index=False)
    pd.DataFrame({"x": [1]}).to_csv(tmp_path / "other.csv", index=False)
    sources: list[str] = []
    with pr.saidi_ports_arm(tmp_path):
        saidi = pr.pf._read_csv(tmp_path, "saidi/adaptive.csv", sources)
        other = pr.pf._read_csv(tmp_path, "other.csv", sources)
    assert saidi["arm"].tolist() == ["main"]
    assert saidi["macro_f1"].tolist() == [0.9]  # the ports row, relabelled
    assert other["x"].tolist() == [1]
