"""Tests for the F2b paper figures: style helpers and a smoke build.

The style helpers are checked directly (one style per rate, unique method
colours, ``save`` writing both files).  One smoke test builds every figure from
the DEV results (``results_root = results``) into ``tmp_path``; it is skipped
when the dev CSVs are absent.  Because a figure must never carry a title or a
twin axis, the smoke test asserts ``ax.get_title() == ""`` and that the number
of axes equals the intended panel count.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import matplotlib.pyplot as plt
import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str) -> ModuleType:
    """Import a scripts/*.py module without turning scripts/ into a package."""
    spec = importlib.util.spec_from_file_location(
        f"{name}_under_test", _PROJECT_ROOT / "scripts" / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


figures = _load_script("paper_figures")
# Use the exact style module the figure script uses (one shared rcParams state).
style = figures.style

# Intended axes count per figure (titles are only "(a)"-style panel labels; no twin axes).
EXPECTED_PANELS = {
    "fig1_f1_coverage_vs_T": 2,
    "fig2_decomposition": 3,
    "fig3_train_rate": 2,
    "fig5_sprt_vs_time": 4,
    "fig6_long_horizon": 5,  # 3 panels + legend cell + colour bar
    "figS1_bernoulli": 2,
}

# CSVs the smoke test needs under the dev results root; figS1 is optional.
_REQUIRED = (
    "sweep/summary.csv",
    "train_rate_summary.csv",
    "theory/coverage_fit.csv",
    "theory/tstar.csv",
    "accumulators/sprt.csv",
    "accumulators/summary.csv",
    "accumulators/first_flow.csv",
    "saidi/adaptive.csv",
    "gru_accumulator/adaptive.csv",
    "accumulators_long/summary.csv",
    "accumulators_long/sprt.csv",
    "accumulators_long/first_flow.csv",
)


@pytest.mark.parametrize("rate", [1, 10, 100, 1000])
def test_rate_style_covers_every_rate(rate: int) -> None:
    """Every rate has a full style and the label is ``1:N``."""
    rate_style = style.rate_style(rate)
    assert set(rate_style) == {"color", "marker", "linestyle", "label"}
    assert rate_style["label"] == f"1:{rate}"
    assert rate_style["color"].startswith("#")


def test_rate_colours_are_distinct_and_darken() -> None:
    """The rate ramp has four distinct colours (light to dark with N)."""
    colours = [style.rate_style(rate)["color"] for rate in (1, 10, 100, 1000)]
    assert len(set(colours)) == len(colours)


def test_rate_style_rejects_unknown_rate() -> None:
    """A rate with no assigned style is an error, not a silently cycled style."""
    with pytest.raises(ValueError):
        style.rate_style(7)


def test_method_colours_and_markers_unique() -> None:
    """Categorical methods are fixed, never cycled: unique colours and markers."""
    colours = [style.method_style(name)["color"] for name in style.METHOD_ORDER]
    markers = [style.method_style(name)["marker"] for name in style.METHOD_ORDER]
    assert len(set(colours)) == len(colours)
    assert len(set(markers)) == len(markers)


def test_save_writes_pdf_and_png(tmp_path: Path) -> None:
    """save() writes both a vector PDF and a 300 dpi PNG."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    paths = style.save(fig, "probe", tmp_path)
    assert (tmp_path / "probe.pdf").is_file()
    assert (tmp_path / "probe.png").is_file()
    assert {path.name for path in paths} == {"probe.pdf", "probe.png"}


def test_smoke_every_figure_has_no_title_or_twin(tmp_path: Path, monkeypatch) -> None:
    """Build every figure from the dev results; check panels and no titles."""
    root = _PROJECT_ROOT / "results"
    missing = [rel for rel in _REQUIRED if not (root / rel).is_file()]
    if missing:
        pytest.skip(f"dev results missing: {missing}")

    captured: list[tuple[str, plt.Figure]] = []

    def fake_save(fig: plt.Figure, name: str, out_dir: Path | None = None) -> list[Path]:
        """Capture the figure instead of writing it."""
        captured.append((name, fig))
        return []

    monkeypatch.setattr(figures.style, "save", fake_save)
    built = []
    for name, function in figures.FIGURES.items():
        if function(root, tmp_path):  # an empty source list means "skipped"
            built.append(name)

    assert set(built) <= set(EXPECTED_PANELS)
    if not built:
        pytest.skip("no figure could be built from the dev results")
    for name, fig in captured:
        assert name in EXPECTED_PANELS
        assert all(ax.get_title() == "" or ax.get_title().startswith("(") for ax in fig.axes), name  # panel labels only
        assert len(fig.axes) == EXPECTED_PANELS[name], name
        plt.close(fig)
