#!/usr/bin/env python3
"""F2b -- one matplotlib style shared by every paper figure.

The figures read only from a results root (default ``results/final``) and are
written as vector PDF + 300 dpi PNG by :func:`save`.  Two encodings do most of
the work and must stay fixed across the paper:

* Sampling rates: one Okabe-Ito colour, marker and line style each (:func:`rate_style`).
  (:func:`rate_style`).  Each rate also has its own marker and line style so the
  series stay readable in greyscale.
* Methods are CATEGORICAL: a fixed order, never cycled, from a colour-blind-safe
  Okabe-Ito subset (:func:`method_style`).  Because two pairs sit close for
  colour-blind readers, every series also carries its marker and line style, and
  text never takes the series colour.

This module lives at ``scripts/paper_style.py`` (not ``paper/style.py``) because
``scripts/`` is the import root the other figure scripts already use: they are
run as scripts and, in tests, loaded by file location with ``scripts/`` on
``sys.path`` (see ``scripts/run_accumulators_long.py::_load_siblings``).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Full width = \textwidth = 390 pt = 5.4 in; figures are drawn at this width and included at
# width=\linewidth, so nothing is scaled.  SINGLE is only for the (unused) half-width figure.
FULL = 5.4
DOUBLE = FULL
SINGLE = 2.7

# Default figures directory; save() writes <name>.pdf and <name>.png here.
DEFAULT_OUT_DIR = Path("paper/figures")

# One colour map for the whole paper (Okabe-Ito).  A sampling rate and a stopping rule never
# share a plot as colour keys, but each keeps ONE colour/marker/line style everywhere.
# Rates: sky blue, green, vermillion, black (light -> dark in greyscale, plus own markers).
_RATE_STYLES: dict[int, dict[str, str]] = {
    1: {"color": "#56B4E9", "marker": "o", "linestyle": "-", "label": "1:1"},
    10: {"color": "#009E73", "marker": "s", "linestyle": "--", "label": "1:10"},
    100: {"color": "#D55E00", "marker": "^", "linestyle": "-.", "label": "1:100"},
    1000: {"color": "#000000", "marker": "D", "linestyle": ":", "label": "1:1000"},
}

# Rules: fixed order, never cycled.  GRU uses a neutral grey (Okabe-Ito yellow is unreadable on white).
METHOD_ORDER = ("sprt", "fixed", "bayes", "first_flow", "first_tau", "first_k", "saidi", "gru")
_METHOD_STYLES: dict[str, dict[str, str]] = {
    "sprt": {"color": "#0072B2", "marker": "o", "linestyle": "-", "label": "SPRT"},
    "fixed": {"color": "#D55E00", "marker": "s", "linestyle": "--", "label": "fixed"},
    "bayes": {"color": "#009E73", "marker": "^", "linestyle": "-.", "label": "Bayes"},
    "first_flow": {"color": "#000000", "marker": "x", "linestyle": "-", "label": "first flow"},
    "first_tau": {"color": "#E69F00", "marker": ">", "linestyle": (0, (5, 1.5)), "label": "first + wait"},
    "first_k": {"color": "#56B4E9", "marker": "<", "linestyle": ":", "label": "first-k"},
    "saidi": {"color": "#CC79A7", "marker": "D", "linestyle": "", "label": "Saidi"},
    "gru": {"color": "#6E6E6E", "marker": "v", "linestyle": (0, (1, 1)), "label": "GRU"},
}

# Two training / sampling arms (same rate vs trained on 1:1; systematic vs Bernoulli): neutrals.
ARM_A = {"color": "#000000", "marker": "o", "linestyle": "-"}
ARM_B = {"color": "#7F7F7F", "marker": "s", "linestyle": "--"}

# Stacked decomposition (greyscale-safe): empty-window loss on dark blue,
# misclassification loss hatched on light blue.
EMPTY_COLOR = "#08519C"
MISCLASS_COLOR = "#9ECAE1"
MISCLASS_HATCH = "////"
BAR_EDGE_LINEWIDTH = 0.8  # thin white gap between stacked segments

# Shared neutrals.  Text is always black/grey, never a series colour.
REFERENCE_GREY = "#7F7F7F"
GRID_GREY = "#e5e5e5"
TEXT_COLOR = "#000000"


def rate_style(rate: int) -> dict[str, str]:
    """Return the colour, marker, line style and label for one sampling rate."""
    try:
        return dict(_RATE_STYLES[int(rate)])
    except KeyError as exc:  # a rate with no assigned style is a bug, not a cycle
        raise ValueError(f"no style for sampling rate 1:{rate}") from exc


def method_style(method: str) -> dict[str, str]:
    """Return the colour, marker, line style and label for one categorical method."""
    try:
        return dict(_METHOD_STYLES[method])
    except KeyError as exc:
        raise ValueError(f"no style for method {method!r} (order {METHOD_ORDER})") from exc


def apply() -> None:
    """Install the shared rcParams (serif, 8 pt, thin lines, light grid)."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIXGeneral"],
            "mathtext.fontset": "stix",
            "font.size": 8,
            "figure.constrained_layout.use": True,
            "figure.constrained_layout.w_pad": 0.04,
            "figure.constrained_layout.h_pad": 0.04,
            "text.color": TEXT_COLOR,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "axes.titlelocation": "left",
            "axes.linewidth": 0.6,
            "axes.edgecolor": "#333333",
            "axes.labelcolor": TEXT_COLOR,
            "axes.axisbelow": True,
            "axes.grid": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": GRID_GREY,
            "grid.linewidth": 0.4,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "xtick.color": TEXT_COLOR,
            "ytick.color": TEXT_COLOR,
            "legend.fontsize": 9,
            "legend.frameon": True,
            "legend.framealpha": 0.9,
            "legend.edgecolor": "none",
            "lines.linewidth": 1.0,
            "lines.markersize": 3.5,
            "legend.handlelength": 2.2,
            "legend.columnspacing": 1.2,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def end_labels(
    ax: plt.Axes, entries: Iterable[tuple[float, float, str]], fontsize: int = 8
) -> None:
    """Label each line at its right end, nudging y apart so labels do not overlap.

    ``entries`` are ``(x, y, text)`` in data coordinates (the end of each line).
    The text is placed to the right of the point with a small offset and stays
    black, as the style requires.
    """
    points = sorted(entries, key=lambda entry: entry[1])
    lo, hi = ax.get_ylim()
    gap = 0.055 * (hi - lo)
    placed: list[float] = []
    for _, y, _ in points:
        placed.append(y if not placed else max(y, placed[-1] + gap))
    # Grow the top of the axis so a nudged label is not pushed off the axes.
    if placed and placed[-1] > hi:
        ax.set_ylim(lo, placed[-1] + 0.4 * gap)
    for (x, _, text), y_new in zip(points, placed, strict=True):
        ax.annotate(
            text,
            xy=(x, y_new),
            xytext=(3, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=fontsize,
            color=TEXT_COLOR,
        )


def panel_label(ax: plt.Axes, letter: str, title: str = "") -> None:
    """Set the panel title "(a) title" (left aligned above the axes)."""
    ax.set_title(f"({letter}) {title}".rstrip(), loc="left", fontsize=9)


def ink_on(color: Sequence[float]) -> str:
    """Black or white ink that reads on a cell colour (by its luminance)."""
    red, green, blue = (float(value) for value in color[:3])
    luminance = 0.299 * red + 0.587 * green + 0.114 * blue
    return "#000000" if luminance > 0.5 else "#FFFFFF"


def save(fig: plt.Figure, name: str, out_dir: Path | str = DEFAULT_OUT_DIR) -> list[Path]:
    """Write ``<name>.pdf`` (vector) and ``<name>.png`` (300 dpi) with a tight bbox."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{name}.pdf"
    png_path = out_dir / f"{name}.png"
    # No bbox_inches="tight": the page must be exactly FULL wide so LaTeX does not rescale it.
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    return [pdf_path, png_path]


# Importing the module is enough to get the shared style.
apply()
