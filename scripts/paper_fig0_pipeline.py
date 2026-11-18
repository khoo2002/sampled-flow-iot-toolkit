#!/usr/bin/env python3
"""Fig 1: the pipeline diagram (packets -> sampler -> flow meter -> export -> classifier -> (a)/(b)).

Drawn at the final width (5.4 in) in the shared paper style, so it is included unscaled.
Usage: python scripts/paper_fig0_pipeline.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_style as style  # noqa: E402

EDGE, HILITE_EDGE, HILITE_FILL = "#14213D", "#2563A8", "#E6EEF8"
H = 2.15


def box(ax, cx, cy, w, h, text, hilite=False):
    ax.add_patch(
        FancyBboxPatch(
            (cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.08",
            facecolor=HILITE_FILL if hilite else "white",
            edgecolor=HILITE_EDGE if hilite else EDGE, linewidth=1.2,
        )
    )
    ax.text(cx, cy, text, ha="center", va="center", fontsize=9, linespacing=1.15)


def arrow(ax, p, q):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="->", mutation_scale=9, color=EDGE, linewidth=1.1,
                                 shrinkA=0, shrinkB=0))


def main() -> int:
    fig = plt.figure(figsize=(style.FULL, H), layout=None)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, style.FULL)
    ax.set_ylim(0, H)
    ax.axis("off")
    labels = ["device\npackets", "1-in-$N$\nsampler", "flow meter\n(NFStream)",
              "export at last\npacket + idle\ntimeout", "per-flow\nclassifier"]
    w, h, gap, y = 0.88, 0.78, 0.2, 1.62
    centres = [0.1 + w / 2 + i * (w + gap) for i in range(5)]
    for i, (cx, text) in enumerate(zip(centres, labels, strict=True)):
        box(ax, cx, y, w, h, text, hilite=(i == 1))
        if i:
            arrow(ax, (centres[i - 1] + w / 2, y), (cx - w / 2, y))
    bw, bh, by = 1.5, 0.7, 0.4
    xa, xb = 2.95, 4.6
    box(ax, xa, by, bw, bh, "(a) fixed window $T$\n$\\rightarrow$ window label")
    box(ax, xb, by, bw, bh, "(b) episode + stopping\nrule $\\rightarrow$ decision time", hilite=True)
    arrow(ax, (centres[4] - 0.1, y - h / 2), (xa + 0.2, by + bh / 2))
    arrow(ax, (centres[4] + 0.1, y - h / 2), (xb - 0.2, by + bh / 2))
    ax.text(0.1, by, "Sections 4–5 use (a);\nSections 6–7 use (b).", ha="left", va="center",
            fontsize=9, color="#3E4A5C", linespacing=1.2)
    style.save(fig, "fig0_pipeline", Path("paper/figures"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
