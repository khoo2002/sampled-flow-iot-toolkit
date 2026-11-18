#!/usr/bin/env python3
r"""Figure 4 with the out-of-sample forecast.

(a) coverage predicted from the TRAINING days (predictor A, out of sample) against the measured packet-level coverage of the test
days, per device, sampling rate and window length; (b) T* (90 % coverage) per device at 1:10 and 1:100: out-of-sample predictor A
and the two training-day Poisson variants of predictor B against the measured T*.  Reads <theory>/coverage_oos.csv,
tstar_oos_device.csv and tstar_predb_device.csv.
Usage: python scripts/paper_fig4_oos.py --theory results/final/theory --out paper/figures/fig4_coverage_theory.pdf
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_style as style  # noqa: E402

COV_RATES = (10, 100, 1000)
TSTAR_RATES = (10, 100, 1000)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--theory", default="results/final/theory")
    ap.add_argument("--out", default="paper/figures/fig4_coverage_theory.pdf")
    args = ap.parse_args()
    th = Path(args.theory)
    cov = pd.read_csv(th / "coverage_oos.csv")
    cov = cov[(cov.device != "ALL") & cov["T"].isin([1, 2, 5, 10, 30, 60]) & cov.pred_A_oos.notna()]
    ts = pd.concat([pd.read_csv(th / "tstar_oos_device.csv"), pd.read_csv(th / "tstar_predb_device.csv")])
    fig, (a, b) = plt.subplots(1, 2, figsize=(style.FULL, 3.5))
    for n in COV_RATES:
        st = style.rate_style(n)
        g = cov[cov.N == n]
        a.scatter(g.pred_A_oos, g.measured_packet, s=11, marker=st["marker"], color=st["color"],
                  alpha=0.75, linewidths=0)
    a.plot([0, 1], [0, 1], color=style.REFERENCE_GREY, lw=0.8, ls="--")
    a.set_xlim(-0.03, 1.03)
    a.set_ylim(-0.03, 1.03)
    a.set_xlabel("predicted coverage")
    a.set_ylabel("measured coverage")
    style.panel_label(a, "a", "packet-level coverage")
    pts_x: list[float] = []
    pts_y: list[float] = []
    for n in TSTAR_RATES:
        st = style.rate_style(n)
        m = ts[(ts.N == n) & (ts.method == "measured_packet")].set_index("device").tstar_minutes
        # A filled, B matched to the active windows open, B from the calendar rate light-filled; all fitted on the training days
        for meth, face in (("pred_A_oos", "full"), ("pred_B_matched", "open"), ("pred_B_calendar", "light")):
            p = ts[(ts.N == n) & (ts.method == meth)].set_index("device").tstar_minutes
            j = pd.concat([p, m], axis=1, keys=["p", "m"])
            finite = j.replace([float("inf"), float("-inf")], float("nan")).notna().all(axis=1)
            if (~finite).any():  # never reaches 90 % in the horizon: no finite T*, cannot be placed
                print(f"  1:{n} {meth}: {int((~finite).sum())} of {len(j)} devices have no finite T* (not drawn)")
            j = j[finite]
            pts_x += list(j.p)
            pts_y += list(j.m)
            fc = {"full": st["color"], "open": "none", "light": matplotlib.colors.to_rgba(st["color"], 0.45)}[face]
            b.scatter(j.p, j.m, s=18, marker=st["marker"], facecolors=fc, edgecolors=st["color"], linewidths=0.9)
    # Both axes cover every point (nothing is clipped); the diagonal spans the whole range.
    lim = [min(min(pts_x), min(pts_y)) * 0.7, max(max(pts_x), max(pts_y)) * 1.5]
    b.plot(lim, lim, color=style.REFERENCE_GREY, lw=0.8, ls="--")
    b.set_xscale("log")
    b.set_yscale("log")
    b.set_xlim(lim)
    b.set_ylim(lim)
    print(f"{args.out}: panel (b) shows {len(pts_x)} points, axes {lim[0]:.3g}..{lim[1]:.3g} min")
    b.set_xlabel(r"predicted $T^{*}$ (min)")
    b.set_ylabel(r"measured $T^{*}$ (min)")
    style.panel_label(b, "b", "time to 90 % coverage, $T^{*}$")
    for ax in (a, b):
        ax.set_box_aspect(1)
    rate_h = {n: Line2D([], [], marker=style.rate_style(n)["marker"], linestyle="none",
                        color=style.rate_style(n)["color"], label=style.rate_style(n)["label"])
              for n in COV_RATES}
    pred_a = Line2D([], [], marker="o", linestyle="none", color="black", label="predictor A (filled)")
    pred_b = Line2D([], [], marker="o", linestyle="none", color="black", markerfacecolor="none",
                    label="B, active windows (open)")
    pred_c = Line2D([], [], marker="o", linestyle="none", color="black", markerfacecolor=(0.75, 0.75, 0.75, 1.0),
                    label="B, calendar rate (light)")
    # Column-major fill with 3 columns: rows read "1:10 1:100 1:1000" / "A  B active  B calendar".
    handles = [rate_h[10], pred_a, rate_h[100], pred_b, rate_h[1000], pred_c]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, columnspacing=0.9, handletextpad=0.2)
    style.save(fig, Path(args.out).stem, Path(args.out).parent)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
