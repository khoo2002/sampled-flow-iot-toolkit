#!/usr/bin/env python3
"""F2b -- the paper figures in one style, reading only from a results root.

Every function below reads only the CSVs under the results root (default
``results/final``) that the corresponding dev figure reads -- no model is
refitted; the small aggregations (a seed mean, an interpolation) are the ones
the dev scripts already do.  Each function returns the list of CSV paths it
read, and the CLI writes ``<out_dir>/sources.json`` (``{figure: [csv paths]}``)
so every figure can be traced back to its inputs.

Figures and the dev figure they replace:

* ``fig1_f1_coverage_vs_T``  <- ``sweep_f1_vs_T.png`` (RF, +0 horizon only)
* ``fig2_decomposition``     <- ``sweep_decomposition.png`` (order B)
* ``fig3_train_rate``        <- ``train_rate_report`` numbers
* Fig 4 (coverage theory) is drawn by ``scripts/paper_fig4_oos.py`` (``make paper-figures`` runs it).
* ``fig5_sprt_vs_time``      <- ``acc2_sprt.png`` (+ Saidi and GRU points)
* ``fig6_long_horizon``      <- ``acc_long_horizon.png`` + ``sweep_heatmap.png``
* ``figS1_bernoulli``        <- ``bernoulli_report.py`` (F3); missing -> skip
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.lines import Line2D
from matplotlib.patches import Patch  # noqa: F401

from iotdrift.eval.accumulators import interp_at_time
from iotdrift.eval.long_horizon_report import horizon_label


# Import the sibling style module the way the other scripts import siblings
# (``scripts`` is not a package; see run_accumulators_long._load_siblings).
def _load_style() -> Any:
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    return importlib.import_module("paper_style")


style = _load_style()

RATE_ORDER = (1, 10, 100, 1000)
HORIZON_ORDER = ("plus0", "test_p1", "test_p2", "test_p4", "test_latest")

# The two "arms" of a comparison (same-rate vs trained-on-1:1, systematic vs
# Bernoulli): a categorical pair, not a rate ramp.
_ARM_A = style.ARM_A
_ARM_B = style.ARM_B



def _read_csv(root: Path, relpath: str, sources: list[str]) -> pd.DataFrame:
    """Read one CSV under the results root and record its path."""
    path = root / relpath
    if not path.is_file():
        raise FileNotFoundError(f"missing input for the paper figures: {path}")
    sources.append(str(path))
    return pd.read_csv(path)


def _ordered(values: Sequence[int], order: Sequence[int]) -> list[int]:
    """Keep the values of ``order`` that are present in ``values``."""
    present = {int(value) for value in values}
    return [int(value) for value in order if int(value) in present]


# --------------------------------------------------------------------------- #
# Fig 1 - window F1 and coverage vs window length, per sampling rate.
# --------------------------------------------------------------------------- #
def fig1_f1_coverage_vs_T(
    root: Path, out_dir: Path, name: str = "fig1_f1_coverage_vs_T"
) -> list[str]:
    """(a) RF window F1 and (b) coverage vs T at +0, one colour per rate."""
    sources: list[str] = []
    summary = _read_csv(root, "sweep/summary.csv", sources)
    sub = summary[
        (summary["model"] == "random_forest")
        & (summary["device_set"] == "per_horizon")
        & (summary["horizon"] == "plus0")
    ]
    rates = _ordered(sub["rate"].unique(), RATE_ORDER)
    bins = sorted(int(value) for value in sub["bin_minutes"].unique())

    fig, (ax_f1, ax_cov) = plt.subplots(2, 1, figsize=(style.FULL, 4.5), sharex=True)
    for rate in rates:
        st = style.rate_style(rate)
        rows = sub[sub["rate"] == rate].sort_values("bin_minutes")
        xs = rows["bin_minutes"].to_numpy()
        for ax, col in ((ax_f1, "F1"), (ax_cov, "coverage")):
            ax.fill_between(
                xs, rows[f"{col}_lo"], rows[f"{col}_hi"], color=st["color"], alpha=0.18, linewidth=0
            )
            ax.plot(
                xs,
                rows[col].to_numpy(),
                color=st["color"],
                marker=st["marker"],
                linestyle=st["linestyle"],
                label=st["label"],
            )
    for ax in (ax_f1, ax_cov):
        ax.set_xscale("log")
        ax.set_xticks(bins)
        ax.set_xticklabels([str(value) for value in bins])
        ax.minorticks_off()
        ax.set_ylim(-0.02, 1.05)
    ax_f1.set_ylabel("window macro-F1")
    ax_cov.set_ylabel("coverage")
    ax_cov.set_xlabel("window length T (minutes, log scale)")
    style.panel_label(ax_f1, "a")
    style.panel_label(ax_cov, "b")
    fig.legend(*ax_f1.get_legend_handles_labels(), loc="outside lower center", ncol=4)
    style.save(fig, name, out_dir)
    return sources


# --------------------------------------------------------------------------- #
# Fig 2 - loss decomposition (order B) at three window lengths.
# --------------------------------------------------------------------------- #
def fig2_decomposition(
    root: Path, out_dir: Path, name: str = "fig2_decomposition"
) -> list[str]:
    """Gap to 1:1 split into empty-window and misclassification loss (order B)."""
    sources: list[str] = []
    summary = _read_csv(root, "sweep/summary.csv", sources)
    sub = summary[
        (summary["model"] == "random_forest")
        & (summary["device_set"] == "per_horizon")
        & (summary["horizon"] == "plus0")
    ]
    rates = _ordered(sub["rate"].unique(), (10, 100, 1000))
    bins = [value for value in (1, 10, 60) if value in set(sub["bin_minutes"])]

    fig, axes = plt.subplots(1, len(bins), figsize=(style.FULL, 3.0), sharey=True)
    positions = np.arange(len(rates))
    totals: list[float] = []
    for letter, ax, t_minutes in zip("abc", np.atleast_1d(axes), bins, strict=True):
        for index, rate in enumerate(rates):
            row = sub[(sub["rate"] == rate) & (sub["bin_minutes"] == t_minutes)].iloc[0]
            empty = float(row["loss_empty"])
            misclass = float(row["loss_misclass"])
            total = empty + misclass
            totals.append(total)
            ax.bar(
                index,
                empty,
                width=0.7,
                color=style.EMPTY_COLOR,
                edgecolor="white",
                linewidth=style.BAR_EDGE_LINEWIDTH,
            )
            ax.bar(
                index,
                misclass,
                bottom=empty,
                width=0.7,
                color=style.MISCLASS_COLOR,
                edgecolor="white",
                linewidth=style.BAR_EDGE_LINEWIDTH,
                hatch=style.MISCLASS_HATCH,
            )
            ax.errorbar(
                [index],
                [total],
                yerr=[
                    [max(0.0, total - float(row["gap_lo"]))],
                    [max(0.0, float(row["gap_hi"]) - total)],
                ],
                fmt="none",
                ecolor="black",
                elinewidth=0.8,
                capsize=2.5,
            )
        ax.set_xticks(positions)
        ax.set_xticklabels([f"1:{rate}" for rate in rates])
        style.panel_label(ax, letter, f"T = {t_minutes} min")
    axes[0].set_ylabel("macro-F1 gap vs 1:1")
    axes[0].set_ylim(0.0, max(totals) * 1.12)
    handles = [
        Patch(facecolor=style.EMPTY_COLOR, edgecolor="white", label="empty-window loss"),
        Patch(
            facecolor=style.MISCLASS_COLOR,
            edgecolor="white",
            hatch=style.MISCLASS_HATCH,
            label="misclassification loss",
        ),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=2)
    style.save(fig, name, out_dir)
    return sources


# --------------------------------------------------------------------------- #
# Fig 3 - train-on-same-rate vs train-on-1:1 at T = 10.
# --------------------------------------------------------------------------- #
def fig3_train_rate(root: Path, out_dir: Path, name: str = "fig3_train_rate") -> list[str]:
    """(a) RF window F1 and (b) covered-window F1 by rate, two training arms."""
    sources: list[str] = []
    frame = _read_csv(root, "train_rate_summary.csv", sources)
    sub = frame[
        (frame["dataset"] == "window")
        & (frame["model"] == "random_forest")
        & (frame["bin_minutes"] == 10)
    ]
    rates = _ordered(sub["rate"].unique(), RATE_ORDER)
    arms = (("same", "trained at test rate", _ARM_A), ("train1", "trained on 1:1", _ARM_B))

    fig, (ax_w, ax_c) = plt.subplots(1, 2, figsize=(style.FULL, 2.9), sharex=True, sharey=True)
    xs = np.arange(len(rates))
    for suffix, label, arm in arms:
        for ax, col in ((ax_w, "window_f1"), (ax_c, "covered_f1")):
            values = [float(sub[sub["rate"] == rate][f"{col}_{suffix}"].iloc[0]) for rate in rates]
            ax.plot(
                xs,
                values,
                color=arm["color"],
                marker=arm["marker"],
                linestyle=arm["linestyle"],
                label=label,
            )
    for ax in (ax_w, ax_c):
        ax.set_xticks(xs)
        ax.set_xticklabels([f"1:{rate}" for rate in rates])
        ax.set_xlim(-0.2, len(rates) - 0.8)
        ax.set_xlabel("sampling rate")
        ax.tick_params(labelleft=True)  # sharey hides the right panel's labels
    ax_w.set_ylabel("window macro-F1")
    ax_c.set_ylabel("covered-window macro-F1")
    # Head room below 0 holds the legend, so no line crosses it (lower left).
    ax_w.set_ylim(-0.3, 1.03)
    ax_w.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    style.panel_label(ax_w, "a")
    style.panel_label(ax_c, "b")
    ax_w.legend(loc="lower left", handlelength=1.4, labelspacing=0.3, borderpad=0.3)
    style.save(fig, name, out_dir)
    return sources


# --------------------------------------------------------------------------- #
# Fig 5 - macro-F1 vs mean decision time, one panel per rate.
# --------------------------------------------------------------------------- #
def _adaptive_curve(ax: plt.Axes, frame: pd.DataFrame, method: str) -> None:
    """One Round-5 rule (first-k, first + wait) as a curve over its parameter."""
    st = style.method_style(method)
    rows = frame[frame["method"] == method].sort_values("mean_time_minutes")
    ax.plot(
        rows["mean_time_minutes"],
        rows["macro_f1"],
        color=st["color"],
        marker=st["marker"],
        linestyle=st["linestyle"],
        markersize=3,
    )


def fig5_sprt_vs_time(
    root: Path,
    out_dir: Path,
    name: str = "fig5_sprt_vs_time",
    adaptive: pd.DataFrame | None = None,
) -> list[str]:
    """Macro-F1 vs mean decision time per rate: every rule, one colour per rule."""
    sources: list[str] = []
    sprt = _read_csv(root, "accumulators/sprt.csv", sources)
    summary = _read_csv(root, "accumulators/summary.csv", sources)
    first_flow = _read_csv(root, "accumulators/first_flow.csv", sources)
    saidi = _read_csv(root, "saidi/adaptive.csv", sources)
    gru = _read_csv(root, "gru_accumulator/adaptive.csv", sources)
    rates = _ordered(summary["rate"].unique(), RATE_ORDER)

    fig, axes = plt.subplots(2, 2, figsize=(style.FULL, 4.9), sharex=True)
    flat = axes.ravel()
    has_ref: list[plt.Axes] = []
    for letter, ax, rate in zip("abcd", flat, rates, strict=False):
        # Fixed (open, large) and Bayes (filled, small) coincide almost everywhere.
        for method, size, hollow in (("fixed", 4.5, True), ("bayes", 2.5, False)):
            grouped = (
                summary[(summary["rate"] == rate) & (summary["method"] == method)]
                .groupby("t")["macro_f1"]
                .mean()
                .sort_index()
            )
            ms = style.method_style(method)
            ax.plot(
                grouped.index,
                grouped.to_numpy(),
                color=ms["color"],
                marker=ms["marker"],
                linestyle=ms["linestyle"],
                markersize=size,
                markerfacecolor="none" if hollow else ms["color"],
            )
        if adaptive is not None:
            cell = adaptive[adaptive["rate"] == rate]
            for method in ("first_k", "first_tau"):
                _adaptive_curve(ax, cell, method)
        gru_cell = (
            gru[gru["rate"] == rate]
            .groupby("p")
            .agg(t=("mean_time_minutes", "mean"), f1=("macro_f1", "mean"))
            .sort_values("t")
        )
        gr = style.method_style("gru")
        ax.plot(
            gru_cell["t"],
            gru_cell["f1"],
            color=gr["color"],
            marker=gr["marker"],
            linestyle=gr["linestyle"],
            markersize=3,
        )
        sd = saidi[(saidi["arm"] == "main") & (saidi["rate"] == rate)].sort_values("mean_time_min")
        sd_style = style.method_style("saidi")
        ax.plot(
            sd["mean_time_min"],
            sd["macro_f1"],
            color=sd_style["color"],
            marker=sd_style["marker"],
            linestyle="none",
            markersize=3,
            alpha=0.8,
        )
        curve = (
            sprt[sprt["rate"] == rate]
            .groupby("threshold")
            .agg(t=("mean_time_minutes", "mean"), f1=("macro_f1", "mean"))
            .sort_values("t")
        )
        st = style.method_style("sprt")
        ax.plot(
            curve["t"],
            curve["f1"],
            color=st["color"],
            marker=st["marker"],
            linestyle=st["linestyle"],
            markersize=3,
            linewidth=1.3,
        )
        ff = first_flow[(first_flow["rate"] == rate) & (first_flow["scope"] == "point")]
        ff_style = style.method_style("first_flow")
        ax.plot(
            [ff["mean_time_minutes"].mean()],
            [ff["macro_f1"].mean()],
            color=ff_style["color"],
            marker=ff_style["marker"],
            linestyle="none",
            markersize=6,
            markeredgewidth=1.4,
        )
        ax.set_xscale("log")
        ax.set_xlim(8, 300)
        if rate == 1000:  # own range: nothing here reaches F1 = 0.9
            ax.set_ylim(0.2, 0.85)
        else:
            ax.set_ylim(0.6, 1.005)
            ax.axhline(0.9, color=style.REFERENCE_GREY, linewidth=0.8, linestyle=(0, (4, 3)))
            has_ref.append(ax)
        style.panel_label(ax, letter, f"1:{rate}")
    for ax in flat[len(rates) :]:
        ax.set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("mean decision time (min, log scale)")
    for ax in axes[:, 0]:
        ax.set_ylabel("macro-F1")
    methods = ["sprt", "fixed", "bayes", "first_flow"]
    methods += ["first_tau", "first_k"] if adaptive is not None else []
    methods += ["saidi"] + (["gru"] if not gru.empty else [])
    fig.legend(handles=[_handle(m) for m in methods], loc="outside lower center", ncol=4)
    fig.canvas.draw()  # final layout, so the label can be placed clear of the data
    for ax in has_ref:
        _reference_label(ax, 0.9, "F1 = 0.9")
    style.save(fig, name, out_dir)
    return sources


def _reference_label(ax: plt.Axes, y: float, text: str) -> None:
    """Label the dashed line at ``y`` in the corner (above/below, left/right) with no data under it."""
    ax.figure.canvas.draw()
    renderer = ax.figure.canvas.get_renderer()
    pts = []
    for line in ax.lines:
        xy = line.get_xydata()
        if len(xy) < 2:
            pts.append(xy)
            continue
        t = np.linspace(0, 1, 25)[:, None]
        pts.append(np.concatenate([xy[:-1] + t[i] * (xy[1:] - xy[:-1]) for i in range(len(t))]))
    data = ax.transData.transform(np.concatenate([p for p in pts if len(p)]))
    best = None
    for va, dy in (("top", -0.006), ("bottom", 0.006)):
        for ha, fx in (("right", 0.98), ("left", 0.02)):
            label = ax.text(fx, y + dy, text, transform=ax.get_yaxis_transform(), ha=ha, va=va,
                            fontsize=8, color=style.REFERENCE_GREY)
            box = label.get_window_extent(renderer).expanded(1.15, 1.3)
            hits = int(((data[:, 0] > box.x0) & (data[:, 0] < box.x1) & (data[:, 1] > box.y0)
                        & (data[:, 1] < box.y1)).sum())
            label.remove()
            if best is None or hits < best[0]:
                best = (hits, va, ha, fx, dy)
            if hits == 0:
                break
        if best[0] == 0:
            break
    _, va, ha, fx, dy = best
    ax.text(fx, y + dy, text, transform=ax.get_yaxis_transform(), ha=ha, va=va, fontsize=8,
            color=style.REFERENCE_GREY)


def _handle(method: str, label: str | None = None) -> Line2D:
    """A legend handle for one rule (colour, marker, line style from the shared map)."""
    st = style.method_style(method)
    return Line2D(
        [],
        [],
        color=st["color"],
        marker=st["marker"],
        linestyle=st["linestyle"] or "none",
        label=label or st["label"],
        markersize=4.5,
    )


# --------------------------------------------------------------------------- #
# Fig 6 - long horizon (a, b) and the sweep heatmap (c).
# --------------------------------------------------------------------------- #
def _sprt_cell(sprt: pd.DataFrame, rate: int, horizon: str, threshold: float) -> pd.Series:
    """The per-horizon SPRT row at ``threshold`` for the per-horizon device set."""
    return sprt[
        (sprt["rate"] == rate)
        & (sprt["horizon"] == horizon)
        & (sprt["device_set"] == "per_horizon")
        & (sprt["threshold"] == threshold)
    ].iloc[0]


def _long_horizon_panel(
    ax: plt.Axes,
    rate: int,
    horizons: list[str],
    summary: pd.DataFrame,
    sprt: pd.DataFrame,
    first_flow: pd.DataFrame,
    threshold: float,
    budgets: list[int],
    adaptive: pd.DataFrame | None,
    params: dict[str, str],
) -> tuple[list[float], list[float]]:
    """One rate's curves by horizon; returns (all plotted F1 values, SPRT mean times)."""
    fixed_curve: list[float] = []
    sprt_curve: list[float] = []
    times: list[float] = []
    for horizon in horizons:
        mean_t = float(_sprt_cell(sprt, rate, horizon, threshold)["mean_time_minutes"])
        times.append(mean_t)
        values = [
            float(
                summary[
                    (summary["rate"] == rate)
                    & (summary["horizon"] == horizon)
                    & (summary["device_set"] == "per_horizon")
                    & (summary["method"] == "fixed")
                    & (summary["t"] == budget)
                ]["macro_f1"].iloc[0]
            )
            for budget in budgets
        ]
        fixed_curve.append(interp_at_time(budgets, values, mean_t)[0])
        sprt_curve.append(float(_sprt_cell(sprt, rate, horizon, threshold)["macro_f1"]))
    flow = [
        float(
            first_flow[
                (first_flow["rate"] == rate)
                & (first_flow["horizon"] == horizon)
                & (first_flow["device_set"] == "per_horizon")
                & (first_flow["scope"] == "point")
            ]["macro_f1"].iloc[0]
        )
        for horizon in horizons
    ]
    x = np.arange(len(horizons))
    curves = [("fixed", fixed_curve), ("first_flow", flow)]
    if adaptive is not None:
        for method, param in params.items():
            cell = adaptive[
                (adaptive["rate"] == rate)
                & (adaptive["device_set"] == "per_horizon")
                & (adaptive["method"] == method)
                & (adaptive["param"].astype(str) == param)
            ].set_index("horizon")
            curves.append((method, [float(cell.loc[h, "macro_f1"]) for h in horizons]))
    curves.append(("sprt", sprt_curve))
    every = []
    for method, values in curves:
        ms = style.method_style(method)
        ax.plot(
            x,
            values,
            color=ms["color"],
            marker=ms["marker"],
            linestyle=ms["linestyle"],
            markersize=4,
            linewidth=1.3 if method == "sprt" else 1.0,
        )
        every += values
    ax.set_xticks(x)
    ax.set_xticklabels([horizon_label(horizon) for horizon in horizons])
    ax.set_xlabel("test horizon")
    return every, times


def fig6_long_horizon(
    root: Path,
    out_dir: Path,
    name: str = "fig6_long_horizon",
    adaptive: pd.DataFrame | None = None,
    params: dict[str, str] | None = None,
) -> list[str]:
    """(a, b) long-horizon F1 for 1:100 and 1:10 with one shared legend; (c) F1 heatmap."""
    params = params or {}
    sources: list[str] = []
    summary = _read_csv(root, "accumulators_long/summary.csv", sources)
    sprt = _read_csv(root, "accumulators_long/sprt.csv", sources)
    first_flow = _read_csv(root, "accumulators_long/first_flow.csv", sources)
    sweep = _read_csv(root, "sweep/summary.csv", sources)

    horizons = [h for h in HORIZON_ORDER if h in set(summary["horizon"])]
    thresholds = sorted(sprt["threshold"].unique())
    threshold = float(thresholds[len(thresholds) // 2])
    budgets = sorted(int(value) for value in summary["t"].unique())

    fig = plt.figure(figsize=(style.FULL, 5.0))
    grid = fig.add_gridspec(2, 2)
    ax_100 = fig.add_subplot(grid[0, 0])
    ax_10 = fig.add_subplot(grid[0, 1], sharey=ax_100)
    ax_heat = fig.add_subplot(grid[1, 0])
    ax_leg = fig.add_subplot(grid[1, 1])
    ax_leg.axis("off")

    values_all: list[float] = []
    time_rows: list[tuple[int, str, float]] = []
    for letter, ax, rate in (("a", ax_100, 100), ("b", ax_10, 10)):
        values, times = _long_horizon_panel(
            ax, rate, horizons, summary, sprt, first_flow, threshold, budgets, adaptive, params
        )
        values_all += values
        time_rows += [(rate, h, t) for h, t in zip(horizons, times, strict=True)]
        style.panel_label(ax, letter, f"1:{rate}")
    low = max(0.0, np.floor((min(values_all) - 0.03) * 20) / 20)
    ax_100.set_ylim(low, 1.0)
    ax_100.set_ylabel("macro-F1")
    ax_10.tick_params(labelleft=True)

    # One legend for (a) and (b), in the free cell next to the heatmap.
    entries = [("fixed", "fixed window (at SPRT time)"), ("first_flow", None)]
    for method, param in params.items():
        entries.append(
            (method, f"first-k (k = {param})" if method == "first_k" else f"first + wait ({param} min)")
        )
    entries.append(("sprt", f"SPRT (threshold {threshold:g})"))
    ax_leg.legend(
        handles=[_handle(method, label) for method, label in entries],
        loc="center",
        title="rules in (a) and (b)",
        title_fontsize=9,
        frameon=False,
    )

    # (c) RF window F1 at T = 10, horizon x rate, with a colour bar.
    cell = sweep[
        (sweep["model"] == "random_forest")
        & (sweep["device_set"] == "per_horizon")
        & (sweep["bin_minutes"] == 10)
    ]
    heat_horizons = [h for h in HORIZON_ORDER if h in set(cell["horizon"])]
    heat_rates = _ordered(cell["rate"].unique(), RATE_ORDER)
    values = np.full((len(heat_horizons), len(heat_rates)), np.nan)
    for i, horizon in enumerate(heat_horizons):
        for j, rate in enumerate(heat_rates):
            match = cell[(cell["horizon"] == horizon) & (cell["rate"] == rate)]
            if not match.empty:
                values[i, j] = float(match["F1"].iloc[0])
    image = ax_heat.imshow(values, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
    for i in range(len(heat_horizons)):
        for j in range(len(heat_rates)):
            ink = style.ink_on(image.cmap(image.norm(values[i, j])))
            ax_heat.text(
                j, i, f"{values[i, j]:.2f}", ha="center", va="center", fontsize=8, color=ink
            )
    ax_heat.set_xticks(range(len(heat_rates)))
    ax_heat.set_xticklabels([f"1:{rate}" for rate in heat_rates])
    ax_heat.set_yticks(range(len(heat_horizons)))
    ax_heat.set_yticklabels([horizon_label(horizon) for horizon in heat_horizons])
    ax_heat.set_xlabel("sampling rate")
    ax_heat.set_ylabel("test horizon")
    ax_heat.grid(False)
    style.panel_label(ax_heat, "c", "RF window F1, T = 10 min")
    fig.colorbar(image, ax=ax_heat, label="window macro-F1", fraction=0.08, pad=0.03)

    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(time_rows, columns=["rate", "horizon", "sprt_mean_time_min"]).to_csv(
        out_dir / f"{name}_sprt_times.csv", index=False
    )
    style.save(fig, name, out_dir)
    return sources


# --------------------------------------------------------------------------- #
# Fig S1 - systematic vs Bernoulli sampling (F3); skipped until the file exists.
# --------------------------------------------------------------------------- #
def figS1_bernoulli(root: Path, out_dir: Path) -> list[str]:
    """RF T=10 window F1 and coverage by rate, systematic vs Bernoulli (two panels)."""
    path = root / "bernoulli_summary.csv"
    if not path.is_file():
        print(f"skip figS1_bernoulli: {path} is missing (written later)")
        return []
    sources: list[str] = [str(path)]
    frame = pd.read_csv(path)
    rates = _ordered(
        [
            int(row.split("/")[2])
            for row in frame["key"]
            if row.startswith("window/random_forest/") and row.endswith("/window_macro_f1_mean")
        ],
        RATE_ORDER,
    )

    def cell(rate: int, metric: str) -> pd.Series:
        """The summary row for one RF T=10 metric at a rate."""
        return frame[frame["key"] == f"window/random_forest/{rate}/10/{metric}"].iloc[0]

    fig, (ax_f1, ax_cov) = plt.subplots(2, 1, figsize=(style.FULL, 4.0), sharex=True)
    xs = np.arange(len(rates))
    for arm, label in (("systematic", "systematic"), ("bernoulli", "Bernoulli")):
        arm_style = _ARM_A if arm == "systematic" else _ARM_B
        for ax, metric in ((ax_f1, "window_macro_f1_mean"), (ax_cov, "coverage")):
            ax.plot(
                xs,
                [float(cell(rate, metric)[arm]) for rate in rates],
                color=arm_style["color"],
                marker=arm_style["marker"],
                linestyle=arm_style["linestyle"],
                label=label,
            )
    for ax in (ax_f1, ax_cov):
        ax.set_xticks(xs)
        ax.set_xticklabels([f"1:{rate}" for rate in rates])
        ax.set_ylim(0.0, 1.0)
    ax_f1.set_ylabel("window macro-F1")
    ax_cov.set_ylabel("coverage")
    ax_cov.set_xlabel("sampling rate")
    style.panel_label(ax_f1, "a")
    style.panel_label(ax_cov, "b")
    ax_f1.legend(loc="lower left")
    style.save(fig, "figS1_bernoulli", out_dir)
    return sources


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
FIGURES: dict[str, Callable[[Path, Path], list[str]]] = {
    "fig1_f1_coverage_vs_T": fig1_f1_coverage_vs_T,
    "fig2_decomposition": fig2_decomposition,
    "fig3_train_rate": fig3_train_rate,
    "fig5_sprt_vs_time": fig5_sprt_vs_time,
    "fig6_long_horizon": fig6_long_horizon,
    "figS1_bernoulli": figS1_bernoulli,
}


def main() -> int:
    """CLI entry point: build every selected figure and write sources.json."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/paper_figures.yaml", help="Figure config")
    parser.add_argument("--results-root", default=None, help="Results root (default: config)")
    parser.add_argument("--out-dir", default=None, help="Output directory (default: config)")
    parser.add_argument(
        "--only", default=None, help="Build only figures whose name starts with this"
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    root = Path(args.results_root or cfg["results_root"])
    out_dir = Path(args.out_dir or cfg["out_dir"])

    if args.only and not any(name.startswith(args.only) for name in FIGURES):
        parser.error(f"--only {args.only!r} matches no figure ({', '.join(FIGURES)})")

    sources: dict[str, list[str]] = {}
    for name, function in FIGURES.items():
        if args.only and not name.startswith(args.only):
            continue
        read = function(root, out_dir)
        sources[name] = read
        print(f"Wrote {name} ({len(read)} source CSV)")

    out_dir.mkdir(parents=True, exist_ok=True)
    sources_path = out_dir / "sources.json"
    sources_path.write_text(json.dumps(sources, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {sources_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
