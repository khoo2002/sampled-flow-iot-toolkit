"""Write the window-evaluation summary CSV, figure and markdown report."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# Fixed column order for results/window_summary.csv.
SUMMARY_COLUMNS = [
    "model",
    "rate",
    "bin_minutes",
    "aggregate",
    "use_src_port",
    "drop_device_to_device",
    "timeout_mode",
    "window_rule",
    "window_macro_f1_mean",
    "window_macro_f1_std",
    "covered_macro_f1_mean",
    "covered_macro_f1_std",
    "coverage",
    "flow_macro_f1_mean",
    "flow_macro_f1_std",
    "n_universe",
    "n_covered",
    "n_extra",
    "n_seeds",
    "train_rate",
]

_MODEL_LABELS = {"random_forest": "random forest", "lightgbm": "LightGBM"}
_MODEL_COLORS = {"random_forest": "tab:blue", "lightgbm": "tab:orange"}


def _fmt(value: float, digits: int = 4) -> str:
    """Format a float to a fixed number of decimals."""
    return f"{value:.{digits}f}"


def _fmt_pm(mean: float, std: float, digits: int = 4) -> str:
    """Format ``mean ± std``."""
    return f"{_fmt(mean, digits)} ± {_fmt(std, digits)}"


def _label(model: str) -> str:
    """Return a human-readable model name."""
    return _MODEL_LABELS.get(model, model)


def write_summary_csv(summary_rows: list[dict[str, Any]], path: str | Path) -> None:
    """Write the window summary CSV with the fixed column order."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary_rows, columns=SUMMARY_COLUMNS).to_csv(path, index=False)


def write_window_figure(summary_rows: list[dict[str, Any]], path: str | Path) -> None:
    """Plot window macro-F1 and coverage against rate, one panel per bin length.

    Solid lines are window macro-F1 (missed = wrong), dashed lines are the
    covered-only macro-F1, and the grey dotted line is coverage on a twin
    y-axis scaled to 0..1.
    """
    frame = pd.DataFrame(summary_rows)
    if frame.empty:
        raise ValueError("cannot draw figure from an empty summary")

    bins = sorted(int(value) for value in frame["bin_minutes"].unique())
    rates = sorted(int(value) for value in frame["rate"].unique())
    models = [str(value) for value in dict.fromkeys(frame["model"])]

    fig, axes = plt.subplots(1, len(bins), figsize=(5.0 * len(bins), 4.0), squeeze=False)
    for ax, bin_minutes in zip(axes[0], bins, strict=True):
        subset = frame[frame["bin_minutes"] == bin_minutes]
        for model in models:
            rows = subset[subset["model"] == model].set_index("rate")
            color = _MODEL_COLORS.get(model)
            means = [_cell(rows, rate, "window_macro_f1_mean") for rate in rates]
            stds = [_cell(rows, rate, "window_macro_f1_std") for rate in rates]
            covered = [_cell(rows, rate, "covered_macro_f1_mean") for rate in rates]
            ax.errorbar(
                rates,
                means,
                yerr=stds,
                color=color,
                linestyle="-",
                marker="o",
                capsize=3,
                label=f"{_label(model)} window",
            )
            ax.plot(
                rates,
                covered,
                color=color,
                linestyle="--",
                marker="s",
                markersize=4,
                label=f"{_label(model)} covered-only",
            )

        ax.set_xscale("log")
        ax.set_xticks(rates)
        ax.set_xticklabels([f"1:{rate}" for rate in rates])
        ax.set_xlabel("Sampling rate")
        ax.set_ylabel("Window macro-F1")
        ax.set_title(f"{bin_minutes}-minute windows")
        ax.set_ylim(-0.02, 1.02)

        # Coverage does not depend on the model, so one series is enough.
        cov_rows = subset[subset["model"] == models[0]].set_index("rate")
        coverage = [_cell(cov_rows, rate, "coverage") for rate in rates]
        ax2 = ax.twinx()
        ax2.plot(rates, coverage, color="grey", linestyle=":", marker="x", label="coverage")
        ax2.set_ylim(0.0, 1.0)
        ax2.set_ylabel("Coverage", color="grey")
        ax2.tick_params(axis="y", colors="grey")

        handles, labels = ax.get_legend_handles_labels()
        handles2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(handles + handles2, labels + labels2, fontsize=7, loc="lower left")

    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _cell(rows: pd.DataFrame, rate: int, column: str) -> float:
    """Return one summary cell by rate, or NaN when the rate is missing."""
    if rate not in rows.index:
        return float("nan")
    return float(rows.loc[rate, column])


def _find(
    summary_rows: list[dict[str, Any]],
    model: str,
    rate: int,
    bin_minutes: int,
) -> dict[str, Any] | None:
    """Return the summary row for ``(model, rate, bin_minutes)``, if present."""
    for row in summary_rows:
        if (
            row["model"] == model
            and int(row["rate"]) == rate
            and int(row["bin_minutes"]) == bin_minutes
        ):
            return row
    return None


def _round1_flow_f1(baseline_summary_path: str | Path) -> dict[tuple[str, int], float]:
    """Read the Round 1 chronological flow-level macro-F1 by ``(model, rate)``."""
    path = Path(baseline_summary_path)
    if not path.exists():
        return {}
    frame = pd.read_csv(path)
    frame = frame[frame["split_type"] == "chronological"]
    return {
        (str(row["model"]), int(row["rate"])): float(row["macro_f1_mean"])
        for _, row in frame.iterrows()
    }


def write_window_markdown(
    summary_rows: list[dict[str, Any]],
    metrics: dict[str, Any],
    baseline_summary_path: str | Path,
    path: str | Path,
) -> None:
    """Write the human-readable window report."""
    rates = [int(rate) for rate in metrics["rates"]]
    default_bin = int(metrics["default_bin_minutes"])
    other_bins = sorted({int(row["bin_minutes"]) for row in summary_rows} - {default_bin})
    max_rate = max(rates)
    aggregate = str(metrics["aggregate"])
    window_rule = str(metrics.get("config", {}).get("window_rule", "start"))

    lines = [
        "# Window report (Task F)",
        "",
        "## Method",
        "",
        "- **Window rule.** A flow is mapped to a window with "
        f"`{window_rule}`: `start` uses the flow-start bin (Round 2), `export` "
        "uses the bin the flow record is exported in (end plus the idle timeout "
        "when the flow expired by idle, else just the end), and `span` uses every "
        "bin from start to end. `export` is the Round 3 main rule: it is what a "
        "collector sees.",
        "- **Universe.** The reference universe is built once from the 1:1 flows of "
        "the chronological test split (after the session-boundary drop): every "
        "`(device, bin)` pair that holds a 1:1 flow under the same window rule, "
        "restricted to the label set. The same universe is scored at "
        "every sampling rate, so rates are compared on the same windows.",
        "- **Missed = wrong.** A universe window with no predicted flow is labelled "
        "`none` and counts as a miss for its device; `none` only lowers recall and "
        "never adds a class. Predicted windows that are not in the universe "
        "(a sampled flow can start in a bin with no 1:1 flow start) are dropped and "
        "counted as `n_extra`.",
        "- **Aggregation.** Flow-level probabilities are turned into one label per "
        f"window with `{aggregate}` (mean probability, or a flow vote with "
        "probability tie-break). Flow-level macro-F1 is kept for continuity with "
        "Round 1.",
        f"- `src_port` in the features: **{metrics['use_src_port']}**; "
        f"device-to-device flows dropped: **{metrics['drop_device_to_device']}**; "
        f"flow timeouts: **{metrics.get('config', {}).get('timeout_mode', 'fixed')}** "
        "(scaled multiplies the idle/active timeout by the sampling rate, capped, "
        "so the flows at every rate come from `flows_scaled`).",
        "",
        f"## Main table ({default_bin}-minute windows)",
        "",
        "| rate | model | window macro-F1 | covered-only macro-F1 | coverage | flow macro-F1 |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for row in _rows_for_bin(summary_rows, default_bin):
        lines.append(
            f"| 1:{int(row['rate'])} | {_label(row['model'])} | "
            f"{_fmt_pm(row['window_macro_f1_mean'], row['window_macro_f1_std'])} | "
            f"{_fmt_pm(row['covered_macro_f1_mean'], row['covered_macro_f1_std'])} | "
            f"{_fmt(row['coverage'])} | "
            f"{_fmt_pm(row['flow_macro_f1_mean'], row['flow_macro_f1_std'])} |"
        )

    lines += [
        "",
        "## Comparison with Round 1 (chronological, flow level)",
        "",
        f"Window macro-F1 at {default_bin} min next to the Round 1 flow-level macro-F1 "
        f"(read from `results/baseline_summary.csv`), and the window drop from 1:1.",
        "",
        "| rate | model | window macro-F1 | Round 1 flow macro-F1 | window F1 − window F1(1:1) |",
        "|---:|---|---:|---:|---:|",
    ]
    round1 = _round1_flow_f1(baseline_summary_path)
    for row in _rows_for_bin(summary_rows, default_bin):
        model = str(row["model"])
        rate = int(row["rate"])
        base = _find(summary_rows, model, min(rates), default_bin)
        drop = (
            float(row["window_macro_f1_mean"]) - float(base["window_macro_f1_mean"])
            if base is not None
            else float("nan")
        )
        r1 = round1.get((model, rate))
        lines.append(
            f"| 1:{rate} | {_label(model)} | {_fmt(row['window_macro_f1_mean'])} | "
            f"{'—' if r1 is None else _fmt(r1)} | {_fmt(drop)} |"
        )

    lines += [
        "",
        "## Other window lengths",
        "",
        "| rate | model | bin (min) | window macro-F1 | coverage |",
        "|---:|---|---:|---:|---:|",
    ]
    for bin_minutes in other_bins:
        for row in _rows_for_bin(summary_rows, bin_minutes):
            lines.append(
                f"| 1:{int(row['rate'])} | {_label(row['model'])} | {bin_minutes} | "
                f"{_fmt_pm(row['window_macro_f1_mean'], row['window_macro_f1_std'])} | "
                f"{_fmt(row['coverage'])} |"
            )

    lines += [
        "",
        f"## Per-device coverage at 1:{max_rate} ({default_bin}-minute windows)",
        "",
    ]
    lines += _per_device_table(metrics, max_rate, default_bin)

    lines += [
        "",
        "## Caveats",
        "",
        "- A 1-minute window usually holds a single flow at 1:1 and often none under "
        "sampling, so the 1-minute numbers mostly reflect whether the one flow "
        "survived.",
        "- Predicted windows outside the 1:1 universe are dropped and only counted "
        "(`n_extra`); they do not enter the F1.",
        "- The label set is the Task D label set (chosen from the training days at the "
        "reference rate); devices absent from the test days cannot be evaluated.",
        "- Coverage does not depend on the model or seed, so it is reported once per (rate, bin).",
    ]

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(str(line) for line in lines) + "\n", encoding="utf-8")


def _rows_for_bin(summary_rows: list[dict[str, Any]], bin_minutes: int) -> list[dict[str, Any]]:
    """Return summary rows for one bin length, sorted by rate then model."""
    rows = [row for row in summary_rows if int(row["bin_minutes"]) == bin_minutes]
    return sorted(rows, key=lambda row: (int(row["rate"]), str(row["model"])))


def _per_device_table(
    metrics: dict[str, Any],
    rate: int,
    bin_minutes: int,
) -> list[str]:
    """Markdown rows for per-device coverage, taken from the first model/seed."""
    models = [str(model) for model in metrics["models"]]
    entry = metrics["per_rate"][str(rate)][models[0]]["windows"][str(bin_minutes)][0]
    coverage = entry["per_device_coverage"]
    lines = ["| device | coverage |", "|---|---:|"]
    for device in sorted(coverage):
        lines.append(f"| {device} | {_fmt(float(coverage[device]))} |")
    return lines
