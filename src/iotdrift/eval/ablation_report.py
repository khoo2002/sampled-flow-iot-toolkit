"""Plan the Task H ablation runs and write the ablation report.

The runner (``scripts/run_ablations.py``) uses the pure helpers here to build
the ``run_windows.py`` argument list for each setting and to decide which
settings still need running.  It then reads the per-setting summary CSVs and
uses this module to write the delta tables and the figure.  Everything here is
deterministic and side-effect free except the two ``write_*`` functions.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from iotdrift.config import PROJECT_ROOT
from iotdrift.eval.long_horizon_report import RANDOM_HORIZON, horizon_label

# The three metrics shown, in report order: (column, human title).
ABLATION_METRICS = [
    ("window_macro_f1_mean", "Window macro-F1 (missed = wrong)"),
    ("coverage", "Coverage"),
    ("flow_macro_f1_mean", "Flow-level macro-F1"),
]

# One colour and marker per setting, in plot order.
_SETTING_STYLES = [
    ("tab:blue", "o"),
    ("tab:orange", "s"),
    ("tab:green", "^"),
    ("tab:red", "D"),
    ("tab:purple", "v"),
]

# Readable y-axis labels for the metric columns the callers pass in; anything
# not listed here falls back to the raw column name in ``metric_label``.
_METRIC_LABELS = {
    "window_macro_f1_mean": "Window macro-F1 (missed = wrong)",
    "covered_macro_f1_mean": "Covered-window macro-F1",
    "coverage_mean": "Coverage",
    "coverage": "Coverage",
    "flow_macro_f1_mean": "Flow-level macro-F1",
}


def metric_label(metric: str) -> str:
    """Return a readable y-axis label for a metric column, or the raw name."""
    return _METRIC_LABELS.get(metric, metric)


def command_for(
    flags: dict[str, Any],
    base_config: str | Path,
    tag: str | None,
    python: str | None = None,
) -> list[str]:
    """Build the ``run_windows.py`` argument list for one ablation setting.

    ``flags`` holds ``use_src_port``, ``timeout_mode`` and
    ``drop_device_to_device``; ``tag`` is the output tag (``None`` for the main
    setting).  Pure function: it only returns the list, it never runs anything.
    """
    script = PROJECT_ROOT / "scripts" / "run_windows.py"
    command = [python or sys.executable, str(script), "--config", str(base_config)]
    if not bool(flags.get("use_src_port", True)):
        command.append("--no-src-port")
    command += ["--timeout-mode", str(flags.get("timeout_mode", "fixed"))]
    if bool(flags.get("drop_device_to_device", False)):
        command.append("--drop-device-to-device")
    # A setting may override the config window rule; otherwise the config default
    # (export) applies.
    if flags.get("window_rule"):
        command += ["--window-rule", str(flags["window_rule"])]
    if tag:
        command += ["--tag", tag]
    return command


def long_command_for(
    flags: dict[str, Any],
    base_config: str | Path,
    tag: str | None,
    python: str | None = None,
) -> list[str]:
    """Build the ``run_long_horizon.py`` argument list for one long ablation.

    Same flags as :func:`command_for` but the long-horizon script, so the Task I
    ablations reuse the Task H variant definitions without a code fork.
    """
    script = PROJECT_ROOT / "scripts" / "run_long_horizon.py"
    command = [python or sys.executable, str(script), "--config", str(base_config)]
    if not bool(flags.get("use_src_port", True)):
        command.append("--no-src-port")
    command += ["--timeout-mode", str(flags.get("timeout_mode", "fixed"))]
    if bool(flags.get("drop_device_to_device", False)):
        command.append("--drop-device-to-device")
    if flags.get("window_rule"):
        command += ["--window-rule", str(flags["window_rule"])]
    if tag:
        command += ["--tag", tag]
    return command


def runs_needed(
    names: list[str],
    summary_paths: dict[str, Path],
    force: bool = False,
) -> list[str]:
    """Return the setting names whose tagged summary CSV does not exist yet.

    With ``force`` every name is returned, so the caller re-runs everything.
    """
    if force:
        return list(names)
    return [name for name in names if not Path(summary_paths[name]).exists()]


def _bin_rows(frame: pd.DataFrame, bin_minutes: int) -> pd.DataFrame:
    """Return one summary's rows for a bin length, with int rate and model."""
    rows = frame[frame["bin_minutes"].astype(int) == int(bin_minutes)].copy()
    rows["rate"] = rows["rate"].astype(int)
    rows["model"] = rows["model"].astype(str)
    return rows.sort_values(["rate", "model"]).reset_index(drop=True)


def delta_table(
    summaries: dict[str, pd.DataFrame],
    metric: str,
    bin_minutes: int,
) -> pd.DataFrame:
    """Build a rate x model table of ``metric`` for main and each variant.

    ``summaries`` maps a setting name to its window summary DataFrame; the
    ``"main"`` key is required and every other key becomes a variant.  Returns a
    DataFrame with ``rate`` and ``model`` first, then a column per setting and a
    ``delta_<variant>`` column holding variant minus main.
    """
    main = _bin_rows(summaries["main"], bin_minutes).set_index(["rate", "model"])
    table = main[[metric]].rename(columns={metric: "main"})
    for name, frame in summaries.items():
        if name == "main":
            continue
        variant = _bin_rows(frame, bin_minutes).set_index(["rate", "model"])[metric]
        table[name] = variant.reindex(table.index)
        table[f"delta_{name}"] = table[name] - table["main"]
    return table.reset_index()


def write_combined_summary(summaries: dict[str, pd.DataFrame], path: str | Path) -> None:
    """Write one CSV with every setting's summary rows and a ``setting`` column."""
    frames = []
    for name, frame in summaries.items():
        tagged = frame.copy()
        tagged.insert(0, "setting", name)
        frames.append(tagged)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(path, index=False)


def _fmt(value: Any) -> str:
    """Format one table cell: rates as 1:N, strings as is, floats to 4 decimals."""
    if isinstance(value, str):
        return value
    if pd.isna(value):
        return "—"
    number = float(value)
    if number.is_integer() and abs(number) < 1_000_000:
        return str(int(number))
    return f"{number:.4f}"


def _markdown_table(table: pd.DataFrame) -> str:
    """Render a DataFrame as a Markdown table (rate shown as 1:N)."""
    columns = list(table.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "|" + "|".join("---" if column in ("model",) else "---:" for column in columns) + "|",
    ]
    for _, row in table.iterrows():
        cells = [
            f"1:{int(row['rate'])}" if column == "rate" else _fmt(row[column]) for column in columns
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_ablation_figure(
    summaries: dict[str, pd.DataFrame],
    metric: str,
    bin_minutes: int,
    path: str | Path,
) -> None:
    """Plot ``metric`` against sampling rate, one subplot per model.

    The x-axis is the sampling rate on a log scale (1:1 .. the largest rate) and
    each setting is one line, so a variant that changes the metric is visible
    against the main line within the same model.
    """
    settings = list(summaries)
    models = sorted({model for frame in summaries.values() for model in frame["model"].astype(str)})
    rates = sorted({int(rate) for frame in summaries.values() for rate in frame["rate"]})

    fig, axes = plt.subplots(1, len(models), figsize=(5.0 * len(models), 4.0), squeeze=False)
    for ax, model in zip(axes[0], models, strict=True):
        for index, setting in enumerate(settings):
            rows = _bin_rows(summaries[setting], bin_minutes)
            rows = rows[rows["model"] == model].set_index("rate")
            values = [
                float(rows.loc[rate, metric]) if rate in rows.index else float("nan")
                for rate in rates
            ]
            color, marker = _SETTING_STYLES[index % len(_SETTING_STYLES)]
            ax.plot(rates, values, color=color, marker=marker, label=setting)
        ax.set_xscale("log")
        ax.set_xticks(rates)
        ax.set_xticklabels([f"1:{rate}" for rate in rates])
        ax.set_xlabel("Sampling rate")
        ax.set_ylabel(metric_label(metric))
        ax.set_title(model)
        ax.set_ylim(-0.02, 1.02)
        ax.legend(fontsize=7)

    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_ablation_markdown(
    summaries: dict[str, pd.DataFrame],
    path: str | Path,
    bin_minutes: int,
    figure_rel: str,
) -> None:
    """Write ``results/ablation_report.md`` from the per-setting summaries.

    For the default bin length it prints one table per metric (main vs each
    variant, plus the variant-minus-main delta) and embeds the figure.
    """
    variants = [name for name in summaries if name != "main"]
    lines = [
        "# Ablation report (Task H)",
        "",
        "## Method",
        "",
        "- Each setting runs the Task F window evaluation (`scripts/run_windows.py`) "
        "with one config flag flipped; the code path is identical.",
        "- The main setting is `use_src_port=true`, `timeout_mode=fixed`, "
        "`drop_device_to_device=false`. The variants are "
        + ", ".join(f"`{name}`" for name in variants)
        + ".",
        f"- Tables use the default bin length ({bin_minutes} minutes). Delta is "
        "variant minus main, so a positive delta means the ablation helped.",
        f"![Window macro-F1 by setting]({figure_rel})",
        "",
        "## Delta tables",
    ]
    for metric, title in ABLATION_METRICS:
        table = delta_table(summaries, metric, bin_minutes)
        lines += ["", f"### {title}", "", _markdown_table(table), ""]
    lines += [
        "## Caveats",
        "",
        "- `scaled_timeouts` re-exports the flows with rate-scaled NFStream "
        "timeouts, so every rate's flows (and coverage) change together.",
        "- `no_src_port` and `d2d_dropped` reuse the same flow parquet files; only "
        "the feature matrix or the training rows change.",
        "- A delta near zero on a single 7-day window is not evidence of no effect; "
        "seed spread is not shown in the delta tables.",
    ]

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


# --- Task I: the same ablations on the long-horizon runner ------------------

LONG_DEVICE_SET = "per_horizon"


def _labelled_rows(frame: pd.DataFrame, device_set: str) -> pd.DataFrame:
    """Return one summary's rows for a device set, with int rate and str model."""
    rows = frame[frame["device_set"] == device_set].copy()
    rows["rate"] = rows["rate"].astype(int)
    rows["model"] = rows["model"].astype(str)
    return rows


def long_horizons(frame: pd.DataFrame) -> list[str]:
    """Return the horizon names ordered by ``horizon_days`` (random excluded)."""
    positions = {
        str(horizon): float(days)
        for horizon, days in zip(frame["horizon"], frame["horizon_days"], strict=True)
        if str(horizon) != RANDOM_HORIZON
    }
    return sorted(positions, key=lambda name: (positions[name], name))


def long_delta_table(
    summaries: dict[str, pd.DataFrame],
    metric: str,
    horizon: str,
    device_set: str = LONG_DEVICE_SET,
) -> pd.DataFrame:
    """Build a rate x model delta table for one horizon and device set.

    ``summaries`` maps a setting name to its long-horizon summary DataFrame; the
    ``"main"`` key is required and every other key becomes a variant.  The last
    column per variant is variant minus main.
    """
    main = _labelled_rows(summaries["main"], device_set)
    main = main[main["horizon"] == horizon].set_index(["rate", "model"])
    table = main[[metric]].rename(columns={metric: "main"})
    for name, frame in summaries.items():
        if name == "main":
            continue
        variant = _labelled_rows(frame, device_set)
        variant = variant[variant["horizon"] == horizon].set_index(["rate", "model"])[metric]
        table[name] = variant.reindex(table.index)
        table[f"delta_{name}"] = table[name] - table["main"]
    return table.reset_index()


def long_aut_delta_table(
    aut_summaries: dict[str, pd.DataFrame],
    metric: str = "aut_equal",
    device_set: str = LONG_DEVICE_SET,
) -> pd.DataFrame:
    """Build a rate x model delta table of one AUT metric for a device set."""

    def labelled(frame: pd.DataFrame) -> pd.DataFrame:
        """Filter a AUT frame to one device set and normalise rate/model types."""
        rows = frame[frame["device_set"] == device_set].copy()
        rows["rate"] = rows["rate"].astype(int)
        rows["model"] = rows["model"].astype(str)
        return rows

    main = labelled(aut_summaries["main"]).set_index(["rate", "model"])
    table = main[[metric]].rename(columns={metric: "main"})
    for name, frame in aut_summaries.items():
        if name == "main":
            continue
        variant = labelled(frame).set_index(["rate", "model"])[metric]
        table[name] = variant.reindex(table.index)
        table[f"delta_{name}"] = table[name] - table["main"]
    return table.reset_index()


def write_long_ablation_figure(
    summaries: dict[str, pd.DataFrame],
    metric: str,
    path: str | Path,
    device_set: str = LONG_DEVICE_SET,
) -> None:
    """Plot one long-horizon metric against rate, one subplot per horizon."""
    horizons = long_horizons(summaries["main"])
    settings = list(summaries)
    rates = sorted({int(rate) for frame in summaries.values() for rate in frame["rate"]})

    fig, axes = plt.subplots(1, len(horizons), figsize=(4.4 * len(horizons), 4.0), squeeze=False)
    for ax, horizon in zip(axes[0], horizons, strict=True):
        for index, setting in enumerate(settings):
            rows = _labelled_rows(summaries[setting], device_set)
            rows = rows[rows["horizon"] == horizon]
            means = rows.groupby("rate")[metric].mean()
            values = [float(means[rate]) if rate in means.index else float("nan") for rate in rates]
            color, marker = _SETTING_STYLES[index % len(_SETTING_STYLES)]
            ax.plot(rates, values, color=color, marker=marker, label=setting)
        ax.set_xscale("log")
        ax.set_xticks(rates)
        ax.set_xticklabels([f"1:{rate}" for rate in rates])
        ax.set_xlabel("Sampling rate")
        ax.set_ylabel(metric_label(metric))
        ax.set_title(horizon_label(horizon))
        ax.set_ylim(-0.02, 1.02)
        ax.legend(fontsize=7)

    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_long_ablation_markdown(
    summaries: dict[str, pd.DataFrame],
    aut_summaries: dict[str, pd.DataFrame],
    path: str | Path,
    figure_rel: str,
    device_set: str = LONG_DEVICE_SET,
) -> None:
    """Write ``results/ablation_report_long.md`` from the per-setting summaries."""
    horizons = long_horizons(summaries["main"])
    variants = [name for name in summaries if name != "main"]
    lines = [
        "# Ablation report (Task I, long horizon)",
        "",
        "## Method",
        "",
        "- Each setting runs `scripts/run_long_horizon.py` with one config flag "
        "flipped; the code path is identical.",
        "- The main setting is `use_src_port=true`, `timeout_mode=fixed`, "
        "`drop_device_to_device=false`. The variants are "
        + ", ".join(f"`{name}`" for name in variants)
        + ".",
        f"- Tables use the `{device_set}` device set. Delta is variant minus main, "
        "so a positive delta means the ablation helped.",
        "- The figure averages the window macro-F1 over models; the tables keep models separate.",
        f"![Window macro-F1 by setting]({figure_rel})",
        "",
        "## Window macro-F1 (missed = wrong) by horizon",
    ]
    for horizon in horizons:
        table = long_delta_table(summaries, "window_macro_f1_mean", horizon, device_set)
        lines += ["", f"### {horizon_label(horizon)}", "", _markdown_table(table), ""]
    lines += [
        "## AUT (aut_equal, per_horizon)",
        "",
        _markdown_table(long_aut_delta_table(aut_summaries, "aut_equal", device_set)),
        "",
        "## Caveats",
        "",
        "- `scaled_timeouts` re-exports the flows with rate-scaled NFStream "
        "timeouts, so every rate's flows (and coverage) change together.",
        "- `no_src_port` and `d2d_dropped` reuse the same flow parquet files; only "
        "the feature matrix or the training rows change.",
        "- AUT is computed on the four test horizons only; the +0 week is excluded.",
        "- Seed spread is not shown in the delta tables.",
    ]

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
