"""Write the long-horizon summary CSV, AUT CSV, figures and markdown report.

The runner (``scripts/run_long_horizon.py``) collects one score record per
(rate, model, seed, horizon, device set) and calls the pure helpers here to turn
them into the summary rows, the AUT table, the two figures and the markdown
report.  Every ``write_*`` function creates the parent directory of its output.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from iotdrift.eval.aut import aut

NAN = float("nan")
# The random-split comparison reuses the ``horizon`` column with this name.
RANDOM_HORIZON = "plus0_random"

# Fixed column order for results/long_horizon_summary.csv.
SUMMARY_COLUMNS = [
    "model",
    "rate",
    "horizon",
    "horizon_days",
    "device_set",
    "n_devices",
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
    "use_src_port",
    "timeout_mode",
    "window_rule",
    "drop_device_to_device",
    "train_rate",
]

# Fixed column order for results/long_horizon_aut.csv.
AUT_COLUMNS = [
    "model",
    "rate",
    "device_set",
    "n_horizons",
    "aut_equal",
    "aut_time",
    "aut_equal_covered",
]

_MODEL_LABELS = {
    "random_forest": "random forest",
    "lightgbm": "LightGBM",
    "dns_tfidf": "DNS TF-IDF",
}
_MODEL_COLORS = {"random_forest": "tab:blue", "lightgbm": "tab:orange", "dns_tfidf": "tab:green"}
_SET_STYLES = {"per_horizon": "-", "core": "--"}


def horizon_days(train_end: dt.date, period_days: Sequence[dt.date]) -> float:
    """Return days from the end of training to the middle of a horizon's days.

    The middle is ``first_day + (n - 1) / 2`` days, so the 7-day +0 week
    (2016-11-24..30) sits 4 days after training ends on 2016-11-23 and the
    +1 week (2016-12-24..30) sits 34 days after.
    """
    days = sorted(period_days)
    if not days:
        raise ValueError("a horizon must have at least one day")
    middle = days[0] + dt.timedelta(days=(len(days) - 1) / 2.0)
    return (middle - train_end).total_seconds() / 86_400.0


def summary_row(
    model: str,
    rate: int,
    horizon: str,
    days_after_train: float,
    device_set: str,
    n_devices: int,
    n_seeds: int,
    window_macro_f1: tuple[float, float] = (NAN, NAN),
    covered_macro_f1: tuple[float, float] = (NAN, NAN),
    coverage: float = NAN,
    flow_macro_f1: tuple[float, float] = (NAN, NAN),
    n_universe: float = NAN,
    n_covered: float = NAN,
    n_extra: float = NAN,
    use_src_port: bool = True,
    timeout_mode: str = "fixed",
    window_rule: str = "start",
    drop_device_to_device: bool = False,
    train_rate: str = "same",
) -> dict[str, Any]:
    """Build one long-horizon summary row (a pure function).

    A random-split row fills only the flow metrics; the window metrics are left
    NaN because its test windows are fragments of arbitrary periods.
    """
    return {
        "model": model,
        "rate": int(rate),
        "horizon": horizon,
        "horizon_days": float(days_after_train),
        "device_set": device_set,
        "n_devices": int(n_devices),
        "window_macro_f1_mean": float(window_macro_f1[0]),
        "window_macro_f1_std": float(window_macro_f1[1]),
        "covered_macro_f1_mean": float(covered_macro_f1[0]),
        "covered_macro_f1_std": float(covered_macro_f1[1]),
        "coverage": float(coverage),
        "flow_macro_f1_mean": float(flow_macro_f1[0]),
        "flow_macro_f1_std": float(flow_macro_f1[1]),
        "n_universe": n_universe,
        "n_covered": n_covered,
        "n_extra": n_extra,
        "n_seeds": int(n_seeds),
        "use_src_port": bool(use_src_port),
        "timeout_mode": str(timeout_mode),
        "window_rule": str(window_rule),
        "drop_device_to_device": bool(drop_device_to_device),
        "train_rate": str(train_rate),
    }


def write_summary_csv(summary_rows: list[dict[str, Any]], path: str | Path) -> None:
    """Write the long-horizon summary CSV with the fixed column order."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary_rows, columns=SUMMARY_COLUMNS).to_csv(path, index=False)


def write_aut_csv(aut_rows: list[dict[str, Any]], path: str | Path) -> None:
    """Write the AUT CSV with the fixed column order."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(aut_rows, columns=AUT_COLUMNS).to_csv(path, index=False)


def ordered_horizons(summary_rows: list[dict[str, Any]]) -> list[str]:
    """Return the horizon names ordered by days after training, random excluded."""
    positions = {
        str(row["horizon"]): float(row["horizon_days"])
        for row in summary_rows
        if row["horizon"] != RANDOM_HORIZON
    }
    return sorted(positions, key=lambda name: (positions[name], name))


def horizon_label(horizon: str) -> str:
    """Return a short tick/table label for a horizon name."""
    if horizon == "plus0":
        return "+0"
    if horizon == "test_latest":
        return "latest"
    if horizon.startswith("test_p"):
        return "+" + horizon[len("test_p") :]
    return horizon


def build_aut_rows(
    summary_rows: list[dict[str, Any]],
    test_horizons: list[str],
) -> list[dict[str, Any]]:
    """Build the per (model, rate, device set) AUT rows from the summary rows.

    The AUT is taken over the test horizons only in the order given (the +0 week
    is training-period performance and is excluded).  ``aut_equal`` treats the
    periods as equally spaced (TESSERACT); ``aut_time`` uses ``horizon_days``.
    ``aut_equal_covered`` repeats the equal-spacing AUT on the covered-only F1.
    """
    index = {
        (str(row["model"]), int(row["rate"]), str(row["device_set"]), str(row["horizon"])): row
        for row in summary_rows
    }
    keys = sorted(
        {
            (str(row["model"]), int(row["rate"]), str(row["device_set"]))
            for row in summary_rows
            if row["horizon"] in test_horizons
        }
    )

    rows: list[dict[str, Any]] = []
    for model, rate, device_set in keys:
        values: list[float] = []
        covered: list[float] = []
        positions: list[float] = []
        for horizon in test_horizons:
            row = index.get((model, rate, device_set, horizon))
            if row is None or pd.isna(row["window_macro_f1_mean"]):
                continue
            values.append(float(row["window_macro_f1_mean"]))
            positions.append(float(row["horizon_days"]))
            value = row["covered_macro_f1_mean"]
            covered.append(NAN if pd.isna(value) else float(value))
        if not values:
            continue
        covered_values = None if any(pd.isna(value) for value in covered) else covered
        rows.append(
            {
                "model": model,
                "rate": rate,
                "device_set": device_set,
                "n_horizons": len(values),
                "aut_equal": aut(values),
                "aut_time": aut(values, positions) if len(values) > 1 else float(values[0]),
                "aut_equal_covered": aut(covered_values) if covered_values else NAN,
            }
        )
    return rows


def _find(
    summary_rows: list[dict[str, Any]],
    model: str,
    rate: int,
    horizon: str,
    device_set: str,
) -> dict[str, Any] | None:
    """Return the summary row for one (model, rate, horizon, device set), if any."""
    for row in summary_rows:
        if (
            str(row["model"]) == model
            and int(row["rate"]) == int(rate)
            and str(row["horizon"]) == horizon
            and str(row["device_set"]) == device_set
        ):
            return row
    return None


def _models(summary_rows: list[dict[str, Any]]) -> list[str]:
    """Return the model names in first-seen order."""
    return list(dict.fromkeys(str(row["model"]) for row in summary_rows))


def _label(model: str) -> str:
    """Return a human-readable model name."""
    return _MODEL_LABELS.get(model, model)


def _fmt(value: Any, digits: int = 4) -> str:
    """Format one value to a fixed number of decimals, ``—`` when missing."""
    if value is None or pd.isna(value):
        return "—"
    return f"{float(value):.{digits}f}"


def _fmt_pm(mean: Any, std: Any, digits: int = 4) -> str:
    """Format ``mean ± std``, falling back to the mean when std is missing."""
    if mean is None or pd.isna(mean):
        return "—"
    if std is None or pd.isna(std):
        return _fmt(mean, digits)
    return f"{_fmt(mean, digits)} ± {_fmt(std, digits)}"


def _md_table(header: list[str], rows: list[list[str]]) -> str:
    """Render a list of string rows as a Markdown table."""
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def write_horizon_figure(
    summary_rows: list[dict[str, Any]],
    path: str | Path,
    preferred_rates: Sequence[int] = (1, 100),
) -> None:
    """Plot window macro-F1 against the test horizon for the given rates.

    One subplot per requested rate that is present (1:1 and 1:100 by default).
    The x-axis is categorical at the horizon positions (``horizon_days``); a
    solid line is the per-horizon device set and a dashed line the core set.
    """
    available = sorted({int(row["rate"]) for row in summary_rows})
    rates = [rate for rate in preferred_rates if rate in available] or available
    if not rates:
        raise ValueError("cannot draw the horizon figure from an empty summary")
    horizons = ordered_horizons(summary_rows)
    positions = {
        str(row["horizon"]): float(row["horizon_days"])
        for row in summary_rows
        if row["horizon"] != RANDOM_HORIZON
    }
    models = _models(summary_rows)

    fig, axes = plt.subplots(1, len(rates), figsize=(6.2 * len(rates), 4.6), squeeze=False)
    for ax, rate in zip(axes[0], rates, strict=True):
        for model in models:
            for device_set, style in _SET_STYLES.items():
                xs, ys = [], []
                for horizon in horizons:
                    row = _find(summary_rows, model, rate, horizon, device_set)
                    if row is None or pd.isna(row["window_macro_f1_mean"]):
                        continue
                    xs.append(positions[horizon])
                    ys.append(float(row["window_macro_f1_mean"]))
                if not xs:
                    continue
                ax.plot(
                    xs,
                    ys,
                    style,
                    color=_MODEL_COLORS.get(model),
                    marker="o",
                    markersize=4,
                    label=f"{_label(model)} ({device_set})",
                )
        ax.set_xticks([positions[horizon] for horizon in horizons])
        ax.set_xticklabels([horizon_label(horizon) for horizon in horizons])
        for horizon in horizons:
            row = _find(summary_rows, models[0], rate, horizon, "per_horizon")
            if row is None:
                continue
            ax.annotate(
                f"n={int(row['n_devices'])}",
                xy=(positions[horizon], -0.17),
                xycoords=("data", "axes fraction"),
                ha="center",
                fontsize=7,
                color="grey",
            )
        ax.set_xlabel("Test horizon (months after the training month)")
        ax.set_ylabel("Window macro-F1 (missed = wrong)")
        ax.set_title(f"F1 vs horizon at 1:{rate}")
        ax.set_ylim(-0.02, 1.02)
        ax.legend(fontsize=7)

    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_rate_figure(summary_rows: list[dict[str, Any]], path: str | Path) -> None:
    """Plot window macro-F1 against sampling rate, one subplot per horizon.

    Lines are models on the per-horizon device set.  Coverage is drawn on a twin
    axis: a grey dotted line is the (shared) RF/LightGBM coverage and a grey
    dash-dot line the DNS coverage.
    """
    horizons = ordered_horizons(summary_rows)
    if not horizons:
        raise ValueError("cannot draw the rate figure from an empty summary")
    rates = sorted({int(row["rate"]) for row in summary_rows})
    models = _models(summary_rows)

    fig, axes = plt.subplots(1, len(horizons), figsize=(4.4 * len(horizons), 4.2), squeeze=False)
    for ax, horizon in zip(axes[0], horizons, strict=True):
        for model in models:
            xs, ys = [], []
            for rate in rates:
                row = _find(summary_rows, model, rate, horizon, "per_horizon")
                if row is None or pd.isna(row["window_macro_f1_mean"]):
                    continue
                xs.append(rate)
                ys.append(float(row["window_macro_f1_mean"]))
            if xs:
                ax.plot(xs, ys, color=_MODEL_COLORS.get(model), marker="o", label=_label(model))
        ax.set_xscale("log")
        ax.set_xticks(rates)
        ax.set_xticklabels([f"1:{rate}" for rate in rates])
        ax.set_xlabel("Sampling rate")
        ax.set_ylabel("Window macro-F1 (missed = wrong)")
        ax.set_title(horizon_label(horizon))
        ax.set_ylim(-0.02, 1.02)

        ax2 = ax.twinx()
        shared_model = "random_forest" if "random_forest" in models else models[0]
        _plot_coverage(ax2, summary_rows, horizon, rates, shared_model, "RF/LGBM coverage", ":")
        if "dns_tfidf" in models:
            _plot_coverage(ax2, summary_rows, horizon, rates, "dns_tfidf", "DNS coverage", "-.")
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


def _plot_coverage(
    ax: Any,
    summary_rows: list[dict[str, Any]],
    horizon: str,
    rates: list[int],
    model: str,
    label: str,
    linestyle: str,
) -> None:
    """Plot one model's per-horizon coverage against rate on a twin axis."""
    xs, ys = [], []
    for rate in rates:
        row = _find(summary_rows, model, rate, horizon, "per_horizon")
        if row is None or pd.isna(row["coverage"]):
            continue
        xs.append(rate)
        ys.append(float(row["coverage"]))
    if xs:
        ax.plot(xs, ys, color="grey", linestyle=linestyle, marker="x", markersize=4, label=label)


def write_report(
    summary_rows: list[dict[str, Any]],
    aut_rows: list[dict[str, Any]],
    metrics: dict[str, Any],
    path: str | Path,
    figure_rel: dict[str, str],
) -> None:
    """Write the long-horizon markdown report from the summary and metrics."""
    config = metrics["config"]
    label_set = [str(device) for device in metrics["label_set"]]
    device_sets = metrics["device_sets"]
    horizons = [str(name) for name in config["horizons"]]
    all_horizons = ordered_horizons(summary_rows)
    rates = [int(rate) for rate in config["rates"]]
    models = [str(model) for model in config["models"]]

    lines = [
        "# Long-horizon report (Task I)",
        "",
        "## Design",
        "",
        f"- Training month: {config['train_days'][0]} .. {config['train_days'][-1]} "
        f"({len(config['train_days'])} days).",
        f"- +0 horizon: {config['plus0_days'][0]} .. {config['plus0_days'][-1]} "
        f"({len(config['plus0_days'])} day(s)), the last week of the training month; "
        "scored through the same chronological split as Round 2 (`boundary_policy=drop`, "
        "session gap 120 s).",
        "- Test horizons, days after the end of training:",
    ]
    for horizon in horizons:
        days = metrics["periods"][horizon]
        lines.append(
            f"  - {horizon_label(horizon)} (`{horizon}`): {days[0]} .. {days[-1]}, "
            f"{float(metrics['horizon_days'][horizon]):.0f} days after training."
        )
    lines += [
        "",
        f"- Label set ({len(label_set)} devices, trained on the training month only): "
        + ", ".join(label_set),
        "",
        "- Device sets scored at each horizon:",
    ]
    for horizon in all_horizons:
        devices = device_sets.get(horizon, [])
        lines.append(f"  - {horizon_label(horizon)}: {len(devices)} devices.")
    lines.append(
        f"  - core ({len(device_sets.get('core', []))} devices): "
        + ", ".join(device_sets.get("core", []))
    )

    lines += [
        "",
        "## Method",
        "",
        "- **Windows.** The reference universe of a horizon is built from that "
        f"horizon's 1:1 flows ({config['bin_minutes']}-minute bins) under the "
        f"`{config.get('window_rule', 'start')}` rule (`start` = flow-start bin, "
        "`export` = the bin the flow is exported in, `span` = every bin from "
        "start to end); for +0 it is the 1:1 chronological test split after the "
        "boundary drop, exactly like the Task F window evaluation.",
        "- **Missed = wrong.** A universe window with no prediction is labelled "
        "`none` and counts as a miss for its device; the window macro-F1 averages "
        "over the scored devices. Coverage and the covered-only macro-F1 (skip the "
        "missed windows) are reported next to it.",
        "- **Device-set restriction.** Each horizon is scored on two sets: "
        "`per_horizon` (the devices the design found in that week, intersected with "
        "the label set) and `core` (the devices present in every week). Predictions "
        "of any label-set class are allowed, so predicting an unscored device is a "
        "mistake, not a window that drops out.",
        "- **DNS TF-IDF.** The fifth model reads `requested_server_name` at window "
        "level only (a document per (device, bin) = its DNS lookups); the column "
        "stays blocked for RF/LightGBM. Windows without a DNS name have no "
        "prediction, so its coverage is the fraction of windows it could score and "
        "its covered-only F1 is the 'skip windows with no DNS' number.",
        "- **AUT.** `aut_equal` is the TESSERACT area for equally spaced test "
        "periods, `aut_time` divides the trapezoidal area by the span of "
        f"`horizon_days`; both are computed on the {len(horizons)} test horizons, "
        "never on +0 (training-period performance).",
        "- **Random split at +0.** For RF and LightGBM the train+plus0 flows are also "
        "split at random (23 of 30 days) to show the leakage gap at flow level; its "
        "test windows are fragments of arbitrary periods, so no window metrics are "
        "computed for it.",
        f"![Window F1 vs horizon]({figure_rel['horizon']})",
        "",
        f"![Window F1 vs rate]({figure_rel['rate']})",
        "",
        "## Window macro-F1 (per_horizon device set)",
        "",
    ]
    lines += _f1_tables(summary_rows, models, rates, all_horizons, "per_horizon")
    lines += ["## Window macro-F1 (core device set)", ""]
    lines += _f1_tables(summary_rows, models, rates, all_horizons, "core")

    lines += [
        "## AUT",
        "",
        "`aut_equal` and `aut_time` are on window macro-F1 (missed = wrong); "
        "`aut_equal_covered` repeats the equal-spacing AUT on covered-only F1.",
        "",
    ]
    aut_header = ["model", "rate", "device set", "n", "AUT (equal)", "AUT (time)", "AUT (covered)"]
    aut_table_rows = [
        [
            _label(str(row["model"])),
            f"1:{int(row['rate'])}",
            str(row["device_set"]),
            str(int(row["n_horizons"])),
            _fmt(row["aut_equal"]),
            _fmt(row["aut_time"]),
            _fmt(row["aut_equal_covered"]),
        ]
        for row in aut_rows
    ]
    lines += [_md_table(aut_header, aut_table_rows), ""]

    lines += [
        "## +0 leakage gap (flow level, RF/LightGBM)",
        "",
        "Random split over the same train+plus0 flows (23 of 30 days) against the "
        "chronological +0 flow-level macro-F1. A positive gap is the random split "
        "looking too good; window metrics are not computed for the random split.",
        "",
    ]
    gap_header = ["model", "rate", "chronological +0", "random +0", "gap"]
    gap_rows = []
    for model in models:
        if model == "dns_tfidf":
            continue
        for rate in rates:
            chrono = _find(summary_rows, model, rate, "plus0", "per_horizon")
            random_row = _find(summary_rows, model, rate, RANDOM_HORIZON, "per_horizon")
            chrono_f1 = NAN if chrono is None else chrono["flow_macro_f1_mean"]
            random_f1 = NAN if random_row is None else random_row["flow_macro_f1_mean"]
            gap = NAN if (pd.isna(chrono_f1) or pd.isna(random_f1)) else random_f1 - chrono_f1
            gap_rows.append(
                [
                    _label(model),
                    f"1:{rate}",
                    _fmt(chrono_f1),
                    _fmt(random_f1),
                    _fmt(gap),
                ]
            )
    lines += [_md_table(gap_header, gap_rows), ""]

    lines += _recall_section(metrics, all_horizons)
    lines += _dns_coverage_section(summary_rows, rates, all_horizons)

    horizon_device_counts = [
        int(row["n_devices"])
        for row in summary_rows
        if row["device_set"] == "per_horizon" and row["horizon"] in horizons
    ]
    max_horizon_devices = max(horizon_device_counts, default=0)
    core_devices = len(device_sets.get("core", []))
    lines += [
        "## Caveats",
        "",
        f"- Each horizon week has at most {max_horizon_devices} devices "
        f"({core_devices} in core), so every number carries that sample size; "
        "n_devices is printed under the figure ticks and in the JSON.",
        "- The per-horizon device sets differ between weeks, so the `per_horizon` curve "
        "mixes device drift with a change of scored devices. The `core` curve keeps the "
        f"same {core_devices} devices throughout and is the cleanest drift signal; the "
        f"label set ({len(label_set)} devices) is always the training set.",
        f"- Seeds: {len(config['seeds'])} for RF/LightGBM. LightGBM without bagging is "
        "deterministic, so its seed spread is 0; the DNS TF-IDF model is deterministic "
        "and is fitted once per rate (n_seeds=1).",
        "- Rates are not compared on the same flows: sampling changes which flows exist, "
        "so a higher F1 at a sparser rate means a different task, not a better one.",
        "- Coverage does not depend on the RF/LightGBM seed; the DNS model has its own, "
        "usually much lower, coverage.",
    ]

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(str(line) for line in lines) + "\n", encoding="utf-8")


def _f1_tables(
    summary_rows: list[dict[str, Any]],
    models: list[str],
    rates: list[int],
    horizons: list[str],
    device_set: str,
) -> list[str]:
    """Return one markdown F1 table per model for one device set."""
    header = ["rate"] + [horizon_label(horizon) for horizon in horizons]
    lines: list[str] = []
    for model in models:
        rows = []
        for rate in rates:
            cells = [f"1:{rate}"]
            for horizon in horizons:
                row = _find(summary_rows, model, rate, horizon, device_set)
                cells.append(
                    "—"
                    if row is None
                    else _fmt_pm(row["window_macro_f1_mean"], row["window_macro_f1_std"])
                )
            rows.append(cells)
        lines += [f"### {_label(model)}", "", _md_table(header, rows), ""]
    return lines


def _recall_section(metrics: dict[str, Any], horizons: list[str]) -> list[str]:
    """Return the RF per-device recall table at 1:1, one table per device set."""
    recalls = metrics.get("per_device_recall_rf_rate1") or {}
    lines = [
        "## Per-device recall at 1:1 (RF)",
        "",
        "Flow-level recall of the random forest at the reference rate, averaged over "
        "seeds, for the scored devices of each horizon.",
        "",
    ]
    for device_set in ("per_horizon", "core"):
        present = [horizon for horizon in horizons if recalls.get(horizon, {}).get(device_set)]
        if not present:
            continue
        devices: list[str] = []
        for horizon in present:
            for device in recalls[horizon][device_set]:
                if device not in devices:
                    devices.append(device)
        header = ["device"] + [horizon_label(horizon) for horizon in present]
        rows = [
            [device] + [_fmt(recalls[horizon][device_set].get(device, NAN)) for horizon in present]
            for device in devices
        ]
        lines += [f"### {device_set}", "", _md_table(header, rows), ""]
    return lines


def _dns_coverage_section(
    summary_rows: list[dict[str, Any]],
    rates: list[int],
    horizons: list[str],
) -> list[str]:
    """Return the DNS coverage table per horizon and rate."""
    lines = [
        "## DNS coverage",
        "",
        "Fraction of the per-horizon universe windows the DNS TF-IDF model could "
        "score (a window needs at least one DNS lookup with a server name).",
        "",
    ]
    header = ["rate", "device set"] + [horizon_label(horizon) for horizon in horizons]
    rows = []
    for rate in rates:
        for device_set in ("per_horizon", "core"):
            cells = [f"1:{rate}", device_set]
            for horizon in horizons:
                row = _find(summary_rows, "dns_tfidf", rate, horizon, device_set)
                cells.append("—" if row is None else _fmt(row["coverage"]))
            rows.append(cells)
    lines += [_md_table(header, rows), ""]
    return lines
