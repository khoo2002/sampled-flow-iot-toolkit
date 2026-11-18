"""Write the baseline summary CSV, metrics JSON, figure and markdown report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SUMMARY_COLUMNS = [
    "split_type",
    "model",
    "rate",
    "macro_f1_mean",
    "macro_f1_std",
    "auprc_mean",
    "auprc_std",
    "val_macro_f1_mean",
    "n_train",
    "n_val",
    "n_test",
    "n_classes",
    "n_seeds",
]

_MODEL_LABELS = {"random_forest": "random forest", "lightgbm": "LightGBM"}


def _fmt(value: float, digits: int = 4) -> str:
    """Format a float to a fixed number of decimals."""
    return f"{value:.{digits}f}"


def tagged_path(path: str | Path, tag: str | None) -> Path:
    """Append ``_<tag>`` before a path's suffix, or return it unchanged.

    Used to keep sensitivity runs from overwriting the main outputs, e.g.
    ``baseline_summary.csv`` with tag ``d2d-dropped`` becomes
    ``baseline_summary_d2d-dropped.csv``.
    """
    path = Path(path)
    if not tag:
        return path
    return path.with_name(f"{path.stem}_{tag}{path.suffix}")


def final_tag(tag: str | None, final: bool) -> str | None:
    """Append ``final`` to an output tag when a final run is requested.

    ``--final`` writes to a separate file set (e.g. ``window_summary_final.csv``)
    so a reproducible final run never overwrites the parallel development one.
    Without ``--final`` the tag is returned unchanged.
    """
    if not final:
        return tag
    return f"{tag}_final" if tag else "final"


def rule_tag(rule: str, tag: str | None) -> str | None:
    """Compose an output tag with the window rule.

    The Round 2 ``start`` rule adds nothing, so its files keep their old names.
    Any other rule is appended after the existing tag, e.g. tag ``scaled-timeouts``
    and rule ``span`` give ``scaled-timeouts_span`` (and so
    ``window_summary_scaled-timeouts_span.csv``).
    """
    if not rule or rule == "start":
        return tag
    return f"{tag}_{rule}" if tag else rule


def train_tag(train_rate: str, tag: str | None) -> str | None:
    """Compose an output tag with the training-rate arm (Task M-a).

    ``train_rate == "1"`` means train every rate's model on the rate-1 training
    split and appends ``train1`` after the existing tag; the default ``same``
    trains on each rate's own split and adds nothing.  The full output tag order
    is ``<tag>[_final][_train1][_<rule>]``, e.g. a final, train-1, export-rule
    window run writes ``window_summary_final_train1_export.csv``.
    """
    if str(train_rate) != "1":
        return tag
    return f"{tag}_train1" if tag else "train1"


def _fmt_pm(mean: float, std: float, digits: int = 4) -> str:
    """Format ``mean ± std``."""
    return f"{_fmt(mean, digits)} ± {_fmt(std, digits)}"


def write_summary_csv(summary_rows: list[dict[str, Any]], path: str | Path) -> None:
    """Write the summary CSV with the fixed column order."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary_rows, columns=SUMMARY_COLUMNS).to_csv(path, index=False)


def write_metrics_json(metrics: dict[str, Any], path: str | Path) -> None:
    """Write the full per-seed metrics as indented JSON."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


def write_figure(summary_rows: list[dict[str, Any]], path: str | Path) -> None:
    """Plot test macro-F1 mean ± std against sampling rate on a log x-axis."""
    frame = pd.DataFrame(summary_rows)
    if frame.empty:
        raise ValueError("cannot draw figure from an empty summary")

    rates = sorted(int(rate) for rate in frame["rate"].unique())
    splits = ["chronological", "random"]
    models = ["random_forest", "lightgbm"]
    split_styles = {"chronological": "-", "random": "--"}
    model_colors = {"random_forest": "tab:blue", "lightgbm": "tab:orange"}

    fig, ax = plt.subplots()
    for model in models:
        for split in splits:
            rows = frame[(frame["model"] == model) & (frame["split_type"] == split)]
            rows_by_rate = rows.set_index("rate")
            means = []
            stds = []
            for rate in rates:
                if rate in rows_by_rate.index:
                    row = rows_by_rate.loc[rate]
                    means.append(float(row["macro_f1_mean"]))
                    stds.append(float(row["macro_f1_std"]))
                else:
                    means.append(float("nan"))
                    stds.append(float("nan"))
            ax.errorbar(
                rates,
                means,
                yerr=stds,
                label=f"{_MODEL_LABELS.get(model, model)} {split}",
                color=model_colors[model],
                linestyle=split_styles[split],
                marker="o",
                capsize=3,
            )

    ax.set_xscale("log")
    ax.set_xticks(rates)
    ax.set_xticklabels([f"1:{rate}" for rate in rates])
    ax.set_xlabel("Sampling rate")
    ax.set_ylabel("Test macro-F1")
    ax.set_title("Macro-F1 vs packet sampling rate")
    ax.legend()
    fig.tight_layout()

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _summary_value(
    summary_rows: list[dict[str, Any]],
    rate: int,
    split_type: str,
    model: str,
    column: str,
) -> float | None:
    """Return one summary cell, or ``None`` when it is missing."""
    for row in summary_rows:
        if int(row["rate"]) == rate and row["split_type"] == split_type and row["model"] == model:
            return float(row[column])
    return None


def _better_model(
    summary_rows: list[dict[str, Any]],
    models: list[str],
    min_rate: int,
) -> str | None:
    """Return the model with the best chronological test macro-F1 at min_rate."""
    best_model = None
    best_score = None
    for model in models:
        score = _summary_value(summary_rows, min_rate, "chronological", model, "macro_f1_mean")
        if score is not None and (best_score is None or score > best_score):
            best_model = model
            best_score = score
    return best_model


def _recall_table(
    metrics: dict[str, Any],
    model: str,
    min_rate: int,
) -> list[tuple[str, float | None]]:
    """Average the chronological test per-class recall over seeds."""
    entry = metrics["per_rate"][str(min_rate)]["chronological"]["models"][model]
    seed_metrics = entry["test"]

    recalls: dict[str, list[float]] = {}
    for seed in seed_metrics:
        for device, recall in seed["per_class_recall"].items():
            recalls.setdefault(device, []).append(float(recall))

    label_set = list(metrics["label_set"])
    table = []
    for device in sorted(label_set):
        values = recalls.get(device)
        table.append((device, None if not values else float(sum(values) / len(values))))
    return table


def write_markdown(
    summary_rows: list[dict[str, Any]],
    metrics: dict[str, Any],
    path: str | Path,
) -> None:
    """Write the human-readable baseline report."""
    rates = [int(rate) for rate in metrics["rates"]]
    models = [str(model) for model in metrics["models"]]
    min_rate = min(rates)

    lines = [
        "# Baseline report",
        "",
        "## Summary (test set)",
        "",
        "| rate | split | model | macro-F1 | AUPRC | val macro-F1 |",
        "|---:|---|---|---|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            "| "
            + f"1:{int(row['rate'])} | {row['split_type']} | "
            + f"{_MODEL_LABELS.get(row['model'], row['model'])} | "
            + f"{_fmt_pm(row['macro_f1_mean'], row['macro_f1_std'])} | "
            + f"{_fmt_pm(row['auprc_mean'], row['auprc_std'])} | "
            + f"{_fmt(row['val_macro_f1_mean'])} |"
        )

    label_set = [str(device) for device in metrics["label_set"]]
    lines += [
        "",
        f"## Label set ({len(label_set)} devices)",
        "",
    ]
    lines.append(", ".join(label_set))

    excluded = metrics["excluded_devices"]
    lines += [
        "",
        "## Devices excluded",
        "",
        f"Devices below the reference-rate training minimum ({metrics['min_train_flows']} flows):",
        "",
    ]
    if excluded:
        lines.append(", ".join(f"{device} ({count})" for device, count in sorted(excluded.items())))
    else:
        lines.append("none")

    session_gap_s = int(metrics["config"].get("session_gap_s", 120))
    lines += [
        "",
        "## Boundary-policy drop counts",
        "",
        f"Session gap: {session_gap_s} s.",
        "",
        "| rate | sessions spanning a boundary | val dropped (rows, % of val) | "
        "test dropped (rows, % of test) |",
        "|---:|---:|---:|---:|",
    ]
    for rate in rates:
        counts = metrics["per_rate"][str(rate)]["chronological"]["split_counts"]
        val_before = counts["val"]["before"]
        test_before = counts["test"]["before"]
        val_dropped = counts["val"]["dropped"]
        test_dropped = counts["test"]["dropped"]
        val_pct = val_dropped / val_before * 100 if val_before else 0.0
        test_pct = test_dropped / test_before * 100 if test_before else 0.0
        lines.append(
            f"| 1:{rate} | {counts['sessions_spanning_boundary']} | "
            f"{val_dropped} ({_fmt(val_pct, 1)}%) | "
            f"{test_dropped} ({_fmt(test_pct, 1)}%) |"
        )

    d2d = metrics.get("device_to_device", {})
    d2d_dropped = bool(d2d.get("dropped", False))
    d2d_counts = d2d.get("counts_per_rate", {})
    d2d_total = int(d2d.get("total", 0))
    d2d_detail = ", ".join(
        f"1:{rate} {int(d2d_counts.get(str(rate), 0))}" for rate in rates if str(rate) in d2d_counts
    )
    lines += [
        "",
        "## Device-to-device flows",
        "",
        f"Flows with an IoT device at both ends were "
        f"{'dropped' if d2d_dropped else 'kept'}: {d2d_total} flows across the "
        f"reported rates ({d2d_detail}).",
        "",
        "Flows between two IoT devices are labelled with the initiating device "
        "(NFStream source = sender of the first observed packet; under sampling "
        "this is the first sampled packet).",
    ]

    better_model = _better_model(summary_rows, models, min_rate)
    if better_model is not None:
        table = _recall_table(metrics, better_model, min_rate)
        lines += [
            "",
            f"## Per-class recall, chronological split at 1:{min_rate} "
            f"({_MODEL_LABELS.get(better_model, better_model)})",
            "",
            "| device | recall |",
            "|---|---:|",
        ]
        for device, recall in table:
            lines.append(f"| {device} | {'—' if recall is None else _fmt(recall)} |")

    lines += ["", "## What this shows", ""]
    lines.append(_what_this_shows(summary_rows, rates, models, better_model))
    lines += ["", "## Caveats (read before interpreting)", ""]
    lines += _caveats(summary_rows, rates)

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _what_this_shows(
    summary_rows: list[dict[str, Any]],
    rates: list[int],
    models: list[str],
    better_model: str | None,
) -> str:
    """One honest paragraph computed from the chronological/random gaps."""
    model = better_model if better_model is not None else models[0]
    gap_texts = []
    for rate in rates:
        chrono = _summary_value(summary_rows, rate, "chronological", model, "macro_f1_mean")
        random = _summary_value(summary_rows, rate, "random", model, "macro_f1_mean")
        if chrono is None or random is None:
            continue
        gap = random - chrono
        direction = "ahead of" if gap >= 0 else "behind"
        gap_texts.append(
            f"at 1:{rate} the random split is {abs(gap) * 100:.1f} macro-F1 points "
            f"(x100) {direction} "
            "the chronological split"
        )

    gaps = "; ".join(gap_texts) + "." if gap_texts else "no gaps could be computed."
    return (
        f"For the {_MODEL_LABELS.get(model, model)} baseline, the random/chronological "
        f"test macro-F1 gap varies by rate ({gaps}). The random split mixes all seven "
        "days and has no conversation grouping, so it trains on the future and can see "
        "pieces of the same conversations in train and test. The chronological split "
        "removes both and is the honest estimate."
    )


def _caveats(summary_rows: list[dict[str, Any]], rates: list[int]) -> list[str]:
    """Fixed caveats plus the test-set size at the heaviest sampling rate."""
    max_rate = max(rates)
    n_test = [
        int(row["n_test"])
        for row in summary_rows
        if int(row["rate"]) == max_rate and row["split_type"] == "chronological"
    ]
    n_test_text = str(n_test[0]) if n_test else "unknown"
    return [
        "- Rates are not compared on the same flows. Sampling changes which flows exist "
        "(it removes short flows and splits long ones, see results/sampling_sanity.md), so "
        "each rate has its own train and test set. A higher macro-F1 at 1:100 than at 1:1 "
        "does NOT mean sampling helps; it means the task is different at each rate.",
        "- Seeds mean different things per split type. For the chronological split the "
        "split is fixed, so the seed only changes model randomness: LightGBM without "
        "bagging is deterministic (std 0) and the random forest varies slightly. For the "
        "random split the seed also changes the split, so its std is larger. Do not "
        "compare the std columns across split types.",
        f"- At 1:{max_rate} the chronological test set has only {n_test_text} flows, so "
        "results there are noisy.",
        "- The label set is fixed from the chronological training days at the reference "
        "rate; devices with no traffic in the window cannot be evaluated.",
        "- A sensitivity run without flows between two IoT devices is written with the "
        "tag d2d-dropped (baseline_report_d2d-dropped.md), if it was run.",
    ]
