#!/usr/bin/env python3
"""Write the Task M-a train-on-1:1 vs train-on-same-rate report.

The two arms differ only in the training split:

* ``same`` trains each sampling rate on its OWN training split (today's run), and
* ``train1`` trains every rate's model on the RATE-1 training split, scoring the
  rate's test data exactly as before.

The report reads the saved summary CSVs of both arms for the 7-day window run
(export rule) and the long-horizon run (export rule) and writes, per
(dataset, model, rate, bin/horizon), the window F1, coverage, covered-only F1
and flow F1 for ``same`` and ``train1`` plus ``Δ = train1 - same``.

Every number comes from the input files.  A missing input is written as
``missing: <path>`` and the run still exits 0 (same pattern as
``scripts/rules_report.py``).
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from iotdrift.eval.long_horizon_report import RANDOM_HORIZON
from iotdrift.provenance import write_run_metadata

ARMS = ("same", "train1")
DATASETS = ("window", "long_horizon")
_MODEL_ORDER = ("random_forest", "lightgbm", "dns_tfidf")

# Summary metric column -> output name; each is reported for both arms and as a
# train1 - same delta.
_METRICS = (
    ("window_macro_f1_mean", "window_f1"),
    ("coverage", "coverage"),
    ("covered_macro_f1_mean", "covered_f1"),
    ("flow_macro_f1_mean", "flow_f1"),
)

SUMMARY_COLUMNS = [
    "dataset",
    "model",
    "rate",
    "bin_minutes",
    "horizon",
    "device_set",
    "window_f1_same",
    "window_f1_train1",
    "d_window_f1",
    "coverage_same",
    "coverage_train1",
    "d_coverage",
    "covered_f1_same",
    "covered_f1_train1",
    "d_covered_f1",
    "flow_f1_same",
    "flow_f1_train1",
    "d_flow_f1",
]


def _project_root(config_path: Path) -> Path:
    """Infer the project root from the config file location.

    The config lives under ``<root>/configs`` or a generated mirror such as
    ``<root>/configs/final``, so the root is the parent of the ``configs``
    directory on the path.
    """
    config_path = config_path.resolve()
    for parent in config_path.parents:
        if parent.name == "configs":
            return parent.parent
    return config_path.parent


def _resolve(root: Path, value: str | Path) -> Path:
    """Resolve a YAML path value (absolute or relative to root)."""
    path = Path(value)
    return path if path.is_absolute() else (root / path).resolve()


def read_optional_csv(path: str | Path) -> pd.DataFrame | None:
    """Read a CSV, or return ``None`` when the file does not exist."""
    path = Path(path)
    if not path.is_file():
        return None
    return pd.read_csv(path)


def _fmt(value: float | None, digits: int = 4) -> str:
    """Format a value to fixed decimals, or an em dash when it is missing."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    return f"{value:.{digits}f}"


def _fmt_delta(value: float | None, digits: int = 4) -> str:
    """Format a delta with an explicit sign, or an em dash when missing."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    return f"{value:+.{digits}f}"


def _find(frame: pd.DataFrame | None, matches: dict[str, Any]) -> pd.Series | None:
    """Return the summary row matching ``matches``, or ``None`` when absent."""
    if frame is None:
        return None
    mask = pd.Series(True, index=frame.index)
    for column, value in matches.items():
        mask &= frame[column] == value
    subset = frame.loc[mask]
    if subset.empty:
        return None
    return subset.iloc[0]


def _metric(frame: pd.DataFrame | None, matches: dict[str, Any], column: str) -> float:
    """Return one summary cell, or NaN when the row or column is missing."""
    row = _find(frame, matches)
    if row is None or column not in row:
        return float("nan")
    return float(row[column])


def _record(
    dataset: str,
    model: str,
    rate: int,
    bin_minutes: Any,
    horizon: str,
    device_set: str,
    frames: dict[str, pd.DataFrame | None],
    matches: dict[str, Any],
) -> dict[str, Any]:
    """Build one long-format row: both arms and the train1 - same deltas."""
    record: dict[str, Any] = {
        "dataset": dataset,
        "model": model,
        "rate": int(rate),
        "bin_minutes": bin_minutes,
        "horizon": horizon,
        "device_set": device_set,
    }
    for column, name in _METRICS:
        same = _metric(frames.get("same"), matches, column)
        train1 = _metric(frames.get("train1"), matches, column)
        record[name + "_same"] = same
        record[name + "_train1"] = train1
        record["d_" + name] = (
            float("nan") if (math.isnan(same) or math.isnan(train1)) else train1 - same
        )
    return record


def _model_key(model: str) -> tuple[int, str]:
    """Sort models in a fixed order, then alphabetically."""
    index = _MODEL_ORDER.index(model) if model in _MODEL_ORDER else len(_MODEL_ORDER)
    return (index, model)


def _window_rows(frames: dict[str, pd.DataFrame | None]) -> list[dict[str, Any]]:
    """One row per (model, rate, bin) seen in either arm's window summary."""
    keys: set[tuple[str, int, int]] = set()
    for frame in frames.values():
        if frame is None or frame.empty:
            continue
        for _, row in frame.iterrows():
            keys.add((str(row["model"]), int(row["rate"]), int(row["bin_minutes"])))
    rows = []
    for model, rate, bin_minutes in sorted(keys, key=lambda key: (_model_key(key[0]), key[1:])):
        matches = {"model": model, "rate": rate, "bin_minutes": bin_minutes}
        rows.append(_record("window", model, rate, bin_minutes, "", "", frames, matches))
    return rows


def _long_rows(frames: dict[str, pd.DataFrame | None]) -> list[dict[str, Any]]:
    """One row per (model, rate, horizon, device set) in either arm's summary.

    The leaky ``plus0_random`` horizon (flow F1 only, skipped under train_rate 1)
    is excluded: its window metrics are NaN and it has no train1 counterpart.
    """
    keys: set[tuple[str, int, str, str]] = set()
    for frame in frames.values():
        if frame is None or frame.empty:
            continue
        for _, row in frame.iterrows():
            if str(row["horizon"]) == RANDOM_HORIZON:
                continue
            keys.add(
                (str(row["model"]), int(row["rate"]), str(row["horizon"]), str(row["device_set"]))
            )
    rows = []
    for model, rate, horizon, device_set in sorted(
        keys, key=lambda key: (_model_key(key[0]), key[1], key[2], key[3])
    ):
        matches = {
            "model": model,
            "rate": rate,
            "horizon": horizon,
            "device_set": device_set,
        }
        rows.append(_record("long_horizon", model, rate, "", horizon, device_set, frames, matches))
    return rows


def build_summary_rows(
    frames_by_dataset: dict[str, dict[str, pd.DataFrame | None]],
) -> list[dict[str, Any]]:
    """Build the long table: window rows first, then long-horizon rows."""
    rows = _window_rows(frames_by_dataset.get("window", {}))
    rows += _long_rows(frames_by_dataset.get("long_horizon", {}))
    return rows


def write_summary_csv(rows: list[dict[str, Any]], path: str | Path) -> None:
    """Write the long table with the fixed column order."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=SUMMARY_COLUMNS).to_csv(path, index=False)


def _group_cells(row: dict[str, Any]) -> list[str]:
    """Return the leading key cells for one row (columns depend on the dataset)."""
    if row["dataset"] == "window":
        return [str(row["model"]), f"1:{int(row['rate'])}", str(int(row["bin_minutes"]))]
    return [
        str(row["model"]),
        f"1:{int(row['rate'])}",
        str(row["horizon"]),
        str(row["device_set"]),
    ]


def _table(rows: list[dict[str, Any]], dataset: str) -> list[str]:
    """Render one dataset's rows as a markdown table (numbers only)."""
    subset = [row for row in rows if row["dataset"] == dataset]
    if not subset:
        return []
    if dataset == "window":
        header = ["model", "rate", "bin"]
    else:
        header = ["model", "rate", "horizon", "device set"]
    for _, name in _METRICS:
        header += [f"{name} same", f"{name} train1", f"d {name}"]
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join(["---"] * len(header)) + "|",
    ]
    for row in subset:
        cells = _group_cells(row)
        for _, name in _METRICS:
            cells.append(_fmt(row[name + "_same"]))
            cells.append(_fmt(row[name + "_train1"]))
            cells.append(_fmt_delta(row["d_" + name]))
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _missing_lines(paths: dict[str, dict[str, Path]], frames: dict[str, Any]) -> list[str]:
    """Return one ``missing: <path>`` line per absent input file."""
    lines = []
    for dataset in DATASETS:
        for arm in ARMS:
            if frames.get(dataset, {}).get(arm) is None:
                lines.append(f"missing: {paths[dataset][arm]}")
    return lines


def render_report(
    frames_by_dataset: dict[str, dict[str, pd.DataFrame | None]],
    paths: dict[str, dict[str, Path]],
    summary_rows: list[dict[str, Any]],
) -> str:
    """Render the markdown report from the loaded frames."""
    lines = [
        "# Train-on-1:1 vs train-on-same-rate report (Task M-a)",
        "",
        "Two training arms, identical test data.  `same` trains each sampling rate",
        "on its own training split; `train1` trains every rate's model on the",
        "RATE-1 training split.  `d = train1 - same`; a positive `d` means training",
        "on the 1:1 flows helped that (model, rate) cell.",
        "",
        "The 7-day run uses the export window rule and the long-horizon run uses",
        "the export rule; the leaky `plus0_random` horizon (flow F1 only, skipped",
        "under `train1`) is excluded.",
        "",
    ]
    for dataset, title in (
        ("window", "## Window evaluation (7-day, export rule)"),
        ("long_horizon", "## Long horizon (export rule)"),
    ):
        lines += [title, ""]
        lines += _missing_lines(paths, frames_by_dataset)
        table = _table(summary_rows, dataset)
        if table:
            lines += table
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def main() -> int:
    """CLI entry point for the train-rate report."""
    parser = argparse.ArgumentParser(
        description="Write the Task M-a train-on-1:1 vs train-on-same-rate report."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/train_rate_report.yaml",
        help="Path to the report config (default: configs/train_rate_report.yaml)",
    )
    args = parser.parse_args()

    cfg_path = Path(args.config).resolve()
    root = _project_root(cfg_path)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

    inputs = cfg["inputs"]
    output_cfg = cfg["output"]
    report_path = _resolve(root, output_cfg["report_md"])
    summary_path = _resolve(root, output_cfg["summary_csv"])

    paths: dict[str, dict[str, Path]] = {
        dataset: {arm: _resolve(root, inputs[dataset][arm]) for arm in ARMS} for dataset in DATASETS
    }
    frames_by_dataset: dict[str, dict[str, pd.DataFrame | None]] = {
        dataset: {arm: read_optional_csv(paths[dataset][arm]) for arm in ARMS}
        for dataset in DATASETS
    }
    for dataset in DATASETS:
        for arm in ARMS:
            if frames_by_dataset[dataset][arm] is None:
                print(f"warning: missing input: {paths[dataset][arm]}", file=sys.stderr)

    summary_rows = build_summary_rows(frames_by_dataset)
    write_summary_csv(summary_rows, summary_path)

    report = render_report(frames_by_dataset, paths, summary_rows)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")

    meta_path = write_run_metadata(
        summary_path,
        config_paths=[cfg_path],
        seeds=[],
        extra={
            "inputs": {
                dataset: {arm: str(paths[dataset][arm]) for arm in ARMS} for dataset in DATASETS
            },
        },
    )

    print(f"Wrote {summary_path}")
    print(f"Wrote {meta_path}")
    print(f"Wrote {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
