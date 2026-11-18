#!/usr/bin/env python3
"""Write the Task J-c window-rule report from the saved window summaries.

The report compares the three flow-to-window rules (``start``, ``export``,
``span``) for the main fixed-timeout run and the scaled-timeout ablation, adds
the P0-1 flow-level coverage re-test and a copy of the determinism summary.
Every number comes from the input files; a missing input is written as
``missing: <path>`` and the run still exits 0.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from iotdrift.provenance import write_run_metadata

MODES = ("fixed", "scaled")
RULES = ("start", "export", "span")
_MODEL_ORDER = ("random_forest", "lightgbm")

SUMMARY_COLUMNS = [
    "mode",
    "rule",
    "model",
    "rate",
    "bin_minutes",
    "window_macro_f1_mean",
    "covered_macro_f1_mean",
    "coverage",
    "n_universe",
    "d_window_f1",
    "d_covered_f1",
    "d_coverage",
]

# (source column, delta column) for the three window metrics vs the start rule.
_DELTA_COLUMNS = (
    ("window_macro_f1_mean", "d_window_f1"),
    ("covered_macro_f1_mean", "d_covered_f1"),
    ("coverage", "d_coverage"),
)
_METRIC_COLUMNS = ("window_macro_f1_mean", "coverage", "covered_macro_f1_mean")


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


def warn_missing(path: str | Path) -> None:
    """Print the standard missing-input warning to stderr."""
    print(f"warning: missing input: {path}", file=sys.stderr)


def read_optional_csv(path: str | Path) -> pd.DataFrame | None:
    """Read a CSV, or return ``None`` when the file does not exist."""
    path = Path(path)
    if not path.is_file():
        return None
    return pd.read_csv(path)


def read_optional_json(path: str | Path) -> dict[str, Any] | None:
    """Read a JSON object, or return ``None`` when the file does not exist."""
    path = Path(path)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def read_optional_text(path: str | Path) -> str | None:
    """Read a UTF-8 text file, or return ``None`` when it does not exist."""
    path = Path(path)
    if not path.is_file():
        return None
    return path.read_text(encoding="utf-8")


def _fmt(value: float | None, digits: int = 4) -> str:
    """Format a value to fixed decimals, or an em dash when it is missing."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    return f"{value:.{digits}f}"


def _fmt_delta(value: float | None, digits: int = 4) -> str:
    """Format a delta with an explicit sign, or an em dash when it is missing."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    return f"{value:+.{digits}f}"


def metric_cell(
    frame: pd.DataFrame | None,
    model: str,
    rate: int,
    bin_minutes: int,
    column: str,
) -> float | None:
    """Return one summary cell for an (model, rate, bin), or ``None``."""
    if frame is None:
        return None
    mask = (
        (frame["model"] == model) & (frame["rate"] == rate) & (frame["bin_minutes"] == bin_minutes)
    )
    subset = frame.loc[mask]
    if subset.empty:
        return None
    return float(subset.iloc[0][column])


def delta_value(
    frames: dict[str, pd.DataFrame | None],
    rule: str,
    model: str,
    rate: int,
    bin_minutes: int,
    column: str,
) -> float | None:
    """Return ``rule - start`` for one cell, or ``None`` when either is missing."""
    value = metric_cell(frames.get(rule), model, rate, bin_minutes, column)
    base = metric_cell(frames.get("start"), model, rate, bin_minutes, column)
    if value is None or base is None:
        return None
    return value - base


def _collect(frames: dict[str, pd.DataFrame | None], column: str) -> list[Any]:
    """Return the sorted unique values of a column across every rule frame."""
    values: set[Any] = set()
    for frame in frames.values():
        if frame is None or frame.empty or column not in frame.columns:
            continue
        values.update(frame[column].tolist())
    return sorted(values)


def _models(frames: dict[str, pd.DataFrame | None]) -> list[str]:
    """Return the models present in the frames, ``random_forest`` first."""
    values = [str(value) for value in _collect(frames, "model")]
    return sorted(
        values,
        key=lambda model: (
            _MODEL_ORDER.index(model) if model in _MODEL_ORDER else len(_MODEL_ORDER),
            model,
        ),
    )


def build_summary_rows(
    frames_by_mode: dict[str, dict[str, pd.DataFrame | None]],
) -> list[dict[str, Any]]:
    """Build the long delta table: one row per (mode, rule, model, rate, bin)."""
    rows: list[dict[str, Any]] = []
    for mode in MODES:
        frames = frames_by_mode.get(mode, {})
        for rule in RULES:
            frame = frames.get(rule)
            if frame is None:
                continue
            for _, source in frame.iterrows():
                model = str(source["model"])
                rate = int(source["rate"])
                bin_minutes = int(source["bin_minutes"])
                record: dict[str, Any] = {
                    "mode": mode,
                    "rule": rule,
                    "model": model,
                    "rate": rate,
                    "bin_minutes": bin_minutes,
                    "window_macro_f1_mean": float(source["window_macro_f1_mean"]),
                    "covered_macro_f1_mean": float(source["covered_macro_f1_mean"]),
                    "coverage": float(source["coverage"]),
                    "n_universe": int(source["n_universe"]),
                }
                for column, key in _DELTA_COLUMNS:
                    if rule == "start":
                        record[key] = 0.0
                        continue
                    delta = delta_value(frames, rule, model, rate, bin_minutes, column)
                    record[key] = float("nan") if delta is None else delta
                rows.append(record)
    rows.sort(
        key=lambda row: (
            MODES.index(row["mode"]),
            RULES.index(row["rule"]),
            row["model"],
            row["rate"],
            row["bin_minutes"],
        )
    )
    return rows


def write_summary_csv(rows: list[dict[str, Any]], path: str | Path) -> None:
    """Write the long delta table with the fixed column order."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=SUMMARY_COLUMNS).to_csv(path, index=False)


def _per_model_table(
    frames: dict[str, pd.DataFrame | None],
    model: str,
    rates: list[int],
    bin_minutes: int,
) -> list[str]:
    """One rate-per-row table with every rule and the export/span deltas."""
    header = ["rate"]
    for rule in RULES:
        header += [f"{rule} win", f"{rule} cov", f"{rule} cF1"]
        if rule != "start":
            header += [f"{rule} Δwin", f"{rule} Δcov", f"{rule} ΔcF1"]
    lines = [
        f"### {model} (bin = {bin_minutes} min)",
        "",
        "| " + " | ".join(header) + " |",
        "|" + "|".join(["---"] * len(header)) + "|",
    ]
    for rate in rates:
        cells = [f"1:{rate}"]
        for rule in RULES:
            frame = frames.get(rule)
            for column in _METRIC_COLUMNS:
                cells.append(_fmt(metric_cell(frame, model, rate, bin_minutes, column)))
            if rule != "start":
                for column in _METRIC_COLUMNS:
                    delta = delta_value(frames, rule, model, rate, bin_minutes, column)
                    cells.append(_fmt_delta(delta))
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _compact_table(
    frames: dict[str, pd.DataFrame | None],
    models: list[str],
    rates: list[int],
    bins: list[int],
) -> list[str]:
    """Export/span deltas only, for the non-default bins."""
    if not bins:
        return []
    header = [
        "model",
        "bin",
        "rate",
        "export Δwin",
        "export Δcov",
        "export ΔcF1",
        "span Δwin",
        "span Δcov",
        "span ΔcF1",
    ]
    lines = [
        f"### Export/span deltas, bins {', '.join(str(b) for b in bins)} min",
        "",
        "| " + " | ".join(header) + " |",
        "|" + "|".join(["---"] * len(header)) + "|",
    ]
    for model in models:
        for bin_minutes in bins:
            for rate in rates:
                cells = [model, str(bin_minutes), f"1:{rate}"]
                for rule in ("export", "span"):
                    for column in _METRIC_COLUMNS:
                        delta = delta_value(frames, rule, model, rate, bin_minutes, column)
                        cells.append(_fmt_delta(delta))
                lines.append("| " + " | ".join(cells) + " |")
    return lines


def render_rule_section(
    frames: dict[str, pd.DataFrame | None],
    paths: dict[str, Path],
    default_bin: int,
    title: str,
) -> list[str]:
    """Render one mode's rule tables (per-model default bin + compact deltas)."""
    lines = [f"## {title}", ""]
    missing = [paths[rule] for rule in RULES if frames.get(rule) is None]
    for path in missing:
        lines.append(f"missing: {path}")
    if missing:
        lines.append("")
    models = _models(frames)
    rates = [int(rate) for rate in _collect(frames, "rate")]
    bins = [int(value) for value in _collect(frames, "bin_minutes")]
    if not models or not rates:
        return lines
    for model in models:
        lines += _per_model_table(frames, model, rates, default_bin)
        lines.append("")
    compact_bins = [bin_minutes for bin_minutes in (1, 60) if bin_minutes in bins]
    compact = _compact_table(frames, models, rates, compact_bins)
    lines += compact
    if compact:
        lines.append("")
    return lines


def _scaled_minus_fixed_table(
    fixed_frames: dict[str, pd.DataFrame | None],
    scaled_frames: dict[str, pd.DataFrame | None],
    models: list[str],
    rates: list[int],
    default_bin: int,
) -> list[str]:
    """Per-rule (scaled - fixed) deltas at the default bin."""
    header = [
        "model",
        "rate",
        "rule",
        "scaled-fixed Δwin",
        "scaled-fixed Δcov",
        "scaled-fixed ΔcF1",
    ]
    lines = [
        f"### Scaled - fixed per rule (bin = {default_bin} min)",
        "",
        "| " + " | ".join(header) + " |",
        "|" + "|".join(["---"] * len(header)) + "|",
    ]
    for model in models:
        for rate in rates:
            for rule in RULES:
                cells = [model, f"1:{rate}", rule]
                for column in _METRIC_COLUMNS:
                    scaled = metric_cell(scaled_frames.get(rule), model, rate, default_bin, column)
                    fixed = metric_cell(fixed_frames.get(rule), model, rate, default_bin, column)
                    delta = None if scaled is None or fixed is None else scaled - fixed
                    cells.append(_fmt_delta(delta))
                lines.append("| " + " | ".join(cells) + " |")
    return lines


def render_p01_section(
    p01: dict[str, Any] | None,
    path: Path,
    mae_bar: float,
) -> list[str]:
    """Render the P0-1 flow-level coverage re-test."""
    lines = ["## P0-1 re-test (coverage theory, flow level)", ""]
    if p01 is None:
        lines += [f"missing: {path}", ""]
        return lines
    lines += [
        f"Bar: MAE(A,flow) <= {_fmt(mae_bar, 2)} over N in {{10,100,1000}}. The "
        "all-device, unweighted MAE is the primary number; the >=20-window devices "
        "column is secondary.",
        "",
        "| rule | MAE(A,packet) | MAE(A,flow) | pass | "
        "MAE(A,flow) devices >=20 windows | n_devices_ge20 |",
        "|---|---:|---:|---|---:|---:|",
    ]
    rules = p01.get("rules", {})
    for rule in sorted(rules):
        entry = rules[rule]
        mae_flow = float(entry["mae_A_flow"])
        passed = "yes" if mae_flow <= mae_bar else "no"
        lines.append(
            f"| {rule} | {_fmt(float(entry['mae_A_packet']))} | {_fmt(mae_flow)} | "
            f"{passed} | {_fmt(float(entry['mae_A_flow_ge20']))} | "
            f"{int(entry['n_devices_ge20'])} |"
        )
    shifted = p01.get("shifted_export")
    if shifted:
        overall = shifted["overall"]
        lines += [
            "",
            "**Post hoc diagnostic** (shifted `export` timing, "
            f"idle_s = {int(shifted['idle_s'])}): "
            f"A_flow = {_fmt(float(overall['A_flow']))}, "
            f"A_shift_flow = {_fmt(float(overall['A_shift_flow']))}.",
        ]
    lines.append("")
    return lines


def copy_determinism_summary(text: str) -> list[str]:
    """Copy the Summary/Conclusion bullets, else the n_meters=0 vs 1 table."""
    lines = text.splitlines()
    start = next((index for index, line in enumerate(lines) if line.startswith("## ")), None)
    if start is None:
        return []
    bullets: list[str] = []
    heading = ""
    for line in lines[start:]:
        if line.startswith("#"):
            heading = line
        elif line.startswith("- ") and ("Summary" in heading or "Conclusion" in heading):
            bullets.append(line)
    if bullets:
        return bullets
    marker = "### n_meters=0 vs n_meters=1"
    marker_index = next((index for index, line in enumerate(lines) if marker in line), None)
    if marker_index is None:
        return []
    table: list[str] = []
    for line in lines[marker_index + 1 :]:
        if line.startswith("|"):
            table.append(line)
        elif table:
            break
    return table


def render_determinism_section(text: str | None, path: Path) -> list[str]:
    """Render the determinism link plus a copy of its summary."""
    lines = [
        "## Determinism",
        "",
        "[results/determinism.md](determinism.md)",
        "",
    ]
    if text is None:
        lines += [f"missing: {path}", ""]
        return lines
    copied = copy_determinism_summary(text)
    if copied:
        lines += copied
    else:
        lines.append("(no Summary/Conclusion bullets or n_meters table found)")
    lines.append("")
    return lines


def render_report(
    fixed_frames: dict[str, pd.DataFrame | None],
    fixed_paths: dict[str, Path],
    scaled_frames: dict[str, pd.DataFrame | None],
    scaled_paths: dict[str, Path],
    p01: dict[str, Any] | None,
    p01_path: Path,
    determinism_text: str | None,
    determinism_path: Path,
    default_bin: int,
    mae_bar: float,
) -> str:
    """Render the whole rules report from the loaded inputs."""
    lines = ["# Window rules report (Task J-c)", ""]
    lines += render_rule_section(
        fixed_frames,
        fixed_paths,
        default_bin,
        "Window F1 / coverage per rule (fixed timeouts)",
    )
    lines += render_rule_section(
        scaled_frames,
        scaled_paths,
        default_bin,
        "Scaled-timeout ablation per rule",
    )
    fixed_models = _models(fixed_frames)
    fixed_rates = [int(rate) for rate in _collect(fixed_frames, "rate")]
    if fixed_models and fixed_rates:
        lines += _scaled_minus_fixed_table(
            fixed_frames,
            scaled_frames,
            fixed_models,
            fixed_rates,
            default_bin,
        )
        lines.append("")
    lines += render_p01_section(p01, p01_path, mae_bar)
    lines += render_determinism_section(determinism_text, determinism_path)
    return "\n".join(lines).rstrip("\n") + "\n"


def _load_frames(paths: dict[str, Path]) -> dict[str, pd.DataFrame | None]:
    """Load every rule's summary CSV, warning about any that is missing."""
    frames: dict[str, pd.DataFrame | None] = {}
    for rule, path in paths.items():
        frame = read_optional_csv(path)
        if frame is None:
            warn_missing(path)
        frames[rule] = frame
    return frames


def main() -> int:
    """CLI entry point for the window-rule report."""
    parser = argparse.ArgumentParser(description="Write the Task J-c window-rule report.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/rules_report.yaml",
        help="Path to the report config (default: configs/rules_report.yaml)",
    )
    args = parser.parse_args()

    cfg_path = Path(args.config).resolve()
    root = _project_root(cfg_path)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

    inputs = cfg["inputs"]
    default_bin = int(cfg["default_bin_minutes"])
    mae_bar = float(cfg["mae_bar"])

    fixed_paths = {rule: _resolve(root, inputs["fixed"][rule]) for rule in RULES}
    scaled_paths = {rule: _resolve(root, inputs["scaled"][rule]) for rule in RULES}
    p01_path = _resolve(root, inputs["p01_json"])
    determinism_path = _resolve(root, inputs["determinism_md"])
    output_cfg = cfg["output"]
    report_path = _resolve(root, output_cfg["report_md"])
    summary_path = _resolve(root, output_cfg["summary_csv"])

    fixed_frames = _load_frames(fixed_paths)
    scaled_frames = _load_frames(scaled_paths)
    p01 = read_optional_json(p01_path)
    if p01 is None:
        warn_missing(p01_path)
    determinism_text = read_optional_text(determinism_path)
    if determinism_text is None:
        warn_missing(determinism_path)

    frames_by_mode = {"fixed": fixed_frames, "scaled": scaled_frames}
    write_summary_csv(build_summary_rows(frames_by_mode), summary_path)

    report = render_report(
        fixed_frames,
        fixed_paths,
        scaled_frames,
        scaled_paths,
        p01,
        p01_path,
        determinism_text,
        determinism_path,
        default_bin,
        mae_bar,
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")

    meta_path = write_run_metadata(
        summary_path,
        config_paths=[cfg_path],
        seeds=[],
        extra={
            "default_bin_minutes": default_bin,
            "mae_bar": mae_bar,
            "inputs": {
                "fixed": {rule: str(path) for rule, path in fixed_paths.items()},
                "scaled": {rule: str(path) for rule, path in scaled_paths.items()},
                "p01_json": str(p01_path),
                "determinism_md": str(determinism_path),
            },
        },
    )

    print(f"Wrote {summary_path}")
    print(f"Wrote {meta_path}")
    print(f"Wrote {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
