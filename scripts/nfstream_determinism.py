#!/usr/bin/env python3
"""Task J-b: NFStream and Random Forest determinism checks.

For every sampling rate this script samples the merged day pcap (rate 1 uses the
day file directly), exports the flows with NFStream once per meter count and
repeat, and hashes the canonical flow table.  It then re-fits the Random Forest
pipeline (same label set / chronological split / aligned proba as
run_windows.py, seed 0) for each n_jobs value and hashes the test probability
matrix.

The report says plainly whether n_meters=1 makes NFStream reproducible and
whether n_jobs=1 makes the Random Forest reproducible, and what each switch
costs in wall seconds.  Temporary pcaps go under <flows tmp_dir>/determinism and
are removed again; nothing under data/ is written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from iotdrift.config import load_config
from iotdrift.data.flows import (
    CANONICAL_SORT_COLUMNS,
    canonical_flow_frame,
    export_flows,
    flow_table_hash,
    tidy_flows,
)
from iotdrift.data.labels import load_device_macs
from iotdrift.data.load import load_flows
from iotdrift.data.sampling import sample_pcap
from iotdrift.features.build import split_xy
from iotdrift.models.train import (
    aligned_proba,
    build_model_configs,
    filter_to_label_set,
    fit_model,
)
from iotdrift.provenance import write_run_metadata
from iotdrift.splits.chrono import chronological_split

FLOW_COLUMNS = ["rate", "n_meters", "repeat", "n_flows", "hash", "seconds"]
RF_COLUMNS = ["rf_rate", "n_jobs", "repeat", "hash", "seconds"]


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


def proba_hash(proba: np.ndarray) -> str:
    """Return a sha1 over the rounded probability-matrix bytes."""
    return hashlib.sha1(np.round(np.asarray(proba), 12).tobytes()).hexdigest()


def compare_tables(left: pd.DataFrame, right: pd.DataFrame) -> dict[str, Any]:
    """Compare two canonical flow tables row-by-row (merge on all columns).

    Returns whether they hold the same rows, how many single-sided rows there
    are (present in exactly one table) and the flow-count difference.
    """
    merged = left.merge(right, how="outer", indicator=True)
    differing = int((merged["_merge"] != "both").sum())
    return {
        "identical": differing == 0,
        "n_diff_rows": differing,
        "n_count_diff": int(len(left) - len(right)),
    }


def _plain(value: Any) -> Any:
    """Return a JSON-friendly plain value (NaN -> None, numpy scalars -> Python)."""
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def compare_columns(
    new: pd.DataFrame,
    old: pd.DataFrame,
    key_columns: list[str],
    max_examples: int = 5,
) -> dict[str, Any]:
    """Diff two canonical flow tables joined on ``key_columns``.

    ``new`` and ``old`` are canonicalised (see
    :func:`iotdrift.data.flows.canonical_flow_frame`) so the key columns align.
    Returns the row counts, the number of matched rows that differ per value
    column, and up to ``max_examples`` examples that show the old and new value
    of every column that differs in that row.  Columns whose name starts with
    ``id_`` are skipped unless they are part of the join key (owner request: no
    id_* columns other than the key), so ``id_src_mac`` / ``id_dst_mac`` /
    ``id_session`` never appear even if they move.
    """
    key_columns = [str(column) for column in key_columns]
    new = new.reset_index(drop=True)
    old = old.reset_index(drop=True)
    merged = new.merge(old, on=key_columns, how="outer", suffixes=("_new", "_old"), indicator=True)
    matched = (merged["_merge"] == "both").to_numpy()
    reported = [
        column
        for column in new.columns
        if column not in key_columns and not str(column).startswith("id_")
    ]

    differing = np.zeros(len(merged), dtype=bool)
    counts: dict[str, int] = {}
    for column in reported:
        left = merged[f"{column}_new"]
        right = merged[f"{column}_old"]
        diff = ~(left.eq(right) | (left.isna() & right.isna())).to_numpy(dtype=bool) & matched
        counts[str(column)] = int(diff.sum())
        differing |= diff

    examples: list[dict[str, Any]] = []
    for _, row in merged.loc[differing].head(max_examples).iterrows():
        changes = {
            str(column): {
                "old": _plain(row[f"{column}_old"]),
                "new": _plain(row[f"{column}_new"]),
            }
            for column in reported
            if _plain(row[f"{column}_old"]) != _plain(row[f"{column}_new"])
        }
        examples.append(
            {
                "key": {column: _plain(row[column]) for column in key_columns},
                "changes": changes,
            }
        )

    return {
        "n_new": int(len(new)),
        "n_old": int(len(old)),
        "n_matched": int(matched.sum()),
        "n_only_new": int((merged["_merge"] == "left_only").sum()),
        "n_only_old": int((merged["_merge"] == "right_only").sum()),
        "n_diff_rows": int(differing.sum()),
        "key_columns": key_columns,
        "column_counts": counts,
        "columns_differing": [column for column in reported if counts[str(column)] > 0],
        "examples": examples,
    }


def _diff_section_markdown(day: str, info: dict[str, Any]) -> str:
    """Render the 'Differences vs the existing 1:1 parquet' Markdown section."""
    lines = [
        "## Differences vs the existing 1:1 parquet",
        "",
        f"Day {day}; one export at 1:1 with `n_meters=1`, canonicalised and joined to "
        "the existing parquet on the canonical sort key columns "
        f"(`{'`, `'.join(info['key_columns'])}`). Rows are matched on the key; a value "
        "column that moves inside a matched row is a difference. Columns named `id_*` "
        "are hidden unless they are part of the key.",
        "",
        f"- rows: new {info['n_new']}, existing {info['n_old']}, matched {info['n_matched']} "
        f"(key-only new {info['n_only_new']}, key-only existing {info['n_only_old']})",
        f"- matched rows that differ in at least one value column: **{info['n_diff_rows']}**",
        "",
        "| column | rows differing |",
        "|---|---:|",
    ]
    for column, count in sorted(info["column_counts"].items()):
        if count > 0:
            lines.append(f"| `{column}` | {count} |")
    if not info["columns_differing"]:
        lines.append("| — | 0 |")
    lines += ["", "Example difference rows (old -> new; key columns first):", ""]
    if not info["examples"]:
        lines.append("None.")
    for index, example in enumerate(info["examples"], start=1):
        key_text = ", ".join(f"{col}={value}" for col, value in example["key"].items())
        lines.append(f"{index}. key: {key_text}")
        for column, change in sorted(example["changes"].items()):
            lines.append(f"   - `{column}`: {change['old']} -> {change['new']}")
    return "\n".join(lines) + "\n"


def _mean_seconds(rows: list[dict[str, Any]], **match: Any) -> float:
    """Mean ``seconds`` over the rows whose columns equal ``match``."""
    values = [
        float(row["seconds"])
        for row in rows
        if all(row[column] == value for column, value in match.items())
    ]
    return float(np.mean(values)) if values else float("nan")


def _determinism_checks(
    flow_frame: pd.DataFrame,
    canonical: dict[tuple[int, int], pd.DataFrame],
    rates: list[int],
    day: str,
    existing_dir: Path,
) -> tuple[dict[tuple[int, int], bool], dict[int, dict[str, Any]], dict[int, Any]]:
    """Return repeat-identical flags and the two flow-table comparisons."""
    repeat_ok: dict[tuple[int, int], bool] = {}
    for (rate, meters), group in flow_frame.groupby(["rate", "n_meters"], sort=False):
        repeat_ok[(int(rate), int(meters))] = bool(
            group["hash"].nunique() == 1 and group["n_flows"].nunique() == 1
        )

    meter_compare: dict[int, dict[str, Any]] = {}
    for rate in rates:
        if (rate, 0) in canonical and (rate, 1) in canonical:
            meter_compare[rate] = compare_tables(canonical[(rate, 0)], canonical[(rate, 1)])

    existing_compare: dict[int, dict[str, Any] | None] = {}
    for rate in rates:
        parquet = existing_dir / f"rate{rate}" / f"{day}.parquet"
        if not parquet.exists() or (rate, 1) not in canonical:
            existing_compare[rate] = None
            continue
        existing = canonical_flow_frame(pd.read_parquet(parquet))
        existing_compare[rate] = compare_tables(canonical[(rate, 1)], existing)
    return repeat_ok, meter_compare, existing_compare


def _rf_determinism(
    cfg: dict[str, Any],
    baseline_cfg: dict[str, Any],
    split_cfg: dict[str, Any],
    flow_dir: Path,
    all_days: list[str],
    train_days: list[str],
    devices_csv: Path,
) -> tuple[list[dict[str, Any]], dict[int, bool], dict[int, float]]:
    """Fit/predict the Random Forest per n_jobs value and hash the test proba."""
    rf_rate = int(cfg["rf_rate"])
    rf_n_jobs = [int(value) for value in cfg["rf_n_jobs"]]
    rf_repeats = int(cfg["rf_repeats"])
    reference_rate = int(baseline_cfg["label_set"]["reference_rate"])
    min_train_flows = int(baseline_cfg["label_set"]["min_train_flows"])
    max_train_rows = int(baseline_cfg["max_train_rows_per_class"])
    categorical_features = [str(column) for column in baseline_cfg["categorical_features"]]

    reference = load_flows(flow_dir, reference_rate, all_days)
    train_counts = reference[reference["day"].isin(train_days)]["device"].value_counts()
    catalog = set(load_device_macs(devices_csv).values())
    all_devices = sorted(set(reference["device"].unique()) | catalog)
    label_set = sorted(
        device for device in all_devices if int(train_counts.get(device, 0)) >= min_train_flows
    )
    if not label_set:
        raise SystemExit("empty label set; check min_train_flows")

    splits, _ = chronological_split(load_flows(flow_dir, rf_rate, all_days), split_cfg)
    splits, _ = filter_to_label_set(splits, label_set)
    X_test, _ = split_xy(splits["test"], label_set)

    rows: list[dict[str, Any]] = []
    hashes_by_jobs: dict[int, list[str]] = {}
    matrices_by_jobs: dict[int, list[np.ndarray]] = {}
    for n_jobs in rf_n_jobs:
        model_cfg = build_model_configs(["random_forest"], baseline_cfg["models"])["random_forest"]
        model_cfg["n_jobs"] = n_jobs
        matrices: list[np.ndarray] = []
        hashes: list[str] = []
        for repeat in range(rf_repeats):
            started = time.perf_counter()
            pipeline = fit_model(
                splits["train"],
                label_set,
                "random_forest",
                model_cfg,
                categorical_features,
                max_train_rows,
                0,
            )
            proba = aligned_proba(pipeline, X_test, label_set)
            seconds = time.perf_counter() - started
            matrices.append(proba)
            hashes.append(proba_hash(proba))
            rows.append(
                {
                    "rf_rate": rf_rate,
                    "n_jobs": n_jobs,
                    "repeat": repeat,
                    "hash": hashes[-1],
                    "seconds": round(seconds, 3),
                }
            )
        matrices_by_jobs[n_jobs] = matrices
        hashes_by_jobs[n_jobs] = hashes

    # "Identical" uses the same rounded-hash criterion as the flow tables; the
    # max abs difference is reported alongside to show any sub-1e-12 wobble.
    repeat_ok: dict[int, bool] = {}
    max_diff: dict[int, float] = {}
    for n_jobs, matrices in matrices_by_jobs.items():
        repeat_ok[n_jobs] = bool(len(set(hashes_by_jobs[n_jobs])) == 1)
        diffs = [float(np.max(np.abs(matrices[0] - m))) for m in matrices[1:]]
        max_diff[n_jobs] = max(diffs) if diffs else 0.0
    return rows, repeat_ok, max_diff


def _render_markdown(summary: dict[str, Any]) -> str:
    """Render results/determinism.md from the computed summary."""
    flow_rows = summary["flow_rows"]
    rates = summary["rates"]
    meter_values = summary["n_meters"]
    repeat_ok = summary["repeat_ok"]
    meter_compare = summary["meter_compare"]
    existing_compare = summary["existing_compare"]
    rf_rows = summary["rf_rows"]
    rf_repeat_ok = summary["rf_repeat_ok"]
    rf_max_diff = summary["rf_max_diff"]

    lines = [
        "# Determinism and provenance (Task J-b)",
        "",
        f"Day **{summary['day']}**; rates " + ", ".join(f"1:{r}" for r in rates) + "; "
        "n_meters " + ", ".join(str(m) for m in meter_values) + "; "
        f"{summary['repeats']} NFStream runs per cell.",
        "",
        "Flow tables are canonicalised before hashing: `id_flow_id` is dropped (it "
        "is a running index), the rows are sorted by "
        "`(flow_start_ms, flow_end_ms, id_src_ip, id_dst_ip, src_port, dst_port, "
        "protocol, packets, bytes)`, the index is reset, and the row hashes are "
        "combined with `pandas.util.hash_pandas_object`.",
        "",
        "## NFStream export",
        "",
        "| rate | n_meters | repeat | n_flows | hash (prefix) | seconds |",
        "|---:|---:|---:|---:|---|---:|",
    ]
    for row in flow_rows:
        lines.append(
            f"| 1:{row['rate']} | {row['n_meters']} | {row['repeat']} | {row['n_flows']} | "
            f"`{row['hash'][:16]}` | {row['seconds']:.2f} |"
        )

    lines += [
        "",
        "### Repeats identical per (rate, n_meters)",
        "",
        "| rate | n_meters | repeats identical |",
        "|---:|---:|---|",
    ]
    for rate in rates:
        for meters in meter_values:
            lines.append(f"| 1:{rate} | {meters} | {repeat_ok.get((rate, meters), False)} |")

    lines += [
        "",
        "### n_meters=0 vs n_meters=1 (same rate, repeat 0)",
        "",
        "| rate | identical | differing rows | flow-count (0 - 1) |",
        "|---:|---|---:|---:|",
    ]
    for rate in rates:
        info = meter_compare.get(rate)
        if info is None:
            lines.append(f"| 1:{rate} | n/a | n/a | n/a |")
        else:
            lines.append(
                f"| 1:{rate} | {info['identical']} | {info['n_diff_rows']} | "
                f"{info['n_count_diff']} |"
            )

    lines += [
        "",
        "### n_meters=1 vs the existing parquet (same canonicalisation)",
        "",
        "| rate | identical | differing rows | flow-count (new - existing) |",
        "|---:|---|---:|---:|",
    ]
    for rate in rates:
        info = existing_compare.get(rate)
        if info is None:
            lines.append(f"| 1:{rate} | missing | n/a | n/a |")
        else:
            lines.append(
                f"| 1:{rate} | {info['identical']} | {info['n_diff_rows']} | "
                f"{info['n_count_diff']} |"
            )

    rf_rate = summary["rf_rate"]
    lines += [
        "",
        f"## Random Forest (rate 1:{rf_rate}, seed 0)",
        "",
        "The test probability matrix is hashed as `sha1(np.round(proba, 12).tobytes())`.",
        "",
        "| n_jobs | repeat | hash (prefix) | fit+predict seconds |",
        "|---:|---:|---|---:|",
    ]
    for row in rf_rows:
        lines.append(
            f"| {row['n_jobs']} | {row['repeat']} | `{row['hash'][:16]}` | {row['seconds']:.2f} |"
        )
    lines += [
        "",
        "| n_jobs | repeats identical (hash) | max abs diff | mean seconds |",
        "|---:|---|---:|---:|",
    ]
    for n_jobs in summary["rf_n_jobs"]:
        lines.append(
            f"| {n_jobs} | {rf_repeat_ok[n_jobs]} | {rf_max_diff[n_jobs]:.3e} | "
            f"{_mean_seconds(rf_rows, n_jobs=n_jobs):.2f} |"
        )

    # Plain-language conclusion.
    nf_ok = all(repeat_ok.get((rate, 1), False) for rate in rates)
    rf_ok = bool(rf_repeat_ok.get(1, False))
    nf_cost = {
        (rate, meters): _mean_seconds(flow_rows, rate=rate, n_meters=meters)
        for rate in rates
        for meters in meter_values
    }
    lines += [
        "",
        "## Conclusion",
        "",
        f"- **NFStream reproducible at n_meters=1: {nf_ok}.** "
        + (
            "Every repeat of the n_meters=1 table hashed identically at every rate."
            if nf_ok
            else "At least one n_meters=1 repeat still differs, so a single meter "
            "does not make NFStream reproducible."
        ),
    ]
    for rate in rates:
        cost0 = nf_cost.get((rate, 0), float("nan"))
        cost1 = nf_cost.get((rate, 1), float("nan"))
        lines.append(
            f"  - 1:{rate}: mean {cost1:.1f} s at n_meters=1 vs {cost0:.1f} s at "
            f"n_meters=0 (+{cost1 - cost0:.1f} s)."
        )
    lines.append(
        f"- **Random Forest reproducible at n_jobs=1: {rf_ok}.** "
        + (
            "Both n_jobs=1 repeats hashed identically; the bitwise max abs difference "
            f"is {rf_max_diff[1]:.1e}."
            if rf_ok
            else "The n_jobs=1 repeats still differ."
        )
    )
    if 8 in rf_repeat_ok:
        lines.append(
            f"  - n_jobs=8 repeats hash-identical here too: {rf_repeat_ok[8]} "
            f"(bitwise max abs diff {rf_max_diff[8]:.1e}), so on this data the RF is "
            "already reproducible to 1e-12; n_jobs=1 is a safety margin, not a fix."
        )
    lines += [
        f"  - mean fit+predict: {_mean_seconds(rf_rows, n_jobs=1):.1f} s at n_jobs=1 "
        f"vs {_mean_seconds(rf_rows, n_jobs=8):.1f} s at n_jobs=8.",
        "",
    ]
    return "\n".join(str(line) for line in lines) + "\n"


def _upsert_section(md_path: Path, marker: str, section: str) -> None:
    """Append ``section`` to a Markdown file, replacing an earlier copy of it.

    Everything before ``marker`` is kept unchanged; if the marker is already
    present the old section (which is always last) is dropped before the new one
    is appended, so re-running is idempotent.
    """
    text = md_path.read_text(encoding="utf-8") if md_path.exists() else ""
    if marker in text:
        text = text[: text.index(marker)].rstrip() + "\n\n"
    else:
        text = text.rstrip() + "\n\n"
    md_path.write_text(text + section, encoding="utf-8")


def _diff_existing(root: Path, cfg: dict[str, Any], data_config: Any) -> int:
    """--diff-existing: export the day once and report the column differences.

    The day is exported at 1:1 with ``n_meters=1`` into the flows tmp dir (no
    data/ file is written or changed), tidied and canonicalised, then joined to
    the existing 1:1 parquet on the canonical sort key columns.  The column
    differences are appended to results/determinism.md and written to a small
    JSON sidecar for scripts/rules_report.py.
    """
    day = str(cfg["day"])
    days_dir = Path(data_config.paths.window_dir) / "days"
    mac_to_device = load_device_macs(data_config.paths.devices_csv)
    day_pcap = days_dir / f"{day}.pcapng"
    existing_path = Path(data_config.flows["out_dir"]) / "rate1" / f"{day}.parquet"

    tmp_dir = Path(data_config.flows["tmp_dir"]) / "diff-existing"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    # NFStream drops temporary csvs in the working directory while merging
    # meters, so export from tmp_dir (absolute paths everywhere else).
    prev_cwd = Path.cwd()
    os.chdir(tmp_dir)
    try:
        started = time.perf_counter()
        raw = export_flows(day_pcap, data_config, rate=1, n_meters=1)
        seconds = time.perf_counter() - started
        new = tidy_flows(raw, mac_to_device, day, 1)
    finally:
        os.chdir(prev_cwd)
        for path in tmp_dir.glob("nfstream-*.csv"):
            path.unlink(missing_ok=True)
        if tmp_dir.exists() and not any(tmp_dir.iterdir()):
            tmp_dir.rmdir()

    existing = pd.read_parquet(existing_path)
    info = compare_columns(
        canonical_flow_frame(new),
        canonical_flow_frame(existing),
        CANONICAL_SORT_COLUMNS,
    )
    info["day"] = day
    info["rate"] = 1
    info["n_meters"] = 1
    info["seconds"] = round(seconds, 3)

    print(f"exported {day} at 1:1 n_meters=1: {info['n_new']} flows in {seconds:.1f} s")
    print(
        f"existing parquet: {info['n_old']} flows; matched {info['n_matched']}; "
        f"key-only new {info['n_only_new']}, key-only existing {info['n_only_old']}; "
        f"differing rows {info['n_diff_rows']}"
    )
    for column in info["columns_differing"]:
        print(f"  {column}: {info['column_counts'][column]} rows")

    output = cfg["output"]
    md_path = _resolve(root, output["report_md"])
    section = _diff_section_markdown(day, info)
    _upsert_section(md_path, "## Differences vs the existing 1:1 parquet", section)
    print(f"Wrote {md_path}")

    json_path = _resolve(root, output["csv"]).with_name("determinism_diff.json")
    json_path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {json_path}")
    return 0


def main() -> int:
    """CLI entry point for the determinism check."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/determinism.yaml",
        help="Path to the determinism config (default: configs/determinism.yaml)",
    )
    parser.add_argument(
        "--diff-existing",
        action="store_true",
        help="Only export the configured day once at 1:1 with n_meters=1, join it "
        "to the existing parquet on the canonical sort key columns, report the "
        "column differences, and append that to results/determinism.md",
    )
    args = parser.parse_args()

    cfg_path = Path(args.config).resolve()
    root = _project_root(cfg_path)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    data_cfg_path = _resolve(root, cfg["data_config"])
    baseline_cfg_path = _resolve(root, cfg["baseline_config"])
    split_cfg_path = _resolve(root, cfg["split_config"])
    data_config = load_config(data_cfg_path)
    baseline_cfg = yaml.safe_load(baseline_cfg_path.read_text(encoding="utf-8")) or {}
    split_cfg = yaml.safe_load(split_cfg_path.read_text(encoding="utf-8")) or {}

    if args.diff_existing:
        return _diff_existing(root, cfg, data_config)

    day = str(cfg["day"])
    rates = [int(rate) for rate in cfg["rates"]]
    meter_values = [int(value) for value in cfg["n_meters"]]
    repeats = int(cfg["repeats"])

    days_dir = Path(data_config.paths.window_dir) / "days"
    devices_csv = data_config.paths.devices_csv
    mac_to_device = load_device_macs(devices_csv)
    offset = int(data_config.flows["sampling_offset"])

    # Temporary pcaps live under <flows tmp_dir>/determinism; nothing under
    # data/ is written.  Only paths this run creates are removed at the end.
    tmp_dir = Path(data_config.flows["tmp_dir"]) / "determinism"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    flow_rows: list[dict[str, Any]] = []
    canonical: dict[tuple[int, int], pd.DataFrame] = {}
    # NFStream drops temporary ``nfstream-*.csv`` files in the working directory
    # while it merges meter output, so run the exports from tmp_dir to keep every
    # temporary file out of the repository.  All paths used below are absolute.
    prev_cwd = Path.cwd()
    os.chdir(tmp_dir)
    try:
        # Warm the OS page cache once so the first timed run is not penalised by
        # reading the ~150 MB day file from the slow /mnt/b Windows drive; the
        # per-cell timings must be comparable.
        day_pcap = days_dir / f"{day}.pcapng"
        with day_pcap.open("rb") as handle:
            while handle.read(1 << 20):
                pass

        # Discard one NFStream run: the first export in a fresh process carries
        # a fixed ~45 s start-up cost (nDPI/meter initialisation) that would
        # otherwise be charged entirely to the first cell and skew its timing.
        warm = export_flows(day_pcap, data_config, rate=rates[0], n_meters=meter_values[0])
        print(f"warm-up export discarded ({len(warm)} flows)")

        for rate in rates:
            if rate == 1:
                # Rate 1 keeps every packet, so the day file is read directly.
                pcap_path = day_pcap
            else:
                pcap_path = tmp_dir / f"{day}_rate{rate}.pcap"
                sample_pcap(day_pcap, pcap_path, rate, offset)
                created.append(pcap_path)
            for meters in meter_values:
                for repeat in range(repeats):
                    started = time.perf_counter()
                    raw = export_flows(pcap_path, data_config, rate=rate, n_meters=meters)
                    tidy = tidy_flows(raw, mac_to_device, day, rate)
                    seconds = time.perf_counter() - started
                    if repeat == 0:
                        canonical[(rate, meters)] = canonical_flow_frame(tidy)
                    flow_rows.append(
                        {
                            "rate": rate,
                            "n_meters": meters,
                            "repeat": repeat,
                            "n_flows": len(tidy),
                            "hash": flow_table_hash(tidy),
                            "seconds": round(seconds, 3),
                        }
                    )
                    print(
                        f"rate=1:{rate} n_meters={meters} repeat={repeat} "
                        f"flows={len(tidy)} seconds={seconds:.1f}"
                    )
    finally:
        os.chdir(prev_cwd)
        for path in created:
            path.unlink(missing_ok=True)
        # Remove any NFStream temporary csv the export left in tmp_dir.
        for path in tmp_dir.glob("nfstream-*.csv"):
            path.unlink(missing_ok=True)
        if tmp_dir.exists() and not any(tmp_dir.iterdir()):
            tmp_dir.rmdir()

    flow_frame = pd.DataFrame(flow_rows, columns=FLOW_COLUMNS)
    repeat_ok, meter_compare, existing_compare = _determinism_checks(
        flow_frame, canonical, rates, day, Path(data_config.flows["out_dir"])
    )

    all_days = (
        list(split_cfg["train_days"]) + list(split_cfg["val_days"]) + list(split_cfg["test_days"])
    )
    train_days = [str(value) for value in split_cfg["train_days"]]
    rf_rows, rf_repeat_ok, rf_max_diff = _rf_determinism(
        cfg,
        baseline_cfg,
        split_cfg,
        Path(data_config.flows["out_dir"]),
        [str(day_str) for day_str in all_days],
        train_days,
        devices_csv,
    )

    output = cfg["output"]
    csv_path = _resolve(root, output["csv"])
    md_path = _resolve(root, output["report_md"])
    summary = {
        "day": day,
        "rates": rates,
        "n_meters": meter_values,
        "repeats": repeats,
        "repeat_ok": repeat_ok,
        "meter_compare": meter_compare,
        "existing_compare": existing_compare,
        "flow_rows": flow_rows,
        "rf_rate": int(cfg["rf_rate"]),
        "rf_n_jobs": [int(value) for value in cfg["rf_n_jobs"]],
        "rf_repeat_ok": rf_repeat_ok,
        "rf_max_diff": rf_max_diff,
        "rf_rows": rf_rows,
    }
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    flow_frame.to_csv(csv_path, index=False)
    md_path.write_text(_render_markdown(summary), encoding="utf-8")
    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")

    meta_path = write_run_metadata(
        csv_path,
        config_paths=[cfg_path, data_cfg_path, baseline_cfg_path, split_cfg_path],
        seeds=[0],
        extra={
            "day": day,
            "rates": rates,
            "n_meters": meter_values,
            "repeats": repeats,
            "rf_rate": int(cfg["rf_rate"]),
            "rf_n_jobs": [int(value) for value in cfg["rf_n_jobs"]],
            "rf_repeats": int(cfg["rf_repeats"]),
        },
    )
    print(f"Wrote {meta_path}")

    print("\n=== NFStream determinism ===")
    print(flow_frame.to_string(index=False))
    print("\n=== Random Forest determinism ===")
    print(pd.DataFrame(rf_rows, columns=RF_COLUMNS).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
