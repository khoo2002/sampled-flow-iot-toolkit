#!/usr/bin/env python3
"""Compare every headline number between the development results and the final re-run.

The headline registry lives in ``configs/diff_vs_dev.yaml`` (one entry per paper
number).  For every entry the script reads the number from ``results/<path>`` and
from the same relative path under ``results/final/`` and writes
``results/final/diff_vs_dev.{md,csv}``.  A missing final file is written as
"pending" and never raises, so the script can run while the final run is still in
progress (see the config header for the entry schema).
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path
from typing import Any, NamedTuple

import pandas as pd
import yaml

# Flag threshold per unit.  "count" flags on any change and "p" on a change of
# the 0.05 significance decision; see flag_value.
FLAG_THRESHOLDS = {"f1": 0.01, "share": 0.01, "min": 1.0}
P_THRESHOLD = 0.05
FILTER_TOL = 1e-9

CLAIM_ORDER = ("C1", "C2", "C3", "C4", "C5", "C6", "context")
CLAIM_TITLES = {
    "C1": "C1 -- window evaluation; the loss is coverage, not error",
    "C2": "C2 -- train/test sampling-rate mismatch",
    "C3": "C3 -- burst-aware coverage theory (packet level)",
    "C4": "C4 -- adaptive stopping (SPRT) vs fixed windows and baselines",
    "C5": "C5 -- holds over months of drift",
    "C6": "C6 -- reproducible toolkit (determinism)",
    "context": "context -- ablations and the rules table",
}

SUMMARY_COLUMNS = [
    "key",
    "claim",
    "description",
    "rule",
    "unit",
    "dev",
    "final",
    "delta",
    "flag",
    "quote_key",
]


class DiffError(ValueError):
    """Raised when a filter does not match exactly one row (agg = single)."""


class Roots(NamedTuple):
    """Resolved results and flow roots for one side (development or final)."""

    results: Path
    flows: Path
    train_days: list[str]
    packet_column: str


def project_root(config_path: Path) -> Path:
    """Infer the repository root from the config location (parent of configs/)."""
    config_path = config_path.resolve()
    for parent in config_path.parents:
        if parent.name == "configs":
            return parent.parent
    return config_path.parent


def resolve(root: Path, value: str | Path) -> Path:
    """Resolve a YAML path value (absolute or relative to ``root``)."""
    path = Path(value)
    return path if path.is_absolute() else (root / path).resolve()


def is_number(value: Any) -> bool:
    """True for int/float (but not bool), i.e. values compared with tolerance."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def match_rows(frame: pd.DataFrame, filters: dict[str, Any] | None) -> pd.DataFrame:
    """Return the rows where every ``column -> value`` filter matches.

    Float values are compared with tolerance ``FILTER_TOL``; everything else is
    compared for equality.  A column that is not in the table is an error (a
    mis-specified filter must not pass silently).
    """
    mask = pd.Series(True, index=frame.index)
    for column, value in (filters or {}).items():
        if column not in frame.columns:
            raise DiffError(f"column {column!r} is not in the table")
        series = frame[column]
        if is_number(value) and pd.api.types.is_numeric_dtype(series):
            mask &= (series.astype(float) - float(value)).abs() <= FILTER_TOL
        else:
            mask &= series == value
    return frame.loc[mask]


def scalar_from_frame(frame: pd.DataFrame, entry: dict[str, Any]) -> float | None:
    """Return one cell for an entry: agg=single needs exactly one row, else error."""
    rows = match_rows(frame, entry.get("filter"))
    column = entry["column"]
    agg = str(entry.get("agg", "single"))
    if agg == "single":
        if len(rows) != 1:
            raise DiffError(f"{entry['key']}: expected exactly 1 row, found {len(rows)}")
        return float(rows.iloc[0][column])
    if agg == "mean":
        if rows.empty:
            return None
        return float(rows[column].mean())
    raise DiffError(f"{entry['key']}: unknown agg {agg!r}")


def lookup_json(obj: Any, dotted: str) -> Any:
    """Follow a dotted key path such as ``rules.export.mae_A_flow`` in a JSON dict."""
    for part in dotted.split("."):
        obj = obj[part]
    return obj


def parse_group(text: str) -> float:
    """Parse an md_regex group: True/False map to 1/0, everything else to float."""
    stripped = text.strip()
    if stripped.lower() == "true":
        return 1.0
    if stripped.lower() == "false":
        return 0.0
    return float(stripped)


def md_regex_value(path: Path, entry: dict[str, Any]) -> float | None:
    """Extract the one regex group from a markdown report, or None if absent."""
    match = re.search(str(entry["regex"]), path.read_text(encoding="utf-8"))
    if match is None:
        return None
    return parse_group(match.group(1))


def hash_identical_value(frame: pd.DataFrame, entry: dict[str, Any]) -> float | None:
    """1.0 when every filtered value of ``column`` is the same, else 0.0."""
    rows = match_rows(frame, entry.get("filter"))
    values = rows[entry["column"]].tolist()
    if not values:
        return None
    return 1.0 if len(set(values)) == 1 else 0.0


def delta_value(frame: pd.DataFrame, entry: dict[str, Any]) -> float:
    """``value - base`` for a type=delta entry (base = base_filter), both single."""
    base = scalar_from_frame(frame, {**entry, "filter": entry["base_filter"]})
    value = scalar_from_frame(frame, entry)
    assert base is not None  # agg=single returned a float, never None
    return value - base


def flows_single_packet_share(entry: dict[str, Any], roots: Roots) -> float | None:
    """Share of the 7-day TRAIN flows with packet count == 1, at one rate.

    Reads the flow parquets of every configured train day for ``rate``; missing
    files (the final run may not have exported them yet) yield None.
    """
    directory = roots.flows / f"rate{int(entry['rate'])}"
    files = [directory / f"{day}.parquet" for day in roots.train_days]
    if not files or not all(path.is_file() for path in files):
        return None
    column = roots.packet_column
    counts = pd.concat(
        [pd.read_parquet(path, columns=[column]) for path in files],
        ignore_index=True,
    )
    return float((counts[column] == 1).mean())


def _seed_mean(frame: pd.DataFrame, keys: list[str]) -> pd.Series:
    """Mean of ``macro_f1`` grouped by ``keys`` (already seed-averaged if needed)."""
    return frame.groupby(keys)["macro_f1"].mean()


def gru_minus_best(entry: dict[str, Any], roots: Roots) -> float | None:
    """min/max over rate x budget of GRU F1 minus the best statistical accumulator.

    The best accumulator per rate is the seed-mean F1 leader at ``best_at`` (as in
    results/gru_accumulator/report.md, which names it per rate).  GRU comes from
    gru_path, the statistical accumulators from stat_path.
    """
    stat_path = roots.results / str(entry["stat_path"])
    gru_path = roots.results / str(entry["gru_path"])
    if not (stat_path.is_file() and gru_path.is_file()):
        return None
    stat = pd.read_csv(stat_path)
    gru = pd.read_csv(gru_path)
    methods = [str(method) for method in entry["methods"]]
    budgets = [int(t) for t in entry["budgets"]]
    best_at = int(entry["best_at"])
    stat_means = _seed_mean(stat, ["rate", "t", "method"])
    gru_means = _seed_mean(gru, ["rate", "t"])
    deltas: list[float] = []
    for rate in sorted(int(value) for value in stat["rate"].unique()):
        row = stat_means.loc[(rate, best_at)]
        # Ties resolve to the alphabetically first method, like pandas idxmax.
        best_method = max(sorted(methods), key=lambda method: row[method])
        for t in budgets:
            deltas.append(float(gru_means.loc[(rate, t)] - stat_means.loc[(rate, t, best_method)]))
    if not deltas:
        return None
    return min(deltas) if entry["reduce"] == "min" else max(deltas)


def extract_value(entry: dict[str, Any], roots: Roots) -> float | None:
    """Return the entry value under ``roots``, or None when the source is missing."""
    kind = str(entry.get("type", "csv"))
    if kind == "flows_single_packet_share":
        return flows_single_packet_share(entry, roots)
    if kind == "gru_minus_best":
        return gru_minus_best(entry, roots)
    path = roots.results / str(entry["path"])
    if not path.is_file():
        return None
    if kind == "md_regex":
        return md_regex_value(path, entry)
    if kind == "json":
        return float(lookup_json(yaml.safe_load(path.read_text(encoding="utf-8")), entry["column"]))
    frame = pd.read_csv(path)
    if kind == "hash_identical":
        return hash_identical_value(frame, entry)
    if kind == "delta":
        return delta_value(frame, entry)
    if kind == "csv":
        return scalar_from_frame(frame, entry)
    raise DiffError(f"{entry['key']}: unknown type {kind!r}")


def flag_value(unit: str, dev: float | None, final: float | None) -> bool:
    """Whether a dev -> final change crosses the flag threshold for ``unit``."""
    if dev is None or final is None:
        return False
    if unit == "p":
        return (dev < P_THRESHOLD) != (final < P_THRESHOLD)
    if unit == "count":
        return dev != final
    threshold = FLAG_THRESHOLDS.get(unit)
    return threshold is not None and abs(final - dev) > threshold


def _is_missing(value: float | None) -> bool:
    """True when a value is absent (None or NaN)."""
    return value is None or (isinstance(value, float) and math.isnan(value))


def format_value(value: float | None, unit: str) -> str:
    """Format a value for the tables: 3 decimals, 1 for minutes, 0 for counts."""
    if _is_missing(value):
        return "pending"
    if unit == "min":
        return f"{value:.1f}"
    if unit == "count":
        return f"{value:.0f}"
    return f"{value:.3f}"


def format_delta(value: float | None, unit: str) -> str:
    """Format a signed delta with the same rounding as format_value."""
    if _is_missing(value):
        return ""
    if unit == "min":
        return f"{value:+.1f}"
    if unit == "count":
        return f"{value:+.0f}"
    return f"{value:+.3f}"


def build_rows(
    entries: list[dict[str, Any]], dev_roots: Roots, final_roots: Roots
) -> list[dict[str, Any]]:
    """Build one output row per entry with dev, final, delta and flag."""
    rows: list[dict[str, Any]] = []
    for entry in entries:
        dev = extract_value(entry, dev_roots)
        final = extract_value(entry, final_roots)
        delta = None if (dev is None or final is None) else final - dev
        rows.append(
            {
                "key": entry["key"],
                "claim": entry["claim"],
                "description": entry["description"],
                "rule": entry["rule"],
                "unit": entry["unit"],
                "dev": dev,
                "final": final,
                "delta": delta,
                "flag": "FLAG" if flag_value(entry["unit"], dev, final) else "",
                "quote_key": entry.get("final_key", ""),
            }
        )
    return rows


def write_csv(rows: list[dict[str, Any]], path: str | Path) -> None:
    """Write the flat diff table with the fixed column order."""
    data = [
        {
            "key": row["key"],
            "claim": row["claim"],
            "description": row["description"],
            "rule": row["rule"],
            "unit": row["unit"],
            "dev": format_value(row["dev"], row["unit"]),
            "final": format_value(row["final"], row["unit"]),
            "delta": format_delta(row["delta"], row["unit"]),
            "flag": row["flag"],
            "quote_key": row["quote_key"],
        }
        for row in rows
    ]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(data, columns=SUMMARY_COLUMNS).to_csv(path, index=False)


def _header_lines(cfg: dict[str, Any]) -> list[str]:
    """Describe what is compared and the final run settings."""
    settings = cfg.get("final_settings", {})
    return [
        "Every headline number of PAPER1_PLAN.md section 2 is compared between the",
        "development results (`results/`) and the final deterministic re-run",
        "(`results/final/`), using the registry `configs/diff_vs_dev.yaml`.",
        "",
        "Final run settings: "
        f"NFStream n_meters={settings.get('n_meters')}, "
        f"RF n_jobs={settings.get('rf_n_jobs')}, "
        f"{settings.get('window_rule')} window rule, "
        f"{settings.get('timeouts')} timeouts, "
        f"d2d {settings.get('d2d')}, "
        f"src_port {settings.get('src_port')}, "
        f"seeds {'/'.join(str(s) for s in settings.get('seeds', []))}, "
        f"cap {settings.get('cap_minutes')} min.",
        "",
        "Flags (`**FLAG**`): |delta| > 0.01 for f1/share, > 1.0 for minutes, any",
        "change for count; for p-values when the 0.05 significance decision changes.",
        'A missing final file is "pending" (the final run may still be running).',
        "",
    ]


def _table(rows: list[dict[str, Any]]) -> list[str]:
    """Render one claim section as a markdown table."""
    header = ["key", "description", "rule", "unit", "dev", "final", "delta", "flag", "quote"]
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join(["---"] * len(header)) + "|",
    ]
    for row in rows:
        flag = "**FLAG**" if row["flag"] else ""
        cells = [
            row["key"],
            row["description"],
            row["rule"],
            row["unit"],
            format_value(row["dev"], row["unit"]),
            format_value(row["final"], row["unit"]),
            format_delta(row["delta"], row["unit"]),
            flag,
            row["quote_key"],
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _start_section(rows: list[dict[str, Any]]) -> list[str]:
    """List every start-rule entry with the final export value the paper should quote."""
    by_key = {row["key"]: row for row in rows}
    lines = [
        "## Dev headlines that were not export-rule numbers",
        "",
        "These entries were measured under the development `start` window rule.  For the",
        "paper, quote the FINAL export value of the `quote key` where one is given; the",
        "start-rule context rows (rules table) have no export counterpart.",
        "",
        "| key | dev (start) | final export value to quote | quote key |",
        "|---|---|---|---|",
    ]
    for row in rows:
        if row["rule"] != "start":
            continue
        quote_key = row["quote_key"]
        if quote_key:
            quote = by_key.get(quote_key)
            value = format_value(quote["final"], quote["unit"]) if quote is not None else "?"
        else:
            quote_key = "(none)"
            value = "—"
        lines.append(
            f"| {row['key']} | {format_value(row['dev'], row['unit'])} | {value} | {quote_key} |"
        )
    return lines


def render_markdown(rows: list[dict[str, Any]], cfg: dict[str, Any]) -> str:
    """Render the full report: a header, one table per claim, then the start section."""
    lines = ["# Dev vs final diff of the paper headline numbers", ""]
    lines += _header_lines(cfg)
    for claim in CLAIM_ORDER:
        subset = [row for row in rows if row["claim"] == claim]
        if not subset:
            continue
        lines += [f"## {CLAIM_TITLES[claim]}", ""]
        lines += _table(subset)
        lines.append("")
    lines += _start_section(rows)
    return "\n".join(lines).rstrip("\n") + "\n"


def main() -> int:
    """CLI entry point for the dev-vs-final diff."""
    parser = argparse.ArgumentParser(
        description="Compare the paper headline numbers between dev and final results."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/diff_vs_dev.yaml",
        help="Path to the headline registry (default: configs/diff_vs_dev.yaml)",
    )
    args = parser.parse_args()

    cfg_path = Path(args.config).resolve()
    root = project_root(cfg_path)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    train_days = [str(day) for day in cfg["train_days"]]
    packet_column = str(cfg["packet_count_column"])
    dev_roots = Roots(
        results=resolve(root, cfg["results_root"]),
        flows=resolve(root, cfg["flows_root"]),
        train_days=train_days,
        packet_column=packet_column,
    )
    final_roots = Roots(
        results=resolve(root, cfg["final_results_root"]),
        flows=resolve(root, cfg["final_flows_root"]),
        train_days=train_days,
        packet_column=packet_column,
    )

    rows = build_rows(cfg["entries"], dev_roots, final_roots)
    csv_path = resolve(root, cfg["output"]["summary_csv"])
    md_path = resolve(root, cfg["output"]["report_md"])
    write_csv(rows, csv_path)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render_markdown(rows, cfg), encoding="utf-8")

    flagged = [row["key"] for row in rows if row["flag"]]
    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")
    print(f"{len(rows)} entries, {len(flagged)} flagged")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
