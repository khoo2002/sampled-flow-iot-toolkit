#!/usr/bin/env python3
"""F2a -- the paper numbers registry (``paper/numbers.yaml`` -> a JSON file).

The registry in ``paper/numbers.yaml`` lists every number the paper text quotes,
one entry per stable key (schema = ``configs/diff_vs_dev.yaml`` plus ``round``,
optional ``percent`` and ``section``).  This script resolves every entry against
the results root (default ``results/final``), rounds the value, and writes a JSON
mapping ``key -> {value, raw, unit, source, filter, column, agg, extractor,
round, percent, section, description, note}`` plus a ``_meta`` block holding the
git commit, the timestamp and the results root (see configs/paper_numbers.yaml).

A missing source file or a filter that does not match exactly one row is an
ERROR: the run exits 1 and lists every failing key, because the registry must be
complete before the paper quotes it.  ``--allow-missing`` downgrades a missing
file / row to a warning, for development smoke runs only.

Extraction reuses ``scripts/diff_vs_dev.py`` (imported as a sibling module, the
same way ``scripts/bernoulli_report.py`` does) so the two registries cannot drift
apart.  The only extra extractor is ``summary_row``: it reads one of the
*formatted* columns (systematic / bernoulli / delta) of
``results/final/bernoulli_summary.csv``, keyed by the report's ``key`` column.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from iotdrift.provenance import git_commit


def _load_diff_vs_dev():
    """Import the sibling diff_vs_dev script (``scripts`` is not a package)."""
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    return importlib.import_module("diff_vs_dev")


# Reuse the diff_vs_dev extractors (and roots container) instead of copying them.
diff = _load_diff_vs_dev()

# Extractor types whose entry carries a single-row ``filter`` (so the output
# records the aggregation).  The others read one cell / one path directly.
SINGLE_AGGS = ("csv", "summary_row", "delta")
# diff_vs_dev.scalar_from_frame raises "found N" when a filter is not unique.
ROW_COUNT_RE = re.compile(r"found (\d+)")


class MissingError(ValueError):
    """The source file, or the filtered row, does not exist."""


class AmbiguousError(ValueError):
    """A filter matched more than one row (a spec bug)."""


class RegistryError(ValueError):
    """One or more registry keys could not be resolved; lists every key."""

    def __init__(self, problems: list[tuple[str, str]]) -> None:
        self.problems = list(problems)
        keys = ", ".join(key for key, _ in self.problems)
        super().__init__(f"unresolved registry keys: {keys}")


def entry_type(entry: dict[str, Any]) -> str:
    """The extractor type of an entry (``csv`` when omitted)."""
    return str(entry.get("type", "csv"))


def entry_source(entry: dict[str, Any]) -> str:
    """A human-readable source for the output (path, or a small description)."""
    kind = entry_type(entry)
    if kind == "flows_single_packet_share":
        return f"flows/rate{int(entry['rate'])}/<train_days>.parquet"
    if kind == "gru_minus_best":
        return f"{entry['stat_path']} + {entry['gru_path']}"
    return str(entry["path"])


def parse_summary_cell(text: Any) -> float | None:
    """One formatted bernoulli_summary.csv cell; ``""`` / ``pending`` maps to None."""
    stripped = str(text).strip()
    if stripped == "" or stripped.lower() == "pending":
        return None
    return float(stripped)


def summary_row_value(entry: dict[str, Any], roots: diff.Roots) -> float | None:
    """Value of a ``summary_row`` entry from the report's formatted columns."""
    path = roots.results / str(entry["path"])
    if not path.is_file():
        return None
    frame = pd.read_csv(path)
    rows = diff.match_rows(frame, entry.get("filter"))
    if len(rows) == 0:
        return None
    if len(rows) > 1:
        raise AmbiguousError(f"{entry['key']}: expected exactly 1 row, found {len(rows)}")
    return parse_summary_cell(rows.iloc[0][entry["column"]])


def extract_raw(entry: dict[str, Any], roots: diff.Roots) -> float:
    """Full-precision value for one entry, or raise MissingError / AmbiguousError."""
    if entry_type(entry) == "summary_row":
        raw = summary_row_value(entry, roots)
    else:
        try:
            raw = diff.extract_value(entry, roots)
        except diff.DiffError as exc:
            match = ROW_COUNT_RE.search(str(exc))
            found = int(match.group(1)) if match else 2
            raise (MissingError if found == 0 else AmbiguousError)(str(exc)) from exc
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        raise MissingError(f"{entry['key']}: no value")
    return float(raw)


def round_value(raw: float, entry: dict[str, Any]) -> float:
    """The quoted value: ``value * 100`` for percent entries, rounded to ``round``."""
    value = raw * 100.0 if entry.get("percent") else raw
    return round(value, int(entry.get("round", 0)))


def registry_row(entry: dict[str, Any], raw: float) -> dict[str, Any]:
    """The output record for one resolved entry."""
    kind = entry_type(entry)
    return {
        "value": round_value(raw, entry),
        "raw": raw,
        "unit": entry["unit"],
        "source": entry_source(entry),
        "filter": entry.get("filter"),
        "column": entry.get("column"),
        "agg": entry.get("agg", "single") if kind in SINGLE_AGGS else None,
        "extractor": kind,
        "round": int(entry.get("round", 0)),
        "percent": bool(entry.get("percent", False)),
        "section": entry["section"],
        "description": entry["description"],
        "note": entry.get("note", ""),
    }


def build_registry(
    entries: list[dict[str, Any]], roots: diff.Roots, allow_missing: bool = False
) -> tuple[dict[str, Any], list[str]]:
    """Resolve every entry; return ``(registry, missing_keys)``.

    An ambiguous filter always raises.  A missing file / row raises too, unless
    ``allow_missing`` is set -- then the key is reported and left out.
    """
    registry: dict[str, Any] = {}
    missing: list[str] = []
    problems: list[tuple[str, str]] = []
    for entry in entries:
        try:
            raw = extract_raw(entry, roots)
        except AmbiguousError as exc:
            problems.append((entry["key"], str(exc)))
            continue
        except MissingError as exc:
            missing.append(entry["key"])
            if not allow_missing:
                problems.append((entry["key"], str(exc)))
            continue
        registry[entry["key"]] = registry_row(entry, raw)
    if problems:
        raise RegistryError(problems)
    return registry, missing


def load_spec(path: str | Path) -> dict[str, Any]:
    """Load the registry YAML (entries + the flow extraction settings)."""
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def make_roots(spec: dict[str, Any], results_root: Path, flows_root: Path) -> diff.Roots:
    """Build the diff_vs_dev Roots for the registry.

    ``flows_root`` is the interim root (e.g. ``data/interim/final``); the 7-day
    TRAIN flow parquet files live under ``<flows_root>/flows/rate<N>/``.
    """
    return diff.Roots(
        results=results_root,
        flows=flows_root / "flows",
        train_days=[str(day) for day in spec.get("train_days", [])],
        packet_column=str(spec.get("packet_count_column", "packets")),
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for the paper numbers registry."""
    parser = argparse.ArgumentParser(description="Resolve the paper numbers registry.")
    parser.add_argument(
        "--config",
        default="configs/paper_numbers.yaml",
        help="Path to the registry config (default: configs/paper_numbers.yaml)",
    )
    parser.add_argument("--results-root", default=None, help="Override the results root")
    parser.add_argument("--flows-root", default=None, help="Override the interim flows root")
    parser.add_argument("--out-json", default=None, help="Override the output JSON path")
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Development smoke only: report missing keys instead of failing",
    )
    args = parser.parse_args(argv)

    config_path = Path(args.config).resolve()
    root = diff.project_root(config_path)
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}

    spec = load_spec(diff.resolve(root, cfg["spec"]))
    results_root = diff.resolve(root, args.results_root or cfg["results_root"])
    flows_root = diff.resolve(root, args.flows_root or cfg["flows_root"])
    out_json = diff.resolve(root, args.out_json or cfg["out_json"])

    roots = make_roots(spec, results_root, flows_root)
    try:
        registry, missing = build_registry(spec["entries"], roots, args.allow_missing)
    except RegistryError as exc:
        # ``reason`` already starts with the failing key (see extract_raw).
        for _, reason in exc.problems:
            print(f"ERROR {reason}", file=sys.stderr)
        print(f"{len(exc.problems)} unresolved registry keys", file=sys.stderr)
        return 1

    payload: dict[str, Any] = {
        "_meta": {
            "git_commit": git_commit(),
            "timestamp": datetime.now(UTC).isoformat(),
            "results_root": str(results_root),
        }
    }
    payload.update(registry)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"Wrote {out_json}")
    print(f"{len(registry)} keys resolved, {len(missing)} missing")
    if missing:
        print("missing: " + ", ".join(sorted(missing)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
