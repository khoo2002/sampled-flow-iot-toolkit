#!/usr/bin/env python3
"""Extract the long-horizon days from ``pcaps.zip`` and merge them per day.

One streaming pass over ``pcaps.zip`` writes per-device per-day pcapng files
for every day named in the ``long_horizon`` config section; packets on other
days are skipped.  The pass is followed by a per-day merge (all devices
combined, duplicate packets removed) using the same helpers as the Round 1
window extraction, then one summary JSON is written.

The run is resumable: a JSON marker in the per-device directory records the
pass statistics and the merge progress, so an interrupted run only repeats the
missing work.  Per-device files are kept on disk.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

from iotdrift.config import LongHorizon, load_config
from iotdrift.data import window
from iotdrift.data.extract_window import (
    merge_device_days,
    scan_pcaps_zip,
    sort_out_of_order_files,
)

# Marker written after the per-device pass.  It is a JSON file: besides marking
# the pass as done it holds the packet counts and merge progress, so a resume
# never has to read pcaps.zip again.
MARKER_NAME = "_DONE"


def _counter_to_json(counter: Counter) -> dict[str, dict[str, int]]:
    """Convert a ``(device, day)`` Counter to a nested JSON-serialisable dict."""
    result: dict[str, dict[str, int]] = {}
    for (device, day), packets in counter.items():
        result.setdefault(device, {})[day.isoformat()] = packets
    return result


def _day_bounds(days: list[dt.date]) -> tuple[float, float]:
    """Return ``(start_ts, end_ts)`` spanning the first to the last day."""
    return window.date_to_ts(days[0]), window.date_to_ts(days[-1] + dt.timedelta(days=1))


def _load_marker(marker: Path) -> dict | None:
    """Read the state marker, or ``None`` when the pass has not run yet."""
    if not marker.exists():
        return None
    return json.loads(marker.read_text(encoding="utf-8"))


def _save_marker(marker: Path, state: dict) -> None:
    """Write the state marker (creating its directory if needed)."""
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")


def _missing_merge_days(days: list[dt.date], merged_days_dir: Path) -> list[dt.date]:
    """Days whose merged pcapng file does not exist yet, in order."""
    return [day for day in days if not (merged_days_dir / f"{day.isoformat()}.pcapng").exists()]


def _write_summary(
    long_horizon: LongHorizon,
    state: dict,
    elapsed: dict[str, float | None],
    summary_path: Path,
) -> Path:
    """Write ``long.summary_json`` from the state marker."""
    packet_counts = state.get("packet_counts", {})
    merged = state.get("merged", {})
    days: dict[str, dict[str, object]] = {}
    for day in long_horizon.all_days():
        day_iso = day.isoformat()
        per_device = {
            device: counts[day_iso]
            for device, counts in sorted(packet_counts.items())
            if day_iso in counts
        }
        info = merged.get(day_iso, {"duplicates_removed": 0, "merged_total": 0})
        days[day_iso] = {
            "period": long_horizon.period_of(day),
            "packets_per_device": per_device,
            "duplicates_removed": info["duplicates_removed"],
            "merged_total": info["merged_total"],
        }

    all_days = long_horizon.all_days()
    summary: dict[str, object] = {
        "long_horizon": {
            "periods": {
                name: [day.isoformat() for day in period_days]
                for name, period_days in long_horizon.periods.items()
            },
            "start": all_days[0].isoformat(),
            "end": all_days[-1].isoformat(),
            "days": len(all_days),
        },
        "days": days,
        "out_of_order": state.get("out_of_order", {}),
        "total_packets_scanned": state.get("total_packets_scanned", 0),
        "truncated_final_block": state.get("truncated_final_block", {}),
        "elapsed_seconds": elapsed,
        "timestamp": dt.datetime.now(dt.UTC).isoformat(),
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary_path


def main() -> int:
    """CLI entry point for the long-horizon extraction."""
    parser = argparse.ArgumentParser(description="Extract the long-horizon days from pcaps.zip.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/data.yaml",
        help="Path to config file (default: configs/data.yaml)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Delete existing long-horizon outputs and extract again",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    long_horizon = config.long_horizon
    if long_horizon is None:
        print(f"{args.config} has no long_horizon section", file=sys.stderr)
        return 1

    days = long_horizon.all_days()
    per_device_dir = long_horizon.per_device_dir
    merged_days_dir = long_horizon.merged_days_dir
    summary_path = long_horizon.summary_json
    marker = per_device_dir / MARKER_NAME

    merged_all_exist = all((merged_days_dir / f"{day.isoformat()}.pcapng").exists() for day in days)
    if summary_path.exists() and merged_all_exist and not args.force:
        print("already extracted")
        return 0

    if args.force:
        shutil.rmtree(per_device_dir, ignore_errors=True)
        shutil.rmtree(merged_days_dir, ignore_errors=True)
        summary_path.unlink(missing_ok=True)

    if not config.pcaps_zip.exists():
        print(f"missing {config.pcaps_zip}; download it first", file=sys.stderr)
        return 1

    start_ts, end_ts = _day_bounds(days)
    started = time.monotonic()
    state = _load_marker(marker)
    per_device_seconds: float | None

    if state is None:
        print(f"Extracting {len(days)} long-horizon days from {config.pcaps_zip.name}")
        pass_start = time.monotonic()
        stats = scan_pcaps_zip(
            config.pcaps_zip,
            per_device_dir,
            start_ts,
            end_ts,
            keep_days=set(days),
        )
        per_device_seconds = time.monotonic() - pass_start
        sort_out_of_order_files(per_device_dir, stats.day_out_of_order)
        state = {
            "timestamp": dt.datetime.now(dt.UTC).isoformat(),
            "per_device_seconds": per_device_seconds,
            "total_packets_scanned": stats.total_scanned,
            "packet_counts": _counter_to_json(stats.window_counts),
            "out_of_order": dict(sorted(stats.out_of_order.items())),
            "truncated_final_block": dict(sorted(stats.truncated_tail.items())),
            "merged": {},
        }
        _save_marker(marker, state)
        print(f"Per-device pass finished in {per_device_seconds:.1f} s; wrote {marker}")
    else:
        per_device_seconds = state.get("per_device_seconds")
        print("Per-device pass already done; resuming")

    missing = _missing_merge_days(days, merged_days_dir)
    merge_seconds = 0.0
    if missing:
        print(f"Merging {len(missing)} missing day(s)")
        merge_start = time.monotonic()
        merged_paths, merged_info = merge_device_days(per_device_dir, merged_days_dir, missing)
        for path in merged_paths:
            print(f"  {path}")
        for merge_day, info in merged_info.items():
            state["merged"][merge_day.isoformat()] = info
        _save_marker(marker, state)
        merge_seconds = time.monotonic() - merge_start
    else:
        print("All merged day files already exist")

    elapsed: dict[str, float | None] = {
        "per_device": per_device_seconds,
        "merge": merge_seconds,
        "total": time.monotonic() - started,
    }
    _write_summary(long_horizon, state, elapsed, summary_path)
    print(f"Wrote {summary_path}")
    print(f"Total elapsed: {elapsed['total']:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
