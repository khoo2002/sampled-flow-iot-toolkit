#!/usr/bin/env python3
"""Extract the seven-day packet window from ``pcaps.zip``.

This is the single command-line entry point for the extraction job.  The
reusable streaming/merging helpers live in :mod:`iotdrift.data.extract_window`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import shutil
import sys
from pathlib import Path

from iotdrift.config import load_config
from iotdrift.data import devices
from iotdrift.data.download import update_manifest_section
from iotdrift.data.extract_window import (
    merge_device_days,
    scan_pcaps_zip,
    sort_out_of_order_files,
    write_coverage_csv,
    write_summary_json,
)


def _outputs_exist(
    per_device_dir: Path,
    merged_days_dir: Path,
    summary_path: Path,
) -> bool:
    """Return ``True`` when any extraction output already exists."""
    if summary_path.exists():
        return True
    for directory in (per_device_dir, merged_days_dir):
        if directory.exists() and any(directory.rglob("*.pcapng")):
            return True
    return False


def _manifest_window_text(config, merged_info: dict[dt.date, dict[str, int]], stats) -> str:
    """Build the markdown text stored in the MANIFEST window section."""
    lines = [
        f"- Window: {config.window.dates()[0]} to {config.window.dates()[-1]} inclusive "
        f"({config.window.days} UTC days)",
        "- Method: streamed from pcaps.zip members with dpkt.pcapng.Reader; "
        "per-device per-day pcapng, then per-day merge in timestamp order with "
        "exact-duplicate removal",
        "- Format: pcapng, microsecond timestamps",
        f"- Extraction date: {dt.date.today().isoformat()}",
        f"- Packets scanned in pcaps.zip: {stats.total_scanned:,}",
    ]
    for device, n in sorted(stats.truncated_tail.items()):
        lines.append(
            f"- Note: the last packet block of {device} is truncated (capture ended "
            f"mid-write); {n} incomplete packet skipped, outside the window"
        )
    lines += [
        "",
        "| day | merged_total | duplicates_removed |",
        "|---|---:|---:|",
    ]
    for day in config.window.dates():
        info = merged_info.get(day, {})
        lines.append(
            f"| {day.isoformat()} | {info.get('merged_total', 0)} | "
            f"{info.get('duplicates_removed', 0)} |"
        )
    return "\n".join(lines)


def main() -> None:
    """CLI entry point for window extraction."""
    parser = argparse.ArgumentParser(description="Extract the 7-day window from pcaps.zip.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/data.yaml",
        help="Path to config file (default: configs/data.yaml)",
    )
    parser.add_argument(
        "--members",
        type=str,
        default=None,
        help="Filter to members matching this substring (for quick testing)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-extract even if output files already exist",
    )

    args = parser.parse_args()
    config = load_config(args.config)

    per_device_dir = Path(config.extraction["per_device_dir"])
    merged_days_dir = Path(config.extraction["merged_days_dir"])
    window_dir = config.paths.window_dir
    summary_path = window_dir / "summary.json"

    if _outputs_exist(per_device_dir, merged_days_dir, summary_path) and not args.force:
        print("already extracted, skipping (use --force to re-extract)")
        return 0

    if args.force:
        shutil.rmtree(per_device_dir, ignore_errors=True)
        shutil.rmtree(merged_days_dir, ignore_errors=True)
        summary_path.unlink(missing_ok=True)

    if not config.pcaps_zip.exists():
        print(
            f"missing {config.pcaps_zip}; download it into data/raw/unsw_iotraffic first",
            file=sys.stderr,
        )
        return 1

    print(
        f"Extracting {config.window.days}-day window "
        f"{config.window.dates()[0]}..{config.window.dates()[-1]} from {config.pcaps_zip.name}"
    )

    stats = scan_pcaps_zip(
        config.pcaps_zip,
        per_device_dir,
        config.window.start_ts,
        config.window.end_ts,
        members_filter=args.members,
    )

    coverage_csv = write_coverage_csv(stats.coverage, config.paths.coverage_csv)
    print(f"Wrote {coverage_csv}")

    sort_out_of_order_files(per_device_dir, stats.day_out_of_order)

    if config.extraction.get("merge_days", True):
        merged_paths, merged_info = merge_device_days(
            per_device_dir,
            merged_days_dir,
            config.window.dates(),
        )
        for path in merged_paths:
            print(f"  {path}")
    else:
        merged_info = {}

    summary_path = write_summary_json(
        config,
        stats.window_counts,
        merged_info,
        stats.out_of_order,
        stats.total_scanned,
        summary_path,
        truncated_tail=stats.truncated_tail,
    )
    print(f"Wrote {summary_path}")

    summary_csv = config.paths.unsw_iotraffic_dir / "device_pcap_summary.csv"
    if summary_csv.exists():
        devices.build_device_table(
            config.pcaps_zip,
            summary_csv,
            output_csv=config.paths.devices_csv,
        )
        print(f"Wrote {config.paths.devices_csv}")
    else:
        print(f"Skipping devices.csv ({summary_csv} missing)", file=sys.stderr)

    update_manifest_section(
        config.paths.manifest,
        _manifest_window_text(config, merged_info, stats),
    )
    print(f"Updated {config.paths.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
