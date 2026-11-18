"""Extract the seven-day packet window from ``pcaps.zip``.

The primary output is one pcapng file per device and day::

    window/per_device/<DeviceName>/<DeviceName>_<YYYY-MM-DD>.pcapng

When ``merge_days`` is enabled, those files are merged into one pcapng file
per calendar day (all devices combined, duplicate packets removed)::

    window/days/<YYYY-MM-DD>.pcapng

The command-line entry point lives in ``scripts/extract_window.py``; this
module only provides the reusable building blocks.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import zipfile
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import dpkt
from dpkt.pcapng import Reader
from tqdm import tqdm

from iotdrift.config import Config
from iotdrift.data import window
from iotdrift.data.devices import parse_pcap_member


def _day_filename(device_name: str, day: dt.date) -> str:
    """Return the output filename for one device/day pair."""
    return f"{device_name}_{day.isoformat()}.pcapng"


@dataclass(frozen=True)
class ExtractionStats:
    """Counters produced by one streaming pass over ``pcaps.zip``."""

    window_counts: Counter[tuple[str, dt.date]]
    coverage: Counter[tuple[str, str]]
    out_of_order: Counter[str]
    day_out_of_order: set[tuple[str, dt.date]]
    total_scanned: int
    # Members whose last packet block is cut short (the capture ended mid-write).
    truncated_tail: Counter[str]


def scan_pcaps_zip(
    zip_path: str | Path,
    out_dir: str | Path,
    start_ts: float,
    end_ts: float,
    members_filter: str | None = None,
    keep_days: set[dt.date] | None = None,
) -> ExtractionStats:
    """Stream ``pcaps.zip`` and write one pcapng file per device and day.

    Every packet is counted for the day-coverage CSV (not just packets inside
    the window).  Packets inside the window are written to ``out_dir`` in the
    archive's original order; no per-device deduplication is attempted here.

    When ``keep_days`` is given, a packet is kept when its UTC day is in that
    set and the ``start_ts``/``end_ts`` check is skipped (callers still pass
    the min/max of the days so those bounds stay meaningful).  This lets the
    long-horizon extractor collect non-contiguous days in one pass.
    """
    zip_path = Path(zip_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    window_counts: Counter[tuple[str, dt.date]] = Counter()
    coverage: Counter[tuple[str, str]] = Counter()
    out_of_order: Counter[str] = Counter()
    day_out_of_order: set[tuple[str, dt.date]] = set()
    truncated_tail: Counter[str] = Counter()
    total_scanned = 0

    with zipfile.ZipFile(zip_path) as archive:
        members = [
            info for info in archive.infolist() if parse_pcap_member(info.filename) is not None
        ]

        for info in tqdm(members, desc="pcaps.zip", unit="member"):
            member = parse_pcap_member(info.filename)
            if member is None:
                continue
            if members_filter and members_filter not in member.device_name:
                continue

            writers: dict[dt.date, window.PcapngWriter] = {}
            prev_ts: float | None = None
            prev_by_day: dict[tuple[str, dt.date], float] = {}
            try:
                with archive.open(info.filename) as handle:
                    reader = Reader(handle)
                    if reader.datalink() != 1:
                        raise ValueError(
                            f"unsupported link type {reader.datalink()} in "
                            f"{info.filename}; expected Ethernet (1)"
                        )

                    try:
                        for ts, buf in tqdm(
                            reader,
                            desc=member.device_name,
                            unit="pkt",
                            leave=False,
                        ):
                            total_scanned += 1
                            if prev_ts is not None and ts < prev_ts:
                                out_of_order[member.device_name] += 1
                            prev_ts = ts

                            day = window.ts_to_day(ts)
                            coverage[(member.device_name, day.isoformat())] += 1

                            if keep_days is None:
                                if not (start_ts <= ts < end_ts):
                                    continue
                            elif day not in keep_days:
                                continue

                            key = (member.device_name, day)
                            normalised = window.normalise_ts(ts)
                            if prev_by_day.get(key) is not None and normalised < prev_by_day[key]:
                                day_out_of_order.add(key)
                            prev_by_day[key] = normalised

                            writer = writers.get(day)
                            if writer is None:
                                output_path = (
                                    out_dir
                                    / member.device_name
                                    / _day_filename(member.device_name, day)
                                )
                                writer = window.PcapngWriter(output_path)
                                writers[day] = writer
                            writer.write(ts, buf)
                            window_counts[key] += 1
                    except dpkt.NeedData:
                        # dpkt raises NeedData when a block is shorter than its
                        # header says. Accept this only for the final block of the
                        # file (a capture that stopped mid-write); anything else
                        # means corruption and must stop the run.
                        if handle.read(1):
                            raise
                        truncated_tail[member.device_name] += 1
            finally:
                for writer in writers.values():
                    writer.close()

    return ExtractionStats(
        window_counts=window_counts,
        coverage=coverage,
        out_of_order=out_of_order,
        day_out_of_order=day_out_of_order,
        total_scanned=total_scanned,
        truncated_tail=truncated_tail,
    )


def extract_per_device_days(
    zip_path: str | Path,
    out_dir: str | Path,
    start_ts: float,
    end_ts: float,
    members_filter: str | None = None,
    keep_days: set[dt.date] | None = None,
) -> Counter[tuple[str, dt.date]]:
    """Stream ``pcaps.zip`` and return the per-device per-day packet counts."""
    return scan_pcaps_zip(
        zip_path, out_dir, start_ts, end_ts, members_filter, keep_days
    ).window_counts


def sort_out_of_order_files(
    per_device_dir: str | Path,
    day_out_of_order: set[tuple[str, dt.date]],
) -> None:
    """Rewrite per-device per-day files that were observed out of order."""
    per_device_dir = Path(per_device_dir)
    for device, day in sorted(day_out_of_order):
        path = per_device_dir / device / _day_filename(device, day)
        if not path.exists():
            continue
        packets = list(window.iter_pcapng(path))
        packets.sort(key=lambda item: (item[0], item[1]))
        window.write_pcapng(path, packets)


def merge_device_days(
    per_device_dir: str | Path,
    out_dir: str | Path,
    days: Sequence[dt.date],
) -> tuple[list[Path], dict[dt.date, dict[str, int]]]:
    """Merge per-device per-day files into one deduplicated pcap per day.

    Returns the list of written day files and a per-day dictionary with
    ``duplicates_removed`` and ``merged_total``.  Inputs must already be
    sorted by timestamp; exact duplicates are removed with a bounded buffer
    that only holds packets sharing the current timestamp.
    """
    per_device_dir = Path(per_device_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    merged_info: dict[dt.date, dict[str, int]] = {}

    for day in days:
        inputs = sorted(per_device_dir.glob(f"*/{_day_filename('*', day)}"))
        if not inputs:
            continue

        output = out_dir / f"{day.isoformat()}.pcapng"
        output.parent.mkdir(parents=True, exist_ok=True)

        streams = [window.iter_pcapng(path) for path in inputs]
        packets, duplicates = window.merge_unique_counted(streams)
        writer = window.PcapngWriter(output)
        total = 0
        for ts, buf in packets:
            writer.write(ts, buf)
            total += 1
        writer.close()

        written.append(output)
        merged_info[day] = {
            "duplicates_removed": duplicates[0],
            "merged_total": total,
        }

    return written, merged_info


def write_coverage_csv(
    coverage: Counter[tuple[str, str]],
    coverage_csv: str | Path,
) -> Path:
    """Write the day-coverage CSV sorted by device and day."""
    coverage_csv = Path(coverage_csv)
    coverage_csv.parent.mkdir(parents=True, exist_ok=True)
    with coverage_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["device", "day", "packets"])
        for (device, day), packets in sorted(coverage.items()):
            writer.writerow([device, day, packets])
    return coverage_csv


def write_summary_json(
    config: Config,
    window_counts: Counter[tuple[str, dt.date]],
    merged_info: dict[dt.date, dict[str, int]],
    out_of_order: Counter[str],
    total_scanned: int,
    summary_path: str | Path,
    truncated_tail: Counter[str] | None = None,
) -> Path:
    """Write ``window_dir/summary.json``."""
    days: dict[str, dict[str, object]] = {}
    for day in config.window.dates():
        day_iso = day.isoformat()
        packets_per_device = {
            device: packets
            for (device, packet_day), packets in sorted(window_counts.items())
            if packet_day == day
        }
        merge = merged_info.get(day, {"duplicates_removed": 0, "merged_total": 0})
        days[day_iso] = {
            "packets_per_device": packets_per_device,
            "duplicates_removed": merge["duplicates_removed"],
            "merged_total": merge["merged_total"],
        }

    summary: dict[str, object] = {
        "window": {"start": str(config.window.start), "end": str(config.window.end)},
        "days": days,
        "out_of_order": dict(sorted(out_of_order.items())),
        "total_packets_scanned": total_scanned,
        "truncated_final_block": dict(sorted((truncated_tail or Counter()).items())),
        "timestamp": dt.datetime.now(dt.UTC).isoformat(),
    }
    summary_path = Path(summary_path)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary_path
