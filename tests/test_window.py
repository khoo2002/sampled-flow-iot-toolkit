"""Tests for streaming pcaps.zip and extracting the packet window."""

from __future__ import annotations

import datetime as dt
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

from dpkt.pcapng import Reader, Writer

from iotdrift.config import load_config
from iotdrift.data import window
from iotdrift.data.extract_window import (
    extract_per_device_days,
    merge_device_days,
    scan_pcaps_zip,
    sort_out_of_order_files,
    write_summary_json,
)

START = dt.date(2016, 11, 18)
DAYS = 7
START_TS, END_TS = window.day_bounds(START, DAYS)


def _pcapng_bytes(packets: list[tuple[float, bytes]]) -> bytes:
    """Build an in-memory pcapng file (without closing the BytesIO)."""
    buffer = io.BytesIO()
    writer = Writer(buffer, snaplen=65535, linktype=1)
    for ts, buf in packets:
        writer.writepkt(buf, ts=ts)
    return buffer.getvalue()


def _make_zip(zip_path: Path, members: dict[str, bytes]) -> None:
    with zipfile.ZipFile(zip_path, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)


def _read_packets(path: Path) -> list[tuple[float, bytes]]:
    with path.open("rb") as handle:
        return list(Reader(handle))


def _config(tmp_path: Path):
    configs = tmp_path / "configs"
    configs.mkdir(exist_ok=True)
    config_path = configs / "data.yaml"
    config_path.write_text('window:\n  start: "2016-11-18"\n  days: 7\n', encoding="utf-8")
    return load_config(config_path)


def test_day_bounds_and_ts_to_day() -> None:
    assert START_TS == dt.datetime(2016, 11, 18, tzinfo=dt.UTC).timestamp()
    assert END_TS == dt.datetime(2016, 11, 25, tzinfo=dt.UTC).timestamp()
    assert window.ts_to_day(START_TS) == START
    assert window.ts_to_day(END_TS - 0.001) == dt.date(2016, 11, 24)


def test_iter_window_packets_filters_by_timestamp(tmp_path: Path) -> None:
    zip_path = tmp_path / "pcaps.zip"
    inside_a = [(START_TS + 1, b"\x01"), (START_TS + 2, b"\x02")]
    inside_b = [(END_TS - 1, b"\x03")]
    _make_zip(
        zip_path,
        {
            "pcaps/Alpha_000000000001.pcap": _pcapng_bytes([(START_TS - 10, b"\x00"), *inside_a]),
            "pcaps/Beta_000000000002.pcap": _pcapng_bytes([*inside_b, (END_TS + 10, b"\x04")]),
        },
    )

    packets = list(window.iter_window_packets(zip_path, START_TS, END_TS))
    assert len(packets) == 3
    assert {p.device_name for p in packets} == {"Alpha", "Beta"}
    assert all(START_TS <= p.ts < END_TS for p in packets)
    assert [p.mac_address for p in packets[:2]] == ["00:00:00:00:00:01"] * 2


def test_write_pcapng_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "out.pcapng"
    packets = [(1.5, b"\x01\x02"), (2.25, b"\x03")]
    window.write_pcapng(path, packets)
    assert _read_packets(path) == packets


def test_merge_unique_deduplicates_within_timestamp_group() -> None:
    first = [(1.0, b"a"), (1.0, b"a"), (1.0, b"b"), (2.0, b"c"), (2.0, b"c")]
    assert list(window.merge_unique([first])) == [
        (1.0, b"a"),
        (1.0, b"b"),
        (2.0, b"c"),
    ]


def test_merge_unique_bounded_buffer_keeps_duplicates_in_other_groups() -> None:
    # The bounded deduplicator only buffers the current timestamp, so the same
    # payload at a *different* timestamp must be kept.
    first = [(1.0, b"a"), (2.0, b"a")]
    assert list(window.merge_unique([first])) == [(1.0, b"a"), (2.0, b"a")]


def test_merge_unique_deduplicates_across_streams() -> None:
    first = [(1.0, b"a"), (1.0, b"b"), (2.0, b"c")]
    second = [(1.0, b"a")]
    merged = list(window.merge_unique([first, second]))
    assert merged == [(1.0, b"a"), (1.0, b"b"), (2.0, b"c")]


def test_extract_per_device_days_writes_one_file_per_day(tmp_path: Path) -> None:
    zip_path = tmp_path / "pcaps.zip"
    out_dir = tmp_path / "per_device"

    # Alpha: two days inside the window, one repeated packet, one packet outside.
    # Beta: one day inside the window.
    _make_zip(
        zip_path,
        {
            "pcaps/Alpha_000000000001.pcap": _pcapng_bytes(
                [
                    (START_TS - 5, b"\x00"),
                    (START_TS + 1, b"\x01"),
                    (START_TS + 1, b"\x01"),  # exact duplicate, kept per-device
                    (END_TS + 5, b"\x00"),
                    (START_TS + 86400, b"\x02"),
                ]
            ),
            "pcaps/Beta_000000000002.pcap": _pcapng_bytes([(START_TS + 3, b"\x03")]),
        },
    )

    counts = extract_per_device_days(zip_path, out_dir, START_TS, END_TS)

    day1 = dt.date(2016, 11, 18)
    day2 = dt.date(2016, 11, 19)
    assert counts[("Alpha", day1)] == 2
    assert counts[("Alpha", day2)] == 1
    assert counts[("Beta", day1)] == 1

    alpha_day1 = out_dir / "Alpha" / f"Alpha_{day1.isoformat()}.pcapng"
    alpha_day2 = out_dir / "Alpha" / f"Alpha_{day2.isoformat()}.pcapng"
    beta_day1 = out_dir / "Beta" / f"Beta_{day1.isoformat()}.pcapng"
    assert _read_packets(alpha_day1) == [(START_TS + 1, b"\x01"), (START_TS + 1, b"\x01")]
    assert _read_packets(alpha_day2) == [(START_TS + 86400, b"\x02")]
    assert _read_packets(beta_day1) == [(START_TS + 3, b"\x03")]


def test_scan_pcaps_zip_keep_days_filters_non_contiguous_days(tmp_path: Path) -> None:
    """Only the requested non-contiguous days are written, even far apart."""
    zip_path = tmp_path / "pcaps.zip"
    out_dir = tmp_path / "per_device"
    day_a = dt.date(2016, 12, 24)
    day_b = dt.date(2017, 4, 7)
    gap_day = dt.date(2017, 2, 1)
    ts_a = window.date_to_ts(day_a) + 10
    ts_b = window.date_to_ts(day_b) + 10
    ts_gap = window.date_to_ts(gap_day) + 10
    _make_zip(
        zip_path,
        {
            "pcaps/Alpha_000000000001.pcap": _pcapng_bytes(
                [(ts_a, b"\x01"), (ts_gap, b"\x02"), (ts_b, b"\x03")]
            ),
        },
    )

    counts = extract_per_device_days(
        zip_path,
        out_dir,
        window.date_to_ts(day_a),
        window.date_to_ts(day_b + dt.timedelta(days=1)),
        keep_days={day_a, day_b},
    )

    assert counts == Counter({("Alpha", day_a): 1, ("Alpha", day_b): 1})
    written = sorted(path.name for path in out_dir.rglob("*.pcapng"))
    assert written == [
        f"Alpha_{day_a.isoformat()}.pcapng",
        f"Alpha_{day_b.isoformat()}.pcapng",
    ]
    assert not (out_dir / "Alpha" / f"Alpha_{gap_day.isoformat()}.pcapng").exists()


def test_scan_pcaps_zip_coverage_counts_all_days(tmp_path: Path) -> None:
    zip_path = tmp_path / "pcaps.zip"
    out_dir = tmp_path / "per_device"
    _make_zip(
        zip_path,
        {
            "pcaps/Alpha_000000000001.pcap": _pcapng_bytes(
                [
                    (START_TS - 5, b"\x00"),  # 2016-11-17 (outside window)
                    (START_TS + 1, b"\x01"),  # 2016-11-18 (inside window)
                    (END_TS + 5, b"\x00"),  # 2016-11-25 (outside window)
                ]
            ),
        },
    )

    stats = scan_pcaps_zip(zip_path, out_dir, START_TS, END_TS)

    assert stats.coverage[("Alpha", "2016-11-17")] == 1
    assert stats.coverage[("Alpha", "2016-11-18")] == 1
    assert stats.coverage[("Alpha", "2016-11-25")] == 1
    assert stats.total_scanned == 3
    assert stats.window_counts[("Alpha", dt.date(2016, 11, 18))] == 1


def test_scan_pcaps_zip_tolerates_truncated_final_block(tmp_path: Path) -> None:
    # CanaryCamera's real trace ends with a half-written packet block.
    zip_path = tmp_path / "pcaps.zip"
    data = _pcapng_bytes([(START_TS + 1, b"\x01" * 60), (START_TS + 2, b"\x02" * 60)])
    _make_zip(zip_path, {"pcaps/Alpha_000000000001.pcap": data[:-20]})

    stats = scan_pcaps_zip(zip_path, tmp_path / "per_device", START_TS, END_TS)

    assert stats.total_scanned == 1  # the complete first packet only
    assert stats.truncated_tail["Alpha"] == 1


def test_merge_device_days_deduplicates_shared_packets(tmp_path: Path) -> None:
    per_device = tmp_path / "per_device"
    day = dt.date(2016, 11, 18)

    # Both devices record the same packet at START_TS + 1; it must appear once.
    window.write_pcapng(
        per_device / "Alpha" / f"Alpha_{day.isoformat()}.pcapng",
        [(START_TS + 1, b"shared"), (START_TS + 2, b"a")],
    )
    window.write_pcapng(
        per_device / "Beta" / f"Beta_{day.isoformat()}.pcapng",
        [(START_TS + 1, b"shared"), (START_TS + 3, b"b")],
    )

    merged, info = merge_device_days(per_device, tmp_path / "days", [day])
    assert len(merged) == 1
    packets = _read_packets(merged[0])
    assert packets == [
        (START_TS + 1, b"shared"),
        (START_TS + 2, b"a"),
        (START_TS + 3, b"b"),
    ]
    assert info[day]["duplicates_removed"] == 1
    assert info[day]["merged_total"] == 3


def test_sort_out_of_order_files_rewrites_sorted(tmp_path: Path) -> None:
    per_device = tmp_path / "per_device"
    day = dt.date(2016, 11, 18)
    path = per_device / "Alpha" / f"Alpha_{day.isoformat()}.pcapng"
    window.write_pcapng(path, [(START_TS + 2, b"b"), (START_TS + 1, b"a")])

    sort_out_of_order_files(per_device, {("Alpha", day)})

    assert _read_packets(path) == [(START_TS + 1, b"a"), (START_TS + 2, b"b")]


def test_write_summary_json_contains_per_day_counts(tmp_path: Path) -> None:
    config = _config(tmp_path)
    day = dt.date(2016, 11, 18)
    summary_path = tmp_path / "summary.json"

    write_summary_json(
        config,
        Counter({("Alpha", day): 2}),
        {day: {"duplicates_removed": 1, "merged_total": 1}},
        Counter({"Alpha": 1}),
        42,
        summary_path,
        truncated_tail=Counter({"Alpha": 1}),
    )

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["window"] == {"start": "2016-11-18", "end": "2016-11-25"}
    assert summary["days"]["2016-11-18"]["packets_per_device"]["Alpha"] == 2
    assert summary["days"]["2016-11-18"]["duplicates_removed"] == 1
    assert summary["days"]["2016-11-18"]["merged_total"] == 1
    assert summary["out_of_order"]["Alpha"] == 1
    assert summary["total_packets_scanned"] == 42
    assert summary["truncated_final_block"] == {"Alpha": 1}
    assert "timestamp" in summary
