"""Stream ``pcaps.zip`` and extract packets inside a time window.

Every trace in ``pcaps.zip`` is pcapng (despite the ``.pcap`` suffix on most
members).  We never unpack the 14 GB archive; instead we stream one member at
a time with :class:`dpkt.pcapng.Reader` and keep only packets whose timestamp
falls inside the configured window.
"""

from __future__ import annotations

import datetime as dt
import heapq
import zipfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from dpkt.pcapng import Reader, Writer

from iotdrift.data.devices import parse_pcap_member

MICROSECOND = 1_000_000


def date_to_ts(day: dt.date) -> float:
    """Return seconds since the Unix epoch for midnight UTC of ``day``."""
    return dt.datetime(day.year, day.month, day.day, tzinfo=dt.UTC).timestamp()


def day_bounds(start: dt.date, days: int) -> tuple[float, float]:
    """Return ``(start_ts, end_ts)`` for a window of ``days`` days."""
    return date_to_ts(start), date_to_ts(start + dt.timedelta(days=days))


def ts_to_day(ts: float) -> dt.date:
    """Return the UTC calendar day for a packet timestamp."""
    return dt.datetime.fromtimestamp(ts, tz=dt.UTC).date()


def normalise_ts(ts: float) -> float:
    """Round a timestamp to microseconds (pcapng's on-disk precision)."""
    return round(ts * MICROSECOND) / MICROSECOND


@dataclass(frozen=True)
class Packet:
    """A packet read from one device trace."""

    ts: float
    buf: bytes
    device_name: str
    mac_address: str


def iter_member_packets(
    zip_path: str | Path,
    member_name: str,
) -> Iterator[tuple[float, bytes]]:
    """Yield ``(ts, buf)`` for every packet in one ZIP member."""
    with zipfile.ZipFile(zip_path) as archive, archive.open(member_name) as handle:
        yield from Reader(handle)


def iter_window_packets(
    zip_path: str | Path,
    start_ts: float,
    end_ts: float,
) -> Iterator[Packet]:
    """Stream all pcap members and yield packets with ``start_ts <= ts < end_ts``."""
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            member = parse_pcap_member(info.filename)
            if member is None:
                continue
            with archive.open(info.filename) as handle:
                for ts, buf in Reader(handle):
                    if start_ts <= ts < end_ts:
                        yield Packet(
                            ts=ts,
                            buf=buf,
                            device_name=member.device_name,
                            mac_address=member.mac_address,
                        )


class PcapngWriter:
    """A tiny wrapper around :class:`dpkt.pcapng.Writer` for one output file."""

    def __init__(self, path: str | Path, linktype: int = 1) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # A large buffer: writes to /mnt/b go through the slow WSL file bridge,
        # and the default 8 KB buffer made the long-horizon extraction I/O-bound.
        self._handle = self.path.open("wb", buffering=4 * 1024 * 1024)
        self._writer = Writer(self._handle, snaplen=65535, linktype=linktype)
        self.count = 0

    def write(self, ts: float, buf: bytes) -> None:
        self._writer.writepkt(buf, ts=ts)
        self.count += 1

    def close(self) -> None:
        self._writer.close()
        self._handle.close()


def write_pcapng(
    path: str | Path,
    packets: Iterable[tuple[float, bytes]],
    linktype: int = 1,
) -> Path:
    """Write ``(ts, buf)`` packets to a pcapng file."""
    writer = PcapngWriter(path, linktype=linktype)
    for ts, buf in packets:
        writer.write(ts, buf)
    writer.close()
    return Path(path)


def iter_pcapng(path: str | Path) -> Iterator[tuple[float, bytes]]:
    """Yield ``(ts, buf)`` packets from a pcapng file."""
    with Path(path).open("rb") as handle:
        yield from Reader(handle)


def _dedupe_timestamp_groups(
    packets: Iterable[tuple[float, bytes]],
    duplicates: list[int] | None = None,
) -> Iterator[tuple[float, bytes]]:
    """Drop exact duplicate packets that share the same timestamp.

    The input must be sorted by timestamp.  Only the packets for the current
    timestamp are buffered, so memory use is proportional to one timestamp
    group rather than to the whole day.
    """
    current_ts: float | None = None
    seen: set[bytes] = set()
    for ts, buf in packets:
        ts = normalise_ts(ts)
        if ts != current_ts:
            current_ts = ts
            seen.clear()
        elif buf in seen:
            if duplicates is not None:
                duplicates[0] += 1
            continue
        seen.add(buf)
        yield ts, buf


def merge_unique(
    iterables: Iterable[Iterable[tuple[float, bytes]]],
) -> Iterator[tuple[float, bytes]]:
    """Merge sorted packet streams and drop exact duplicates.

    ``heapq.merge`` assumes every input is already sorted by timestamp, which
    is true for our pcapng traces.  Duplicates are only removed within a single
    timestamp group so the merge never buffers a whole day in memory.
    """
    merged = heapq.merge(*iterables, key=lambda item: item[0])
    yield from _dedupe_timestamp_groups(merged)


def merge_unique_counted(
    iterables: Iterable[Iterable[tuple[float, bytes]]],
) -> tuple[Iterator[tuple[float, bytes]], list[int]]:
    """Like :func:`merge_unique`, but also report how many packets were dropped.

    The returned iterator must be consumed before reading the final value of
    the one-element ``duplicates`` list.
    """
    merged = heapq.merge(*iterables, key=lambda item: item[0])
    duplicates = [0]
    return _dedupe_timestamp_groups(merged, duplicates), duplicates
