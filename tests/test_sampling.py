"""Tests for systematic packet sampling and the pcapng-to-pcap round trip."""

from __future__ import annotations

import io
from pathlib import Path

from dpkt.pcap import Reader
from dpkt.pcapng import Writer

from iotdrift.data import sampling


def _pcapng_bytes(packets: list[tuple[float, bytes]]) -> bytes:
    """Build an in-memory pcapng file."""
    buffer = io.BytesIO()
    writer = Writer(buffer, snaplen=65535, linktype=1)
    for ts, buf in packets:
        writer.writepkt(buf, ts=ts)
    return buffer.getvalue()


def test_rate_1_keeps_all_packets() -> None:
    packets = [(float(i), bytes([i])) for i in range(25)]
    assert list(sampling.systematic_sample(packets, 1)) == packets


def test_rate_10_offset_0_keeps_every_tenth_packet() -> None:
    packets = [(float(i), bytes([i])) for i in range(95)]
    kept = list(sampling.systematic_sample(packets, 10, offset=0))
    assert [ts for ts, _ in kept] == [float(i) for i in range(0, 95, 10)]


def test_rate_10_offset_7_keeps_expected_indices() -> None:
    packets = [(float(i), bytes([i])) for i in range(95)]
    kept = list(sampling.systematic_sample(packets, 10, offset=7))
    assert [ts for ts, _ in kept] == [float(i) for i in range(7, 95, 10)]


def test_sample_pcap_writes_readable_classic_pcap(tmp_path: Path) -> None:
    in_path = tmp_path / "in.pcapng"
    out_path = tmp_path / "out.pcap"
    packets = [(float(i), bytes([i])) for i in range(20)]
    in_path.write_bytes(_pcapng_bytes(packets))

    packets_in, packets_kept = sampling.sample_pcap(in_path, out_path, 4)

    assert (packets_in, packets_kept) == (20, 5)
    with out_path.open("rb") as handle:
        assert list(Reader(handle)) == packets[::4]
