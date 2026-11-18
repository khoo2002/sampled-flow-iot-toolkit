"""Tests for the Bernoulli 1-in-N sampling option (Task F0 part 2).

The systematic mode is compatibility-critical: ``sample_pcap(..., mode="systematic")``
must stay byte-identical to the pre-F0 loop (``i % n == offset``).  The Bernoulli
mode is the idealised router model: one uniform per packet from
``np.random.default_rng([seed, YYYYMMDD])`` and keep iff ``u < 1/n``, the same
keep rule as ``iotdrift.theory.coverage.attach_sampling_flags``.
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import dpkt
import numpy as np
import pytest
from dpkt.pcap import Reader
from dpkt.pcapng import Writer as PcapngWriter

from iotdrift.config import load_config
from iotdrift.data import sampling


def _pcapng_bytes(packets: list[tuple[float, bytes]]) -> bytes:
    """Build an in-memory pcapng file from ``(ts, buf)`` packets."""
    buffer = io.BytesIO()
    writer = PcapngWriter(buffer, snaplen=65535, linktype=1)
    for ts, buf in packets:
        writer.writepkt(buf, ts=ts)
    return buffer.getvalue()


def _packets(n: int) -> list[tuple[float, bytes]]:
    """Return ``n`` packets with distinct payloads (so a wrong rule cannot hide)."""
    return [(float(i), i.to_bytes(4, "little") + bytes([i % 251])) for i in range(n)]


def _sha256(path: Path) -> str:
    """Return the sha256 of a file, for byte-for-byte comparison."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _systematic_reference(in_path: Path, n: int, offset: int, out_path: Path) -> None:
    """The pre-F0 sample_pcap loop, kept here as the byte-identity reference."""
    with in_path.open("rb") as handle:
        reader = dpkt.pcapng.Reader(handle)
        with out_path.open("wb") as out_handle:
            writer = dpkt.pcap.Writer(out_handle, linktype=1)
            try:
                for i, (ts, buf) in enumerate(reader):
                    if i % n == offset:
                        writer.writepkt(buf, ts=ts)
            finally:
                writer.close()


def _write_pcapng(tmp_path: Path, packets: list[tuple[float, bytes]]) -> Path:
    """Write a pcapng file and return its path."""
    in_path = tmp_path / "in.pcapng"
    in_path.write_bytes(_pcapng_bytes(packets))
    return in_path


def test_systematic_output_is_byte_identical(tmp_path: Path) -> None:
    """mode="systematic" reproduces the old loop byte for byte (n = 1, 10, 100)."""
    packets = _packets(2000)
    in_path = _write_pcapng(tmp_path, packets)
    for n in (1, 10, 100):
        reference = tmp_path / f"ref_{n}.pcap"
        _systematic_reference(in_path, n, 0, reference)

        new = tmp_path / f"new_{n}.pcap"
        packets_in, packets_kept = sampling.sample_pcap(in_path, new, n, mode="systematic")

        assert packets_in == len(packets)
        assert packets_kept == len(packets[::n])
        assert _sha256(reference) == _sha256(new)


def test_bernoulli_is_deterministic_per_seed_and_day(tmp_path: Path) -> None:
    """The same (seed, day) gives the same file; another day gives another file."""
    in_path = _write_pcapng(tmp_path, _packets(500))
    first = tmp_path / "first.pcap"
    second = tmp_path / "second.pcap"
    other_day = tmp_path / "other_day.pcap"

    sampling.sample_pcap(in_path, first, 10, mode="bernoulli", seed=0, day="2016-11-18")
    sampling.sample_pcap(in_path, second, 10, mode="bernoulli", seed=0, day="2016-11-18")
    sampling.sample_pcap(in_path, other_day, 10, mode="bernoulli", seed=0, day="2016-11-19")

    assert _sha256(first) == _sha256(second)
    assert _sha256(first) != _sha256(other_day)


def test_bernoulli_rate_1_keeps_all(tmp_path: Path) -> None:
    """1-in-1 Bernoulli keeps every packet (u < 1 is always true)."""
    in_path = _write_pcapng(tmp_path, _packets(300))
    out = tmp_path / "out.pcap"

    packets_in, packets_kept = sampling.sample_pcap(
        in_path, out, 1, mode="bernoulli", seed=0, day="2016-11-18"
    )

    assert (packets_in, packets_kept) == (300, 300)


def test_bernoulli_kept_fraction_is_close_to_one_over_n(tmp_path: Path) -> None:
    """1-in-10 on 20000 packets keeps 0.1 +- 0.01 of them."""
    in_path = _write_pcapng(tmp_path, _packets(20000))
    out = tmp_path / "out.pcap"

    packets_in, packets_kept = sampling.sample_pcap(
        in_path, out, 10, mode="bernoulli", seed=0, day="2016-11-18"
    )

    assert packets_in == 20000
    assert abs(packets_kept / packets_in - 0.1) <= 0.01


def test_bernoulli_keep_mask_matches_documented_generator() -> None:
    """bernoulli_keep equals u < 1/n for np.random.default_rng([seed, YYYYMMDD])."""
    day = "2016-11-18"
    mask = sampling.bernoulli_keep(5000, 10, 0, day)
    expected = np.random.default_rng([0, int(day.replace("-", ""))]).random(5000) < 1.0 / 10
    assert np.array_equal(mask, expected)


def test_sample_pcap_bernoulli_matches_the_mask(tmp_path: Path) -> None:
    """The packets written by sample_pcap are exactly the kept mask positions."""
    packets = _packets(400)
    in_path = _write_pcapng(tmp_path, packets)
    out = tmp_path / "out.pcap"

    sampling.sample_pcap(in_path, out, 10, mode="bernoulli", seed=3, day="2016-11-18")
    mask = sampling.bernoulli_keep(len(packets), 10, 3, "2016-11-18")

    with out.open("rb") as handle:
        kept_ts = [ts for ts, _ in Reader(handle)]
    expected_ts = [ts for (ts, _), keep in zip(packets, mask, strict=True) if keep]
    assert kept_ts == expected_ts


def test_default_config_still_uses_systematic() -> None:
    """The shipped default config keeps the systematic mode (off by default)."""
    config = load_config()
    assert config.flows["sampling_mode"] == "systematic"
    assert config.flows["bernoulli_seed"] == 0


def test_bernoulli_without_day_or_unknown_mode_fails_loudly(tmp_path: Path) -> None:
    """A missing day or a typo raises instead of silently sampling wrongly."""
    in_path = _write_pcapng(tmp_path, _packets(10))
    out = tmp_path / "out.pcap"
    with pytest.raises(ValueError):
        sampling.sample_pcap(in_path, out, 10, mode="bernoulli")
    with pytest.raises(ValueError):
        sampling.sample_pcap(in_path, out, 10, mode="typo")
