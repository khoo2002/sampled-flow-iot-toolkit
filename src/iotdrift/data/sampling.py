"""Deterministic 1-in-N packet sampling: systematic or Bernoulli.

Systematic count-based 1-in-N is what routers do for sampled NetFlow/IPFIX:
packet ``i`` (0-based within the merged day stream) is kept iff
``i % N == offset``.  Rate 1 therefore keeps every packet.

The Bernoulli option is the idealised router model the systematic rule is meant
to approximate: ONE uniform per packet, drawn from
``np.random.default_rng([seed, YYYYMMDD])`` (day ``"2016-11-18"`` -> ``20161118``),
and packet ``i`` is kept iff ``u_i < 1/N``.  Rate 1 keeps everything.  This is
the same keep rule as :func:`iotdrift.theory.coverage.attach_sampling_flags`.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

import dpkt
import numpy as np
from dpkt.pcapng import Reader

# Bernoulli uniforms are drawn from the generator in chunks this big and then
# consumed one per packet.  Drawing in chunks and drawing one at a time give the
# same stream, but the chunked form avoids a per-packet numpy call on a
# 600k-packet day and needs no extra pass over the file.
_BERNOULLI_CHUNK = 1 << 16


def _bernoulli_rng(seed: int, day: str) -> np.random.Generator:
    """Return the Bernoulli mask RNG: ``[seed, YYYYMMDD]`` as the seed."""
    return np.random.default_rng([int(seed), int(str(day).replace("-", ""))])


def bernoulli_keep(n_packets: int, n: int, seed: int, day: str) -> np.ndarray:
    """Return the Bernoulli(1/n) keep mask for a day's packet stream.

    One uniform per packet from ``np.random.default_rng([seed, YYYYMMDD])``;
    packet ``i`` is kept iff ``u_i < 1/n`` (rate 1 keeps everything).  Same keep
    rule as :func:`iotdrift.theory.coverage.attach_sampling_flags`.
    """
    return _bernoulli_rng(seed, day).random(int(n_packets)) < 1.0 / n


def systematic_sample(
    packets: Iterable[tuple[float, bytes]],
    n: int,
    offset: int = 0,
) -> Iterator[tuple[float, bytes]]:
    """Yield every ``n``-th packet from ``packets`` starting at ``offset``."""
    for i, (ts, buf) in enumerate(packets):
        if i % n == offset:
            yield ts, buf


def sample_pcap(
    in_path: str | Path,
    out_path: str | Path,
    n: int,
    offset: int = 0,
    mode: str = "systematic",
    seed: int = 0,
    day: str | None = None,
) -> tuple[int, int]:
    """Sample a pcapng file into a classic pcap file.

    ``mode`` is ``"systematic"`` (the default, keep ``i % n == offset``) or
    ``"bernoulli"`` (keep packet ``i`` iff ``u_i < 1/n``, one uniform per packet
    from ``np.random.default_rng([seed, YYYYMMDD])``; ``day`` is required).
    Returns ``(packets_in, packets_kept)``.  The output is always classic
    pcap with Ethernet linktype so NFStream and softflowd can both read it.
    """
    if mode not in ("systematic", "bernoulli"):
        raise ValueError(f"unknown sampling mode {mode!r}")
    if mode == "bernoulli" and day is None:
        raise ValueError("bernoulli sampling needs a day (YYYY-MM-DD)")

    in_path = Path(in_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    packets_in = 0
    packets_kept = 0
    rng = _bernoulli_rng(seed, day) if mode == "bernoulli" else None
    uniforms = np.empty(0)
    uniforms_pos = 0
    with in_path.open("rb") as handle:
        reader = Reader(handle)
        with out_path.open("wb") as out_handle:
            writer = dpkt.pcap.Writer(out_handle, linktype=1)
            try:
                for i, (ts, buf) in enumerate(reader):
                    packets_in += 1
                    if mode == "systematic":
                        keep = i % n == offset
                    else:
                        if uniforms_pos >= uniforms.size:
                            uniforms = rng.random(_BERNOULLI_CHUNK)
                            uniforms_pos = 0
                        keep = bool(uniforms[uniforms_pos] < 1.0 / n)
                        uniforms_pos += 1
                    if keep:
                        writer.writepkt(buf, ts=ts)
                        packets_kept += 1
            finally:
                writer.close()
    return packets_in, packets_kept
