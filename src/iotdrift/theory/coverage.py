"""Coverage theory for systematic 1-in-N packet sampling (Task P0-1).

No model is trained here.  The module turns the merged-day pcapng files into a
small packet table, maps every packet to the IoT device(s) at its endpoints,
and provides the closed-form and empirical coverage quantities the coverage-fit
script reports.  Every function is pure (a frame in, a frame or a number out),
so the toy tests can drive them directly.

Two sampling mechanisms are compared:

* systematic 1-in-N, which keeps packet ``i`` of the merged per-day stream when
  ``i % N == 0`` (same rule as :mod:`iotdrift.data.sampling`);
* an i.i.d. Bernoulli(1/N) mask, the idealised router model the systematic rule
  is meant to approximate.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from dpkt.pcapng import Reader

# One row per packet: the day file, the 0-based index inside it, the timestamp
# and the IoT device (or null) at each Ethernet endpoint.
PACKET_SCHEMA = pa.schema(
    [
        ("day", pa.string()),
        ("idx", pa.int64()),
        ("ts", pa.float64()),
        ("src_device", pa.string()),
        ("dst_device", pa.string()),
    ]
)


def build_packet_table(
    day_paths: Iterable[tuple[str, Path]],
    mac_to_device: Mapping[str, str],
    out_path: str | Path,
    chunk_size: int = 500_000,
) -> dict[str, int]:
    """Scan the day pcapng files once and write one row per packet.

    The reader, the packet order and the per-day index ``idx`` (0-based) are the
    same as :func:`iotdrift.data.sampling.sample_pcap`, so ``idx % N == 0``
    reproduces the systematic sampling exactly.  A packet shorter than an
    Ethernet header still consumes an ``idx`` but has no device endpoints.
    Rows are written in (day, idx) order, in chunks, to keep memory low.
    Returns the packet count per day.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    writer = pq.ParquetWriter(out_path, PACKET_SCHEMA, compression="snappy")
    try:
        for day, path in day_paths:
            n_day = 0
            chunk: dict[str, list] = _empty_chunk()
            with Path(path).open("rb") as handle:
                for i, (ts, buf) in enumerate(Reader(handle)):
                    n_day += 1
                    if len(buf) >= 14:
                        # Ethernet dst = bytes 0:6, src = bytes 6:12, lower-case.
                        src_device = mac_to_device.get(buf[6:12].hex(":"))
                        dst_device = mac_to_device.get(buf[0:6].hex(":"))
                    else:
                        src_device = dst_device = None
                    chunk["day"].append(day)
                    chunk["idx"].append(i)
                    chunk["ts"].append(float(ts))
                    chunk["src_device"].append(src_device)
                    chunk["dst_device"].append(dst_device)
                    if len(chunk["idx"]) >= chunk_size:
                        _write_chunk(writer, chunk)
                        chunk = _empty_chunk()
            _write_chunk(writer, chunk)
            counts[day] = n_day
    finally:
        writer.close()
    return counts


def _empty_chunk() -> dict[str, list]:
    """Return an empty buffer for one packet-table chunk."""
    return {key: [] for key in ("day", "idx", "ts", "src_device", "dst_device")}


def _write_chunk(writer: pq.ParquetWriter, chunk: dict[str, list]) -> None:
    """Write one buffered chunk to the parquet writer."""
    table = pa.table(
        {
            "day": pa.array(chunk["day"], type=pa.string()),
            "idx": pa.array(chunk["idx"], type=pa.int64()),
            "ts": pa.array(chunk["ts"], type=pa.float64()),
            "src_device": pa.array(chunk["src_device"], type=pa.string()),
            "dst_device": pa.array(chunk["dst_device"], type=pa.string()),
        },
        schema=PACKET_SCHEMA,
    )
    writer.write_table(table)


def packet_events(packets: pd.DataFrame) -> pd.DataFrame:
    """Explode the packet table into one row per (packet, IoT endpoint).

    A packet counts for the source device and for the destination device
    (owner decision R2: either endpoint).  A packet whose two endpoints are the
    same device produces a single row, and ``is_d2d`` is true when BOTH ends are
    IoT devices.  ``_pkt`` is the positional packet row, kept so a per-packet
    sampling flag can be looked up later.
    """
    packets = packets.reset_index(drop=True)
    src = packets["src_device"].to_numpy(dtype=object)
    dst = packets["dst_device"].to_numpy(dtype=object)
    src_has = packets["src_device"].notna().to_numpy()
    dst_has = packets["dst_device"].notna().to_numpy()
    same = packets["src_device"].eq(packets["dst_device"]).to_numpy()

    src_pos = np.flatnonzero(src_has)
    dst_pos = np.flatnonzero(dst_has & ~same)
    pos = np.concatenate([src_pos, dst_pos])
    device = np.concatenate([src[src_pos], dst[dst_pos]]).astype(object)
    is_d2d = np.concatenate([dst_has[src_pos], src_has[dst_pos]])

    return pd.DataFrame(
        {
            "day": packets["day"].to_numpy()[pos],
            "idx": packets["idx"].to_numpy()[pos],
            "ts": packets["ts"].to_numpy()[pos],
            "_pkt": pos,
            "device": device,
            "is_d2d": is_d2d,
        }
    )


def attach_sampling_flags(
    events: pd.DataFrame,
    n_packets: int,
    rates: Iterable[int],
    seed: int,
) -> pd.DataFrame:
    """Add the systematic and Bernoulli keep flags for every rate.

    Systematic keeps ``idx % N == 0``.  Bernoulli draws ONE uniform per packet
    (seeded with ``seed``) and shares it with every endpoint row of that packet,
    so a kept packet is seen by both of its endpoint devices.
    """
    events = events.copy()
    uniform = np.random.default_rng(seed).random(int(n_packets))
    events["u"] = uniform[events["_pkt"].to_numpy()]
    idx = events["idx"].to_numpy()
    for n in rates:
        events[f"sys{n}"] = idx % n == 0
        events[f"ber{n}"] = events["u"].to_numpy() < 1.0 / n
    return events


def packet_bins(ts_seconds: np.ndarray, t_minutes: float) -> np.ndarray:
    """Return the packet window index ``floor(ts*1000) // (T*60000)``.

    Packet timestamps are in seconds.  Flow start times are already in
    milliseconds and are binned by :func:`iotdrift.eval.windows.window_keys`;
    both use the same epoch and the same width, so the bins line up.
    """
    ms = np.floor(np.asarray(ts_seconds, dtype=float) * 1000.0).astype("int64")
    return ms // (int(t_minutes) * 60_000)


def pred_a(n_w: np.ndarray, n: int) -> np.ndarray:
    """Per-window probability that at least one of ``n_w`` packets is kept.

    With independent 1-in-N sampling every packet of the window is kept with
    probability ``1/N``, so the window is covered with ``1 - (1 - 1/N)**n_w``.
    """
    keep = 1.0 - 1.0 / n
    return 1.0 - np.power(keep, np.asarray(n_w, dtype=float))


def pred_a_coverage(n_w: np.ndarray, n: int) -> float:
    """Mean of :func:`pred_a` over the windows (predictor A)."""
    n_w = np.asarray(n_w, dtype=float)
    if n_w.size == 0:
        return float("nan")
    return float(np.mean(pred_a(n_w, n)))


def pred_b(lam: float, t_minutes: float, n: int) -> float:
    """Poisson-limit coverage ``1 - exp(-lambda * T * 60 / N)`` (predictor B)."""
    return float(1.0 - np.exp(-float(lam) * float(t_minutes) * 60.0 / n))


def tstar_b(lam: float, n: int) -> float:
    """Closed-form T* for predictor B: ``N * ln(10) / (lambda * 60)`` minutes."""
    lam = float(lam)
    if lam <= 0:
        return float("inf")
    return float(n * np.log(10.0) / (lam * 60.0))


def universe_packet_frame(
    events: pd.DataFrame,
    universe: pd.DataFrame,
    t_minutes: float,
    rates: Iterable[int],
    shift_ms: int = 0,
) -> pd.DataFrame:
    """Join the universe windows with their per-device packet statistics.

    Returns the universe rows plus ``n_w`` (packet events of the device in the
    window), ``sys{N}`` / ``ber{N}`` (is there a kept packet?) and the A
    prediction per rate.  A window with no packet event gets ``n_w = 0`` and no
    flag, which is the "a flow start with no attributable packet" case the
    report counts.

    ``shift_ms`` moves the packet window back in time by that many milliseconds
    (``n_w`` counted over ``[w_start - shift, w_end - shift)``).  The export-rule
    diagnostic uses it to line a window up with the packets that produce its
    exported flow; the default 0 is the plain window.
    """
    rates = list(rates)
    events = events.assign(device=events["device"].astype("category"))
    categories = events["device"].cat.categories
    codes = events["device"].cat.codes.to_numpy().astype("int64")

    ms = np.floor(events["ts"].to_numpy(dtype=float) * 1000.0).astype("int64")
    bins = (ms - int(shift_ms)) // (int(t_minutes) * 60_000)
    uni_bin = universe["bin"].to_numpy().astype("int64")
    uni_code = pd.Categorical(universe["device"], categories=categories).codes.astype("int64")

    # One compact integer key per (device, bin) so the aggregation is a single
    # pass of bincount instead of a string-keyed groupby.
    lo = int(min(bins.min(), uni_bin.min()))
    hi = int(max(bins.max(), uni_bin.max()))
    span = hi - lo + 1
    size = len(categories) * span
    key = codes * span + (bins - lo)
    n_w = np.bincount(key, minlength=size)

    flags: dict[str, np.ndarray] = {}
    for n in rates:
        for tag in ("sys", "ber"):
            kept = events[f"{tag}{n}"].to_numpy()
            flags[f"{tag}{n}"] = np.bincount(key[kept], minlength=size) > 0

    ukey = np.where(uni_code >= 0, uni_code * span + (uni_bin - lo), -1)
    valid = ukey >= 0
    out = universe[["device", "bin"]].reset_index(drop=True).copy()
    n_w_u = np.zeros(len(out), dtype="int64")
    n_w_u[valid] = n_w[ukey[valid]]
    out["n_w"] = n_w_u
    for n in rates:
        for tag in ("sys", "ber"):
            column = np.zeros(len(out), dtype=bool)
            column[valid] = flags[f"{tag}{n}"][ukey[valid]]
            out[f"{tag}{n}"] = column
        out[f"pred_A_{n}"] = pred_a(n_w_u, n)
    return out


def flow_coverage(universe: pd.DataFrame, preds: pd.DataFrame) -> float:
    """Share of universe windows that hold at least one rate-N flow.

    This is exactly ``score_windows(...)["coverage"]``: predictions outside the
    universe are dropped and a universe window without a prediction counts as a
    miss.
    """
    if len(universe) == 0:
        return 0.0
    keys = set(zip(preds["device"], preds["bin"], strict=True))
    covered = sum(
        (device, bin_) in keys
        for device, bin_ in zip(universe["device"], universe["bin"], strict=True)
    )
    return covered / len(universe)


def tstar_from_grid(
    t_grid: np.ndarray,
    coverage: np.ndarray,
    target: float = 0.9,
) -> tuple[float, str]:
    """Return ``(T*, flag)`` where the coverage curve first reaches ``target``.

    The crossing is linearly interpolated in ``log(T)`` between the two grid
    points that bracket it.  Flags: ``"<=1"`` when the first grid point already
    meets the target, ``"reached"`` on a real crossing and ``"not_reached"``
    (with ``T* = nan``) when the target is never reached.
    """
    t = np.asarray(t_grid, dtype=float)
    c = np.asarray(coverage, dtype=float)
    if c.size == 0:
        return float("nan"), "not_reached"
    if c[0] >= target:
        return 1.0, "<=1"
    for i in range(1, len(t)):
        if c[i] >= target:
            lo_c, hi_c = c[i - 1], c[i]
            if hi_c <= lo_c:
                return float(t[i]), "reached"
            frac = (target - lo_c) / (hi_c - lo_c)
            log_t = np.log(t[i - 1]) + frac * (np.log(t[i]) - np.log(t[i - 1]))
            return float(np.exp(log_t)), "reached"
    return float("nan"), "not_reached"
