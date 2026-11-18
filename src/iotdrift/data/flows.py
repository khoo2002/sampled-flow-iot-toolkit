"""Export and tidy NFStream flow records for the sampled packet days.

Task C needs inter-arrival statistics, TCP flag counts and DNS/TLS server
names; NFStream computes all of them, while softflowd's NetFlow export does
not.  We therefore apply deterministic systematic 1-in-N packet sampling (the
kind routers use for sampled NetFlow/IPFIX) and aggregate the sampled stream
with NFStream.

Flow timeouts default to the fixed values (120 s idle / 1800 s active).  The
Task H ablation can instead scale them with the sampling rate N, capped so the
longest timeout stays usable (see ``configs/data.yaml``): ``scaled`` uses
``min(idle_s * N, idle_cap_s)`` and ``min(active_s * N, active_cap_s)``.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd

from iotdrift.data.labels import label_flow

_PS_DIRS = ("bidirectional", "src2dst", "dst2src")
_PS_STATS = ("min", "mean", "stddev", "max")
_TCP_FLAGS = ("syn", "cwr", "ece", "urg", "ack", "psh", "rst", "fin")

# NFStream column -> tidy column.  Same-name entries keep their name; the rest
# are renamed for readability.  vlan_id is intentionally dropped.
_FEATURE_RENAME: dict[str, str] = {
    "protocol": "protocol",
    "ip_version": "ip_version",
    "src_port": "src_port",
    "dst_port": "dst_port",
    "bidirectional_duration_ms": "duration_ms",
    "bidirectional_packets": "packets",
    "bidirectional_bytes": "bytes",
    "src2dst_packets": "src2dst_packets",
    "src2dst_bytes": "src2dst_bytes",
    "dst2src_packets": "dst2src_packets",
    "dst2src_bytes": "dst2src_bytes",
    "src2dst_duration_ms": "src2dst_duration_ms",
    "dst2src_duration_ms": "dst2src_duration_ms",
}
for _direction in _PS_DIRS:
    for _stat in _PS_STATS:
        _FEATURE_RENAME[f"{_direction}_{_stat}_ps"] = f"{_direction}_{_stat}_ps"
    for _stat in _PS_STATS:
        _FEATURE_RENAME[f"{_direction}_{_stat}_piat_ms"] = f"{_direction}_{_stat}_piat_ms"
    for _flag in _TCP_FLAGS:
        _FEATURE_RENAME[f"{_direction}_{_flag}_packets"] = f"{_direction}_{_flag}_packets"
for _column in (
    "application_name",
    "application_category_name",
    "requested_server_name",
    "expiration_id",
):
    _FEATURE_RENAME[_column] = _column

_TIME_RENAME = {
    "bidirectional_first_seen_ms": "flow_start_ms",
    "bidirectional_last_seen_ms": "flow_end_ms",
}

_ID_RENAME = {
    "src_mac": "id_src_mac",
    "dst_mac": "id_dst_mac",
    "src_ip": "id_src_ip",
    "dst_ip": "id_dst_ip",
}

_RENAME = {**_FEATURE_RENAME, **_TIME_RENAME, **_ID_RENAME}

_FEATURE_ORDER = list(_FEATURE_RENAME.values())
_TIME_ORDER = ["flow_start_ms", "flow_end_ms"]
_SCALED_ORDER = [
    "packets_scaled",
    "bytes_scaled",
    "src2dst_packets_scaled",
    "src2dst_bytes_scaled",
    "dst2src_packets_scaled",
    "dst2src_bytes_scaled",
]
_ID_ORDER = ["id_src_mac", "id_dst_mac", "id_src_ip", "id_dst_ip", "id_flow_id", "id_session"]
_COLUMN_ORDER = [
    "device",
    "day",
    "sampling_rate",
    *_TIME_ORDER,
    "label_side",
    *_FEATURE_ORDER,
    *_SCALED_ORDER,
    *_ID_ORDER,
]

# Sort key for canonicalising a flow table before hashing it.  ``id_flow_id`` is
# deliberately excluded: it is a running index that only depends on row order,
# so two tables holding the same flows in a different order canonicalise equal.
CANONICAL_SORT_COLUMNS = [
    "flow_start_ms",
    "flow_end_ms",
    "id_src_ip",
    "id_dst_ip",
    "src_port",
    "dst_port",
    "protocol",
    "packets",
    "bytes",
]


def canonical_flow_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return ``df`` with ``id_flow_id`` dropped and a stable sort applied.

    Two tables with the same flows in a different row order canonicalise to the
    same frame, so their hashes match (Task J-b determinism check).
    """
    frame = df.drop(columns=["id_flow_id"], errors="ignore")
    return frame.sort_values(CANONICAL_SORT_COLUMNS, kind="mergesort").reset_index(drop=True)


def flow_table_hash(df: pd.DataFrame) -> str:
    """Return a sha1 over the per-row hashes of the canonicalised flow table."""
    frame = canonical_flow_frame(df)
    row_hashes = pd.util.hash_pandas_object(frame, index=False)
    return hashlib.sha1(row_hashes.to_numpy().tobytes()).hexdigest()


def flow_timeouts(
    rate: int,
    idle_s: int,
    active_s: int,
    mode: str,
    idle_cap_s: int,
    active_cap_s: int,
) -> tuple[int, int]:
    """Return the ``(idle, active)`` NFStream timeouts in seconds for a rate.

    ``fixed`` keeps the base timeouts, ``scaled`` multiplies them by ``rate``
    and caps the result.  Any other mode raises ``ValueError`` so a typo in the
    config fails loudly instead of silently using the wrong timeouts.
    """
    if mode == "fixed":
        return int(idle_s), int(active_s)
    if mode == "scaled":
        return (
            min(int(idle_s) * int(rate), int(idle_cap_s)),
            min(int(active_s) * int(rate), int(active_cap_s)),
        )
    raise ValueError(f"unknown timeout mode {mode!r}")


def export_flows(
    pcap_path: str | Path,
    cfg: Any,
    rate: int = 1,
    timeout_mode: str | None = None,
    n_meters: int | None = None,
) -> pd.DataFrame:
    """Run NFStream on ``pcap_path`` and return the raw flow DataFrame.

    ``rate`` is the sampling denominator and ``timeout_mode`` the Task H mode
    (``None`` means the ``flows`` config value, which defaults to ``fixed``).
    ``n_meters`` overrides the ``flows.n_meters`` config value: 0 (the default)
    lets NFStream pick the number of meters, exactly the historical behaviour,
    and 1 pins it to a single meter (Task J-b).  With ``fixed`` timeouts and
    ``n_meters=0`` the NFStreamer arguments are unchanged from Round 2.
    """
    import nfstream

    flows_cfg = cfg.flows
    mode = timeout_mode if timeout_mode is not None else flows_cfg.get("timeout_mode", "fixed")
    idle_timeout, active_timeout = flow_timeouts(
        rate,
        int(flows_cfg["idle_timeout_s"]),
        int(flows_cfg["active_timeout_s"]),
        mode,
        int(flows_cfg.get("idle_timeout_cap_s", 3600)),
        int(flows_cfg.get("active_timeout_cap_s", 7200)),
    )
    meters = int(flows_cfg.get("n_meters", 0)) if n_meters is None else int(n_meters)
    streamer = nfstream.NFStreamer(
        source=str(pcap_path),
        decode_tunnels=True,
        idle_timeout=idle_timeout,
        active_timeout=active_timeout,
        accounting_mode=1,
        n_dissections=int(flows_cfg["n_dissections"]),
        statistical_analysis=True,
        splt_analysis=0,
        n_meters=meters,
    )
    return streamer.to_pandas(columns_to_anonymize=[])


def _session_id(row: pd.Series, day: str) -> str:
    """Hash the direction-normalised 5-tuple plus device and day."""
    pairs = sorted(
        [
            (row["id_src_ip"], int(row["src_port"])),
            (row["id_dst_ip"], int(row["dst_port"])),
        ]
    )
    raw = "|".join(
        [
            str(pairs[0][0]),
            str(pairs[0][1]),
            str(pairs[1][0]),
            str(pairs[1][1]),
            str(row["protocol"]),
            str(row["device"]),
            day,
        ]
    )
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def tidy_flows(
    df: pd.DataFrame,
    mac_to_device: dict[str, str],
    day: str,
    rate: int,
) -> pd.DataFrame:
    """Rename, label and scale a raw NFStream DataFrame.

    Rows whose endpoints are both unknown (not IoT devices) are dropped.
    ``day`` is a ``YYYY-MM-DD`` string and ``rate`` the sampling denominator.
    """
    frame = df.rename(columns=_RENAME)
    frame = frame[[*_TIME_ORDER, *_FEATURE_ORDER, *_ID_RENAME.values()]].copy()

    frame["id_src_mac"] = frame["id_src_mac"].astype(str).str.strip().str.lower()
    frame["id_dst_mac"] = frame["id_dst_mac"].astype(str).str.strip().str.lower()

    if frame.empty:
        return pd.DataFrame(columns=_COLUMN_ORDER)

    labels = [
        label_flow(src, dst, mac_to_device)
        for src, dst in zip(frame["id_src_mac"], frame["id_dst_mac"], strict=True)
    ]
    frame["device"] = [device for device, _ in labels]
    frame["label_side"] = [side for _, side in labels]
    frame = frame[frame["device"].notna()].reset_index(drop=True)

    if frame.empty:
        return pd.DataFrame(columns=_COLUMN_ORDER)

    frame["day"] = day
    frame["sampling_rate"] = int(rate)

    frame["packets_scaled"] = frame["packets"] * rate
    frame["bytes_scaled"] = frame["bytes"] * rate
    frame["src2dst_packets_scaled"] = frame["src2dst_packets"] * rate
    frame["src2dst_bytes_scaled"] = frame["src2dst_bytes"] * rate
    frame["dst2src_packets_scaled"] = frame["dst2src_packets"] * rate
    frame["dst2src_bytes_scaled"] = frame["dst2src_bytes"] * rate

    frame["id_flow_id"] = [f"{day}-r{rate}-{i}" for i in range(len(frame))]
    frame["id_session"] = frame.apply(_session_id, axis=1, args=(day,))

    return frame[_COLUMN_ORDER]
