"""Explicit identifier blocklist applied before any model sees the data."""

from __future__ import annotations

import pandas as pd

# MAC addresses, IP addresses, flow ids and session ids are capture-specific
# identifiers.  They are kept in the parquet files for provenance but must
# never reach a model: a model could memorise endpoints instead of behaviour.
BLOCKED_PREFIXES = ("id_",)

# Rate-multiplied copies of the observed packet/byte counts.  They are exactly
# collinear with the observed columns (``*_scaled = count * rate``).
BLOCKED_SUFFIXES = ("_scaled",)

BLOCKED_COLUMNS = {
    # The label itself and the side used to derive it.
    "device",
    "label_side",
    # Exporter metadata: day and sampling rate describe the capture, not the flow.
    "day",
    "sampling_rate",
    # Absolute timestamps: a model should not key on when a flow happened.
    "flow_start_ms",
    "flow_end_ms",
    # The window id derived from the start time (Task F): same reason.
    "bin",
    "bidirectional_first_seen_ms",
    "bidirectional_last_seen_ms",
    "src2dst_first_seen_ms",
    "src2dst_last_seen_ms",
    "dst2src_first_seen_ms",
    "dst2src_last_seen_ms",
    # Near-identifier server names and certificate/expiration ids.  Kept as
    # data but excluded from this first baseline.
    "requested_server_name",
    "expiration_id",
    # VLAN/tunnel ids describe one capture's topology, not device behaviour.
    "vlan_id",
    "tunnel_id",
    # Raw endpoint identifiers (prefixed copies are caught by BLOCKED_PREFIXES).
    "src_ip",
    "dst_ip",
    "src_mac",
    "dst_mac",
    "src_oui",
    "dst_oui",
    # Generic row/id columns and TCP sequence/ack numbers are identifiers too.
    "id",
    "tcp_seq",
    "tcp_ack",
}


def is_blocked(col: str) -> bool:
    """Return ``True`` when ``col`` must not be used as a feature."""
    name = str(col)
    if name in BLOCKED_COLUMNS:
        return True
    if name.startswith(BLOCKED_PREFIXES):
        return True
    if name.endswith(BLOCKED_SUFFIXES):
        return True
    return False


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Return every non-blocked column in ``df``, in ``df`` column order."""
    return [column for column in df.columns if not is_blocked(column)]


def drop_identifiers(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with every blocked column removed."""
    blocked = [column for column in df.columns if is_blocked(column)]
    return df.drop(columns=blocked)


def assert_no_identifiers(columns: list[str] | pd.Index) -> None:
    """Raise ``ValueError`` when any column is blocked, listing the offenders."""
    offenders = [column for column in columns if is_blocked(column)]
    if offenders:
        raise ValueError(
            "identifier/blocked columns found in feature matrix: " + ", ".join(offenders)
        )
