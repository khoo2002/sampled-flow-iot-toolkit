"""Conversation group ids for leakage-safe chronological splits."""

from __future__ import annotations

import hashlib

import pandas as pd


def _endpoint_key(ip: pd.Series, port: pd.Series) -> pd.Series:
    """Combine an ip and port into one sortable string (port zero-padded)."""
    return ip.astype(str) + "|" + port.astype(int).astype(str).str.zfill(5)


def conversation_key(df: pd.DataFrame) -> pd.Series:
    """Return a 16-hex-char conversation key per flow row.

    The key is the first 16 hex chars of the sha1 of the direction-normalised
    5-tuple plus device, WITHOUT the day.  The two ``(ip, port)`` endpoint
    pairs are sorted, so the same conversation seen from either direction gets
    the same key; omitting the day lets a conversation cut by flow timeouts
    stay in one key across days.
    """
    endpoint_a = _endpoint_key(df["id_src_ip"], df["src_port"])
    endpoint_b = _endpoint_key(df["id_dst_ip"], df["dst_port"])
    # Put the smaller endpoint string first. (A plain element-wise comparison;
    # DataFrame.min(axis=1) on strings is very slow on large frames.)
    a_first = endpoint_a <= endpoint_b
    first = endpoint_a.where(a_first, endpoint_b)
    second = endpoint_b.where(a_first, endpoint_a)

    raw = first + "|" + second + "|" + df["protocol"].astype(str) + "|" + df["device"].astype(str)
    return raw.map(lambda value: hashlib.sha1(value.encode("utf-8")).hexdigest()[:16])


def session_id(df: pd.DataFrame, gap_s: int) -> pd.Series:
    """Return a session id per flow row, aligned with ``df.index``.

    Within each ``conversation_key`` rows are ordered by ``flow_start_ms``.  A
    row starts a new session when its start is more than ``gap_s`` seconds
    after the largest ``flow_end_ms`` seen so far in that conversation (running
    max, so overlapping flows stay together).  Session ids look like
    ``<conversation_key>-<session_number>``.
    """
    gap_ms = gap_s * 1000
    frame = pd.DataFrame(
        {
            "conversation_key": conversation_key(df),
            "flow_start_ms": df["flow_start_ms"],
            "flow_end_ms": df["flow_end_ms"],
        },
        index=df.index,
    )
    frame = frame.sort_values(["conversation_key", "flow_start_ms"], kind="mergesort")

    frame["max_end"] = frame.groupby("conversation_key")["flow_end_ms"].cummax()
    prev_max_end = frame.groupby("conversation_key")["max_end"].shift(1)
    frame["is_new_session"] = prev_max_end.isna() | (frame["flow_start_ms"] > prev_max_end + gap_ms)
    session_number = frame.groupby("conversation_key")["is_new_session"].cumsum()

    return (frame["conversation_key"] + "-" + session_number.astype(int).astype(str)).reindex(
        df.index
    )
