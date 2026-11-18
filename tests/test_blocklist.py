"""Tests for the explicit identifier blocklist."""

from __future__ import annotations

import pandas as pd
import pytest

from iotdrift.features.blocklist import (
    assert_no_identifiers,
    drop_identifiers,
    feature_columns,
    is_blocked,
)


def test_every_blocked_category_is_recognised() -> None:
    blocked = [
        "device",
        "label_side",
        "day",
        "sampling_rate",
        "flow_start_ms",
        "flow_end_ms",
        "requested_server_name",
        "expiration_id",
        "vlan_id",
        "tunnel_id",
        "src_ip",
        "dst_ip",
        "src_mac",
        "dst_mac",
        "src_oui",
        "dst_oui",
        "id",
        "tcp_seq",
        "tcp_ack",
        "bidirectional_first_seen_ms",
        "bidirectional_last_seen_ms",
        "src2dst_first_seen_ms",
        "src2dst_last_seen_ms",
        "dst2src_first_seen_ms",
        "dst2src_last_seen_ms",
        "id_src_mac",
        "id_dst_mac",
        "id_src_ip",
        "id_dst_ip",
        "id_flow_id",
        "id_session",
        "packets_scaled",
        "bytes_scaled",
    ]
    assert all(is_blocked(column) for column in blocked)


def test_feature_columns_excludes_blocked_columns() -> None:
    frame = pd.DataFrame(
        columns=[
            "device",
            "packets",
            "protocol",
            "id_src_mac",
            "packets_scaled",
            "bytes",
        ]
    )
    assert feature_columns(frame) == ["packets", "protocol", "bytes"]


def test_drop_identifiers_keeps_allowed_columns() -> None:
    frame = pd.DataFrame({"packets": [1, 2], "id_src_mac": ["a", "b"], "day": ["x", "y"]})
    dropped = drop_identifiers(frame)
    assert list(dropped.columns) == ["packets"]


def test_assert_no_identifiers_raises_on_id_column() -> None:
    with pytest.raises(ValueError, match="id_src_mac"):
        assert_no_identifiers(["packets", "id_src_mac"])


def test_assert_no_identifiers_passes_clean_columns() -> None:
    assert_no_identifiers(["packets", "bytes", "protocol"])
