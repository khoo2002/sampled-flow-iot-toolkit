"""Tests for NFStream flow tidying and the small end-to-end export."""

from __future__ import annotations

import socket
from pathlib import Path
from types import SimpleNamespace

import dpkt
import pandas as pd
import pytest

from iotdrift.data import flows

DEVICE_A = "aa:bb:cc:dd:ee:ff"
DEVICE_B = "11:22:33:44:55:66"
GATEWAY = "02:00:00:00:00:01"


def _make_frame(rows: list[dict]) -> pd.DataFrame:
    """Build a DataFrame with every NFStream column tidy_flows expects."""
    columns = list(flows._TIME_RENAME) + list(flows._FEATURE_RENAME) + list(flows._ID_RENAME)
    defaults: dict = {column: 0 for column in columns}
    defaults.update(
        {
            "protocol": 6,
            "ip_version": 4,
            "application_name": "Unknown",
            "application_category_name": "Unknown",
            "requested_server_name": None,
            "src_mac": GATEWAY,
            "dst_mac": GATEWAY,
            "src_ip": "10.0.0.1",
            "dst_ip": "8.8.8.8",
        }
    )
    return pd.DataFrame([{**defaults, **row} for row in rows], columns=columns)


def test_flow_timeouts_fixed_ignores_rate() -> None:
    """Fixed mode returns the base timeouts for every rate."""
    for rate in (1, 10, 100, 1000):
        assert flows.flow_timeouts(rate, 120, 1800, "fixed", 3600, 7200) == (120, 1800)


def test_flow_timeouts_scaled_at_one_equals_fixed() -> None:
    """Scaling by 1 is a no-op, so both modes agree at rate 1."""
    assert flows.flow_timeouts(1, 120, 1800, "scaled", 3600, 7200) == (120, 1800)


def test_flow_timeouts_scaled_at_ten() -> None:
    """Idle scales below its cap, active hits its cap (1800 x 10 > 7200)."""
    assert flows.flow_timeouts(10, 120, 1800, "scaled", 3600, 7200) == (1200, 7200)


def test_flow_timeouts_scaled_at_thousand_hits_caps() -> None:
    """At 1:1000 both products exceed their caps, so both are capped."""
    assert flows.flow_timeouts(1000, 120, 1800, "scaled", 3600, 7200) == (3600, 7200)


def test_flow_timeouts_unknown_mode_raises() -> None:
    """A typo in the mode fails loudly instead of using wrong timeouts."""
    with pytest.raises(ValueError):
        flows.flow_timeouts(1, 120, 1800, "bogus", 3600, 7200)


def test_tidy_drops_unlabelled_rows_and_adds_labels() -> None:
    macs = {DEVICE_A: "Alpha"}
    frame = _make_frame(
        [
            {"src_mac": DEVICE_A, "dst_mac": GATEWAY},
            {"src_mac": GATEWAY, "dst_mac": "02:00:00:00:00:02"},
        ]
    )

    tidy = flows.tidy_flows(frame, macs, "2016-11-18", 10)

    assert len(tidy) == 1
    assert tidy.iloc[0]["device"] == "Alpha"
    assert tidy.iloc[0]["label_side"] == "src"
    assert tidy.iloc[0]["day"] == "2016-11-18"
    assert tidy.iloc[0]["sampling_rate"] == 10


def test_tidy_scaled_columns_equal_observed_times_rate() -> None:
    macs = {DEVICE_A: "Alpha"}
    frame = _make_frame(
        [
            {
                "src_mac": DEVICE_A,
                "dst_mac": GATEWAY,
                "bidirectional_packets": 5,
                "bidirectional_bytes": 100,
                "src2dst_packets": 3,
                "src2dst_bytes": 60,
                "dst2src_packets": 2,
                "dst2src_bytes": 40,
            }
        ]
    )

    tidy = flows.tidy_flows(frame, macs, "2016-11-18", 100).iloc[0]

    assert tidy["packets"] == 5
    assert tidy["packets_scaled"] == 500
    assert tidy["bytes_scaled"] == 10_000
    assert tidy["src2dst_packets_scaled"] == 300
    assert tidy["src2dst_bytes_scaled"] == 6_000
    assert tidy["dst2src_packets_scaled"] == 200
    assert tidy["dst2src_bytes_scaled"] == 4_000


def test_tidy_identifier_columns_are_prefixed_and_last() -> None:
    macs = {DEVICE_A: "Alpha"}
    frame = _make_frame([{"src_mac": DEVICE_A, "dst_mac": GATEWAY}])

    tidy = flows.tidy_flows(frame, macs, "2016-11-18", 10)

    assert list(tidy.columns[-6:]) == [
        "id_src_mac",
        "id_dst_mac",
        "id_src_ip",
        "id_dst_ip",
        "id_flow_id",
        "id_session",
    ]
    assert all(column.startswith("id_") for column in tidy.columns[-6:])


def test_tidy_column_order_rule_holds() -> None:
    macs = {DEVICE_A: "Alpha"}
    frame = _make_frame([{"src_mac": DEVICE_A, "dst_mac": GATEWAY}])

    tidy = flows.tidy_flows(frame, macs, "2016-11-18", 10)

    assert list(tidy.columns[:5]) == [
        "device",
        "day",
        "sampling_rate",
        "flow_start_ms",
        "flow_end_ms",
    ]


def test_tidy_id_session_identical_for_both_directions() -> None:
    macs = {DEVICE_A: "Alpha"}
    frame = _make_frame(
        [
            {
                "src_mac": DEVICE_A,
                "dst_mac": GATEWAY,
                "src_ip": "10.0.0.1",
                "dst_ip": "8.8.8.8",
                "src_port": 1234,
                "dst_port": 443,
            },
            {
                "src_mac": GATEWAY,
                "dst_mac": DEVICE_A,
                "src_ip": "8.8.8.8",
                "dst_ip": "10.0.0.1",
                "src_port": 443,
                "dst_port": 1234,
            },
        ]
    )

    tidy = flows.tidy_flows(frame, macs, "2016-11-18", 10)

    assert tidy.iloc[0]["id_session"] == tidy.iloc[1]["id_session"]
    assert len(tidy.iloc[0]["id_session"]) == 16


def _write_tiny_pcap(path: Path) -> None:
    """Write a few TCP/UDP Ethernet packets between a device and the gateway."""
    with path.open("wb") as handle:
        writer = dpkt.pcap.Writer(handle, linktype=1)
        for i in range(6):
            eth = dpkt.ethernet.Ethernet(
                src=bytes.fromhex("aabbccddeeff"),
                dst=bytes.fromhex("020000000001"),
                type=dpkt.ethernet.ETH_TYPE_IP,
            )
            ip = dpkt.ip.IP(
                src=socket.inet_aton("10.0.0.1"),
                dst=socket.inet_aton("8.8.8.8"),
                p=dpkt.ip.IP_PROTO_TCP,
            )
            tcp = dpkt.tcp.TCP(
                sport=12345,
                dport=443,
                flags=dpkt.tcp.TH_SYN if i == 0 else dpkt.tcp.TH_ACK,
                seq=1000 + i,
                win=8192,
            )
            ip.data = tcp
            ip.len = len(ip)
            eth.data = ip
            writer.writepkt(eth.pack(), ts=1000.0 + i * 0.1)
        for i in range(4):
            eth = dpkt.ethernet.Ethernet(
                src=bytes.fromhex("aabbccddeeff"),
                dst=bytes.fromhex("020000000001"),
                type=dpkt.ethernet.ETH_TYPE_IP,
            )
            ip = dpkt.ip.IP(
                src=socket.inet_aton("10.0.0.1"),
                dst=socket.inet_aton("8.8.8.8"),
                p=dpkt.ip.IP_PROTO_UDP,
            )
            udp = dpkt.udp.UDP(sport=53000 + i, dport=53, data=b"\x00" * 16)
            ip.data = udp
            ip.len = len(ip)
            eth.data = ip
            writer.writepkt(eth.pack(), ts=2000.0 + i * 0.1)
        writer.close()


def test_export_flows_integration_small_pcap(tmp_path: Path) -> None:
    pytest.importorskip("nfstream")

    pcap = tmp_path / "tiny.pcap"
    _write_tiny_pcap(pcap)

    cfg = SimpleNamespace(
        flows={"idle_timeout_s": 120, "active_timeout_s": 1800, "n_dissections": 20}
    )
    frame = flows.export_flows(pcap, cfg)

    assert not frame.empty
    assert "bidirectional_packets" in frame.columns
    assert {"src_mac", "dst_mac", "src_ip", "dst_ip"}.issubset(frame.columns)
