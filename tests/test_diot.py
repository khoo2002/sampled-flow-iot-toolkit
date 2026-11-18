"""Tests for the D-IoT SLL -> Ethernet conversion (iotdrift.data.diot)."""

from __future__ import annotations

import ipaddress
import struct

import dpkt

from iotdrift.data import diot

DEV = diot.mac_bytes("10:5a:17:b8:a2:0b")
DEV2 = diot.mac_bytes("10:5a:17:b8:9f:70")
HOST = diot.mac_bytes("aa:bb:cc:dd:ee:ff")


def _ipv4(src: str, dst: str) -> bytes:
    ip = dpkt.ip.IP(
        src=ipaddress.IPv4Address(src).packed,
        dst=ipaddress.IPv4Address(dst).packed,
        p=17,
        data=dpkt.udp.UDP(sport=1, dport=2, data=b"x"),
    )
    ip.len = len(bytes(ip))
    return bytes(ip)


def _sll(pkttype: int, sender: bytes, ethertype: int, payload: bytes) -> bytes:
    return (
        struct.pack("!HHH", pkttype, 1, 6)
        + sender
        + b"\x00\x00"
        + struct.pack("!H", ethertype)
        + payload
    )


def test_sll_parts_and_ip_pair_with_and_without_vlan() -> None:
    payload = _ipv4("192.168.1.218", "8.8.8.8")
    parts = diot.sll_parts(_sll(0, DEV, diot.ETH_IPV4, payload))
    assert parts == (0, DEV, diot.ETH_IPV4, payload)
    assert diot.ip_pair(diot.ETH_IPV4, payload) == ("192.168.1.218", "8.8.8.8")
    tagged = b"\x00\x05" + struct.pack("!H", diot.ETH_IPV4) + payload
    assert diot.ip_pair(diot.ETH_VLAN, tagged) == ("192.168.1.218", "8.8.8.8")
    assert diot.sll_parts(b"\x00" * 10) is None


def test_learn_ip_map_uses_only_device_senders_and_reports_conflicts() -> None:
    frames = [
        (0, DEV, diot.ETH_IPV4, _ipv4("192.168.1.218", "1.1.1.1")),
        (0, DEV, diot.ETH_IPV4, _ipv4("192.168.1.218", "1.1.1.1")),
        (0, DEV2, diot.ETH_IPV4, _ipv4("192.168.1.218", "1.1.1.1")),  # conflict, minority
        (4, HOST, diot.ETH_IPV4, _ipv4("192.168.1.1", "192.168.1.218")),  # not a device
        (0, DEV2, diot.ETH_IPV4, _ipv4("0.0.0.0", "255.255.255.255")),  # DHCP discover, ignored
    ]
    ip_map, conflicts = diot.learn_ip_map(frames, {DEV, DEV2})
    assert ip_map == {"192.168.1.218": DEV}
    assert conflicts == {"192.168.1.218": 2}
    assert diot.capture_host_mac(frames) == HOST


def test_destination_mac_rules() -> None:
    ip_map = {"192.168.1.218": DEV}
    assert diot.destination_mac(4, "192.168.1.218", ip_map, HOST) == DEV  # to a device
    assert diot.destination_mac(0, "8.8.8.8", ip_map, HOST) == HOST  # device -> internet
    assert diot.destination_mac(2, "224.0.0.251", ip_map, HOST) == b"\x01\x00\x5e\x00\x00\xfb"
    assert diot.destination_mac(1, "255.255.255.255", ip_map, HOST) == diot.BROADCAST
    assert diot.destination_mac(2, "ff02::fb", ip_map, HOST) == b"\x33\x33\x00\x00\x00\xfb"


def test_to_ethernet_round_trips_through_dpkt() -> None:
    payload = _ipv4("192.168.1.1", "192.168.1.218")
    frame = diot.to_ethernet((4, HOST, diot.ETH_IPV4, payload), {"192.168.1.218": DEV}, HOST)
    eth = dpkt.ethernet.Ethernet(frame)
    assert eth.src == HOST and eth.dst == DEV
    assert isinstance(eth.data, dpkt.ip.IP)
    assert diot.to_ethernet((0, DEV, 0x0806, b"arp" * 10), {}, HOST) is None  # ARP dropped


def test_drop_copies_keeps_first_copy_and_genuine_repeats() -> None:
    ip = bytes([0x45, 0, 0, 20, 0, 1, 0, 0, 64, 17, 0, 0]) + bytes([192, 168, 1, 5, 8, 8, 8, 8])
    fwd = ip[:8] + bytes([63]) + ip[9:10] + bytes([0x12, 0x34]) + ip[12:]  # TTL decremented, checksum rewritten
    frames = [
        (1.000, (4, b"a" * 6, 0x0800, ip)),
        (1.0001, (4, b"b" * 6, 0x0800, ip)),
        (1.0002, (4, b"b" * 6, 0x0800, fwd)),
        (1.100, (4, b"a" * 6, 0x0800, ip)),  # retransmission 100 ms later is kept
        (1.100, (0, b"a" * 6, 0x0806, b"arp")),  # non-IP is never dropped here
    ]
    kept, dropped = diot.drop_copies(frames, 0.005, masked=True)
    assert dropped == 2 and [t for t, _ in kept] == [1.000, 1.100, 1.100]
    _, dropped_exact = diot.drop_copies(frames, 0.005, masked=False)
    assert dropped_exact == 1
