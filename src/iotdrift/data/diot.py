"""D-IoT (Deakin IoT Traffic Dataset) -> the UNSW merged-day layout.

D-IoT ships one libpcap file per Melbourne local day (``IoT_<date>.pcap``,
14:00 UTC .. 14:00 UTC), link type 113 (Linux "cooked" SLL).  SLL keeps only the
SENDER's link-layer address, so a frame sent to a device does not carry the
device's MAC.  The UNSW pipeline labels flows by MAC from Ethernet frames
(``iotdrift.data.labels``), so each SLL packet is rebuilt as an Ethernet frame:

* source MAC = the SLL sender address;
* destination MAC = the IoT device that owns the destination IP that day (the
  IP -> MAC map is learned from the devices' own packets), else the capture
  host's MAC for packets addressed to it (SLL type 0), else the IP multicast /
  broadcast MAC, else ff:ff:ff:ff:ff:ff.

Only IPv4, IPv6 and 802.1Q-tagged frames are kept (flows need IP).  Output days
are UTC days, as in UNSW (``iotdrift.data.window.ts_to_day``).
"""

from __future__ import annotations

import ipaddress
import struct
from collections import Counter
from collections.abc import Iterable, Mapping

SLL_HEADER = 16
PKT_TO_US, PKT_BROADCAST, PKT_MULTICAST, PKT_OTHERHOST, PKT_OUTGOING = 0, 1, 2, 3, 4
ETH_IPV4, ETH_IPV6, ETH_VLAN = 0x0800, 0x86DD, 0x8100
KEEP_ETHERTYPES = (ETH_IPV4, ETH_IPV6, ETH_VLAN)
BROADCAST = b"\xff" * 6


def mac_bytes(mac: str) -> bytes:
    return bytes(int(part, 16) for part in mac.strip().lower().split(":"))


def mac_text(mac: bytes) -> str:
    return ":".join(f"{b:02x}" for b in mac)


def sll_parts(buf: bytes) -> tuple[int, bytes, int, bytes] | None:
    """``(packet type, sender MAC, ethertype, payload)`` of one SLL frame.

    None when the frame is too short or its sender address is not a 6-byte MAC.
    """
    if len(buf) < SLL_HEADER:
        return None
    pkttype, _hatype, halen = struct.unpack("!HHH", buf[0:6])
    if halen != 6:
        return None
    ethertype = struct.unpack("!H", buf[14:16])[0]
    return pkttype, buf[6:12], ethertype, buf[16:]


def ip_pair(ethertype: int, payload: bytes) -> tuple[str, str] | None:
    """``(src IP, dst IP)`` of an IPv4 / IPv6 payload, also inside one 802.1Q tag."""
    if ethertype == ETH_VLAN:
        if len(payload) < 4:
            return None
        ethertype = struct.unpack("!H", payload[2:4])[0]
        payload = payload[4:]
    if ethertype == ETH_IPV4 and len(payload) >= 20:
        return (
            str(ipaddress.IPv4Address(payload[12:16])),
            str(ipaddress.IPv4Address(payload[16:20])),
        )
    if ethertype == ETH_IPV6 and len(payload) >= 40:
        return (
            str(ipaddress.IPv6Address(payload[8:24])),
            str(ipaddress.IPv6Address(payload[24:40])),
        )
    return None


def multicast_mac(ip: str) -> bytes | None:
    """The link-layer group address of an IP multicast / broadcast destination."""
    addr = ipaddress.ip_address(ip)
    if addr.version == 4:
        if addr == ipaddress.IPv4Address("255.255.255.255") or str(addr).endswith(".255"):
            return BROADCAST
        if addr.is_multicast:
            low = int(addr) & 0x7FFFFF
            return b"\x01\x00\x5e" + low.to_bytes(3, "big")
        return None
    if addr.is_multicast:
        return b"\x33\x33" + addr.packed[-4:]
    return None


def learn_ip_map(
    frames: Iterable[tuple[int, bytes, int, bytes]], device_macs: set[bytes]
) -> tuple[dict[str, bytes], Counter]:
    """IP -> device MAC from the devices' own packets (most frequent MAC per IP).

    Returns the map and a Counter of IPs claimed by more than one device MAC.
    """
    seen: dict[str, Counter] = {}
    for _pkttype, sender, ethertype, payload in frames:
        if sender not in device_macs:
            continue
        pair = ip_pair(ethertype, payload)
        if pair is None:
            continue
        src = pair[0]
        if src in ("0.0.0.0", "::"):
            continue
        seen.setdefault(src, Counter())[sender] += 1
    ip_map = {ip: macs.most_common(1)[0][0] for ip, macs in seen.items()}
    conflicts = Counter({ip: len(macs) for ip, macs in seen.items() if len(macs) > 1})
    return ip_map, conflicts


def capture_host_mac(frames: Iterable[tuple[int, bytes, int, bytes]]) -> bytes | None:
    """The capture host's MAC: the most frequent sender of SLL 'outgoing' frames."""
    counts = Counter(sender for pkttype, sender, _e, _p in frames if pkttype == PKT_OUTGOING)
    return counts.most_common(1)[0][0] if counts else None


def destination_mac(
    pkttype: int,
    dst_ip: str | None,
    ip_map: Mapping[str, bytes],
    host_mac: bytes | None,
) -> bytes:
    """Rebuild the destination MAC of one frame (see the module docstring)."""
    if dst_ip is not None and dst_ip in ip_map:
        return ip_map[dst_ip]
    if pkttype == PKT_TO_US and host_mac is not None:
        return host_mac
    if dst_ip is not None:
        group = multicast_mac(dst_ip)
        if group is not None:
            return group
    return BROADCAST


def to_ethernet(
    parts: tuple[int, bytes, int, bytes],
    ip_map: Mapping[str, bytes],
    host_mac: bytes | None,
) -> bytes | None:
    """Ethernet frame for one SLL frame, or None for a frame without IP (dropped)."""
    pkttype, sender, ethertype, payload = parts
    if ethertype not in KEEP_ETHERTYPES:
        return None
    pair = ip_pair(ethertype, payload)
    if pair is None:
        return None
    dst = destination_mac(pkttype, pair[1], ip_map, host_mac)
    return dst + sender + struct.pack("!H", ethertype) + payload


def _ip_bytes(ethertype: int, payload: bytes) -> tuple[int, bytes] | None:
    """``(IP version, IP packet bytes)`` of an IPv4 / IPv6 payload, also inside one 802.1Q tag."""
    if ethertype == ETH_VLAN:
        if len(payload) < 4:
            return None
        ethertype = struct.unpack("!H", payload[2:4])[0]
        payload = payload[4:]
    if ethertype == ETH_IPV4 and len(payload) >= 20:
        return 4, payload
    if ethertype == ETH_IPV6 and len(payload) >= 40:
        return 6, payload
    return None


def copy_key(ethertype: int, payload: bytes, masked: bool) -> bytes | None:
    """Content key of one IP packet; None for non-IP frames.

    ``masked`` zeroes the IPv4 TTL and header checksum (IPv6 hop limit), so a copy forwarded
    across an interface (TTL decremented, checksum rewritten) keeps the key of the original.
    """
    ip = _ip_bytes(ethertype, payload)
    if ip is None:
        return None
    version, data = ip
    if not masked:
        return data
    if version == 4:
        return data[:8] + b"\x00" + data[9:10] + b"\x00\x00" + data[12:]
    return data[:7] + b"\x00" + data[8:]


def drop_copies(
    frames: list[tuple[float, tuple[int, bytes, int, bytes]]],
    window_s: float,
    masked: bool,
) -> tuple[list[tuple[float, tuple[int, bytes, int, bytes]]], int]:
    """Keep the first copy of every packet; ``frames`` must be sorted by time.

    A frame is a copy when a frame with the same content key was KEPT less than ``window_s``
    earlier (so a chain of copies never extends the window).  Returns ``(kept, n_dropped)``.
    """
    last: dict[bytes, float] = {}
    kept = []
    for ts, parts in frames:
        key = copy_key(parts[2], parts[3], masked)
        if key is not None:
            prev = last.get(key)
            if prev is not None and ts - prev < window_s:
                continue
            last[key] = ts
        kept.append((ts, parts))
    return kept, len(frames) - len(kept)
