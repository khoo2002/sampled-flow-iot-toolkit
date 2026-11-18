#!/usr/bin/env python3
r"""Brief item 13: D-IoT data sanity (single-packet flows at 1:1, independent of NFStream and of our converter).

Reads one raw local-day capture (Linux SLL), the matching rebuilt Ethernet UTC-day pcapng and counts, with dpkt only:
  * how often each IP packet appears in the capture (identical IP bytes within 5 ms = copies of one packet),
  * bidirectional conversations by 5-tuple with and without the NFStream timeouts, and their single-packet share,
  * the same on the capture after collapsing copies.
Usage:  python scripts/diot_check13.py <raw SLL pcap> [max_packets]
"""
import sys
from collections import Counter, defaultdict

import dpkt

SLL = 16


def ip_of(buf, ethertype):
    if ethertype == 0x8100:
        ethertype = int.from_bytes(buf[2:4], "big")
        buf = buf[4:]
    if ethertype == 0x0800 and len(buf) >= 20:
        return 4, buf
    if ethertype == 0x86DD and len(buf) >= 40:
        return 6, buf
    return None


def key_of(ver, ip):
    if ver == 4:
        ihl = (ip[0] & 15) * 4
        proto = ip[9]
        src, dst = ip[12:16], ip[16:20]
        l4 = ip[ihl:]
    else:
        proto = ip[6]
        src, dst = ip[8:24], ip[24:40]
        l4 = ip[40:]
    if proto in (6, 17) and len(l4) >= 4:
        sp, dp = int.from_bytes(l4[0:2], "big"), int.from_bytes(l4[2:4], "big")
    else:
        sp = dp = 0
    a, b = (src, sp), (dst, dp)
    return (proto, min(a, b), max(a, b))


def flows(packets, idle=120.0, active=1800.0):
    """Own bidirectional flow meter; packets = iterable of (ts, key). Returns list of packet counts."""
    cur = {}
    sizes = []
    for ts, key in packets:
        f = cur.get(key)
        if f is not None and (ts - f[1] > idle or ts - f[0] > active):
            sizes.append(f[2])
            f = None
        if f is None:
            cur[key] = [ts, ts, 1]
        else:
            f[1] = ts
            f[2] += 1
    sizes += [f[2] for f in cur.values()]
    return sizes


def share1(sizes):
    return sum(1 for s in sizes if s == 1) / max(1, len(sizes))


def main():
    path = sys.argv[1]
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 10**12
    pk = []
    n = 0
    mult = Counter()
    last = {}
    with open(path, "rb") as fh:
        rd = dpkt.pcap.Reader(fh)
        assert rd.datalink() == 113
        for ts, buf in rd:
            n += 1
            if n > limit:
                break
            if len(buf) < SLL:
                continue
            ethertype = int.from_bytes(buf[14:16], "big")
            r = ip_of(buf[16:], ethertype)
            if r is None:
                continue
            ver, ip = r
            h = hash(bytes(ip))
            prev = last.get(h)
            # copy = identical IP bytes within 5 ms of the previous sighting
            is_copy = prev is not None and ts - prev[0] < 0.005
            last[h] = (ts, (prev[1] + 1) if is_copy else 1)
            if not is_copy and prev is not None:
                mult[prev[1]] += 1
            pk.append((ts, key_of(ver, ip), is_copy))
    for h, (ts, c) in last.items():
        mult[c] += 1
    print(f"frames read {n}, IP frames {len(pk)}")
    tot = sum(mult.values())
    print("copies per packet (1 = no duplicate):", {k: round(v / tot, 4) for k, v in sorted(mult.items())})
    allp = [(t, k) for t, k, _ in pk]
    dedup = [(t, k) for t, k, c in pk if not c]
    conv = Counter(k for _, k in allp)
    convd = Counter(k for _, k in dedup)
    print(f"conversations (no timeouts): {len(conv)}, single-packet {sum(1 for v in conv.values() if v == 1) / len(conv):.4f}")
    print(f"conversations after collapsing copies: {len(convd)}, single-packet {sum(1 for v in convd.values() if v == 1) / len(convd):.4f}")
    for name, p in (("as captured", allp), ("copies collapsed", dedup)):
        s = flows(p)
        print(f"own flow meter (120 s idle, 1800 s active), {name}: {len(s)} flows, single-packet {share1(s):.4f}")


if __name__ == "__main__":
    main()
