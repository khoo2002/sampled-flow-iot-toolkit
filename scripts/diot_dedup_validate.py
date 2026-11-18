#!/usr/bin/env python3
r"""Validate the D-IoT copy removal (src/iotdrift/data/diot.py::drop_copies) on raw local-day captures.

Usage: python scripts/diot_dedup_validate.py data/raw/diot/pcap/IoT_2023-07-27.pcap [more files]
Reports, per file: packets kept at 1/5/20 ms (exact IP bytes), the masked rule (TTL + IPv4 header checksum zeroed)
at 5 ms and what it removes in addition (and whether those extras differ in TTL = forwarded copies, or not =
possible retransmissions), then for the chosen rule the single-packet share of conversations / own-flow-meter flows,
the share of zero inter-arrival times inside a conversation, and per-device packet counts.
"""
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import dpkt  # noqa: E402
from diot_check13 import flows, ip_of, key_of, share1  # noqa: E402

from iotdrift.data import diot  # noqa: E402


def read_parts(path):
    out = []
    with open(path, "rb") as fh:
        rd = dpkt.pcap.Reader(fh)
        for ts, buf in rd:
            parts = diot.sll_parts(buf)
            if parts is not None:
                out.append((float(ts), parts))
    out.sort(key=lambda item: item[0])
    return out


def ttl_of(parts):
    r = diot._ip_bytes(parts[2], parts[3])
    if r is None:
        return None
    v, d = r
    return d[8] if v == 4 else d[7]


def summarize(kept, device_macs):
    ip = []
    for ts, p in kept:
        r = ip_of(p[3], p[2])
        if r is None:
            continue
        ip.append((ts, key_of(*r), p[1]))
    allp = [(t, k) for t, k, _ in ip]
    sizes = flows(allp)
    conv = Counter(k for _, k in allp)
    last = {}
    zero = tot = 0
    for t, k in allp:
        if k in last:
            tot += 1
            zero += t - last[k] < 1e-6
        last[k] = t
    per_dev = Counter(s for _, _, s in ip if s in device_macs)
    return {
        "ip_packets": len(ip),
        "conversations": len(conv),
        "conv_single": sum(1 for v in conv.values() if v == 1) / len(conv),
        "flows": len(sizes),
        "flow_single": share1(sizes),
        "zero_iat_share": zero / max(1, tot),
        "device_packets": per_dev,
    }


def main():
    macs = set()
    for r in csv.DictReader(open("data/raw/diot/macAddresses.csv", encoding="utf-8-sig")):
        macs.add(diot.mac_bytes(r["MAC Address"]))
    for path in sys.argv[1:]:
        frames = read_parts(path)
        n_ip = sum(1 for _, p in frames if diot.copy_key(p[2], p[3], False) is not None)
        print(f"== {path}: {len(frames)} frames, {n_ip} IP packets")
        for ms in (1, 5, 20):
            _, dropped = diot.drop_copies(frames, ms / 1000, False)
            print(f"   exact  {ms:>2} ms: kept {n_ip - dropped}")
        kept_exact, _ = diot.drop_copies(frames, 0.005, False)
        for ms in (1, 5, 20):
            _, dropped = diot.drop_copies(frames, ms / 1000, True)
            print(f"   masked {ms:>2} ms: kept {n_ip - dropped}")
        kept_masked, _ = diot.drop_copies(frames, 0.005, True)
        ids = {id(p) for _, p in kept_exact}
        extras = [(ts, p) for ts, p in kept_masked if id(p) not in ids]
        exact_only = len([1 for _, p in kept_exact]) - len(kept_masked)
        print(f"   masked removes {exact_only} more packets than exact at 5 ms (of {n_ip})")
        # characterise the extra removals: TTL of the removed copy vs the kept one
        last = {}
        diff = same = 0
        for ts, p in frames:
            key = diot.copy_key(p[2], p[3], True)
            if key is None:
                continue
            prev = last.get(key)
            if prev is not None and ts - prev[0] < 0.005:
                if diot.copy_key(p[2], p[3], False) != prev[2]:
                    if ttl_of(p) != prev[1]:
                        diff += 1
                    else:
                        same += 1
                continue
            last[key] = (ts, ttl_of(p), diot.copy_key(p[2], p[3], False))
        print(f"   extra (non-identical) copies removed by the masked rule: TTL differs {diff}, TTL equal {same}")
        for name, kept in (("raw (no removal)", frames), ("exact 5 ms", kept_exact), ("masked 5 ms", kept_masked)):
            s = summarize(kept, macs)
            top = ", ".join(f"{diot.mac_text(m)[-5:]}:{c}" for m, c in s["device_packets"].most_common(4))
            print(
                f"   {name:>16}: IP {s['ip_packets']}, conversations {s['conversations']} (single {s['conv_single']:.3f}), "
                f"flows {s['flows']} (single {s['flow_single']:.3f}), zero-IAT share {s['zero_iat_share']:.4f}; top devices {top}"
            )


if __name__ == "__main__":
    main()
