#!/usr/bin/env python3
"""D-IoT -> UNSW merged-day layout (one Ethernet pcapng per UTC day).

Reads the downloaded ``IoT_<local date>.pcap`` files (Linux SLL, one Melbourne
local day = 14:00 UTC .. 14:00 UTC each), rebuilds Ethernet frames
(``iotdrift.data.diot``) and writes ``<days_dir>/<UTC day>.pcapng`` for every UTC
day whose two overlapping local files were downloaded.  Also writes the device
table in the UNSW format (``devices.csv``; per-model names, owner decision
2026-10-08: duplicated models share one name) and per-device packet coverage.

Checks (exit 1): for every UTC day, the number of IP frames sent by each device
MAC inside the day equals the number written with that source MAC; every written
packet lies inside its UTC day.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import sys
from collections import Counter
from pathlib import Path

import dpkt
import yaml

from iotdrift.data import diot
from iotdrift.data.window import PcapngWriter

# Per-model device names (UNSW style); both units of a duplicated model share a name.
MODEL_NAMES = {
    "Echo Dot (4th Gen)": "EchoDot4",
    "Aeotec Smart Hub": "AeotecSmartHub",
    "Netatmo Smart Indoor Security Camera": "NetatmoIndoorCamera",
    "TP-Link Tapo Pan/Tilt Wi-Fi Camera": "TapoPanTiltCamera",
    "32' Smart Monitor M80B UHD": "SamsungSmartMonitorM80B",
    "SAMSUNG Pan/Tilt 1080P Wi-Fi Camera": "SamsungPanTiltCamera",
    "EZVIZ Security Camera": "EzvizCamera",
    "TOPERSUN Smart Plug": "TopersunSmartPlug",
    "Perfk Motion Sensor": "PerfkMotionSensor",
    "NEST Protect smoke alarm": "NestProtect",
    "Netatmo Weather Station": "NetatmoWeatherStation",
    "Withings Body+ (Scales)": "WithingsBodyPlus",
    "Withings Connect (Blood Pressure)": "WithingsConnectBP",
    "TUYA Smartdoor Bell": "TuyaDoorbell",
    "Pix-Star Easy Digital Photo Frame": "PixStarPhotoFrame",
    "HP Envy": "HPEnvyPrinter",
    "Echo Show 8": "EchoShow8",
    "GALAXY Watch5 Pro": "GalaxyWatch5Pro",
    "Ring Video Doorbell": "RingDoorbell",
}


def read_local(path: Path) -> list[tuple[float, tuple[int, bytes, int, bytes]]]:
    """All SLL frames of one local-day file as ``(ts, parts)`` (unparseable frames skipped)."""
    out = []
    with path.open("rb") as fh:
        reader = dpkt.pcap.Reader(fh)
        if reader.datalink() != 113:
            raise ValueError(f"{path}: link type {reader.datalink()}, expected 113 (Linux SLL)")
        for ts, buf in reader:
            parts = diot.sll_parts(buf)
            if parts is not None:
                out.append((float(ts), parts))
    return out


def utc_days(local_days: list[dt.date]) -> list[dt.date]:
    """UTC days fully covered: UTC day U needs local files U and U + 1."""
    have = set(local_days)
    return [d for d in sorted(have) if d + dt.timedelta(days=1) in have]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/diot/extract.yaml")
    parser.add_argument("--days", default=None, help="only UTC days FIRST:LAST (parallel lanes)")
    parser.add_argument("--part", default=None, help="suffix for the coverage/log CSVs of a lane")
    args = parser.parse_args()
    cfg_path = Path(args.config).resolve()
    root = cfg_path.parents[2]
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    pcap_dir = root / cfg["pcap_dir"]
    days_dir = root / cfg["days_dir"]
    dedup_ms = float(cfg.get("dedup_ms", 0))
    dedup_masked = bool(cfg.get("dedup_masked", True))

    # Device table (UNSW format: device, mac, summary_name, first_seen, last_seen).
    rows = list(csv.DictReader((root / cfg["mac_csv"]).open(encoding="utf-8-sig")))
    devices = {
        r["MAC Address"].strip().lower(): MODEL_NAMES[r["Device Name"].strip()] for r in rows
    }
    device_macs = {diot.mac_bytes(m) for m in devices}

    local = {
        dt.date.fromisoformat(p.stem.removeprefix("IoT_")): p
        for p in sorted(pcap_dir.glob("IoT_*.pcap"))
    }
    days = utc_days(sorted(local))
    if args.days:
        first, last = (dt.date.fromisoformat(x) for x in args.days.split(":"))
        days = [d for d in days if first <= d <= last]
    suffix = f"_{args.part}" if args.part else ""
    print(f"{len(local)} local files -> {len(days)} complete UTC days", flush=True)

    errors: list[str] = []
    coverage: list[dict] = []
    log: list[dict] = []
    cache: dict[dt.date, list] = {}
    for day in days:
        start = dt.datetime(day.year, day.month, day.day, tzinfo=dt.UTC).timestamp()
        end = start + 86400
        written = Counter()
        expected = Counter()
        frames = []
        stats = Counter()
        for local_day in (day, day + dt.timedelta(days=1)):
            if local_day not in cache:
                cache[local_day] = read_local(local[local_day])
            packets = cache[local_day]
            ip_map, conflicts = diot.learn_ip_map((p for _, p in packets), device_macs)
            host = diot.capture_host_mac(p for _, p in packets)
            if dedup_ms > 0:  # each packet is recorded on up to four interfaces: keep the first copy
                packets, dropped = diot.drop_copies(sorted(packets, key=lambda item: item[0]), dedup_ms / 1000, dedup_masked)
                stats["copies_dropped"] += dropped
            stats["ip_conflicts"] += len(conflicts)
            for ts, parts in packets:
                if not start <= ts < end:
                    continue
                stats["in_day"] += 1
                frame = diot.to_ethernet(parts, ip_map, host)
                if frame is None:
                    stats["dropped_non_ip"] += 1
                    continue
                if parts[1] in device_macs:
                    expected[parts[1]] += 1
                frames.append((ts, frame))
        cache.pop(day, None)  # only the next day's file is needed again
        frames.sort(key=lambda item: item[0])
        writer = PcapngWriter(days_dir / f"{day.isoformat()}.pcapng")
        per_device = Counter()
        for ts, frame in frames:
            if not start <= ts < end:
                errors.append(f"{day}: packet outside its UTC day")
                break
            writer.write(ts, frame)
            src, dst = frame[6:12], frame[0:6]
            if src in device_macs:
                written[src] += 1
                per_device[devices[diot.mac_text(src)]] += 1
            if dst in device_macs:
                per_device[devices[diot.mac_text(dst)]] += 1
        writer.close()
        for mac in device_macs:
            if written[mac] != expected[mac]:
                errors.append(
                    f"{day}: {diot.mac_text(mac)} sent {expected[mac]} but wrote {written[mac]}"
                )
        for name in sorted(set(devices.values())):
            coverage.append({"device": name, "day": day.isoformat(), "packets": per_device[name]})
        log.append({"day": day.isoformat(), "written": writer.count, **stats})
        print(
            f"{day}: {writer.count} frames, dropped non-IP {stats['dropped_non_ip']}, "
            f"IP conflicts {stats['ip_conflicts']}, devices active "
            f"{sum(1 for n in set(devices.values()) if per_device[n])}",
            flush=True,
        )

    out = root / cfg["results_dir"]
    out.mkdir(parents=True, exist_ok=True)
    with (root / cfg["devices_csv"]).open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["device", "mac", "summary_name", "first_seen", "last_seen"])
        for mac, name in devices.items():
            w.writerow([name, mac, name, "", ""])
    with (out / f"day_coverage{suffix}.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["device", "day", "packets"])
        w.writeheader()
        w.writerows(coverage)
    with (out / f"extract_log{suffix}.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(
            fh, fieldnames=sorted({k for r in log for k in r}, key=lambda k: k != "day")
        )
        w.writeheader()
        w.writerows(log)
    if errors:
        print("CHECK FAILED")
        for line in errors[:30]:
            print("  " + line)
        return 1
    print(f"check passed: per-device sent == written on {len(days)} days")
    return 0


if __name__ == "__main__":
    sys.exit(main())
