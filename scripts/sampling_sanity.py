#!/usr/bin/env python3
"""Write the sampling sanity report from the exported flow parquet files."""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import pandas as pd

from iotdrift.config import load_config
from iotdrift.data.labels import load_device_macs


def _read_flows(out_dir: Path, day: str, rate: int) -> pd.DataFrame | None:
    """Read one flow parquet, or ``None`` when it is missing."""
    path = out_dir / f"rate{rate}" / f"{day}.parquet"
    if not path.exists():
        return None
    return pd.read_parquet(path)


def _crosscheck_text(results_dir: Path) -> str:
    """Render the softflowd cross-check result, or ``not run``."""
    path = results_dir / "softflowd_crosscheck.json"
    if not path.exists():
        return "not run"
    result = json.loads(path.read_text(encoding="utf-8"))
    if result.get("status") == "skipped":
        return f"skipped: {result.get('skipped_reason', 'unknown')}"
    rate = result.get("rate")
    sf, sf1 = result.get("softflowd_flows_rate"), result.get("softflowd_flows_rate_1")
    nf, nf1 = result.get("nfstream_flows_rate"), result.get("nfstream_flows_rate_1")
    table = [
        f"| tool | flows at 1:1 | flows at 1:{rate} | share of flows kept |",
        "|---|---:|---:|---:|",
        f"| softflowd | {sf1} | {sf} | {sf / sf1:.1%} |",
        f"| NFStream (ours) | {nf1} | {nf} | {nf / nf1:.1%} |",
        "",
    ]
    text = (
        "\n".join(table)
        + "\n"
        + (
            "The absolute counts differ because the two exporters define flows differently "
            "(softflowd uses separate TCP/UDP/ICMP timeouts and its own expiry rules; NFStream "
            "uses one idle timeout of 120 s for all protocols). What the cross-check supports is "
            "that sampling shrinks the flow count by a similar factor in both tools, i.e. our "
            "Python sampler behaves like a real sampled exporter. It does NOT show that the "
            "absolute flow counts agree. Note: softflowd sends its records to nfcapd over "
            "localhost UDP; without nfcapd's large receive buffer (-B) some datagrams were "
            "dropped at 1:1 and the count changed between runs. With -B it is repeatable."
        )
    )
    return text


def main() -> int:
    """CLI entry point for the sampling sanity report."""
    parser = argparse.ArgumentParser(description="Write the sampling sanity report.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/data.yaml",
        help="Path to config file (default: configs/data.yaml)",
    )
    args = parser.parse_args()
    config = load_config(args.config)

    out_dir = Path(config.flows["out_dir"])
    results_dir = Path(config.paths.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    days = [d.isoformat() for d in config.window.dates()]
    rates = [int(rate) for rate in config.sampling_rates]
    sanity_day = str(config.flows["sanity_day"])
    max_rate = max(rates)

    frames: dict[tuple[str, int], pd.DataFrame | None] = {}
    for day in days:
        for rate in rates:
            frames[(day, rate)] = _read_flows(out_dir, day, rate)

    totals = {
        (day, rate): 0 if frame is None else len(frame) for (day, rate), frame in frames.items()
    }

    devices = load_device_macs(config.paths.devices_csv)
    device_names = sorted(set(devices.values()))

    device_table = pd.DataFrame(0, index=device_names, columns=[f"rate{rate}" for rate in rates])
    for rate in rates:
        frame = frames[(sanity_day, rate)]
        if frame is None or frame.empty:
            continue
        counts = frame.groupby("device").size()
        for device in device_names:
            device_table.loc[device, f"rate{rate}"] = int(counts.get(device, 0))

    packets_kept = {}
    export_log = out_dir / "export_log.csv"
    if export_log.exists():
        log = pd.read_csv(export_log)
        for rate in rates:
            rows = log[(log["day"] == sanity_day) & (log["rate"] == rate)]
            if not rows.empty:
                packets_kept[rate] = int(rows["packets_kept"].iloc[0])

    max_column = f"rate{max_rate}"
    zero_devices = [
        device for device in device_names if int(device_table.loc[device, max_column]) == 0
    ]

    monotonic = all(
        all(totals[(day, rates[i])] >= totals[(day, rates[i + 1])] for i in range(len(rates) - 1))
        for day in days
    )

    lines = [
        "# Sampling sanity report",
        "",
        "## Method",
        "",
        "Task C needs inter-arrival statistics, TCP flag counts and DNS/TLS server names; "
        "NFStream computes all of them, while softflowd's NetFlow export does not. Sampling "
        "is systematic count-based 1-in-N on the merged daily stream, which is what routers "
        "do for sampled NetFlow/IPFIX: packet ``i`` (0-based within the day) is kept iff "
        "``i % N == offset``. Rate 1 keeps everything. The sampled packets are written to a "
        "temporary classic pcap, aggregated with NFStream (statistical_analysis=True, "
        "splt_analysis=0, n_dissections=20, idle_timeout=120, active_timeout=1800, "
        "accounting_mode=1, decode_tunnels=True, n_meters=0) and the temporary file is "
        "deleted. Timeouts are deliberately NOT rescaled with N; this is a modelling choice "
        "we may revisit.",
        "",
        "## Total flows per day and rate",
        "",
        "| day | " + " | ".join(f"rate{rate}" for rate in rates) + " |",
        "|---|" + "---:|" * len(rates),
    ]
    for day in days:
        lines.append(
            "| " + day + " | " + " | ".join(str(totals[(day, rate)]) for rate in rates) + " |"
        )
    lines += [
        "",
        f"monotonic decrease with N on every day: {'yes' if monotonic else 'no'}",
        "",
        f"## Per-device flows for {sanity_day}",
        "",
        "| device | " + " | ".join(f"rate{rate}" for rate in rates) + " |",
        "|---|" + "---:|" * len(rates),
    ]
    for device in device_names:
        lines.append(
            "| "
            + device
            + " | "
            + " | ".join(str(int(device_table.loc[device, f"rate{rate}"])) for rate in rates)
            + " |"
        )
    lines.append(
        "| packets_kept | " + " | ".join(str(packets_kept.get(rate, "")) for rate in rates) + " |"
    )
    # Devices whose flow count goes UP when sampling gets heavier.
    rate_columns = [f"rate{rate}" for rate in rates]
    rising = [
        device
        for device in device_names
        if any(
            device_table.loc[device, rate_columns[i + 1]]
            > device_table.loc[device, rate_columns[i]]
            for i in range(len(rate_columns) - 1)
        )
    ]
    lines += [
        "",
        "### Why some devices get more flows under heavier sampling",
        "",
        "Devices with this pattern on this day: " + (", ".join(rising) or "none") + ".",
        "",
        "Sampling removes packets from inside long flows. When the gap between two kept "
        "packets exceeds the 120 s idle timeout, one long flow is split into several short "
        "ones. Example: NestDropCam has a few 30-minute video flows at 1:1, but at 1:1000 "
        "almost every kept packet becomes its own one-packet flow. Because the timeouts are "
        "not rescaled with N, per-device flow counts are not monotonic even though the "
        "total is.",
        "",
        f"## Devices with zero flows at 1:{max_rate} ({sanity_day})",
        "",
    ]
    absent = [d for d in zero_devices if int(device_table.loc[d, rate_columns[0]]) == 0]
    lost = [d for d in zero_devices if d not in absent]
    lines.append("- No traffic in the capture on this day: " + (", ".join(absent) or "none"))
    lines.append("- Present at 1:1 but lost to sampling: " + (", ".join(lost) or "none"))
    both_ends = None
    if export_log.exists():
        rows = log[(log["day"] == sanity_day) & (log["rate"] == rates[0])]
        if not rows.empty:
            both_ends = int(rows["both_ends_device"].iloc[0])
    lines += [
        "",
        "## Labelling note: flows between two IoT devices",
        "",
        f"On {sanity_day} at 1:1, {both_ends} of {totals[(sanity_day, rates[0])]} flows have an "
        "IoT device at BOTH ends (mostly Belkin WeMo devices talking to each other, to the "
        "Philips Hue bridge and to the Samsung camera over UPnP/HTTP and SSDP). These flows "
        "are labelled with the initiating (source) device. This is a modelling choice to "
        "revisit in Task D (alternatives: drop them, or keep one copy per device).",
        "",
        "## softflowd cross-check",
        "",
        _crosscheck_text(results_dir),
        "",
        f"Generated: {dt.date.today().isoformat()}",
        "",
    ]

    report_path = results_dir / "sampling_sanity.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {report_path}")

    rows = []
    for day in days:
        for rate in rates:
            frame = frames[(day, rate)]
            counts = {} if frame is None or frame.empty else frame.groupby("device").size()
            for device in device_names:
                rows.append(
                    {
                        "device": device,
                        "day": day,
                        "rate": rate,
                        "flows": int(counts.get(device, 0)),
                    }
                )
    sanity_csv = pd.DataFrame(rows, columns=["device", "day", "rate", "flows"])
    sanity_csv_path = results_dir / "sampling_sanity_flows.csv"
    sanity_csv.to_csv(sanity_csv_path, index=False)
    print(f"Wrote {sanity_csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
