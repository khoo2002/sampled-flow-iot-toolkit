#!/usr/bin/env python3
"""Write the long-horizon sampling sanity report (Task G part 2).

The sampler, NFStream settings and fixed timeouts are identical to the Round 1
export, so this report only checks that the same behaviour holds across the
long-horizon periods: flow totals per period and rate, a per-day monotonicity
check, per-device counts, devices lost to sampling, and the per-job export
seconds from the export log.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import pandas as pd
from sampling_sanity import _read_flows  # same-directory helper from Round 1

from iotdrift.config import load_config

# NFStream settings, restated from configs/data.yaml so the report is readable.
NFSTREAM_SETTINGS = (
    "statistical_analysis=True, splt_analysis=0, n_dissections=20, "
    "idle_timeout=120 s, active_timeout=1800 s, accounting_mode=1, "
    "decode_tunnels=True, n_meters=0"
)


def _read_frames(days: list[str], rates: list[int], out_dir: Path) -> dict:
    """Read every ``(day, rate)`` flow frame; missing files become ``None``."""
    return {(day, rate): _read_flows(out_dir, day, rate) for day in days for rate in rates}


def _day_total(frames: dict, day: str, rate: int) -> int:
    """Number of flows for one day and rate (0 when the parquet is missing)."""
    frame = frames.get((day, rate))
    return 0 if frame is None else len(frame)


def _period_total(frames: dict, period_days: list[str], rate: int) -> int:
    """Total flows over all days of a period at one rate."""
    return sum(_day_total(frames, day, rate) for day in period_days)


def _device_counts(frames: dict, period_days: list[str], rate: int) -> dict[str, int]:
    """Flows per device over the days of one period at one rate."""
    counts: dict[str, int] = {}
    for day in period_days:
        frame = frames.get((day, rate))
        if frame is None or frame.empty:
            continue
        for device, n in frame.groupby("device").size().items():
            counts[device] = counts.get(device, 0) + int(n)
    return counts


def _period_table(period_totals: dict, rates: list[int]) -> list[str]:
    """Markdown table of total flows per period and rate."""
    lines = [
        "| period | days | " + " | ".join(f"rate{rate}" for rate in rates) + " |",
        "|---" + "|---:" * (len(rates) + 1) + "|",
    ]
    for name, totals in period_totals.items():
        cells = [str(totals[rate]) for rate in rates]
        lines.append(f"| {name} | {totals['days']} | " + " | ".join(cells) + " |")
    return lines


def _per_day_table(
    day_totals: dict, periods: dict, all_days: list[str], rates: list[int]
) -> list[str]:
    """Appendix table of total flows per day and rate, tagged with the period."""
    day_period = {day: name for name, days in periods.items() for day in days}
    lines = [
        "| period | day | " + " | ".join(f"rate{rate}" for rate in rates) + " |",
        "|---|---" + "|---:" * len(rates) + "|",
    ]
    for day in all_days:
        cells = [str(day_totals[(day, rate)]) for rate in rates]
        lines.append(f"| {day_period.get(day, '')} | {day} | " + " | ".join(cells) + " |")
    return lines


def _device_table(device_counts: dict, rates: list[int]) -> list[str]:
    """Markdown table of per-device flows at each rate for one period."""
    devices = sorted({device for counts in device_counts.values() for device in counts})
    if not devices:
        return ["No flows found for this period.", ""]
    lines = [
        "| device | " + " | ".join(f"rate{rate}" for rate in rates) + " |",
        "|---" + "|---:|" * len(rates),
    ]
    for device in devices:
        cells = [str(device_counts[rate].get(device, 0)) for rate in rates]
        lines.append(f"| {device} | " + " | ".join(cells) + " |")
    return lines


def _lost_devices(device_counts: dict, rates: list[int]) -> list[str]:
    """Table of devices with flows at 1:1 but zero flows at a heavier rate."""
    lines = [
        "| period | rate | devices present at 1:1 but with zero flows |",
        "|---|---:|---|",
    ]
    for name, counts in device_counts.items():
        present = set(counts[rates[0]])
        for rate in rates[1:]:
            lost = sorted(device for device in present if counts[rate].get(device, 0) == 0)
            list_text = ", ".join(lost) if lost else "none"
            lines.append(f"| {name} | 1:{rate} | {list_text} |")
    return lines


def _seconds_table(seconds_by_rate: dict, rates: list[int]) -> list[str]:
    """Table of summed export seconds per rate, from the export log."""
    lines = ["| rate | jobs | total seconds |", "|---:|---:|---:|"]
    for rate in rates:
        entry = seconds_by_rate.get(rate)
        if entry is None:
            lines.append(f"| {rate} | 0 | n/a |")
        else:
            lines.append(f"| {rate} | {entry['jobs']} | {entry['seconds']:.1f} |")
    return lines


def _sum_seconds(log_path: Path) -> dict[int, dict[str, float]]:
    """Sum the per-job ``seconds`` column of the export log by rate."""
    if not log_path.exists():
        return {}
    log = pd.read_csv(log_path)
    if "seconds" not in log.columns:
        return {}
    log = log[pd.to_numeric(log["seconds"], errors="coerce").notna()]
    sums: dict[int, dict[str, float]] = {}
    for rate, group in log.groupby("rate"):
        values = pd.to_numeric(group["seconds"], errors="coerce")
        sums[int(rate)] = {"jobs": int(len(group)), "seconds": float(values.sum())}
    return sums


def main() -> int:
    """CLI entry point for the long-horizon sampling sanity report."""
    parser = argparse.ArgumentParser(description="Write the long-horizon sampling sanity report.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/data.yaml",
        help="Path to config file (default: configs/data.yaml)",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    long_horizon = config.long_horizon
    if long_horizon is None:
        print(f"{args.config} has no long_horizon section", file=sys.stderr)
        return 1

    results_dir = Path(config.paths.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    out_dir = long_horizon.flows_out_dir
    rates = [int(rate) for rate in config.sampling_rates]
    periods = {
        name: [day.isoformat() for day in days] for name, days in long_horizon.periods.items()
    }
    all_days = [day.isoformat() for day in long_horizon.all_days()]
    frames = _read_frames(all_days, rates, out_dir)

    period_totals = {
        name: {"days": len(days), **{rate: _period_total(frames, days, rate) for rate in rates}}
        for name, days in periods.items()
    }
    day_totals = {(day, rate): _day_total(frames, day, rate) for day in all_days for rate in rates}
    device_counts = {
        name: {rate: _device_counts(frames, days, rate) for rate in rates}
        for name, days in periods.items()
    }

    monotonic = all(
        all(
            day_totals[(day, rates[i])] >= day_totals[(day, rates[i + 1])]
            for i in range(len(rates) - 1)
        )
        for day in all_days
    )
    non_monotonic = [
        day
        for day in all_days
        if any(
            day_totals[(day, rates[i])] < day_totals[(day, rates[i + 1])]
            for i in range(len(rates) - 1)
        )
    ]

    seconds_by_rate = _sum_seconds(out_dir / "export_log.csv")

    lines = [
        "# Long-horizon sampling sanity report",
        "",
        "## Method",
        "",
        "The sampler and the exporter are unchanged from Round 1. Sampling is systematic "
        "count-based 1-in-N on the merged daily stream: packet ``i`` (0-based within the "
        "day) is kept iff ``i % N == offset`` (offset 0 here), so rate 1 keeps everything. "
        "The sampled packets are aggregated with NFStream using the same settings "
        f"({NFSTREAM_SETTINGS}). Timeouts are deliberately NOT rescaled with N: heavier "
        "sampling can split long flows, so per-device counts are not necessarily monotonic "
        "even when the total is.",
        "",
        "## Periods",
        "",
        "| period | start | end | days |",
        "|---|---|---|---:|",
    ]
    for name, days in periods.items():
        lines.append(f"| {name} | {days[0]} | {days[-1]} | {len(days)} |")

    lines += [
        "",
        "## Total flows per period and rate",
        "",
        *_period_table(period_totals, rates),
        "",
        "## Monotonic decrease with N",
        "",
        f"Total flows decrease monotonically with N on every day: {'yes' if monotonic else 'no'}.",
        "",
        ("Days that violate it: " + (", ".join(non_monotonic) if non_monotonic else "none")),
        "",
        "## Appendix: total flows per day and rate",
        "",
        *_per_day_table(day_totals, periods, all_days, rates),
        "",
        "## Per-device flows per period",
        "",
    ]
    for name, days in periods.items():
        lines += [
            f"### {name} ({days[0]} .. {days[-1]})",
            "",
            *_device_table(device_counts[name], rates),
            "",
        ]

    lines += [
        "## Devices present at 1:1 in a period but with zero flows at rate N",
        "",
        "A device is listed for a rate when it has at least one flow at 1:1 in that period "
        "but no flows at all at that heavier rate.",
        "",
        *_lost_devices(device_counts, rates),
        "",
        "## Export seconds per job (sum per rate)",
        "",
        "Summed ``seconds`` column of the export log in the long-horizon flow directory.",
        "",
        *_seconds_table(seconds_by_rate, rates),
        "",
        f"Generated: {dt.date.today().isoformat()}",
        "",
    ]

    report_path = results_dir / "sampling_sanity_long.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
