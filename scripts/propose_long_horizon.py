#!/usr/bin/env python3
"""Propose test weeks for the long-horizon run and write the design report."""

from __future__ import annotations

import argparse
import calendar
import datetime as dt
import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from iotdrift.config import PROJECT_ROOT, load_config
from iotdrift.data.availability import (
    availability_matrix,
    load_coverage,
    presence,
    propose_design,
    train_devices,
    week_devices,
)
from iotdrift.data.devices import list_pcap_members
from iotdrift.data.labels import load_device_macs


def _load_config(path: str) -> dict:
    """Read configs/long_horizon.yaml into a plain dict."""
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _jsonable(value: Any) -> Any:
    """Recursively convert dates to ISO strings so the result is plain JSON."""
    if isinstance(value, (dt.date, dt.datetime)):
        return value.isoformat()
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    return value


def _week_label(week: dict | None) -> str:
    """Render a week as ``start..end`` or ``n/a`` when there is no candidate."""
    if week is None or week.get("start") is None:
        return "n/a"
    return f"{week['start'].isoformat()}..{week['end'].isoformat()}"


def _names(devices: list[str]) -> str:
    """Comma-separated device list, or ``none``."""
    return ", ".join(devices) if devices else "none"


def _train_day_counts(presence_frame: pd.DataFrame, month: str) -> pd.Series:
    """Per-device count of present days inside a ``YYYY-MM`` month."""
    days = [day for day in presence_frame.columns if day.strftime("%Y-%m") == month]
    return presence_frame[days].sum(axis=1)


def _week_present_counts(
    presence_frame: pd.DataFrame, start: dt.date, week_days: int
) -> tuple[pd.Series, int]:
    """Per-device present-day counts inside one week, plus the number of days."""
    days = [start + dt.timedelta(days=i) for i in range(week_days)]
    known = [day for day in days if day in presence_frame.columns]
    return presence_frame[known].sum(axis=1), len(known)


def _horizon_table(result: dict) -> list[str]:
    """Markdown table of the chosen week and the best-alone count per horizon."""
    lines = [
        "| horizon | nominal start | chosen week | offset (days) "
        "| devices in train ∩ week | best-alone count |",
        "|---|---|---|---:|---:|---:|",
    ]
    for label, week in result["weeks"].items():
        alone = result["best_alone"].get(label) or {}
        if week is None:
            lines.append(f"| {label} | n/a | n/a | n/a | 0 | {alone.get('n_devices', 0)} |")
            continue
        lines.append(
            f"| {label} | {week['nominal_start'].isoformat()} | {_week_label(week)} "
            f"| {week['offset_days']:+d} | {week['n_devices']} | {alone.get('n_devices', 0)} |"
        )
    return lines


def _drop_one_table(result: dict) -> list[str]:
    """Markdown table of survivors when each horizon is left out."""
    lines = ["| dropped horizon | survivors | devices |", "|---|---:|---|"]
    for label, entry in result["drop_one"].items():
        lines.append(f"| {label} | {entry['n_survivors']} | {_names(entry['survivors'])} |")
    return lines


def _per_device_table(
    presence_frame: pd.DataFrame, month: str, result: dict, week_days: int
) -> list[str]:
    """Per-device training and test-week presence for the recommended design."""
    train_counts = _train_day_counts(presence_frame, month)
    week_counts: dict[str, tuple[pd.Series, int]] = {}
    for label, week in result["weeks"].items():
        if week is not None:
            week_counts[label] = _week_present_counts(presence_frame, week["start"], week_days)
    header = ["device", "train days present"] + list(result["weeks"])
    lines = [
        "| " + " | ".join(header) + " |",
        "|---" + "|---:" * len(header[1:]) + "|",
    ]
    for device in result["survivors"]:
        cells = [device, str(int(train_counts.get(device, 0)))]
        for label in result["weeks"]:
            if label in week_counts:
                counts, total = week_counts[label]
                cells.append(f"{int(counts.get(device, 0))}/{total}")
            else:
                cells.append("n/a")
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _design_section(presence_frame: pd.DataFrame, result: dict, week_days: int) -> list[str]:
    """Markdown section for one training month."""
    month = result["train_month"]
    lines = [
        f"## Training month {month}",
        "",
        f"Training devices ({len(result['train_devices'])}): {_names(result['train_devices'])}.",
        "",
        *_horizon_table(result),
        "",
        f"Surviving devices ({result['n_survivors']}): {_names(result['survivors'])}.",
        "",
        "**Drop one horizon** — survivors if that horizon is left out of the joint search:",
        "",
        *_drop_one_table(result),
        "",
    ]
    return lines


def _recommendation(
    results: dict[str, dict], presence_frame: pd.DataFrame, week_days: int
) -> list[str]:
    """Pick the training month with the most survivors and describe it."""
    # Ties go to 2016-11, which contains the Round 1 week.
    best = max(
        results.values(), key=lambda res: (res["n_survivors"], res["train_month"] == "2016-11")
    )
    month = best["train_month"]
    month_days = calendar.monthrange(int(month[:4]), int(month[5:]))[1]
    total_days = month_days + 4 * week_days
    lines = [
        "## Recommendation",
        "",
        f"Train on **{month}** and test on the four weeks below; this keeps the most devices "
        f"through every test week ({best['n_survivors']} survivors; ties are broken in favour "
        f"of 2016-11 because it contains the Round 1 week).",
        "",
        "| horizon | week | nominal start | offset (days) |",
        "|---|---|---|---:|",
    ]
    for label, week in best["weeks"].items():
        if week is None:
            lines.append(f"| {label} | n/a | n/a | n/a |")
        else:
            lines.append(
                f"| {label} | {_week_label(week)} | {week['nominal_start'].isoformat()} "
                f"| {week['offset_days']:+d} |"
            )
    lines += [
        "",
        f"Days that would be extracted: {month_days} (training month) + 4 x {week_days} "
        f"(test weeks) = **{total_days}** calendar days.",
        "",
        "### Recommended design: per-device presence",
        "",
        *_per_device_table(presence_frame, month, best, week_days),
        "",
    ]
    return lines


def _flow_label_map() -> dict[str, str]:
    """Map pcaps.zip device names to the flow-label names used in devices.csv.

    Availability uses the ZIP member names while the flow exporter labels
    devices with the devices.csv names.  The two files share the MAC address,
    so the join is done on it (this is how the flow labels are produced).
    Names with no counterpart fall back to themselves, which is correct for
    every device whose two names already agree.
    """
    data_config = load_config()
    devices_csv = Path(data_config.paths.devices_csv)
    pcaps_zip = Path(data_config.pcaps_zip)
    if not devices_csv.exists() or not pcaps_zip.exists():
        return {}
    mac_to_label = load_device_macs(devices_csv)
    return {
        member.device_name: mac_to_label[member.mac_address]
        for member in list_pcap_members(pcaps_zip)
        if member.mac_address in mac_to_label
    }


def _flow_names(names: set[str] | list[str], mapping: dict[str, str]) -> list[str]:
    """Translate availability names to flow-label names, sorted and deduplicated."""
    return sorted({mapping.get(name, name) for name in names})


def _chosen_design(
    presence_frame: pd.DataFrame,
    cfg: dict,
    long_horizon: Any,
    mapping: dict[str, str],
) -> dict:
    """Build the owner-approved design from the configured periods.

    A test device is present in a week when it is present on at least
    ``min_week_days`` of that week's days (from the availability matrix) and it
    is also a training-month device.  The core set is the intersection over the
    four test periods.
    """
    design = cfg["design"]
    min_week_days = int(design["min_week_days"])
    min_train_days = int(design["min_train_days"])
    train_period = long_horizon.periods["train"]
    train_month = train_period[0].strftime("%Y-%m")
    train_names = set(train_devices(presence_frame, train_month, min_train_days))

    periods: dict[str, dict] = {}
    test_sets: list[set[str]] = []
    for name, days in long_horizon.periods.items():
        if name == "train":
            continue
        present = week_devices(presence_frame, days[0], len(days), min_week_days)
        chosen_names = present & train_names
        test_sets.append(chosen_names)
        periods[name] = {
            "start": days[0].isoformat(),
            "end": days[-1].isoformat(),
            "devices": _flow_names(chosen_names, mapping),
            "n_devices": len(chosen_names),
        }

    core = set.intersection(*test_sets) if test_sets else set()
    return {
        "approved": "2026-10-03",
        "train_month": train_month,
        "train_devices": _flow_names(train_names, mapping),
        "periods": periods,
        "core": _flow_names(core, mapping),
        "n_core": len(core),
    }


def _chosen_section(chosen: dict, min_week_days: int) -> list[str]:
    """Markdown section for the owner-approved design."""
    lines = [
        "## Chosen design (owner-approved 2026-10-03)",
        "",
        "Test devices are present on at least "
        f"{min_week_days} days of their week (availability) and are in the training-month "
        "device list.  Device names are the flow labels from devices.csv: the pcap member "
        "name ``NestProtectSmokeAlarm`` maps to the flow label ``NestProtect`` (the two are "
        "joined on the MAC address).",
        "",
        f"Training month {chosen['train_month']} devices "
        f"({len(chosen['train_devices'])}): {_names(chosen['train_devices'])}.",
        "",
        "| period | week | devices | count |",
        "|---|---|---|---:|",
    ]
    for name, period in chosen["periods"].items():
        lines.append(
            f"| {name} | {period['start']}..{period['end']} | "
            f"{_names(period['devices'])} | {period['n_devices']} |"
        )
    lines += [
        "",
        f"Core set (present in every test week, {chosen['n_core']} devices): "
        f"{_names(chosen['core'])}.",
        "",
    ]
    return lines


def _write_markdown(
    results: dict[str, dict],
    presence_frame: pd.DataFrame,
    cfg: dict,
    out_path: Path,
    chosen: dict | None = None,
) -> None:
    """Write results/long_horizon_design.md."""
    design = cfg["design"]
    week_days = int(design["week_days"])
    lines = [
        "# Long-horizon design (Task G part 1)",
        "",
        "## Method",
        "",
        f"- Presence: a device is present on a day when it sent at least "
        f"{design['min_packets_per_day']} packets (days before "
        f"{design['first_valid_day']} are dropped as bogus timestamps).",
        f"- Training devices: present on at least {design['min_train_days']} days of the "
        f"training month.",
        f"- Test week: {week_days} consecutive days; a device counts as present in the week "
        f"when it is present on at least {design['min_week_days']} of those days.",
        f"- Nominal week: training-month start + k months + 14 days, searched within "
        f"+/- {design['search_radius_days']} days; the latest week must start within "
        f"{design['latest_lookback_days']} days of the last capture day.",
        f"- Joint search: one candidate per horizon; combinations with overlapping weeks are "
        f"rejected; we maximise the devices present in the training month AND in every test "
        f"week (ties: smaller total distance from the nominal dates). The top "
        f"{design['top_k_per_horizon']} weeks per horizon feed the search.",
        "",
    ]
    for month in design["train_month_candidates"]:
        lines += _design_section(presence_frame, results[month], week_days)
    lines += _recommendation(results, presence_frame, week_days)
    if chosen is not None:
        lines += _chosen_section(chosen, int(design["min_week_days"]))
    lines.append(f"Generated: {dt.date.today().isoformat()}")
    lines.append("")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_path}")


def main() -> int:
    """CLI entry point: propose a design per training month and write both outputs."""
    parser = argparse.ArgumentParser(description="Propose the long-horizon design.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/long_horizon.yaml",
        help="Path to config file (default: configs/long_horizon.yaml)",
    )
    args = parser.parse_args()
    config = _load_config(args.config)
    design = config["design"]
    output = config["output"]
    min_packets = int(design["min_packets_per_day"])

    coverage = load_coverage(PROJECT_ROOT / design["coverage_csv"], design["first_valid_day"])
    matrix = availability_matrix(coverage, min_packets)
    presence_frame = presence(matrix, min_packets)

    results = {
        month: propose_design(presence_frame, month, design)
        for month in design["train_month_candidates"]
    }

    data_config = load_config()
    long_horizon = data_config.long_horizon
    chosen: dict | None = None
    if long_horizon is None:
        print("configs/data.yaml has no long_horizon section; skipping chosen design")
    else:
        chosen = _chosen_design(presence_frame, config, long_horizon, _flow_label_map())

    json_path = PROJECT_ROOT / output["design_json"]
    json_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"design": design, "designs": _jsonable(results)}
    if chosen is not None:
        payload["chosen"] = chosen
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {json_path}")

    _write_markdown(
        results,
        presence_frame,
        config,
        PROJECT_ROOT / output["design_md"],
        chosen,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
