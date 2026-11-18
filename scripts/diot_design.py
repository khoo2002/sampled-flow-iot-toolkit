#!/usr/bin/env python3
"""D-IoT long-horizon device sets (the UNSW presence rule, on the owner-approved weeks).

UNSW (``iotdrift.data.availability``): a device is present on a day with >= 100
packets; a train device is present on >= 20 of the 30 train-month days (2/3); a
week device is present on >= 5 of 7 days (5/7) and is a train device; core = the
devices of every week.  D-IoT uses the same fractions on its period lengths
(20 train days -> 14; 6-day weeks -> 5; 5-day week -> 4).

Reads ``results/final/diot/day_coverage_<lane>.csv`` (all extraction lanes), writes the merged
``day_coverage.csv``, the
inline ``experiment.design`` into ``configs/diot/long_horizon.yaml`` and
``results/final/diot/long_horizon_design.md``.
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
MIN_PACKETS = 100
TRAIN_FRACTION, WEEK_FRACTION = 20 / 30, 5 / 7


def main() -> int:
    parts = sorted((ROOT / "results/final/diot").glob("day_coverage_*.csv"))  # one per lane
    cov = pd.concat([pd.read_csv(p) for p in parts]).drop_duplicates(["device", "day"])
    cov = cov.sort_values(["day", "device"]).reset_index(drop=True)
    cov.to_csv(ROOT / "results/final/diot/day_coverage.csv", index=False)  # merged (coverage_csv)
    present = cov.assign(p=cov["packets"] >= MIN_PACKETS).pivot_table(
        index="device", columns="day", values="p", aggfunc="max", fill_value=False
    )
    cfg_path = ROOT / "configs/diot/long_horizon.yaml"
    text = cfg_path.read_text(encoding="utf-8")
    header = text.split("\n", 1)[0] + "\n"
    cfg = yaml.safe_load(text)
    exp = cfg["experiment"]

    def devices(days: list[str], fraction: float) -> tuple[list[str], int]:
        need = math.ceil(fraction * len(days) - 1e-9)
        missing = [d for d in days if d not in present.columns]
        if missing:
            raise SystemExit(f"day coverage missing for {missing}")
        counts = present[days].sum(axis=1)
        return sorted(counts[counts >= need].index), need

    train, need_train = devices(exp["train_days"], TRAIN_FRACTION)
    periods, needs = {}, {}
    for name in ["plus0", *exp["horizons"]]:
        days = exp["plus0_days"] if name == "plus0" else exp["periods"][name]
        week, needs[name] = devices(days, WEEK_FRACTION)
        periods[name] = [d for d in week if d in train]
    core = sorted(set.intersection(*(set(v) for k, v in periods.items() if k != "plus0")))
    exp["design"] = {"train_devices": train, "periods": periods, "core": core}
    cfg_path.write_text(header + yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    lines = [
        "# D-IoT long-horizon design",
        "",
        f"Presence: >= {MIN_PACKETS} packets on a UTC day. Train devices: present on >= "
        f"{need_train} of {len(exp['train_days'])} train days. Week devices: present on >= the "
        "shown number of "
        "days, and a train device. Core: devices of every test week.",
        "",
        f"- train ({len(exp['train_days'])} days): {len(train)} devices: {', '.join(train)}",
    ]
    for name, devs in periods.items():
        days = exp["plus0_days"] if name == "plus0" else exp["periods"][name]
        lines.append(
            f"- {name} ({days[0]}..{days[-1]}, >= {needs[name]} of {len(days)} days): "
            f"{len(devs)} devices: {', '.join(devs)}"
        )
    lines += [f"- core: {len(core)} devices: {', '.join(core)}", ""]
    out = ROOT / "results/final/diot/long_horizon_design.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
