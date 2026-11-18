#!/usr/bin/env python3
"""Write the device x day availability matrix, the long-form CSV and a heatmap."""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.patches import Rectangle

from iotdrift.config import PROJECT_ROOT
from iotdrift.data.availability import availability_matrix, load_coverage, presence

# The Round 1 extraction week, marked on the heatmap.
ROUND1_START = dt.date(2016, 11, 18)
ROUND1_DAYS = 7


def _load_config(path: str) -> dict:
    """Read configs/long_horizon.yaml into a plain dict."""
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def write_long_csv(matrix: pd.DataFrame, min_packets: int, out_path: Path) -> None:
    """Write one row per device per calendar day, zeros included."""
    long = matrix.stack().rename("packets").reset_index()
    long.columns = ["device", "day", "packets"]
    long["present"] = (long["packets"] >= min_packets).astype(int)
    long["day"] = long["day"].map(lambda day: day.isoformat())
    long = long.sort_values(["device", "day"]).reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    long.to_csv(out_path, index=False)
    print(f"Wrote {out_path} ({len(long)} rows)")


def draw_heatmap(matrix: pd.DataFrame, out_path: Path, title: str) -> None:
    """Draw the log10(packets+1) heatmap and mark the Round 1 week."""
    days = list(matrix.columns)
    devices = list(matrix.index)
    values = matrix.to_numpy(dtype=float)
    # Zero-packet cells are masked so they can be painted light grey.
    masked = np.ma.masked_where(values <= 0, np.log10(values + 1.0))
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("lightgrey")

    fig, ax = plt.subplots(figsize=(16, 8))
    image = ax.imshow(masked, aspect="auto", cmap=cmap, interpolation="nearest")

    # One tick (and label) at the first day of each month.
    ticks = [i for i, day in enumerate(days) if day.day == 1]
    ax.set_xticks(ticks)
    ax.set_xticklabels(
        [days[i].strftime("%Y-%m") for i in ticks], rotation=45, ha="right", fontsize=8
    )
    ax.set_yticks(range(len(devices)))
    ax.set_yticklabels(devices, fontsize=7)

    # Thin outline around the Round 1 week (2016-11-18 .. 2016-11-24).
    round1_end = ROUND1_START + dt.timedelta(days=ROUND1_DAYS - 1)
    if ROUND1_START in days and round1_end in days:
        i0 = days.index(ROUND1_START)
        i1 = days.index(round1_end)
        ax.add_patch(
            Rectangle(
                (i0 - 0.5, -0.5),
                i1 - i0 + 1,
                len(devices),
                fill=False,
                edgecolor="crimson",
                linewidth=0.8,
            )
        )

    ax.set_title(title)
    colorbar = fig.colorbar(image, ax=ax, pad=0.01)
    colorbar.set_label("log10(packets + 1)")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Wrote {out_path}")


def main() -> int:
    """CLI entry point: build the matrix, write the CSV and the heatmap."""
    parser = argparse.ArgumentParser(description="Device x day availability matrix.")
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
    print(
        f"Devices: {matrix.shape[0]}, days: {matrix.shape[1]}, "
        f"present cells: {int(presence(matrix, min_packets).to_numpy().sum())}"
    )

    write_long_csv(matrix, min_packets, PROJECT_ROOT / output["availability_csv"])
    draw_heatmap(
        matrix,
        PROJECT_ROOT / output["heatmap"],
        title="UNSW-IoTraffic: packets per device per day",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
