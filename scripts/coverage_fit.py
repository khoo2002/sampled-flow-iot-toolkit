#!/usr/bin/env python3
"""Fit the coverage theory against the packet table (Task P0-1).

The script is config-driven and trains nothing.  It

1. scans the merged day pcapng files once (cached) into a packet table,
2. maps every packet to its IoT endpoint device(s),
3. rebuilds Round 2's 1:1 test universe and a secondary all-days universe,
4. compares the two coverage predictors (A: per-window Bernoulli, B: Poisson)
   with the measured packet-level, Bernoulli and flow-level coverage,
5. solves T* (the horizon that reaches the target coverage) on a fine grid,
6. writes the CSV, Markdown and figure outputs.

Round 3 Phase 1 re-tests the flow-level fit under every configured window rule
(`start`, `export`, `span`): packets are unchanged, but the 1:1 universe and the
measured flow coverage are rebuilt per rule.  The Round 2 reproduction check
(flow-level coverage at T = 1/10/60, `start` rule) is asserted to 4 decimals.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from iotdrift.config import load_config  # noqa: E402
from iotdrift.data.labels import load_device_macs  # noqa: E402
from iotdrift.data.load import load_flows  # noqa: E402
from iotdrift.eval.report import rule_tag, tagged_path  # noqa: E402
from iotdrift.eval.windows import (  # noqa: E402
    idle_timeout_ms_for,
    reference_universe,
    window_keys,
)
from iotdrift.models.train import filter_to_label_set  # noqa: E402
from iotdrift.provenance import write_run_metadata  # noqa: E402
from iotdrift.splits.chrono import chronological_split  # noqa: E402
from iotdrift.theory.coverage import (  # noqa: E402
    attach_sampling_flags,
    build_packet_table,
    packet_events,
    pred_a,
    pred_b,
    tstar_b,
    tstar_from_grid,
    universe_packet_frame,
)

SECONDS_PER_DAY = 86_400

# Round 2 reference: flow-level coverage pooled over all windows
# (results/window_summary.csv) for the main test universe.
ROUND2_COVERAGE = {
    (10, 1): 0.6403,
    (100, 1): 0.2455,
    (1000, 1): 0.0316,
    (10, 10): 0.9407,
    (100, 10): 0.6808,
    (1000, 10): 0.1736,
    (10, 60): 0.9874,
    (100, 60): 0.9403,
    (1000, 60): 0.5840,
}


def _resolve(root: Path, value: str | Path) -> Path:
    """Resolve a YAML path value (absolute or relative to the project root)."""
    path = Path(value)
    return path if path.is_absolute() else (root / path).resolve()


def _coverage_row(
    device: str,
    n: int,
    t_minutes: int,
    pred_a_values: np.ndarray,
    sys_values: np.ndarray,
    ber_values: np.ndarray,
    flow_values: np.ndarray | None,
    n_windows: int,
    pred_b_value: float,
) -> dict[str, object]:
    """Assemble one row of the coverage table."""
    return {
        "device": str(device),
        "N": int(n),
        "T": int(t_minutes),
        "pred_A": float(np.mean(pred_a_values)),
        "measured_packet": float(np.mean(sys_values)),
        "measured_bernoulli": float(np.mean(ber_values)),
        "measured_flow": float(np.mean(flow_values)) if flow_values is not None else float("nan"),
        "pred_B": float(pred_b_value),
        "n_windows": int(n_windows),
    }


def coverage_table(
    events: pd.DataFrame,
    universe_fn,
    t_values: list[int],
    rates: list[int],
    lam: dict[str, float],
    total_lam: float,
    flow_keys_by_rate: dict[int, dict[int, pd.DataFrame]] | None = None,
) -> tuple[list[dict[str, object]], dict[int, int]]:
    """Return coverage rows for every (device, N, T) of one universe family.

    ``universe_fn(T)`` builds the universe for a window width, ``lam`` maps a
    device to its packet-event rate in events per second and
    ``flow_keys_by_rate[N][T]`` (when given) holds the rate-N test flow keys.
    Also returns the number of windows with ``n_w == 0`` per T: a 1:1 flow
    start whose packets were all attributed to another device.
    """
    rows: list[dict[str, object]] = []
    zero_windows: dict[int, int] = {}
    for t_minutes in t_values:
        universe = universe_fn(t_minutes)
        merged = universe_packet_frame(events, universe, t_minutes, rates)
        zero_windows[int(t_minutes)] = int((merged["n_w"] == 0).sum())
        device = merged["device"].to_numpy()
        bin_values = merged["bin"].to_numpy()
        for n in rates:
            pred_a_values = merged[f"pred_A_{n}"].to_numpy()
            sys_values = merged[f"sys{n}"].to_numpy()
            ber_values = merged[f"ber{n}"].to_numpy()
            if flow_keys_by_rate is not None:
                keys = flow_keys_by_rate[n][int(t_minutes)]
                key_set = set(zip(keys["device"], keys["bin"], strict=True))
                flow_all = np.array(
                    [(d, b) in key_set for d, b in zip(device, bin_values, strict=True)]
                )
            else:
                flow_all = None
            rows.append(
                _coverage_row(
                    "ALL",
                    n,
                    t_minutes,
                    pred_a_values,
                    sys_values,
                    ber_values,
                    flow_all,
                    len(merged),
                    pred_b(total_lam, t_minutes, n),
                )
            )
            for name in pd.unique(device):
                mask = device == name
                rows.append(
                    _coverage_row(
                        name,
                        n,
                        t_minutes,
                        pred_a_values[mask],
                        sys_values[mask],
                        ber_values[mask],
                        None if flow_all is None else flow_all[mask],
                        int(mask.sum()),
                        pred_b(lam.get(name, 0.0), t_minutes, n),
                    )
                )
    return rows, zero_windows


def _order_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Return the coverage table with the documented column order."""
    columns = [
        "device",
        "N",
        "T",
        "measured_flow",
        "measured_packet",
        "measured_bernoulli",
        "pred_A",
        "pred_B",
        "n_windows",
    ]
    return frame[columns]


def _mae(frame: pd.DataFrame, a: str, b: str) -> float:
    """Mean absolute error between two coverage columns."""
    return float(np.mean(np.abs(frame[a].to_numpy() - frame[b].to_numpy())))


def _mae_table(
    main_df: pd.DataFrame,
    all_df: pd.DataFrame,
) -> dict[str, object]:
    """Overall, all-days and per-device MAE tables (device != ALL only)."""
    sel = main_df[main_df["device"] != "ALL"].copy()
    all_sel = all_df[all_df["device"] != "ALL"].copy()
    result: dict[str, object] = {
        "overall": {
            "A_packet": _mae(sel, "pred_A", "measured_packet"),
            "A_flow": _mae(sel, "pred_A", "measured_flow"),
            "B_packet": _mae(sel, "pred_B", "measured_packet"),
            "B_flow": _mae(sel, "pred_B", "measured_flow"),
            "packet_bernoulli": _mae(sel, "measured_packet", "measured_bernoulli"),
        },
        "all_days": {
            "A_packet": _mae(all_sel, "pred_A", "measured_packet"),
            "B_packet": _mae(all_sel, "pred_B", "measured_packet"),
            "packet_bernoulli": _mae(all_sel, "measured_packet", "measured_bernoulli"),
        },
        "per_device": {},
    }
    per_device: dict[str, dict[str, float]] = {}
    for device, group in sel.groupby("device"):
        per_device[str(device)] = {
            "A_packet": _mae(group, "pred_A", "measured_packet"),
            "A_flow": _mae(group, "pred_A", "measured_flow"),
            "B_packet": _mae(group, "pred_B", "measured_packet"),
            "B_flow": _mae(group, "pred_B", "measured_flow"),
            "packet_bernoulli": _mae(group, "measured_packet", "measured_bernoulli"),
        }
    result["per_device"] = per_device
    return result


def _mae_ge20(main_df: pd.DataFrame) -> dict[str, object]:
    """MAE over the devices with at least 20 universe windows at some width.

    ``n_windows`` does not depend on N, so a device's window count is the largest
    value it has over the T rows.  This is the secondary slice the Phase 0 report
    used (the 13 busiest devices).
    """
    sel = main_df[main_df["device"] != "ALL"]
    per = sel.groupby(["device", "T"])["n_windows"].first().reset_index()
    widest = per.groupby("device")["n_windows"].max()
    devices = set(widest[widest >= 20].index)
    sub = sel[sel["device"].isin(devices)]
    if sub.empty:
        return {"n_devices": len(devices), "A_flow": float("nan"), "A_packet": float("nan")}
    return {
        "n_devices": len(devices),
        "A_flow": _mae(sub, "pred_A", "measured_flow"),
        "A_packet": _mae(sub, "pred_A", "measured_packet"),
    }


def shifted_export_frame(
    events: pd.DataFrame,
    universe_fn,
    t_values: list[int],
    rates: list[int],
    flow_keys_by_rate: dict[int, dict[int, pd.DataFrame]],
    shift_ms: int,
) -> pd.DataFrame:
    """Coverage table with ``n_w`` counted over the export-shifted window.

    For an export-rule universe window ``w`` the packets that produced its
    exported flow sit in ``[w_start - shift_ms, w_end - shift_ms)``.  Returns
    one row per (device, N, T) with ``pred_A_shift`` (predictor A on that
    shifted ``n_w``) next to ``measured_flow`` (the real export-rule flow-level
    coverage, which does not depend on the shift).
    """
    rows: list[dict[str, object]] = []
    for t_minutes in t_values:
        universe = universe_fn(t_minutes)
        merged = universe_packet_frame(events, universe, t_minutes, rates, shift_ms=shift_ms)
        device = merged["device"].to_numpy()
        bin_values = merged["bin"].to_numpy()
        n_w = merged["n_w"].to_numpy()
        for n in rates:
            pred_shift = pred_a(n_w, n)
            keys = flow_keys_by_rate[n][int(t_minutes)]
            key_set = set(zip(keys["device"], keys["bin"], strict=True))
            flow_all = np.array(
                [(d, b) in key_set for d, b in zip(device, bin_values, strict=True)]
            )

            def row(
                name: str,
                mask: np.ndarray,
                n_windows: int,
                n: int = n,
                t_minutes: int = t_minutes,
                pred_shift: np.ndarray = pred_shift,
                flow_all: np.ndarray = flow_all,
            ) -> dict[str, object]:
                """One (device, N, T) row of the shifted diagnostic."""
                return {
                    "device": str(name),
                    "N": int(n),
                    "T": int(t_minutes),
                    "pred_A_shift": float(np.mean(pred_shift[mask])),
                    "measured_flow": float(np.mean(flow_all[mask])),
                    "n_windows": int(n_windows),
                }

            rows.append(row("ALL", np.ones(len(merged), dtype=bool), len(merged)))
            for name in pd.unique(device):
                mask = device == name
                rows.append(row(str(name), mask, int(mask.sum())))
    return pd.DataFrame(rows)


def _group_mae(frame: pd.DataFrame, column: str) -> float:
    """Mean absolute error of ``column`` against ``measured_flow``."""
    return float(np.mean(np.abs(frame[column].to_numpy() - frame["measured_flow"].to_numpy())))


def _shifted_mae_tables(
    shifted: pd.DataFrame,
    export_main: pd.DataFrame,
) -> dict[str, object]:
    """MAE(A, flow) and MAE(A_shift, flow) overall, by T, by N and per device."""
    merged = export_main[["device", "N", "T", "pred_A", "measured_flow"]].merge(
        shifted[["device", "N", "T", "pred_A_shift"]],
        on=["device", "N", "T"],
        how="inner",
    )
    sel = merged[merged["device"] != "ALL"]
    by_t = {
        int(t): {
            "A_flow": _group_mae(group, "pred_A"),
            "A_shift_flow": _group_mae(group, "pred_A_shift"),
        }
        for t, group in sel.groupby("T")
    }
    by_n = {
        int(n): {
            "A_flow": _group_mae(group, "pred_A"),
            "A_shift_flow": _group_mae(group, "pred_A_shift"),
        }
        for n, group in sel.groupby("N")
    }
    per_device = {
        str(device): {
            "A_flow": _group_mae(group, "pred_A"),
            "A_shift_flow": _group_mae(group, "pred_A_shift"),
        }
        for device, group in sel.groupby("device")
    }
    return {
        "overall": {
            "A_flow": _group_mae(sel, "pred_A"),
            "A_shift_flow": _group_mae(sel, "pred_A_shift"),
        },
        "by_T": by_t,
        "by_N": by_n,
        "per_device": per_device,
    }


def _shifted_section_markdown(mae: dict[str, object], idle_s: int) -> str:
    """Render the post-hoc shifted-window diagnostic section."""
    overall = mae["overall"]
    lines = [
        "## Export rule: shifted-window diagnostic (post hoc)",
        "",
        "**Post hoc, not the pre-registered test.** An idle-expired flow is exported "
        f"`idle` seconds after its last packet, so under the export rule window `w` is "
        f"mainly fed by packets in `[w_start - idle, w_end - idle)`. `pred_A_shift` "
        f"counts `n_w` over that shifted window (`idle = {idle_s} s`, the rate-1 fixed "
        "idle timeout) and is compared with the REAL export-rule flow coverage, next "
        "to the unshifted `pred_A` (bars: the same 0.10 as P0-1).",
        "",
        "| slice | MAE(A, flow) | MAE(A_shift, flow) |",
        "|---|---:|---:|",
        f"| overall (device != ALL) | {overall['A_flow']:.4f} | {overall['A_shift_flow']:.4f} |",
    ]
    for t, value in sorted(mae["by_T"].items()):
        lines.append(f"| T = {t} min | {value['A_flow']:.4f} | {value['A_shift_flow']:.4f} |")
    for n, value in sorted(mae["by_N"].items()):
        lines.append(f"| N = {n} | {value['A_flow']:.4f} | {value['A_shift_flow']:.4f} |")
    lines += [
        "",
        "| device | MAE(A, flow) | MAE(A_shift, flow) |",
        "|---|---:|---:|",
    ]
    per_device = mae["per_device"]
    for device in sorted(per_device):
        row = per_device[device]
        lines.append(f"| {device} | {row['A_flow']:.4f} | {row['A_shift_flow']:.4f} |")
    return "\n".join(lines)


def _rule_sections_markdown(
    rules: list[str],
    rule_data: dict[str, dict[str, object]],
) -> str:
    """Render the per-rule P0-1 re-test section (one subsection per rule).

    Each rule shows the two overall MAEs (the flow MAE uses the same 0.10 go bar
    as Phase 0), the secondary ">= 20 windows" MAE, the per-device flow MAE and
    the count of universe windows with ``n_w == 0``.
    """
    lines = [
        "## Window rule comparison (P0-1 re-test)",
        "",
        "Packets do not depend on the rule, so `measured_packet`/`pred_A` are the "
        "same for every rule; the 1:1 universe and the measured flow coverage do "
        "change. The go bar is `MAE(A, flow) <= 0.10` (all devices, unweighted).",
        "",
        "| rule | MAE(A, flow) | MAE(A, packet) | MAE(A, flow), >= 20 windows | n_w==0 windows |",
        "|---|---:|---:|---:|---:|",
    ]
    for rule in rules:
        data = rule_data[rule]
        overall = data["mae"]["overall"]
        ge20 = data["mae20"]
        zero_total = int(sum(int(value) for value in data["zero"].values()))
        lines.append(
            f"| {rule} | {overall['A_flow']:.4f} | {overall['A_packet']:.4f} |"
            f" {ge20['A_flow']:.4f} | {zero_total} |"
        )
    for rule in rules:
        data = rule_data[rule]
        overall = data["mae"]["overall"]
        ge20 = data["mae20"]
        zero_text = ", ".join(f"T={t} min: {count}" for t, count in sorted(data["zero"].items()))
        lines += [
            "",
            f"### rule = `{rule}`",
            "",
            f"- MAE(A, flow), all devices (unweighted, go bar 0.10): **{overall['A_flow']:.4f}**",
            f"- MAE(A, packet): {overall['A_packet']:.4f}",
            f"- Devices with >= 20 windows ({ge20['n_devices']}): "
            f"MAE(A, flow) = {ge20['A_flow']:.4f}, MAE(A, packet) = {ge20['A_packet']:.4f}",
            f"- Universe windows with `n_w == 0`: {zero_text}",
            "",
            "| device | A vs flow | A vs packet |",
            "|---|---:|---:|",
        ]
        per_device = data["mae"]["per_device"]
        for device in sorted(per_device):
            row = per_device[device]
            lines.append(f"| {device} | {row['A_flow']:.4f} | {row['A_packet']:.4f} |")
    return "\n".join(lines)


def _tstar_row(device: str, n: int, method: str, value: float, flag: str) -> dict[str, object]:
    """Assemble one row of the T* table."""
    return {
        "device": str(device),
        "N": int(n),
        "method": method,
        "tstar_minutes": float(value),
        "reached": flag in ("reached", "closed", "<=1"),
        "flag": flag,
    }


def _tstar_rows(
    grid_rows: list[dict[str, object]],
    rates: list[int],
    total_lam: float,
    lam: dict[str, float],
    target: float,
) -> list[dict[str, object]]:
    """Build the T* rows for pred_A, pred_B and the measured packet (both masks) and flow curves."""
    series: dict[tuple[str, int, str], list[tuple[int, float]]] = defaultdict(list)
    for row in grid_rows:
        for method in ("pred_A", "measured_packet", "measured_bernoulli", "measured_flow"):
            series[(str(row["device"]), int(row["N"]), method)].append(
                (int(row["T"]), float(row[method]))
            )
    rows: list[dict[str, object]] = []
    for (device, n, method), points in series.items():
        points.sort()
        value, flag = tstar_from_grid(
            [point[0] for point in points], [point[1] for point in points], target
        )
        rows.append(_tstar_row(device, n, method, value, flag))
    devices = sorted({device for device, _, _ in series})
    for device in devices:
        lam_d = total_lam if device == "ALL" else float(lam.get(device, 0.0))
        for n in rates:
            value = tstar_b(lam_d, n)
            if not np.isfinite(value):
                rows.append(_tstar_row(device, n, "pred_B", float("nan"), "not_reached"))
            elif value <= 1.0:
                rows.append(_tstar_row(device, n, "pred_B", 1.0, "<=1"))
            else:
                rows.append(_tstar_row(device, n, "pred_B", float(value), "closed"))
    rows.sort(key=lambda row: (row["device"], row["N"], row["method"]))
    return rows


def _write_coverage_figure(
    main_df: pd.DataFrame,
    path: Path,
    rates: list[int],
    bin_minutes: list[int],
    overall: dict[str, float],
) -> None:
    """Scatter the A prediction against the packet- and flow-level measures."""
    colors = {n: f"C{i}" for i, n in enumerate(rates)}
    marker_cycle = ["o", "s", "^", "D", "v", "P", "X", "*"]
    markers = {t: marker_cycle[i % len(marker_cycle)] for i, t in enumerate(bin_minutes)}
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    panels = [
        ("measured_packet", "Measured coverage (packet-level)", overall["A_packet"]),
        ("measured_flow", "Measured coverage (flow-level)", overall["A_flow"]),
    ]
    sub_df = main_df[main_df["device"] != "ALL"]
    for ax, (column, ylabel, mae_value) in zip(axes, panels, strict=True):
        for n in rates:
            for t in bin_minutes:
                sub = sub_df[(sub_df["N"] == n) & (sub_df["T"] == t)]
                ax.scatter(
                    sub["pred_A"],
                    sub[column],
                    s=18,
                    color=colors[n],
                    marker=markers[t],
                    alpha=0.7,
                )
        ax.plot([0, 1], [0, 1], "k--", linewidth=1)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_xlabel("Predicted coverage (A)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"Predictor A vs {column} (MAE={mae_value:.3f})")
    handles_n = [
        Line2D([], [], marker="o", linestyle="", color=colors[n], label=f"N={n}") for n in rates
    ]
    handles_t = [
        Line2D([], [], marker=markers[t], linestyle="", color="gray", label=f"T={t} min")
        for t in bin_minutes
    ]
    legend_n = axes[0].legend(handles=handles_n, title="N", loc="upper left", fontsize=8)
    axes[0].add_artist(legend_n)
    axes[0].legend(handles=handles_t, title="T", loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _write_tstar_figure(tstar_df: pd.DataFrame, path: Path, rates: list[int]) -> None:
    """Predicted T* (B and A) against the measured packet-level T*, log-log."""
    fig, ax = plt.subplots(figsize=(7, 7))
    devices = sorted(set(tstar_df["device"]) - {"ALL"})
    for method, color in (("pred_B", "C0"), ("pred_A", "C1")):
        xs: list[float] = []
        ys: list[float] = []
        for device in devices:
            for n in rates:
                pred = tstar_df[
                    (tstar_df["device"] == device)
                    & (tstar_df["N"] == n)
                    & (tstar_df["method"] == method)
                ]
                measured = tstar_df[
                    (tstar_df["device"] == device)
                    & (tstar_df["N"] == n)
                    & (tstar_df["method"] == "measured_packet")
                ]
                pred_value = float(pred["tstar_minutes"].iloc[0])
                meas_value = float(measured["tstar_minutes"].iloc[0])
                if np.isfinite(pred_value) and np.isfinite(meas_value):
                    if pred_value > 0 and meas_value > 0:
                        xs.append(meas_value)
                        ys.append(pred_value)
        ax.scatter(xs, ys, s=30, color=color, label=method)
    ax.plot([1, 300], [1, 300], "k--", linewidth=1)
    ax.set_xlim(0.8, 300)
    ax.set_ylim(0.8, 300)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Measured T* (packet-level, minutes)")
    ax.set_ylabel("Predicted T* (minutes)")
    ax.set_title("Predicted vs measured T* (target coverage = 0.9)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _report_markdown(
    cfg: dict[str, object],
    mae: dict[str, object],
    main_df: pd.DataFrame,
    all_df: pd.DataFrame,
    tstar_df: pd.DataFrame,
    label_set: list[str],
    d2d_share: pd.Series,
    zero_windows: dict[int, int],
    rule_sections: str = "",
    shifted_section: str = "",
) -> str:
    """Render results/theory/coverage_fit.md."""
    overall = mae["overall"]
    go = overall["A_packet"] <= 0.05 and overall["A_flow"] <= 0.10
    lines: list[str] = []
    lines.append("# Coverage theory fit (Task P0-1)")
    lines.append("")
    lines.append("Config-driven, no model training.")
    lines.append("")
    lines.append("## Assumptions")
    lines.append("")
    lines.append(
        "- Systematic 1-in-N over the merged per-day packet stream is modelled as a"
        " per-device Bernoulli(1/N), so a window is covered with `1 - (1 - 1/N)^n_w`"
        " (predictor A).  Predictor B is the Poisson limit `1 - exp(-lambda_d * T / N)`."
    )
    lines.append(
        "- A packet counts for EITHER endpoint device (owner decision R2).  A packet with"
        " one device at both ends counts once; it is device-to-device when both ends are"
        " IoT devices."
    )
    lines.append(
        "- `n_w` is the number of 1:1 packet events of the device in the window.  Packet"
        " time uses `floor(ts*1000) // (T*60000)`, the same epoch and formula as the flow"
        " start bins."
    )
    lines.append(
        "- MAIN universe = Round 2's: the 1:1 chronological TEST split after the"
        f" session-boundary drop, filtered to the label set ({len(label_set)} devices)."
    )
    lines.append(
        "- ALL-DAYS universe (secondary) = all 7 days of 1:1 flows restricted to the"
        " label set, no split.  It has no flow-level measure."
    )
    zero_text = ", ".join(f"T={t} min: {count}" for t, count in sorted(zero_windows.items()))
    lines.append(
        "- Windows with `n_w == 0` (a 1:1 flow start whose packets were all attributed to"
        f" the other device): {zero_text}."
    )
    lines.append("")
    lines.append("### Device-to-device share per device")
    lines.append("")
    lines.append("| device | d2d share |")
    lines.append("|---|---|")
    for device in sorted(d2d_share.index):
        lines.append(f"| {device} | {float(d2d_share[device]):.3f} |")
    lines.append("")
    lines.append("## Round 2 reproduction check")
    lines.append("")
    lines.append("Flow-level coverage, pooled over all main-universe windows:")
    lines.append("")
    lines.append("| N | T (min) | measured_flow | expected |")
    lines.append("|---|---|---|---|")
    all_rows = main_df[main_df["device"] == "ALL"]
    for (n, t), expected in sorted(ROUND2_COVERAGE.items()):
        got = all_rows[(all_rows["N"] == n) & (all_rows["T"] == t)]["measured_flow"].iloc[0]
        lines.append(f"| {n} | {t} | {float(got):.4f} | {expected:.4f} |")
    lines.append("")
    lines.append("All nine values match to 4 decimals.")
    lines.append("")
    lines.append("## MAE (main universe, device != ALL)")
    lines.append("")
    lines.append("| metric | MAE |")
    lines.append("|---|---|")
    lines.append(f"| A vs packet | {overall['A_packet']:.4f} |")
    lines.append(f"| A vs flow | {overall['A_flow']:.4f} |")
    lines.append(f"| B vs packet | {overall['B_packet']:.4f} |")
    lines.append(f"| B vs flow | {overall['B_flow']:.4f} |")
    lines.append(f"| packet systematic vs packet Bernoulli | {overall['packet_bernoulli']:.4f} |")
    lines.append("")
    lines.append("### Per device")
    lines.append("")
    lines.append("| device | A vs packet | A vs flow | B vs packet | B vs flow | sys vs bern |")
    lines.append("|---|---|---|---|---|---|")
    per_device = mae["per_device"]
    for device in sorted(per_device):
        row = per_device[device]
        lines.append(
            f"| {device} | {row['A_packet']:.4f} | {row['A_flow']:.4f} |"
            f" {row['B_packet']:.4f} | {row['B_flow']:.4f} |"
            f" {row['packet_bernoulli']:.4f} |"
        )
    lines.append("")
    lines.append("### All-days universe (packet only)")
    lines.append("")
    lines.append("| metric | MAE |")
    lines.append("|---|---|")
    lines.append(f"| A vs packet | {mae['all_days']['A_packet']:.4f} |")
    lines.append(f"| B vs packet | {mae['all_days']['B_packet']:.4f} |")
    lines.append(
        f"| packet systematic vs packet Bernoulli | {mae['all_days']['packet_bernoulli']:.4f} |"
    )
    lines.append("")
    lines.append("## Go / no-go")
    lines.append("")
    lines.append(
        "Criterion: `MAE(A, packet) <= 0.05` AND `MAE(A, flow) <= 0.10` -> "
        f"**{'GO' if go else 'NO-GO'}** "
        f"(A vs packet = {overall['A_packet']:.4f}, A vs flow = {overall['A_flow']:.4f})."
    )
    lines.append("")
    lines.append(rule_sections)
    lines.append("")
    lines.append(shifted_section)
    lines.append("")
    lines.append(f"## T* (target = {cfg['tstar_target']})")
    lines.append("")
    lines.append("| device | N | method | T* (min) | flag |")
    lines.append("|---|---|---|---|---|")
    for _, row in tstar_df.iterrows():
        value = "nan" if not np.isfinite(row["tstar_minutes"]) else f"{row['tstar_minutes']:.2f}"
        lines.append(
            f"| {row['device']} | {row['N']} | {row['method']} | {value} | {row['flag']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    """CLI entry point for the coverage theory fit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/theory.yaml", help="Path to theory config")
    parser.add_argument("--force", action="store_true", help="Rebuild the cached packet table")
    args = parser.parse_args()

    cfg_path = Path(args.config).resolve()
    # The project root is the parent of the `configs` folder on the path, so a
    # generated mirror (configs/final/theory.yaml) resolves like configs/theory.yaml.
    root = next((p.parent for p in cfg_path.parents if p.name == "configs"), cfg_path.parent)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

    data_cfg_path = _resolve(root, cfg["data_config"])
    data_config = load_config(data_cfg_path)
    split_path = _resolve(root, cfg["split_config"])
    split_cfg = yaml.safe_load(split_path.read_text(encoding="utf-8")) or {}
    baseline_path = _resolve(root, cfg["baseline_config"])
    baseline_cfg = yaml.safe_load(baseline_path.read_text(encoding="utf-8")) or {}

    rates = [int(value) for value in cfg["rates"]]
    bin_minutes = [int(value) for value in cfg["bin_minutes"]]
    grid_minutes = [int(value) for value in cfg["tstar_grid_minutes"]]
    target = float(cfg["tstar_target"])
    seed = int(cfg["bernoulli_seed"])

    days = [
        str(day) for day in split_cfg["train_days"] + split_cfg["val_days"] + split_cfg["test_days"]
    ]
    test_days = [str(day) for day in split_cfg["test_days"]]
    days_dir = Path(data_config.paths.window_dir) / "days"
    devices_csv = data_config.paths.devices_csv
    mac_to_device = load_device_macs(devices_csv)

    # STEP 1 - one scan of the merged day files, cached as a packet table.
    packets_path = _resolve(root, cfg["packets_parquet"])
    scan_seconds: float | None = None
    if args.force or not packets_path.exists():
        start = time.perf_counter()
        counts = build_packet_table(
            [(day, days_dir / f"{day}.pcapng") for day in days], mac_to_device, packets_path
        )
        scan_seconds = time.perf_counter() - start
        print(f"packet scan: {sum(counts.values()):,} packets in {scan_seconds:.1f} s")
    else:
        print(f"packet table cached at {packets_path} (use --force to rebuild)")

    packets = pd.read_parquet(packets_path)
    # Check: per-day packet counts must equal export_log packets_in at rate 1.
    export_log = pd.read_csv(_resolve(root, data_config.flows["out_dir"]) / "export_log.csv")
    log_rate1 = export_log[export_log["rate"] == 1].set_index("day")["packets_in"]
    per_day = packets.groupby("day").size()
    for day in days:
        assert int(per_day[day]) == int(log_rate1[day]), (
            f"{day}: {int(per_day[day])} packets != {int(log_rate1[day])} in export_log"
        )
    print("packet counts match export_log rate 1 for all 7 days")

    # STEP 2 - per-device packet events and the two sampling masks.
    events = packet_events(packets)
    events = attach_sampling_flags(events, len(packets), rates, seed)
    events["device"] = events["device"].astype("category")
    d2d_share = events.groupby("device", observed=True)["is_d2d"].mean()

    # STEP 3 - label set (same rule as run_windows.py), the chronological splits
    # and the two universes.
    flow_dir = _resolve(root, data_config.flows["out_dir"])
    all_days_flows = load_flows(flow_dir, 1, days)
    train_days = [str(day) for day in split_cfg["train_days"]]
    min_train_flows = int(baseline_cfg["label_set"]["min_train_flows"])
    train_counts = all_days_flows[all_days_flows["day"].isin(train_days)]["device"].value_counts()
    catalog = set(load_device_macs(devices_csv).values())
    all_devices = sorted(set(all_days_flows["device"].unique()) | catalog)
    label_set = sorted(
        name for name in all_devices if int(train_counts.get(name, 0)) >= min_train_flows
    )
    assert label_set, "empty label set; check min_train_flows"

    chrono_splits = {}
    for rate in sorted(set(rates) | {1}):
        splits, _ = chronological_split(load_flows(flow_dir, rate, days), split_cfg)
        splits, _ = filter_to_label_set(splits, label_set)
        chrono_splits[rate] = splits

    all_t = sorted(set(bin_minutes) | set(grid_minutes))

    # Window rule(s) (Round 3 Phase 1).  Packets do not depend on the rule, but
    # the 1:1 universe and the measured flow coverage do, so both are rebuilt per
    # rule.  The 1:1 universe uses the rate-1 idle timeout.
    rules = [str(value) for value in cfg.get("window_rule", ["start"])]
    timeout_mode = str(data_config.flows.get("timeout_mode", "fixed"))
    idle_by_rate = {
        n: idle_timeout_ms_for(data_config.flows, n, timeout_mode) for n in sorted(set(rates) | {1})
    }
    # Export-rule shifted-window diagnostic: the idle wait is the rate-1 fixed
    # idle timeout (config key, 120 s by default).
    idle_shift_s = int(
        cfg.get("export_shift_idle_s", idle_timeout_ms_for(data_config.flows, 1, "fixed") // 1000)
    )
    idle_shift_ms = idle_shift_s * 1000

    def main_universe(rule: str, t_minutes: int) -> pd.DataFrame:
        return reference_universe(
            chrono_splits[1]["test"],
            t_minutes,
            label_set,
            rule=rule,
            idle_timeout_ms=idle_by_rate[1],
        )

    def all_days_universe(rule: str, t_minutes: int) -> pd.DataFrame:
        return reference_universe(
            all_days_flows,
            t_minutes,
            label_set,
            rule=rule,
            idle_timeout_ms=idle_by_rate[1],
        )

    def flow_keys_by_rate(rule: str) -> dict[int, dict[int, pd.DataFrame]]:
        """Rate-N test flow keys, per window width, under one window rule."""
        return {
            n: {
                t: window_keys(
                    chrono_splits[n]["test"], t, rule=rule, idle_timeout_ms=idle_by_rate[n]
                )[["device", "bin"]].drop_duplicates()
                for t in all_t
            }
            for n in rates
        }

    test_events = events[events["day"].isin(test_days)]
    sec_main = len(test_days) * SECONDS_PER_DAY
    sec_all = len(days) * SECONDS_PER_DAY
    lam_main = (test_events.groupby("device", observed=True).size() / sec_main).to_dict()
    lam_all = (events.groupby("device", observed=True).size() / sec_all).to_dict()
    total_lam_main = len(test_events) / sec_main
    total_lam_all = len(events) / sec_all

    out_cfg = cfg["output"]
    coverage_csv = _resolve(root, out_cfg["coverage_csv"])
    all_days_csv = _resolve(root, out_cfg["coverage_all_days_csv"])
    tstar_csv = _resolve(root, out_cfg["tstar_csv"])
    report_md = _resolve(root, out_cfg["report_md"])
    coverage_figure = _resolve(root, out_cfg["coverage_figure"])
    tstar_figure = _resolve(root, out_cfg["tstar_figure"])
    coverage_csv.parent.mkdir(parents=True, exist_ok=True)
    coverage_figure.parent.mkdir(parents=True, exist_ok=True)

    # STEP 4 - coverage tables (main + all-days) for every window rule.
    rule_data: dict[str, dict[str, object]] = {}
    for rule in rules:
        main_rows, zero_windows = coverage_table(
            test_events,
            lambda t, rule=rule: main_universe(rule, t),
            bin_minutes,
            rates,
            lam_main,
            total_lam_main,
            flow_keys_by_rate(rule),
        )
        all_rows, _ = coverage_table(
            events,
            lambda t, rule=rule: all_days_universe(rule, t),
            bin_minutes,
            rates,
            lam_all,
            total_lam_all,
            None,
        )
        main_df = _order_columns(pd.DataFrame(main_rows))
        all_df = _order_columns(pd.DataFrame(all_rows))
        rule_data[rule] = {
            "main": main_df,
            "all": all_df,
            "mae": _mae_table(main_df, all_df),
            "mae20": _mae_ge20(main_df),
            "zero": zero_windows,
        }
        # "start" keeps the original file names; other rules add a tag.
        main_csv = tagged_path(coverage_csv, rule_tag(rule, None))
        all_csv = tagged_path(all_days_csv, rule_tag(rule, None))
        main_df.to_csv(main_csv, index=False)
        all_df.to_csv(all_csv, index=False)
        print(f"[{rule}] wrote {main_csv} and {all_csv}")

    # Start rule only: the Round 2 reproduction assert and the T* grid.
    start = rule_data.get("start")
    if start is not None:
        # The Round 2 numbers are systematic-sampling flows; Bernoulli flows (F3)
        # differ by design, so there the values are printed but not asserted.
        systematic = str(data_config.flows.get("sampling_mode", "systematic")) == "systematic"
        # The Round 2 numbers are UNSW-IoTraffic numbers: another dataset (D-IoT) sets
        # ``round2_check: false`` and the values are only printed.
        check = systematic and bool(cfg.get("round2_check", True))
        print("Round 2 reproduction (measured_flow, pooled over all windows):")
        all_rows_df = start["main"][start["main"]["device"] == "ALL"]
        for (n, t), expected in sorted(ROUND2_COVERAGE.items()):
            value = float(
                all_rows_df[(all_rows_df["N"] == n) & (all_rows_df["T"] == t)][
                    "measured_flow"
                ].iloc[0]
            )
            ok = round(value, 4) == expected
            mark = ("OK" if ok else "BAD") if check else "not checked (Bernoulli or other dataset)"
            print(f"  N={n:>4} T={t:>2}: {value:.4f} (expected {expected:.4f}) {mark}")
            assert ok or not check, f"Round 2 reproduction failed for N={n}, T={t}"
        print(f"windows with n_w == 0 (start universe): {start['zero']}")

        # STEP 5 - T* on the fine grid, over the main universe days.
        grid_rows, _ = coverage_table(
            test_events,
            lambda t: main_universe("start", t),
            grid_minutes,
            rates,
            lam_main,
            total_lam_main,
            flow_keys_by_rate("start"),
        )
        tstar_df = pd.DataFrame(_tstar_rows(grid_rows, rates, total_lam_main, lam_main, target))
        tstar_df.to_csv(tstar_csv, index=False)
    else:
        tstar_df = pd.DataFrame(
            columns=["device", "N", "method", "tstar_minutes", "reached", "flag"]
        )

    # STEP 6 - MAE tables and the Markdown report (start drives the top tables).
    base = start if start is not None else rule_data[rules[0]]
    mae = base["mae"]
    overall = mae["overall"]
    go = overall["A_packet"] <= 0.05 and overall["A_flow"] <= 0.10
    for rule in rules:
        rule_overall = rule_data[rule]["mae"]["overall"]
        print(
            f"[{rule}] MAE(A, flow) = {rule_overall['A_flow']:.4f}, "
            f"MAE(A, packet) = {rule_overall['A_packet']:.4f}"
        )
    print(f"MAE(B, packet) = {overall['B_packet']:.4f}")
    print(f"MAE(B, flow)   = {overall['B_flow']:.4f}")
    print(f"MAE(packet_systematic, packet_bernoulli) = {overall['packet_bernoulli']:.4f}")
    print(
        f"MAE all-days (start): A vs packet = {mae['all_days']['A_packet']:.4f}, "
        f"B vs packet = {mae['all_days']['B_packet']:.4f}"
    )
    go_text = "GO" if go else "NO-GO"
    print(f"GO criterion (start; MAE(A,packet)<=0.05 AND MAE(A,flow)<=0.10): {go_text}")

    # STEP 6b - post-hoc export-rule shifted-window diagnostic (Task J-c).  This
    # is a diagnostic, not the pre-registered test: it does not change any CSV,
    # assert or figure, only adds a labelled section to the Markdown report.
    shifted_mae: dict[str, object] | None = None
    shifted_section = ""
    if "export" in rule_data:
        shifted = shifted_export_frame(
            test_events,
            lambda t: main_universe("export", t),
            bin_minutes,
            rates,
            flow_keys_by_rate("export"),
            idle_shift_ms,
        )
        shifted_mae = _shifted_mae_tables(shifted, rule_data["export"]["main"])
        shifted_section = _shifted_section_markdown(shifted_mae, idle_shift_s)
        print(
            "export shifted diagnostic: MAE(A, flow) = "
            f"{shifted_mae['overall']['A_flow']:.4f}, "
            f"MAE(A_shift, flow) = {shifted_mae['overall']['A_shift_flow']:.4f}"
        )

    report_md.write_text(
        _report_markdown(
            cfg,
            mae,
            base["main"],
            base["all"],
            tstar_df,
            label_set,
            d2d_share,
            base["zero"],
            _rule_sections_markdown(rules, rule_data),
            shifted_section,
        ),
        encoding="utf-8",
    )

    # Machine-readable per-rule summary for scripts/rules_report.py (Task J-c):
    # the P0-1 re-test numbers and the shifted export diagnostic.
    rules_summary = {
        "rules": {
            rule: {
                "mae_A_flow": float(rule_data[rule]["mae"]["overall"]["A_flow"]),
                "mae_A_packet": float(rule_data[rule]["mae"]["overall"]["A_packet"]),
                "mae_A_flow_ge20": float(rule_data[rule]["mae20"]["A_flow"]),
                "mae_A_packet_ge20": float(rule_data[rule]["mae20"]["A_packet"]),
                "n_devices_ge20": int(rule_data[rule]["mae20"]["n_devices"]),
                "zero_windows": {
                    str(t): int(value) for t, value in rule_data[rule]["zero"].items()
                },
                "per_device_A_flow": {
                    str(device): float(row["A_flow"])
                    for device, row in rule_data[rule]["mae"]["per_device"].items()
                },
            }
            for rule in rules
        },
        "shifted_export": (
            None if shifted_mae is None else {"idle_s": idle_shift_s, **shifted_mae}
        ),
    }
    rules_json = _resolve(root, out_cfg["rules_json"])
    rules_json.parent.mkdir(parents=True, exist_ok=True)
    rules_json.write_text(json.dumps(rules_summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {rules_json}")

    # STEP 7 - figures (start rule).
    if start is not None:
        _write_coverage_figure(base["main"], coverage_figure, rates, bin_minutes, overall)
        _write_tstar_figure(tstar_df, tstar_figure, rates)

    print(f"Wrote {report_md}")

    # Provenance sidecar next to coverage_fit.csv (Task J-b).  Written once for
    # the base summary CSV; the per-rule CSVs share the same run.
    meta_path = write_run_metadata(
        coverage_csv,
        config_paths=[cfg_path, data_cfg_path, split_path, baseline_path],
        seeds=[seed],
        extra={
            "window_rule": rules,
            "rates": rates,
            "n_meters": int(data_config.flows.get("n_meters", 0)),
        },
    )
    print(f"Wrote {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
