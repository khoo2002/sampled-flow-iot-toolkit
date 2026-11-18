#!/usr/bin/env python3
"""Task M-b: Saidi-style rule baseline (a simplified Saidi et al., IMC 2020).

For each label-set device this baseline builds a *signature* from its training
flows: the DNS names (``dom:<name>``) and destination IP:port pairs
(``ep:<ip>:<port>``) it talks to.  At test time, for an episode of the true
device starting at ``s``, the observed items are the items of the device's
rate-N test flows whose ``avail_ms`` falls in ``[s, s + t)`` (the export rule,
the Task L episode universe).  A candidate device is declared when it scores
``|observed & sig| / |sig| >= f``; without such a candidate the prediction is
``"none"`` (wrong, as in Task L).

Everything that defines the Task L universe -- windows/baseline/data/split
configs, label set, chronological splits, availability (export) timing, test
grid, episode step, cap and budgets -- is read from the Task L accumulators
config; only the fraction sweep and the signature arms live in
``configs/saidi.yaml``.  The run is deterministic (no seeds).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from iotdrift.config import load_config
from iotdrift.data.labels import is_device_to_device, load_device_macs
from iotdrift.data.load import load_flows
from iotdrift.eval.accumulate import availability_frame, test_grid_bounds
from iotdrift.eval.accumulators import (
    MINUTE_MS,
    MISSING_LABEL,
    build_episodes,
    episode_flow_index,
    interp_at_time,
    per_device_recall,
    score_labels,
)
from iotdrift.eval.saidi import build_signatures, episode_decisions, flow_items
from iotdrift.models.train import filter_to_label_set
from iotdrift.provenance import write_run_metadata
from iotdrift.splits.chrono import chronological_split


def _load_sibling() -> ModuleType:
    """Import scripts/run_accumulators.py (``scripts`` is not a package)."""
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import run_accumulators

    return run_accumulators


ra = _load_sibling()


def _encode(
    signatures: dict[str, frozenset],
    flow_item_list: list[frozenset],
) -> tuple[dict[str, frozenset], list[frozenset]]:
    """Map signature and per-flow items into one shared integer id space."""
    vocab: dict[Any, int] = {}

    def ident(item: Any) -> int:
        index = vocab.get(item)
        if index is None:
            index = len(vocab)
            vocab[item] = index
        return index

    encoded_sig = {
        device: frozenset(ident(item) for item in items) for device, items in signatures.items()
    }
    encoded_flows = [frozenset(ident(item) for item in items) for items in flow_item_list]
    return encoded_sig, encoded_flows


def _signature_rows(
    arms: list[dict[str, Any]],
    signature_cache: dict[tuple[str, int], dict[str, frozenset]],
    label_set: list[str],
    rates: list[int],
) -> list[dict[str, Any]]:
    """One row per (arm, signature rate, device) with the domain/endpoint counts."""
    rows: list[dict[str, Any]] = []
    for arm in arms:
        name = str(arm["name"])
        signature_rate = arm["signature_rate"]
        arm_rates = rates if str(signature_rate) == "same" else [int(signature_rate)]
        for rate in arm_rates:
            signatures = signature_cache[(name, rate)]
            for device in label_set:
                items = signatures[device]
                n_domain = sum(1 for item in items if str(item).startswith("dom:"))
                n_endpoint = sum(1 for item in items if str(item).startswith("ep:"))
                rows.append(
                    {
                        "arm": name,
                        "rate": int(rate),
                        "device": device,
                        "n_domain": n_domain,
                        "n_endpoint": n_endpoint,
                        "n_total": len(items),
                    }
                )
    return rows


def _best_fixed(
    fixed_rows: list[dict[str, Any]], arm: str, rate: int, budget_min: int
) -> dict[str, Any] | None:
    """The fixed-budget row of ``arm`` with the highest macro-F1 at ``budget_min``."""
    subset = [
        row
        for row in fixed_rows
        if row["arm"] == arm and row["rate"] == rate and row["budget_min"] == budget_min
    ]
    if not subset:
        return None
    return max(subset, key=lambda row: row["macro_f1"])


def _task_l_cell(summary: pd.DataFrame | None, rate: int, method: str, budget: int) -> float | None:
    """Seed-mean Task L macro-F1 for one (rate, method, budget), or ``None``."""
    if summary is None:
        return None
    subset = summary[
        (summary["rate"] == rate) & (summary["method"] == method) & (summary["t"] == budget)
    ]
    return float(subset["macro_f1"].mean()) if not subset.empty else None


def _sprt_points(sprt: pd.DataFrame | None, rate: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Seed-mean SPRT (mean time, macro-F1) points for one rate, sorted by time."""
    if sprt is None:
        return None
    subset = sprt[sprt["rate"] == rate]
    if subset.empty:
        return None
    grouped = subset.groupby("threshold").agg(
        mean_time=("mean_time_minutes", "mean"), macro_f1=("macro_f1", "mean")
    )
    grouped = grouped.sort_values("mean_time")
    return grouped["mean_time"].to_numpy(), grouped["macro_f1"].to_numpy()


def _compare_rows(
    fixed_rows: list[dict[str, Any]],
    adaptive_rows: list[dict[str, Any]],
    rates: list[int],
    summary: pd.DataFrame | None,
    sprt: pd.DataFrame | None,
) -> list[dict[str, Any]]:
    """Task L comparison rows: best-f fixed at 10/30/60 and adaptive vs matched SPRT."""
    rows: list[dict[str, Any]] = []
    for rate in rates:
        for budget in (10, 30, 60):
            best = _best_fixed(fixed_rows, "main", rate, budget)
            saidi_f1 = float("nan") if best is None else best["macro_f1"]
            best_f = float("nan") if best is None else best["f"]
            for reference in ("fixed", "bayes"):
                reference_f1 = _task_l_cell(summary, rate, reference, budget)
                delta = (
                    float("nan")
                    if reference_f1 is None or np.isnan(saidi_f1)
                    else saidi_f1 - reference_f1
                )
                rows.append(
                    {
                        "section": "fixed",
                        "rate": rate,
                        "budget_min": budget,
                        "f": best_f,
                        "saidi_macro_f1": saidi_f1,
                        "saidi_mean_time_min": float("nan"),
                        "reference": reference,
                        "reference_macro_f1": (
                            float("nan") if reference_f1 is None else reference_f1
                        ),
                        "delta": delta,
                        "clamped": "",
                        "note": "missing" if reference_f1 is None else "",
                    }
                )
        points = _sprt_points(sprt, rate)
        for row in adaptive_rows:
            if row["arm"] != "main" or row["rate"] != rate:
                continue
            mean_time = row["mean_time_min"]
            if points is None:
                reference_f1, clamped, note = float("nan"), "", "missing"
            else:
                reference_f1, clamped = interp_at_time(points[0], points[1], mean_time)
                note = ""
            rows.append(
                {
                    "section": "adaptive",
                    "rate": rate,
                    "budget_min": float("nan"),
                    "f": row["f"],
                    "saidi_macro_f1": row["macro_f1"],
                    "saidi_mean_time_min": mean_time,
                    "reference": "sprt_matched",
                    "reference_macro_f1": reference_f1,
                    "delta": row["macro_f1"] - reference_f1,
                    "clamped": bool(clamped),
                    "note": note,
                }
            )
    return rows


# --------------------------------------------------------------------------- #
# Figure
# --------------------------------------------------------------------------- #
def make_figure(
    adaptive_rows: list[dict[str, Any]],
    rates: list[int],
    summary: pd.DataFrame | None,
    sprt: pd.DataFrame | None,
    path: Path,
) -> None:
    """Saidi adaptive accuracy vs mean time over f, one panel per rate.

    Task L's SPRT (accuracy vs mean time) and fixed-window points (accuracy vs
    budget) are overlaid when ``results/accumulators`` has been produced.
    """
    fig, axes = plt.subplots(1, len(rates), figsize=(5.0 * len(rates), 4.5), squeeze=False)
    for ax, rate in zip(axes[0], rates, strict=True):
        rows = [row for row in adaptive_rows if row["arm"] == "main" and row["rate"] == rate]
        xs = np.array([row["mean_time_min"] for row in rows], dtype=float)
        ys = np.array([row["accuracy"] for row in rows], dtype=float)
        order = np.argsort(xs)
        ax.plot(xs[order], ys[order], marker="o", color="tab:red", label="Saidi adaptive (f)")
        if sprt is not None:
            subset = sprt[sprt["rate"] == rate]
            if not subset.empty:
                grouped = subset.groupby("threshold").agg(
                    mean_time=("mean_time_minutes", "mean"),
                    accuracy=("accuracy", "mean"),
                )
                grouped = grouped.sort_values("mean_time")
                ax.plot(
                    grouped["mean_time"],
                    grouped["accuracy"],
                    marker=".",
                    color="tab:blue",
                    label="Task L SPRT",
                )
        if summary is not None:
            subset = summary[(summary["rate"] == rate) & (summary["method"] == "fixed")]
            if not subset.empty:
                grouped = subset.groupby("t").agg(accuracy=("accuracy", "mean"))
                grouped = grouped.sort_index()
                ax.plot(
                    grouped.index,
                    grouped["accuracy"],
                    marker="s",
                    linestyle="none",
                    color="grey",
                    alpha=0.7,
                    label="Task L fixed",
                )
        ax.set_xscale("log")
        ax.set_xlabel("Mean time to decision (minutes, log scale)")
        ax.set_ylabel("Accuracy")
        ax.set_title(f"Sampling rate 1:{rate}")
        ax.set_ylim(0.0, 1.02)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {path}")


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def _compare_table(lines: list[str], compare_rows: list[dict[str, Any]], rate: int) -> None:
    """Append the two comparison tables (fixed and adaptive) for one rate."""
    lines += [
        f"### Fixed-budget comparison, rate 1:{rate} (best f, main arm)",
        "",
        "| budget | Saidi F1 | f | Task L fixed | Task L bayes |",
        "|---:|---:|---:|---:|---:|",
    ]
    fixed_rows = [row for row in compare_rows if row["section"] == "fixed" and row["rate"] == rate]
    budgets = sorted({int(row["budget_min"]) for row in fixed_rows})
    for budget in budgets:
        cells = [row for row in fixed_rows if int(row["budget_min"]) == budget]
        saidi = cells[0]
        fixed = next((row for row in cells if row["reference"] == "fixed"), None)
        bayes = next((row for row in cells if row["reference"] == "bayes"), None)
        lines.append(
            f"| {budget} | {ra._fmt(saidi['saidi_macro_f1'])} | {ra._fmt(saidi['f'], 2)} | "
            f"{_ref_text(fixed)} | {_ref_text(bayes)} |"
        )
    lines += [
        "",
        f"### Adaptive vs SPRT at matched mean time, rate 1:{rate} (main arm)",
        "",
        "| f | Saidi F1 | Saidi mean t | SPRT F1 @ matched t | delta | clamped |",
        "|---:|---:|---:|---:|---:|---|",
    ]
    for row in compare_rows:
        if row["section"] != "adaptive" or row["rate"] != rate:
            continue
        lines.append(
            f"| {row['f']:.1f} | {ra._fmt(row['saidi_macro_f1'])} | "
            f"{ra._fmt(row['saidi_mean_time_min'], 2)} | "
            f"{ra._fmt(row['reference_macro_f1'])} | {ra._fmt(row['delta'], 4)} | "
            f"{row['clamped']} |"
        )
    lines.append("")


def _ref_text(row: dict[str, Any] | None) -> str:
    """Format a Task L reference cell, or ``missing`` when the CSV is absent."""
    if row is None:
        return "missing"
    if row["note"] == "missing":
        return "missing"
    return ra._fmt(row["reference_macro_f1"])


def _write_report(
    signature_rows: list[dict[str, Any]],
    fixed_rows: list[dict[str, Any]],
    adaptive_rows: list[dict[str, Any]],
    compare_rows: list[dict[str, Any]],
    rates: list[int],
    budgets: list[int],
    fractions: list[float],
    label_set: list[str],
    meta: dict[str, Any],
    path: Path,
) -> None:
    """Write results/saidi/report.md (numbers only)."""
    lines: list[str] = [
        "# Task M-b: Saidi-style rule baseline",
        "",
        "This is a **simplified re-implementation of Saidi et al. (IMC 2020)**: there is "
        "no IP-to-domain resolution, the signature is just the set of training-period items "
        "(DNS names and destination IP:port pairs), and the ``drop_shared`` rule removes an "
        "item held by two or more devices.  A device is declared when a fraction ``f`` of a "
        "candidate's signature is observed in the episode window.",
        "",
        "## Setup",
        "",
        "- Rates "
        + ", ".join(f"1:{rate}" for rate in rates)
        + "; fractions "
        + ", ".join(f"{f:g}" for f in fractions)
        + ".",
        "- Chronological split and label set as in Task L; signatures are built from the "
        "training days; the test side is the same export-rule episode universe (episodes "
        f"every {meta['episode_every']} min, cap {meta['cap_minutes']} min, budgets "
        f"{budgets} min).",
        f"- Timing = export rule: an item is observed once its flow is exported "
        f"(`avail_ms = flow_end_ms + {meta['idle_timeout_s']} s`).",
        f"- Label set: {len(label_set)} devices; {meta['n_episodes']} episodes "
        "(seed- and rate-independent universe).",
        f"- Main arm: kinds = domain+endpoint, drop_shared = true, signature from the "
        f"1:{meta['reference_rate']} training split.  Arms: "
        + ", ".join(str(arm) for arm in meta["arm_names"])
        + ".",
        "- Deterministic: no seeds.",
        "",
        "## Signature sizes (main arm)",
        "",
        "| device | n_domain | n_endpoint | n_total |",
        "|---|---:|---:|---:|",
    ]
    main_rate = int(meta["reference_rate"])
    main_rows = [
        row for row in signature_rows if row["arm"] == "main" and int(row["rate"]) == main_rate
    ]
    for row in sorted(main_rows, key=lambda item: item["device"]):
        lines.append(
            f"| {row['device']} | {row['n_domain']} | {row['n_endpoint']} | {row['n_total']} |"
        )
    lines += [
        "",
        "Per-arm summary:",
        "",
        "| arm | signature rate | devices | empty | mean n_total |",
        "|---|---|---:|---:|---:|",
    ]
    for arm in meta["arm_names"]:
        arm_rows = [row for row in signature_rows if row["arm"] == arm]
        arm_rates = sorted({int(row["rate"]) for row in arm_rows})
        for rate in arm_rates:
            block = [row for row in arm_rows if int(row["rate"]) == rate]
            totals = [row["n_total"] for row in block]
            empty = sum(1 for value in totals if value == 0)
            mean_total = float(np.mean(totals)) if totals else float("nan")
            lines.append(f"| {arm} | {rate} | {len(block)} | {empty} | {ra._fmt(mean_total, 2)} |")
    empty_main = sum(1 for row in main_rows if row["n_total"] == 0)
    lines += [
        "",
        f"Devices with an empty main signature (never declarable): {empty_main}.",
        "",
        "## Fixed budgets (main arm, macro-F1)",
        "",
        "| rate | budget | best f | macro_f1 | accuracy | none share |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for rate in rates:
        for budget in budgets:
            best = _best_fixed(fixed_rows, "main", rate, budget)
            if best is None:
                continue
            lines.append(
                f"| 1:{rate} | {budget} | {best['f']:.1f} | {ra._fmt(best['macro_f1'])} | "
                f"{ra._fmt(best['accuracy'])} | {ra._fmt(best['none_share'])} |"
            )

    lines += [
        "",
        "## Adaptive decisions (main arm)",
        "",
        "| rate | f | macro_f1 | accuracy | mean time | median time | undecided |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rate in rates:
        for row in adaptive_rows:
            if row["arm"] != "main" or row["rate"] != rate:
                continue
            lines.append(
                f"| 1:{rate} | {row['f']:.1f} | {ra._fmt(row['macro_f1'])} | "
                f"{ra._fmt(row['accuracy'])} | {ra._fmt(row['mean_time_min'], 2)} | "
                f"{ra._fmt(row['median_time_min'], 2)} | {ra._fmt(row['undecided_share'])} |"
            )

    lines += ["", "## Comparison with Task L", ""]
    for rate in rates:
        _compare_table(lines, compare_rows, rate)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {path}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    """CLI entry point for the Task M-b Saidi-style baseline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/saidi.yaml")
    args = parser.parse_args()

    started = time.perf_counter()
    cfg_path = Path(args.config).resolve()
    root = ra._project_root(cfg_path)
    cfg = ra._load_yaml(cfg_path)

    acc_cfg_path = ra._resolve(root, cfg["accumulators_config"])
    acc_cfg = ra._load_yaml(acc_cfg_path)
    windows_cfg_path = ra._resolve(root, acc_cfg["windows_config"])
    windows_cfg = ra._load_yaml(windows_cfg_path)
    baseline_cfg_path = ra._resolve(root, windows_cfg["baseline_config"])
    baseline_cfg = ra._load_yaml(baseline_cfg_path)
    data_cfg_path = ra._resolve(root, baseline_cfg["data_config"])
    data_config = load_config(data_cfg_path)
    split_cfg_path = ra._resolve(root, baseline_cfg["split_config"])
    split_cfg = ra._load_yaml(split_cfg_path)

    # --- settings (all shared with Task L) --------------------------------
    rates = [int(rate) for rate in acc_cfg["rates"]]
    step_minutes = int(acc_cfg["step_minutes"])
    step_ms = step_minutes * MINUTE_MS
    episode_every = int(acc_cfg["episode_every_minutes"])
    cap_minutes = int(acc_cfg["cap_minutes"])
    cap_ms = cap_minutes * MINUTE_MS
    budgets = [int(b) for b in acc_cfg["budgets_minutes"]]
    budgets_ms = [b * MINUTE_MS for b in budgets]
    seeds = [int(s) for s in acc_cfg.get("seeds", [])]
    fractions = [float(f) for f in cfg["fractions"]]
    arms = [dict(arm) for arm in cfg["arms"]]
    drop_d2d = bool(baseline_cfg.get("drop_device_to_device", False))

    # --- flows, label set, chronological splits ---------------------------
    flow_dir = Path(data_config.flows["out_dir"])
    train_days = [str(day) for day in split_cfg["train_days"]]
    test_days = [str(day) for day in split_cfg["test_days"]]
    all_days = train_days + [str(day) for day in split_cfg["val_days"]] + test_days

    flow_cache: dict[int, pd.DataFrame] = {}

    def get_flows(rate: int) -> pd.DataFrame:
        if rate not in flow_cache:
            frame = load_flows(flow_dir, rate, all_days)
            if drop_d2d:
                frame = frame.loc[~is_device_to_device(frame, data_config.paths.devices_csv)]
            flow_cache[rate] = frame.reset_index(drop=True)
        return flow_cache[rate]

    reference_rate = int(baseline_cfg["label_set"]["reference_rate"])
    min_train_flows = int(baseline_cfg["label_set"]["min_train_flows"])
    reference = get_flows(reference_rate)
    train_counts = reference[reference["day"].isin(train_days)]["device"].value_counts()
    catalog = set(load_device_macs(data_config.paths.devices_csv).values())
    all_devices = sorted(set(reference["device"].unique()) | catalog)
    label_set = sorted(
        device for device in all_devices if int(train_counts.get(device, 0)) >= min_train_flows
    )
    if not label_set:
        raise SystemExit("empty label set; check min_train_flows")

    chrono_splits: dict[int, dict[str, pd.DataFrame]] = {}
    for rate in sorted(set(rates) | {reference_rate}):
        splits, _ = chronological_split(get_flows(rate), split_cfg)
        splits, _ = filter_to_label_set(splits, label_set)
        chrono_splits[rate] = splits

    idle_timeout_ms = int(float(data_config.flows["idle_timeout_s"]) * 1000)

    # --- episodes (test grid, export timing -- the Task L universe) -------
    grid_start, grid_len = test_grid_bounds(test_days, step_ms)
    grid_end_ms = (grid_start + grid_len) * step_ms
    cand_ms = ra._starts_on_grid(grid_start, grid_len, episode_every, step_ms)
    avail_rate1 = availability_frame(chrono_splits[reference_rate]["test"], idle_timeout_ms)
    episodes = build_episodes(
        cand_ms, ra._device_times(avail_rate1, "avail_ms"), cap_ms, grid_end_ms
    )
    y_true = episodes["device"].to_numpy(dtype=object)

    # --- signatures (per arm, cached per signature rate) ------------------
    signature_cache: dict[tuple[str, int], dict[str, frozenset]] = {}
    for arm in arms:
        name = str(arm["name"])
        kinds = [str(kind) for kind in arm["kinds"]]
        drop_shared = bool(arm["drop_shared"])
        signature_rate = arm["signature_rate"]
        if str(signature_rate) == "same":
            for rate in rates:
                signature_cache[(name, rate)] = build_signatures(
                    chrono_splits[rate]["train"], label_set, kinds, drop_shared
                )
        else:
            rate = int(signature_rate)
            signature_cache[(name, rate)] = build_signatures(
                chrono_splits[rate]["train"], label_set, kinds, drop_shared
            )

    test_item_cache: dict[tuple[tuple[str, ...], int], list[frozenset]] = {}
    flow_index_cache: dict[int, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for rate in rates:
        avail = availability_frame(chrono_splits[rate]["test"], idle_timeout_ms)
        flow_index_cache[rate] = episode_flow_index(
            avail["device"].to_numpy(dtype=object), avail["avail_ms"].to_numpy(dtype="int64")
        )

    # --- decisions and scoring -------------------------------------------
    fixed_rows: list[dict[str, Any]] = []
    adaptive_rows: list[dict[str, Any]] = []
    per_device_rows: list[dict[str, Any]] = []
    for arm in arms:
        name = str(arm["name"])
        kinds = [str(kind) for kind in arm["kinds"]]
        signature_rate = arm["signature_rate"]
        for rate in rates:
            key = (name, rate if str(signature_rate) == "same" else int(signature_rate))
            signatures = signature_cache[key]
            item_key = (tuple(sorted(kinds)), rate)
            if item_key not in test_item_cache:
                test_item_cache[item_key] = flow_items(chrono_splits[rate]["test"], kinds)
            encoded_sig, encoded_flows = _encode(signatures, test_item_cache[item_key])
            decisions = episode_decisions(
                episodes,
                flow_index_cache[rate],
                encoded_flows,
                encoded_sig,
                budgets_ms,
                fractions,
                cap_ms,
            )
            for budget in budgets:
                for f in fractions:
                    pred = decisions["budget_pred"][budget * MINUTE_MS][f]
                    score = score_labels(y_true, pred, label_set)
                    fixed_rows.append(
                        {
                            "arm": name,
                            "rate": rate,
                            "f": f,
                            "budget_min": budget,
                            "macro_f1": score["macro_f1"],
                            "accuracy": score["accuracy"],
                            "none_share": float(np.mean(pred == MISSING_LABEL)),
                        }
                    )
            for f in fractions:
                pred = decisions["adaptive_pred"][f]
                times = decisions["adaptive_time_minutes"][f]
                undecided = decisions["adaptive_undecided"][f]
                score = score_labels(y_true, pred, label_set)
                adaptive_rows.append(
                    {
                        "arm": name,
                        "rate": rate,
                        "f": f,
                        "macro_f1": score["macro_f1"],
                        "accuracy": score["accuracy"],
                        "mean_time_min": float(np.mean(times)),
                        "median_time_min": float(np.median(times)),
                        "undecided_share": float(np.mean(undecided)),
                    }
                )
                if name == "main":
                    for device, (recall, count) in per_device_recall(y_true, pred).items():
                        device_mask = y_true == device
                        per_device_rows.append(
                            {
                                "arm": name,
                                "rate": rate,
                                "f": f,
                                "device": device,
                                "recall": recall,
                                "mean_time_min": float(np.mean(times[device_mask])),
                                "n_episodes": count,
                            }
                        )
            print(f"arm={name} rate=1:{rate} episodes={len(episodes)} done")

    # --- Task L comparison inputs ----------------------------------------
    # Paths come from the config so a mirror can redirect them under results/final/.
    summary_path = ra._resolve(
        root, cfg.get("accumulators_summary_csv", "results/accumulators/summary.csv")
    )
    sprt_path = ra._resolve(root, cfg.get("accumulators_sprt_csv", "results/accumulators/sprt.csv"))
    summary = pd.read_csv(summary_path) if summary_path.exists() else None
    sprt = pd.read_csv(sprt_path) if sprt_path.exists() else None
    compare_rows = _compare_rows(fixed_rows, adaptive_rows, rates, summary, sprt)

    signature_rows = _signature_rows(arms, signature_cache, label_set, rates)

    # --- CSVs -------------------------------------------------------------
    output = cfg["output"]
    signatures_csv = ra._resolve(root, output["signatures_csv"])
    ra._write_csv(signature_rows, signatures_csv)
    ra._write_csv(fixed_rows, ra._resolve(root, output["fixed_csv"]))
    ra._write_csv(adaptive_rows, ra._resolve(root, output["adaptive_csv"]))
    ra._write_csv(per_device_rows, ra._resolve(root, output["per_device_csv"]))
    ra._write_csv(compare_rows, ra._resolve(root, output["compare_csv"]))

    make_figure(adaptive_rows, rates, summary, sprt, ra._resolve(root, output["figure"]))
    _write_report(
        signature_rows,
        fixed_rows,
        adaptive_rows,
        compare_rows,
        rates,
        budgets,
        fractions,
        label_set,
        {
            "episode_every": episode_every,
            "cap_minutes": cap_minutes,
            "idle_timeout_s": data_config.flows["idle_timeout_s"],
            "n_episodes": int(len(episodes)),
            "reference_rate": reference_rate,
            "arm_names": [str(arm["name"]) for arm in arms],
            "arm_rates": {str(arm["name"]): arm["signature_rate"] for arm in arms},
        },
        ra._resolve(root, output["report_md"]),
    )

    meta_path = write_run_metadata(
        signatures_csv,
        config_paths=[
            cfg_path,
            acc_cfg_path,
            windows_cfg_path,
            data_cfg_path,
            baseline_cfg_path,
            split_cfg_path,
        ],
        seeds=seeds,
        extra={
            "rates": rates,
            "fractions": fractions,
            "budgets_minutes": budgets,
            "cap_minutes": cap_minutes,
            "episode_every_minutes": episode_every,
            "window_rule": "export",
            "arms": arms,
            "label_set": label_set,
        },
    )
    print(f"Wrote {meta_path}")
    print(f"elapsed: {time.perf_counter() - started:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
