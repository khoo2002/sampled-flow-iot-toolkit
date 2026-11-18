#!/usr/bin/env python3
"""Round 5 (R5-4): why is the Saidi-style rule worse at 1:1 (F1 0.888) than at 1:100 (0.960)?

Main arm of ``scripts/run_saidi.py`` (domain + endpoint items, shared items
dropped, signatures from the rate-1 training split), adaptive rule at f = 0.01,
on the Task L 7-day episodes.  Every episode is traced flow by flow (the same
walk as ``iotdrift.eval.saidi.episode_decisions``): when the rule declares, the
script records the time, how many flows / distinct items were seen, which items
of that flow triggered the declaration (and whose signature they belong to) and
the packet count of the triggering flow.

Check (exit 1 on failure): the traced decisions and times equal
``episode_decisions`` exactly, and the macro-F1 equals the main-arm row of
``results/final/saidi/adaptive.csv``.

Outputs (``results/final/round5/``): ``saidi_diagnosis_per_device.csv``,
``saidi_diagnosis_triggers.csv`` (false declarations by trigger item) and
``saidi_diagnosis.md``.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any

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
    score_labels,
)
from iotdrift.eval.saidi import (
    _select_candidates,
    build_signatures,
    episode_decisions,
    flow_items,
)
from iotdrift.models.train import filter_to_label_set
from iotdrift.splits.chrono import chronological_split


def _load(name: str):
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    return __import__(name)


ra = _load("run_accumulators")
rs = _load("run_saidi")


def trace_episodes(
    episodes: pd.DataFrame,
    flow_index: dict[str, tuple[np.ndarray, np.ndarray]],
    flow_item_list: list[frozenset[str]],
    signatures: dict[str, frozenset[str]],
    packets: np.ndarray,
    f: float,
    cap_ms: int,
) -> pd.DataFrame:
    """Walk every episode's flows and record the declaration (one row per episode)."""
    names = sorted(signatures)
    sizes = np.array([len(signatures[n]) for n in names], dtype=float)
    need = np.array([max(int(np.ceil(f * s - 1e-12)), 1) if s > 0 else 0 for s in sizes])
    owner: dict[str, list[int]] = {}
    for i, name in enumerate(names):
        for item in signatures[name]:
            owner.setdefault(item, []).append(i)
    empty = (np.zeros(0, dtype="int64"), np.zeros(0, dtype=np.intp))
    rows = []
    for device, start in zip(
        episodes["device"].to_numpy(dtype=object),
        episodes["start_ms"].to_numpy(dtype="int64"),
        strict=True,
    ):
        times, flow_rows = flow_index.get(str(device), empty)
        j0 = int(np.searchsorted(times, start, side="left"))
        j_cap = int(np.searchsorted(times, start + cap_ms, side="left"))
        seen: set[str] = set()
        counts = np.zeros(len(names))
        record: dict[str, Any] = {
            "device": device,
            "declared": False,
            "pred": MISSING_LABEL,
            "time_min": cap_ms / MINUTE_MS,
        }
        for j in range(j0, j_cap):
            new_sig_items = []
            for item in flow_item_list[int(flow_rows[j])]:
                if item in seen:
                    continue
                seen.add(item)
                for c in owner.get(item, ()):
                    counts[c] += 1
                    new_sig_items.append((item, names[c]))
            if new_sig_items and np.any((need > 0) & (counts >= need)):
                chosen = int(_select_candidates(counts, sizes, f)[0])
                pred = names[chosen]
                record.update(
                    declared=True,
                    pred=pred,
                    time_min=(int(times[j]) - start) / MINUTE_MS,
                    flows_seen=j - j0 + 1,
                    items_seen=len(seen),
                    trigger_items=";".join(sorted(i for i, o in new_sig_items if o == pred)),
                    trigger_packets=int(packets[int(flow_rows[j])]),
                    true_count=float(counts[names.index(device)]) if device in names else 0.0,
                )
                break
        if not record["declared"]:
            # forced at the cap: best candidate with any overlap (as episode_decisions)
            chosen = int(_select_candidates(counts, sizes, 1e-9)[0])
            record["pred"] = names[chosen] if chosen >= 0 else MISSING_LABEL
            record["items_seen"] = len(seen)
        rows.append(record)
    return pd.DataFrame(rows)


def _markdown(frame: pd.DataFrame, digits: int = 3) -> str:
    """Plain markdown table (no tabulate dependency)."""

    def cell(value: Any) -> str:
        if isinstance(value, float | np.floating):
            return "" if np.isnan(value) else f"{value:.{digits}f}"
        return str(value)

    head = "| " + " | ".join(map(str, frame.columns)) + " |"
    rule = "|" + "|".join("---" for _ in frame.columns) + "|"
    body = ["| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([head, rule, *body])


def seven_day_setup(config: str | Path, arm_name: str = "main") -> dict[str, Any]:
    """Task L 7-day universe and the Saidi signatures of one arm (as run_saidi.main 482-545).

    Returns root, configs, rates, cap_ms, idle_ms, label_set, the chronological splits per rate
    (``chrono``), the episodes, ``y_true``, the item ``kinds``, the arm ``signatures`` and the
    pre-filter training items per device (``pre``).  Raises ValueError when the rebuilt
    signatures differ from ``build_signatures``.
    """
    cfg_path = Path(config).resolve()
    root = ra._project_root(cfg_path)
    cfg = ra._load_yaml(cfg_path)
    acc_cfg = ra._load_yaml(ra._resolve(root, cfg["accumulators_config"]))
    windows_cfg = ra._load_yaml(ra._resolve(root, acc_cfg["windows_config"]))
    baseline_cfg = ra._load_yaml(ra._resolve(root, windows_cfg["baseline_config"]))
    data_config = load_config(ra._resolve(root, baseline_cfg["data_config"]))
    split_cfg = ra._load_yaml(ra._resolve(root, baseline_cfg["split_config"]))
    arm = next(a for a in cfg["arms"] if a["name"] == arm_name)
    kinds = [str(k) for k in arm["kinds"]]
    out_dir = root / "results/final/round5"

    # --- setup: identical to run_saidi.main (lines 482-545) -------------------
    rates = [int(r) for r in acc_cfg["rates"]]
    step_ms = int(acc_cfg["step_minutes"]) * MINUTE_MS
    episode_every = int(acc_cfg["episode_every_minutes"])
    cap_ms = int(acc_cfg["cap_minutes"]) * MINUTE_MS
    drop_d2d = bool(baseline_cfg.get("drop_device_to_device", False))
    flow_dir = Path(data_config.flows["out_dir"])
    if not flow_dir.is_absolute():
        flow_dir = root / flow_dir
    train_days = [str(d) for d in split_cfg["train_days"]]
    test_days = [str(d) for d in split_cfg["test_days"]]
    all_days = train_days + [str(d) for d in split_cfg["val_days"]] + test_days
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
    label_set = sorted(d for d in all_devices if int(train_counts.get(d, 0)) >= min_train_flows)
    chrono: dict[int, dict[str, pd.DataFrame]] = {}
    for rate in sorted(set(rates) | {reference_rate}):
        splits, _ = chronological_split(get_flows(rate), split_cfg)
        splits, _ = filter_to_label_set(splits, label_set)
        chrono[rate] = splits
    idle_ms = int(float(data_config.flows["idle_timeout_s"]) * 1000)
    grid_start, grid_len = test_grid_bounds(test_days, step_ms)
    grid_end_ms = (grid_start + grid_len) * step_ms
    cand_ms = ra._starts_on_grid(grid_start, grid_len, episode_every, step_ms)
    avail1 = availability_frame(chrono[reference_rate]["test"], idle_ms)
    episodes = build_episodes(cand_ms, ra._device_times(avail1, "avail_ms"), cap_ms, grid_end_ms)
    y_true = episodes["device"].to_numpy(dtype=object)

    # Signatures (rate-1 training split) and the pre-filter item sets per device.
    sig_rate = int(arm["signature_rate"])
    train = chrono[sig_rate]["train"]
    train_items = flow_items(train, kinds)
    pre: dict[str, set[str]] = {d: set() for d in label_set}
    for device, items in zip(train["device"].to_numpy(dtype=object), train_items, strict=True):
        if str(device) in pre:
            pre[str(device)].update(items)
    appearances = Counter(item for items in pre.values() for item in items)
    signatures = {d: frozenset(i for i in items if appearances[i] < 2) for d, items in pre.items()}
    if signatures != build_signatures(train, label_set, kinds, bool(arm["drop_shared"])):
        raise ValueError("signature reconstruction differs from build_signatures")
    return {
        "root": root,
        "cfg": cfg,
        "acc_cfg": acc_cfg,
        "rates": rates,
        "cap_ms": cap_ms,
        "idle_ms": idle_ms,
        "label_set": label_set,
        "chrono": chrono,
        "episodes": episodes,
        "y_true": y_true,
        "kinds": kinds,
        "signatures": signatures,
        "pre": pre,
        "arm": arm,
        "out_dir": out_dir,
        "step_ms": step_ms,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/final/saidi.yaml")
    parser.add_argument("--f", type=float, default=0.01)
    args = parser.parse_args()

    setup = seven_day_setup(args.config)
    root, rates, cap_ms, idle_ms = setup["root"], setup["rates"], setup["cap_ms"], setup["idle_ms"]
    label_set, chrono, episodes = setup["label_set"], setup["chrono"], setup["episodes"]
    y_true, kinds, signatures, pre = (
        setup["y_true"],
        setup["kinds"],
        setup["signatures"],
        setup["pre"],
    )
    out_dir = setup["out_dir"]

    reference_adaptive = pd.read_csv(root / "results/final/saidi/adaptive.csv")
    errors: list[str] = []
    per_device: list[dict[str, Any]] = []
    triggers: list[dict[str, Any]] = []
    summary: list[dict[str, Any]] = []
    for rate in rates:
        test = chrono[rate]["test"]
        avail = availability_frame(test, idle_ms)
        index = episode_flow_index(
            avail["device"].to_numpy(dtype=object), avail["avail_ms"].to_numpy(dtype="int64")
        )
        items = flow_items(test, kinds)
        trace = trace_episodes(
            episodes, index, items, signatures, test["packets"].to_numpy(), args.f, cap_ms
        )
        # check against the Saidi module and the published adaptive row
        enc_sig, enc_flows = rs._encode(signatures, items)
        ref = episode_decisions(episodes, index, enc_flows, enc_sig, [cap_ms], [args.f], cap_ms)
        if not np.array_equal(trace["pred"].to_numpy(dtype=object), ref["adaptive_pred"][args.f]):
            errors.append(f"rate {rate}: traced predictions differ from episode_decisions")
        if not np.allclose(trace["time_min"].to_numpy(), ref["adaptive_time_minutes"][args.f]):
            errors.append(f"rate {rate}: traced times differ from episode_decisions")
        f1 = score_labels(y_true, trace["pred"].to_numpy(dtype=object), label_set)["macro_f1"]
        want = reference_adaptive.query("arm == 'main' and rate == @rate and f == @args.f")
        if len(want) != 1 or abs(f1 - float(want["macro_f1"].iloc[0])) > 1e-12:
            errors.append(f"rate {rate}: F1 {f1} vs saidi/adaptive.csv {list(want['macro_f1'])}")

        trace["correct"] = trace["pred"] == trace["device"]
        declared = trace[trace["declared"]]
        false = declared[~declared["correct"]]
        summary.append(
            {
                "rate": rate,
                "macro_f1": f1,
                "n_episodes": len(trace),
                "declared": len(declared),
                "false_declarations": len(false),
                "false_share_of_declared": len(false) / max(len(declared), 1),
                "undecided": int((~trace["declared"]).sum()),
                "median_time_declared": float(declared["time_min"].median()),
                "median_items_seen_declared": float(declared["items_seen"].median()),
                "median_trigger_packets_correct": float(
                    declared[declared["correct"]]["trigger_packets"].median()
                ),
                "median_trigger_packets_false": float(false["trigger_packets"].median())
                if len(false)
                else np.nan,
                "false_with_true_count_0": int((false["true_count"] == 0).sum()),
            }
        )
        for device, group in trace.groupby("device"):
            dec = group[group["declared"]]
            wrong = dec[~dec["correct"]]
            top = Counter(wrong["pred"]).most_common(3)
            per_device.append(
                {
                    "rate": rate,
                    "device": device,
                    "n_episodes": len(group),
                    "declared": len(dec),
                    "correct_declared": int(dec["correct"].sum()),
                    "false_declared": len(wrong),
                    "false_to": "; ".join(f"{p} ({n})" for p, n in top),
                    "undecided": int((~group["declared"]).sum()),
                    "median_time_declared": float(dec["time_min"].median()) if len(dec) else np.nan,
                    "median_items_seen_declared": float(dec["items_seen"].median())
                    if len(dec)
                    else np.nan,
                    "signature_size": len(signatures.get(device, ())),
                    "items_before_filter": len(pre.get(device, ())),
                    "items_dropped_shared": len(pre.get(device, ()))
                    - len(signatures.get(device, ())),
                }
            )
        for (device, pred, item), group in false.groupby(["device", "pred", "trigger_items"]):
            triggers.append(
                {
                    "rate": rate,
                    "true_device": device,
                    "declared": pred,
                    "trigger_items": item,
                    "n": len(group),
                    "median_time": float(group["time_min"].median()),
                    "median_trigger_packets": float(group["trigger_packets"].median()),
                }
            )
        print(
            f"rate 1:{rate}: F1 {f1:.4f}, false {len(false)}/{len(declared)} declared", flush=True
        )

    if errors:
        print("check FAILED; nothing written")
        for line in errors:
            print("  " + line)
        return 1
    print("check passed (trace == episode_decisions, F1 == saidi/adaptive.csv)")
    summary_df = pd.DataFrame(summary)
    per_device_df = pd.DataFrame(per_device)
    triggers_df = pd.DataFrame(triggers).sort_values(["rate", "n"], ascending=[True, False])
    summary_df.to_csv(out_dir / "saidi_diagnosis_summary.csv", index=False)
    per_device_df.to_csv(out_dir / "saidi_diagnosis_per_device.csv", index=False)
    triggers_df.to_csv(out_dir / "saidi_diagnosis_triggers.csv", index=False)
    lines = [
        "# Saidi-style rule diagnosis (R5-4)",
        "",
        f"Main arm (domain + endpoint, shared items dropped, signatures from the rate-1 training "
        f"split), adaptive f = {args.f:g}, Task L 7-day episodes. Generated by "
        "`scripts/saidi_diagnosis.py`; the trace reproduces `episode_decisions` and "
        "`saidi/adaptive.csv` exactly.",
        "",
        "## Per rate",
        "",
        _markdown(summary_df),
        "",
        "## Most frequent false-declaration triggers per rate (top 8)",
        "",
    ]
    for rate in rates:
        top = triggers_df[triggers_df["rate"] == rate].head(8)
        lines += [f"### 1:{rate}", "", _markdown(top, 1), ""]
    report = out_dir / "saidi_diagnosis.md"
    text = "\n".join(lines) + "\n"
    # Keep the hand-written findings (from "## Findings" on) across re-runs.
    if report.exists():
        old = report.read_text(encoding="utf-8")
        marker = old.find("## Findings")
        if marker >= 0:
            text += old[marker:]
    report.write_text(text, encoding="utf-8")
    print(f"Wrote {out_dir / 'saidi_diagnosis.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
