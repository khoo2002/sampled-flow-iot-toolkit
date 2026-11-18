#!/usr/bin/env python3
"""Round 5 follow-up (owner item 4): Saidi-style rule without well-known shared services.

Compares two arms on the Task L 7-day episodes (all 4 rates, every f of
``configs/final/saidi.yaml``):

* ``main``: the Task M-b main arm (domain + endpoint items, shared items dropped,
  signatures from the rate-1 training split);
* ``services``: ``main`` plus ``iotdrift.eval.saidi_services.drop_shared_services``
  (endpoints on port 123 / 53 and destination IPs seen for >= 2 devices in training
  are removed from every signature).

Check (exit 1, nothing written): the ``main`` arm reproduces the main rows of
``results/final/saidi/adaptive.csv`` (abs 1e-12).

Outputs (``results/final/round5/saidi_services/``): ``adaptive.csv`` (both arms),
``matched_time.csv`` (each point vs SPRT at its own mean time, Task L SPRT curve),
``signatures.csv`` (signature size per device and arm) and ``report.md``.
The ``services`` arm is called stronger when its matched-time F1 difference to
SPRT at f = 0.01 is higher than the main arm's at >= 3 of the 4 rates.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from iotdrift.eval.accumulate import availability_frame
from iotdrift.eval.accumulators import MINUTE_MS, episode_flow_index, interp_at_time, score_labels
from iotdrift.eval.saidi import episode_decisions, flow_items
from iotdrift.eval.saidi_services import SHARED_SERVICE_PORTS, drop_shared_services

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_saidi as rs  # noqa: E402  (_encode)
import saidi_diagnosis as sd  # noqa: E402  (seven_day_setup, _markdown)

TOL = 1e-12
MAIN_F = 0.01


def _sprt_curve(sprt: pd.DataFrame, rate: int) -> tuple[np.ndarray, np.ndarray]:
    """Seed-mean SPRT (mean time, macro-F1) over thresholds, sorted by time."""
    cell = sprt[sprt["rate"] == rate].groupby("threshold")[["mean_time_minutes", "macro_f1"]].mean()
    cell = cell.sort_values("mean_time_minutes")
    return cell["mean_time_minutes"].to_numpy(), cell["macro_f1"].to_numpy()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/final/saidi.yaml")
    parser.add_argument("--results", default="results/final", help="results root of the dataset")
    parser.add_argument("--out", default="results/final/round5/saidi_services")
    args = parser.parse_args()

    setup = sd.seven_day_setup(args.config)
    root, cfg, acc_cfg = setup["root"], setup["cfg"], setup["acc_cfg"]
    episodes, y_true, label_set = setup["episodes"], setup["y_true"], setup["label_set"]
    cap_ms, idle_ms, chrono = setup["cap_ms"], setup["idle_ms"], setup["chrono"]
    fractions = [float(f) for f in cfg["fractions"]]
    budgets_ms = [int(b) * MINUTE_MS for b in acc_cfg["budgets_minutes"]]
    arms = {
        "main": setup["signatures"],
        "services": drop_shared_services(setup["signatures"], setup["pre"], SHARED_SERVICE_PORTS),
        # port-only variant: NTP / DNS endpoints removed, shared-IP rule off
        "ports": drop_shared_services(
            setup["signatures"], setup["pre"], SHARED_SERVICE_PORTS, drop_shared_ips=False
        ),
    }
    out_dir = root / args.out
    results = root / args.results

    rows: list[dict[str, Any]] = []
    for rate in setup["rates"]:
        test = chrono[rate]["test"]
        avail = availability_frame(test, idle_ms)
        index = episode_flow_index(
            avail["device"].to_numpy(dtype=object), avail["avail_ms"].to_numpy(dtype="int64")
        )
        items = flow_items(test, setup["kinds"])
        for arm, signatures in arms.items():
            enc_sig, enc_flows = rs._encode(signatures, items)
            dec = episode_decisions(
                episodes, index, enc_flows, enc_sig, budgets_ms, fractions, cap_ms
            )
            for f in fractions:
                pred = dec["adaptive_pred"][f]
                times = dec["adaptive_time_minutes"][f]
                undecided = dec["adaptive_undecided"][f]
                score = score_labels(y_true, pred, label_set)
                rows.append(
                    {
                        "arm": arm,
                        "rate": rate,
                        "f": f,
                        "macro_f1": score["macro_f1"],
                        "accuracy": score["accuracy"],
                        "mean_time_min": float(np.mean(times)),
                        "median_time_min": float(np.median(times)),
                        "undecided_share": float(np.mean(undecided)),
                        "false_declarations": int(np.sum(~undecided & (pred != y_true))),
                    }
                )
        print(f"rate 1:{rate} done", flush=True)
    adaptive = pd.DataFrame(rows)

    # --- check: the main arm reproduces Task M-b -------------------------------
    reference = pd.read_csv(results / "saidi/adaptive.csv")
    reference = reference[reference["arm"] == "main"]
    merged = adaptive[adaptive["arm"] == "main"].merge(
        reference, on=["rate", "f"], suffixes=("", "_ref")
    )
    columns = ["macro_f1", "accuracy", "mean_time_min", "median_time_min", "undecided_share"]
    worst = max(float((merged[c] - merged[f"{c}_ref"]).abs().max()) for c in columns)
    print(f"check: main arm vs saidi/adaptive.csv, {len(merged)} rows, max |diff| {worst:.3g}")
    if len(merged) != len(reference) or worst > TOL:
        print("check FAILED; nothing written")
        return 1

    # --- matched time vs SPRT (Task L SPRT curve) ----------------------------------
    sprt = pd.read_csv(results / "accumulators/sprt.csv")
    matched = []
    for row in adaptive.itertuples(index=False):
        times, f1 = _sprt_curve(sprt, int(row.rate))
        value, clamped = interp_at_time(times, f1, row.mean_time_min)
        matched.append(
            {
                "arm": row.arm,
                "rate": row.rate,
                "f": row.f,
                "mean_time_min": row.mean_time_min,
                "macro_f1": row.macro_f1,
                "sprt_f1_at_m": value,
                "delta_f1": row.macro_f1 - value,
                "clamped": clamped,
            }
        )
    matched_df = pd.DataFrame(matched)
    sig_rows = [
        {"arm": arm, "device": device, "signature_size": len(items)}
        for arm, signatures in arms.items()
        for device, items in sorted(signatures.items())
    ]

    at_f = matched_df[np.isclose(matched_df["f"], MAIN_F)].pivot(
        index="rate", columns="arm", values="delta_f1"
    )
    # an alternative arm is "stronger" when it beats the main arm at matched time at >= 3 of 4 rates
    better = {arm: int((at_f[arm] > at_f["main"]).sum()) for arm in arms if arm != "main"}
    out_dir.mkdir(parents=True, exist_ok=True)
    adaptive.to_csv(out_dir / "adaptive.csv", index=False)
    matched_df.to_csv(out_dir / "matched_time.csv", index=False)
    pd.DataFrame(sig_rows).to_csv(out_dir / "signatures.csv", index=False)
    _report(out_dir, adaptive, matched_df, pd.DataFrame(sig_rows), better)
    for arm, n in better.items():
        print(
            f"{arm} arm better than main at matched time (f = {MAIN_F}) at {n}/4 rates; "
            f"stronger = {n >= 3}"
        )
    return 0


def _report(out_dir, adaptive, matched, signatures, better) -> None:
    sizes = signatures.groupby("arm")["signature_size"].agg(["sum", "min"]).reset_index()
    view = (
        adaptive[np.isclose(adaptive["f"], MAIN_F)]
        .merge(matched[["arm", "rate", "f", "delta_f1"]], on=["arm", "rate", "f"])[
            [
                "arm",
                "rate",
                "macro_f1",
                "accuracy",
                "mean_time_min",
                "false_declarations",
                "undecided_share",
                "delta_f1",
            ]
        ]
        .sort_values(["rate", "arm"])
    )
    lines = [
        "# Saidi-style rule without shared services (owner review items 4 and port-only)",
        "",
        "Arms: `main` (Task M-b), `services` (main + endpoints on port 123 / 53 and "
        "destination IPs seen for >= 2 devices in training removed) and `ports` (main + "
        "endpoints on port 123 / 53 removed only). 7-day Task L episodes; "
        "`delta_f1` = macro-F1 minus SPRT's macro-F1 at the same mean decision time "
        "(Task L curve). The main arm reproduces `saidi/adaptive.csv` exactly.",
        "",
        "## Signature sizes (sum over devices, smallest device)",
        "",
        sd._markdown(sizes, 0),
        "",
        f"## f = {MAIN_F}",
        "",
        sd._markdown(view),
        "",
    ]
    for arm, n in better.items():
        verdict = "**stronger than main**" if n >= 3 else "**not stronger than main**"
        lines.append(
            f"- `{arm}` better than `main` at matched time at {n} of 4 rates -> {verdict}."
        )
    lines.append("")
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
