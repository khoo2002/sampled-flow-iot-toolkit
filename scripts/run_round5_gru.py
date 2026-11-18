#!/usr/bin/env python3
"""Round 5 (R5-3, decision 2): re-train the Task O GRU accumulator and dump its decisions.

Runs ``scripts/run_gru_accumulator.py main()`` unchanged (imported, not edited)
with ``configs/round5_gru.yaml``, whose outputs point to
``results/final/round5/gru/``.  The two prediction calls of that script
(``predict_budgets`` / ``predict_adaptive``) are wrapped so that the
per-episode decisions are captured; they are written in the R5-1a dump layout
to ``data/interim/final/round5/episodes_7day_gru_r<rate>.parquet``:

* method ``gru`` (param = budget): the decision at every budget;
* method ``gru_adaptive`` (param = p): the confidence-stop decision; its anytime
  decision at budget t is its own decision if it stopped by t, otherwise the GRU
  arg-max at t (the same forced rule as the cap).

Checks after the run (printed; exit 1 when one fails):
1. the captured decisions, scored against the episode devices of the R5-1a dump,
   reproduce the summary/adaptive CSVs the run just wrote (abs 1e-12) - this
   proves the episode alignment with the R5-1a dumps (paired bootstrap);
2. the re-trained GRU vs the Task O numbers in ``results/final/gru_accumulator``:
   the max |diff| of macro-F1 (summary and adaptive) must stay within
   ``--tolerance`` (torch trains with 4 threads, so it is not bit-identical).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
import yaml

from iotdrift.eval.accumulators import score_labels
from iotdrift.eval.round5 import assemble_dump


def _load(name: str) -> ModuleType:
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    return __import__(name)


def _anytime(pred, times, forced, budgets) -> dict[int, np.ndarray]:
    """Own decision once stopped (time <= t), otherwise the forced decision at t."""
    out = {}
    for budget in budgets:
        out[budget] = np.where(np.asarray(times) <= budget, pred, forced[budget]).astype(object)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/round5_gru.yaml")
    parser.add_argument("--tolerance", type=float, default=0.02)
    args = parser.parse_args()

    g = _load("run_gru_accumulator")
    cfg_path = Path(args.config).resolve()
    root = cfg_path.parents[1]
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    acc_cfg = yaml.safe_load((root / cfg["accumulators_config"]).read_text(encoding="utf-8"))
    rates = [int(r) for r in acc_cfg["rates"]]
    seeds = [int(s) for s in acc_cfg["seeds"]]
    budgets = [int(b) for b in acc_cfg["budgets_minutes"]]
    dump_dir = root / cfg["round5"]["dump_dir"]
    reference_dir = root / cfg["round5"]["reference_dir"]

    # The script loops seeds (outer) x rates (inner) and calls predict_budgets then
    # predict_adaptive once per (seed, rate).
    order = [(seed, rate) for seed in seeds for rate in rates]
    captured: list[dict[str, Any]] = []
    real_budgets, real_adaptive = g.predict_budgets, g.predict_adaptive

    def predict_budgets(*a, **k):
        out = real_budgets(*a, **k)
        captured.append({"budget": out})
        return out

    def predict_adaptive(*a, **k):
        out = real_adaptive(*a, **k)
        captured[-1]["adaptive"] = out
        return out

    g.predict_budgets, g.predict_adaptive = predict_budgets, predict_adaptive
    sys.argv = [sys.argv[0], "--config", str(cfg_path)]
    status = g.main()
    if status:
        return status
    if len(captured) != len(order):
        print(f"captured {len(captured)} prediction calls, expected {len(order)}")
        return 1

    # Episode devices in episode_id order, from the R5-1a dump of the same rate.
    errors: list[str] = []
    summary = pd.read_csv(root / cfg["output"]["summary_csv"])
    adaptive = pd.read_csv(root / cfg["output"]["adaptive_csv"])
    frames: dict[int, list[pd.DataFrame]] = {rate: [] for rate in rates}
    for (seed, rate), cap in zip(order, captured, strict=True):
        ref = pd.read_parquet(
            dump_dir / f"episodes_7day_r{rate}.parquet",
            columns=["seed", "episode_id", "device", "method", "param"],
        )
        ref = ref[(ref["seed"] == seeds[0]) & (ref["method"] == "first_flow")]
        ref = ref.sort_values("episode_id")
        devices = ref["device"].to_numpy(dtype=object)
        label_set = sorted(set(devices.tolist()))
        for budget in budgets:
            got = score_labels(devices, cap["budget"][budget], label_set)["macro_f1"]
            want = summary.query("rate == @rate and seed == @seed and t == @budget")["macro_f1"]
            if len(want) != 1 or abs(got - float(want.iloc[0])) > 1e-12:
                errors.append(f"alignment gru r{rate} s{seed} t{budget}: {got} vs {list(want)}")
        points = [
            {
                "method": "gru",
                "param": str(b),
                "pred": cap["budget"][b],
                "time_min": np.full(len(devices), float(b)),
                "anytime": cap["budget"],
            }
            for b in budgets
        ]
        for p, cell in cap["adaptive"].items():
            got = score_labels(devices, cell["y_pred"], label_set)["macro_f1"]
            want = adaptive.query("rate == @rate and seed == @seed and p == @p")["macro_f1"]
            if len(want) != 1 or abs(got - float(want.iloc[0])) > 1e-12:
                errors.append(f"alignment gru_adaptive r{rate} s{seed} p{p}: {got}")
            points.append(
                {
                    "method": "gru_adaptive",
                    "param": f"{p:g}",
                    "pred": cell["y_pred"],
                    "time_min": cell["time_minutes"],
                    "anytime": _anytime(
                        cell["y_pred"], cell["time_minutes"], cap["budget"], budgets
                    ),
                }
            )
        frames[rate].append(
            assemble_dump(rate, seed, devices, ref["episode_id"].to_numpy(), points, budgets)
        )

    # Re-trained vs Task O (tolerance; torch with 4 threads is not bit-identical).
    for name, keys in (
        ("summary.csv", ["rate", "seed", "t"]),
        ("adaptive.csv", ["rate", "seed", "p"]),
    ):
        new = pd.read_csv(root / cfg["output"][name.replace(".csv", "_csv")])
        old = pd.read_csv(reference_dir / name)
        merged = new.merge(old, on=keys, suffixes=("", "_old"))
        diff = (merged["macro_f1"] - merged["macro_f1_old"]).abs()
        print(
            f"re-train vs Task O {name}: {len(merged)} rows, max |dF1| = {diff.max():.4g}, "
            f"mean = {diff.mean():.4g}"
        )
        if len(merged) != len(old) or diff.max() > args.tolerance:
            errors.append(f"{name}: re-trained GRU differs from Task O beyond {args.tolerance}")

    if errors:
        print("checks FAILED; dumps not written")
        for line in errors[:30]:
            print("  " + line)
        return 1
    for rate in rates:
        path = dump_dir / f"episodes_7day_gru_r{rate}.parquet"
        pd.concat(frames[rate], ignore_index=True).to_parquet(path, index=False)
        print(f"Wrote {path}")
    print("checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
