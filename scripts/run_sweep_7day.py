#!/usr/bin/env python3
"""Round 5 (R5-2): window-length sweep on the 7-day setup (C1 from one setup).

Task K swept T on the long-horizon setup; the C1 headline mixed it with 7-day
numbers.  This run writes the Task K per-window predictions for the 7-day setup
(16 devices, chronological split, test 2016-11-23..24, export rule, each rate
trained on its own training split, Random Forest with n_jobs=1, the final 7-day
seeds) in the Task K layout, so ``scripts/sweep_report.py`` (unchanged) turns
them into the decomposition / bootstrap tables with ``configs/round5_sweep7_report.yaml``.

The setup mirrors ``scripts/run_windows.py main()`` (the final 7-day window run,
``results/final/window_summary_export.csv``).  The only horizon is ``7day``;
``in_per_horizon`` and ``in_core`` are both True (one device set).

Acceptance (before writing; exit 1 on failure): the seed-mean window macro-F1,
covered macro-F1 and coverage at every T the final window run has (1, 10, 60)
reproduce ``window_summary_export.csv`` (abs 1e-9).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from iotdrift.config import load_config
from iotdrift.data.labels import is_device_to_device, load_device_macs
from iotdrift.data.load import load_flows
from iotdrift.eval.windows import (
    idle_timeout_ms_for,
    reference_universe,
    score_windows,
    window_predictions,
)
from iotdrift.features.build import split_xy
from iotdrift.models.train import (
    aligned_proba,
    build_model_configs,
    filter_to_label_set,
    fit_model,
)
from iotdrift.provenance import write_run_metadata
from iotdrift.splits.chrono import chronological_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_sweep  # noqa: E402  (join_universe, _sort_windows)
import run_windows as rw  # noqa: E402  (_project_root, _resolve, select_train)

HORIZON = "7day"
TOL = 1e-9


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/round5_sweep7.yaml")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    started = time.perf_counter()
    cfg_path = Path(args.config).resolve()
    root = rw._project_root(cfg_path)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    window_cfg_path = rw._resolve(root, cfg["windows_config"])
    window_cfg = yaml.safe_load(window_cfg_path.read_text(encoding="utf-8"))
    baseline_cfg_path = rw._resolve(root, window_cfg["baseline_config"])
    baseline_cfg = yaml.safe_load(baseline_cfg_path.read_text(encoding="utf-8"))
    data_cfg_path = rw._resolve(root, baseline_cfg["data_config"])
    data_config = load_config(data_cfg_path)
    split_cfg_path = rw._resolve(root, baseline_cfg["split_config"])
    split_cfg = yaml.safe_load(split_cfg_path.read_text(encoding="utf-8"))

    # --- settings: the final 7-day window run (run_windows.main 245-300) ------
    model = str(cfg["model"])
    model_cfg = build_model_configs([model], baseline_cfg["models"], True)[model]
    rates = [int(r) for r in baseline_cfg["rates"]]
    seeds = [int(s) for s in baseline_cfg["seeds"]]
    bins = sorted(int(b) for b in cfg["bin_minutes"])
    rule = str(window_cfg.get("window_rule", "export"))
    aggregate = str(window_cfg.get("aggregate", "mean"))
    timeout_mode = str(window_cfg.get("timeout_mode", "fixed"))
    train_rate = str(window_cfg.get("train_rate", "same"))
    exclude = () if bool(window_cfg.get("use_src_port", True)) else ("src_port",)
    label_cfg = baseline_cfg["label_set"]
    reference_rate = int(label_cfg["reference_rate"])
    min_train_flows = int(label_cfg["min_train_flows"])
    max_train_rows = int(baseline_cfg["max_train_rows_per_class"])
    categorical = [str(c) for c in baseline_cfg["categorical_features"]]
    drop_d2d = bool(baseline_cfg.get("drop_device_to_device", False))
    devices_csv = data_config.paths.devices_csv
    idle_ms = {
        r: idle_timeout_ms_for(data_config.flows, r, timeout_mode) for r in [*rates, reference_rate]
    }
    flow_dir = Path(data_config.flows["out_dir"])
    all_days = [
        str(d) for d in split_cfg["train_days"] + split_cfg["val_days"] + split_cfg["test_days"]
    ]
    train_days = [str(d) for d in split_cfg["train_days"]]

    cache: dict[int, pd.DataFrame] = {}

    def get_flows(rate: int) -> pd.DataFrame:
        if rate not in cache:
            frame = load_flows(flow_dir, rate, all_days)
            if drop_d2d:
                frame = frame.loc[~is_device_to_device(frame, devices_csv)].reset_index(drop=True)
            cache[rate] = frame
        return cache[rate]

    reference = get_flows(reference_rate)
    train_counts = reference[reference["day"].isin(train_days)]["device"].value_counts()
    catalog = set(load_device_macs(devices_csv).values())
    all_devices = sorted(set(reference["device"].unique()) | catalog)
    label_set = sorted(d for d in all_devices if int(train_counts.get(d, 0)) >= min_train_flows)
    chrono: dict[int, dict[str, pd.DataFrame]] = {}
    for rate in sorted(set(rates) | {reference_rate}):
        splits, _ = chronological_split(get_flows(rate), split_cfg)
        splits, _ = filter_to_label_set(splits, label_set)
        chrono[rate] = splits

    # --- universe: 1:1 test split after the boundary drop (run_windows 325-340) --
    test1 = chrono[reference_rate]["test"]
    universe_frames = []
    for b in bins:
        windows = reference_universe(
            test1, b, label_set, rule=rule, idle_timeout_ms=idle_ms[reference_rate]
        )
        universe_frames.append(
            windows.assign(
                horizon=HORIZON, bin_minutes=np.int16(b), in_per_horizon=True, in_core=True
            )
        )
    universe = pd.concat(universe_frames, ignore_index=True)
    universe = universe[["horizon", "bin_minutes", "device", "bin", "in_per_horizon", "in_core"]]
    universe = run_sweep._sort_windows(universe, [HORIZON])
    universe["bin_minutes"] = universe["bin_minutes"].astype("int16")
    universe["bin"] = universe["bin"].astype("int64")
    universe_by_bin = {
        int(b): g[["device", "bin"]].reset_index(drop=True)
        for b, g in universe.groupby("bin_minutes", sort=False)
    }

    # --- jobs ---------------------------------------------------------------
    pred_frames: list[pd.DataFrame] = []
    scores: dict[tuple[int, int], list[dict]] = {}
    for rate, seed in tqdm([(r, s) for r in rates for s in seeds], desc="sweep7", unit="fit"):
        pipeline = fit_model(
            rw.select_train(chrono, rate, train_rate),
            label_set,
            model,
            model_cfg,
            categorical,
            max_train_rows,
            seed,
            exclude_features=exclude,
        )
        test = chrono[rate]["test"]
        test = test[test["device"].isin(label_set)].reset_index(drop=True)
        X_test, _ = split_xy(test, label_set, exclude=exclude)
        proba = aligned_proba(pipeline, X_test, label_set)
        for b in bins:
            preds = window_predictions(
                test, proba, label_set, b, aggregate, rule=rule, idle_timeout_ms=idle_ms[rate]
            )
            scores.setdefault((rate, b), []).append(
                score_windows(universe_by_bin[b], preds, label_set)
            )
            merged, _ = run_sweep.join_universe(universe_by_bin[b], preds)
            merged["rate"] = np.int16(rate)
            merged["model"] = model
            merged["seed"] = np.int8(seed)
            merged["horizon"] = HORIZON
            merged["bin_minutes"] = np.int16(b)
            pred_frames.append(merged)
        tqdm.write(f"rate=1:{rate} seed={seed} done ({time.perf_counter() - started:.0f} s)")

    # --- acceptance vs the final 7-day window run ---------------------------
    # A sensitivity config (e.g. the guard-off run) sets acceptance_csv: null, because
    # its numbers are meant to differ from the main run.
    if cfg.get("acceptance_csv") is None:
        print("acceptance skipped (acceptance_csv: null, sensitivity run)")
    else:
        status = _accept(rw._resolve(root, cfg["acceptance_csv"]), scores, model, rule)
        if status:
            return status
    if args.check_only:
        print("--check-only so nothing written")
        return 0

    universe_path = rw._resolve(root, cfg["output"]["universe_parquet"])
    preds_path = rw._resolve(root, cfg["output"]["predictions_parquet"])
    preds_path.parent.mkdir(parents=True, exist_ok=True)
    _write_outputs(
        cfg,
        root,
        rw,
        universe,
        universe_path,
        preds_path,
        pred_frames,
        model,
        model_cfg,
        seeds,
        rates,
        bins,
        rule,
        train_rate,
        label_set,
        [cfg_path, window_cfg_path, baseline_cfg_path, data_cfg_path, split_cfg_path],
    )
    print(f"elapsed: {time.perf_counter() - started:.1f} s")
    return 0


def _accept(reference_csv: Path, scores: dict, model: str, rule: str) -> int:
    """Compare seed-mean window scores with the final 7-day window run (0 = pass)."""
    ref = pd.read_csv(reference_csv)
    ref = ref[(ref["model"] == model) & (ref["window_rule"] == rule)]
    errors: list[str] = []
    n = 0
    for row in ref.itertuples(index=False):
        key = (int(row.rate), int(row.bin_minutes))
        if key not in scores:
            continue
        cells = scores[key]
        for name, col in (
            ("window_macro_f1", "window_macro_f1_mean"),
            ("covered_macro_f1", "covered_macro_f1_mean"),
            ("coverage", "coverage"),
        ):
            got = float(np.mean([c[name] for c in cells]))
            n += 1
            if abs(got - float(getattr(row, col))) > TOL:
                errors.append(f"{key} {name}: {got} vs {getattr(row, col)}")
    print(f"acceptance: {n} values vs {reference_csv.name}, {len(errors)} differ")
    if errors or n == 0:
        print("acceptance FAILED; nothing written")
        for line in errors[:20]:
            print("  " + line)
        return 1
    print("acceptance passed")
    return 0


def _write_outputs(
    cfg,
    root,
    rw,
    universe,
    universe_path,
    preds_path,
    pred_frames,
    model,
    model_cfg,
    seeds,
    rates,
    bins,
    rule,
    train_rate,
    label_set,
    config_paths,
) -> None:
    """Write the universe, the per-window predictions and the provenance sidecar."""
    universe.to_parquet(universe_path, index=False)
    columns = ["rate", "model", "seed", "horizon", "bin_minutes", "device", "bin", "pred"]
    predictions = run_sweep._sort_windows(pd.concat(pred_frames, ignore_index=True), [HORIZON])
    predictions = predictions.astype(
        {
            "rate": "int16",
            "model": "category",
            "seed": "int8",
            "horizon": "category",
            "bin_minutes": "int16",
            "device": "category",
            "bin": "int64",
            "pred": "category",
        }
    )[columns]
    predictions.to_parquet(preds_path, index=False)
    print(
        f"Wrote {universe_path} ({len(universe)} rows) and {preds_path} ({len(predictions)} rows)"
    )
    write_run_metadata(
        preds_path,
        config_paths=config_paths,
        seeds=seeds,
        extra={
            "label_set": label_set,
            "rates": rates,
            "bins": bins,
            "model": model,
            "model_n_jobs": model_cfg.get("n_jobs"),
            "window_rule": rule,
            "train_rate": train_rate,
            "acceptance": "skipped" if cfg.get("acceptance_csv") is None else "passed",
        },
    )


if __name__ == "__main__":
    raise SystemExit(main())
