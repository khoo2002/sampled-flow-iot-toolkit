#!/usr/bin/env python3
"""Evidence-accumulation test (Task P0-2) go/no-go runner.

Reuses the Round 2 window pipeline (same label set, chronological split, train
at the test rate, mean-probability windows) and adds calibration, sliding /
Bayesian accumulation and SPRT stopping.  Everything is config-driven through
``configs/accumulate.yaml``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from iotdrift.config import load_config
from iotdrift.data.labels import is_device_to_device, load_device_macs
from iotdrift.data.load import load_flows
from iotdrift.eval.accumulate import (
    availability_frame,
    episode_predictions,
    fixed_predictions,
    monotone_envelope,
    occupied_bins,
    per_device_minute_counts,
    reached_x,
    saving_analysis,
    score_decisions,
    score_sprt,
    sliding_bayes_predictions,
    sprt_predictions,
    test_grid_bounds,
)
from iotdrift.eval.report import final_tag, tagged_path
from iotdrift.eval.windows import reference_universe
from iotdrift.features.build import split_xy
from iotdrift.models.calibration import apply_temperature, ece, fit_temperature, nll, smooth
from iotdrift.models.train import (
    aligned_proba,
    build_model_configs,
    filter_to_label_set,
    fit_model,
)
from iotdrift.provenance import write_run_metadata
from iotdrift.splits.chrono import chronological_split

METHODS = ["fixed", "sliding", "bayes", "bayes_raw"]
SPRT_METHOD = "sprt"


def _project_root(config_path: Path) -> Path:
    """Infer the project root from the config file location.

    The config lives under ``<root>/configs`` or a generated mirror such as
    ``<root>/configs/final``, so the root is the parent of the ``configs``
    directory on the path.
    """
    config_path = config_path.resolve()
    for parent in config_path.parents:
        if parent.name == "configs":
            return parent.parent
    return config_path.parent


def _resolve(root: Path, value: str | Path) -> Path:
    """Resolve a YAML path value (absolute or relative to root)."""
    path = Path(value)
    return path if path.is_absolute() else (root / path).resolve()


def _load_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML file as a dict (empty file -> empty dict)."""
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def main() -> int:
    """CLI entry point for the accumulation test."""
    parser = argparse.ArgumentParser(description="Evidence-accumulation go/no-go test.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/accumulate.yaml",
        help="Path to the accumulation config (default: configs/accumulate.yaml)",
    )
    parser.add_argument(
        "--final",
        action="store_true",
        help="Final run: n_jobs=1 for the model (plus LightGBM deterministic), "
        "and outputs get a _final tag so development files are not overwritten",
    )
    args = parser.parse_args()

    cfg_path = Path(args.config).resolve()
    root = _project_root(cfg_path)
    cfg = _load_yaml(cfg_path)

    windows_cfg_path = _resolve(root, cfg["windows_config"])
    window_cfg = _load_yaml(windows_cfg_path)
    baseline_cfg_path = _resolve(root, window_cfg["baseline_config"])
    baseline_cfg = _load_yaml(baseline_cfg_path)
    data_cfg_path = _resolve(root, baseline_cfg["data_config"])
    data_config = load_config(data_cfg_path)
    split_cfg_path = _resolve(root, baseline_cfg["split_config"])
    split_cfg = _load_yaml(split_cfg_path)

    # --- settings ---------------------------------------------------------
    out_dir = Path(data_config.flows["out_dir"])
    timeout_mode = str(window_cfg.get("timeout_mode", "fixed"))
    flow_dir = out_dir
    if timeout_mode == "scaled":
        flow_dir = Path(str(out_dir) + str(data_config.flows["scaled_out_suffix"]))
    all_days = (
        list(split_cfg["train_days"]) + list(split_cfg["val_days"]) + list(split_cfg["test_days"])
    )
    train_days = [str(day) for day in split_cfg["train_days"]]
    test_days = [str(day) for day in split_cfg["test_days"]]

    model = str(cfg["model"])
    # --final pins n_jobs=1 (and LightGBM deterministic) for a reproducible run.
    model_cfg = build_model_configs([model], baseline_cfg["models"], args.final)[model]
    rates = [int(rate) for rate in cfg["rates"]]
    base_seeds = [int(seed) for seed in cfg["seeds"]]
    extra_rate = int(cfg["extra_seeds_rate"])
    extra_seeds = [int(seed) for seed in cfg["extra_seeds"]]
    horizons = [int(h) for h in cfg["horizons"]]
    step_minutes = int(cfg["step_minutes"])
    step_ms = step_minutes * 60_000
    eps = float(cfg["smoothing_eps"])
    bounds = tuple(cfg["temperature_bounds"])
    n_bins = int(cfg["ece_bins"])

    sprt_cfg = cfg["sprt"]
    episode_every = int(sprt_cfg["episode_every_minutes"])
    max_minutes = int(sprt_cfg["max_minutes"])
    thresholds = [float(value) for value in sprt_cfg["thresholds"]]
    go_cfg = cfg["go"]

    use_src_port = bool(window_cfg.get("use_src_port", True))
    exclude_features = () if use_src_port else ("src_port",)

    # Export rule: a flow is emitted (available) idle_timeout_s after it ends.
    idle_timeout_ms = int(float(data_config.flows["idle_timeout_s"]) * 1000)

    label_cfg = baseline_cfg["label_set"]
    reference_rate = int(label_cfg["reference_rate"])
    min_train_flows = int(label_cfg["min_train_flows"])
    max_train_rows = int(baseline_cfg["max_train_rows_per_class"])
    categorical_features = [str(column) for column in baseline_cfg["categorical_features"]]
    drop_d2d = bool(baseline_cfg.get("drop_device_to_device", False))
    devices_csv = data_config.paths.devices_csv

    # --- flows, label set and chronological splits (as run_windows.py) ----
    flow_cache: dict[int, pd.DataFrame] = {}

    def get_flows(rate: int) -> pd.DataFrame:
        """Load (and cache) the 7-day flow frame for ``rate``."""
        if rate not in flow_cache:
            frame = load_flows(flow_dir, rate, all_days)
            if drop_d2d:
                frame = frame.loc[~is_device_to_device(frame, devices_csv)].reset_index(drop=True)
            flow_cache[rate] = frame
        return flow_cache[rate]

    reference = get_flows(reference_rate)
    train_counts = reference[reference["day"].isin(train_days)]["device"].value_counts()
    catalog_devices = set(load_device_macs(devices_csv).values())
    all_devices = sorted(set(reference["device"].unique()) | catalog_devices)
    label_set = sorted(
        device for device in all_devices if int(train_counts.get(device, 0)) >= min_train_flows
    )
    if not label_set:
        print("label set is empty; check min_train_flows", file=sys.stderr)
        return 1

    chrono_splits: dict[int, dict[str, pd.DataFrame]] = {}
    for rate in sorted(set(rates) | {reference_rate}):
        splits, _ = chronological_split(get_flows(rate), split_cfg)
        splits, _ = filter_to_label_set(splits, label_set)
        chrono_splits[rate] = splits

    # Universe: the 1:1 test split after the boundary drop, plus per-bin counts.
    test_rate1 = chrono_splits[reference_rate]["test"]
    grid_start, grid_len = test_grid_bounds(test_days, step_ms)
    universes = {h: reference_universe(test_rate1, h, label_set) for h in horizons}
    universe_counts = per_device_minute_counts(test_rate1, grid_start, grid_len, step_ms)

    # --- fit per rate/seed and accumulate ---------------------------------
    results: dict[int, dict[int, dict[str, Any]]] = {}
    for rate in rates:
        seeds = base_seeds + (extra_seeds if rate == extra_rate else [])
        results[rate] = {}
        for seed in tqdm(seeds, desc=f"rate {rate}", unit="seed"):
            splits = chrono_splits[rate]
            pipeline = fit_model(
                splits["train"],
                label_set,
                model,
                model_cfg,
                categorical_features,
                max_train_rows,
                seed,
                exclude_features=exclude_features,
            )

            # Temperature is fitted on the validation day at this rate.
            X_val, y_val = split_xy(splits["val"], label_set, exclude=exclude_features)
            proba_val = aligned_proba(pipeline, X_val, label_set)
            y_val_idx = np.array([label_set.index(str(device)) for device in y_val])
            tau = fit_temperature(smooth(proba_val, eps), y_val_idx, bounds)

            X_test, y_test = split_xy(splits["test"], label_set, exclude=exclude_features)
            proba = aligned_proba(pipeline, X_test, label_set)
            test_label = splits["test"][splits["test"]["device"].isin(label_set)].reset_index(
                drop=True
            )
            y_test_idx = np.array([label_set.index(str(device)) for device in y_test])

            raw = smooth(proba, eps)
            scaled = apply_temperature(raw, tau)
            logp = np.log(scaled)
            logp_raw = np.log(raw)

            raw_ece, raw_bins = ece(raw, y_test_idx, n_bins)
            scaled_ece, scaled_bins = ece(scaled, y_test_idx, n_bins)
            calibration = {
                "raw": {
                    "ece": raw_ece,
                    "nll": nll(raw, y_test_idx),
                    "n": int(len(y_test_idx)),
                    "bins": raw_bins,
                },
                "scaled": {
                    "ece": scaled_ece,
                    "nll": nll(scaled, y_test_idx),
                    "n": int(len(y_test_idx)),
                    "bins": scaled_bins,
                },
            }

            fixed = {
                h: fixed_predictions(test_label, proba, label_set, universes[h], h)
                for h in horizons
            }
            sliding_bayes = sliding_bayes_predictions(
                test_label,
                proba,
                logp,
                logp_raw,
                label_set,
                universe_counts,
                grid_start,
                grid_len,
                horizons,
                step_ms,
            )
            method_scores = {
                "sliding": {
                    h: score_decisions(
                        sliding_bayes["y_true"][h], sliding_bayes["sliding"][h], label_set
                    )
                    for h in horizons
                },
                "bayes": {
                    h: score_decisions(
                        sliding_bayes["y_true"][h], sliding_bayes["bayes"][h], label_set
                    )
                    for h in horizons
                },
                "bayes_raw": {
                    h: score_decisions(
                        sliding_bayes["y_true"][h], sliding_bayes["bayes_raw"][h], label_set
                    )
                    for h in horizons
                },
            }
            episodes = sprt_predictions(
                test_label,
                logp,
                label_set,
                universe_counts,
                grid_start,
                grid_len,
                episode_every,
                max_minutes,
                thresholds,
                step_ms,
            )
            sprt = {t: score_sprt(episodes[t], label_set) for t in thresholds}

            # Fixed-budget baselines on the SPRT episode universe, under the
            # start rule and the export rule (flows available only after end +
            # idle timeout).  The episode universe itself is unchanged.
            avail_label = availability_frame(test_label, idle_timeout_ms)
            episode_start = episode_predictions(
                test_label,
                proba,
                logp,
                label_set,
                universe_counts,
                grid_start,
                grid_len,
                episode_every,
                max_minutes,
                horizons,
                "flow_start_ms",
                step_ms,
            )
            episode_export = episode_predictions(
                avail_label,
                proba,
                logp,
                label_set,
                universe_counts,
                grid_start,
                grid_len,
                episode_every,
                max_minutes,
                horizons,
                "avail_ms",
                step_ms,
            )
            sprt_export = sprt_predictions(
                avail_label,
                logp,
                label_set,
                universe_counts,
                grid_start,
                grid_len,
                episode_every,
                max_minutes,
                thresholds,
                step_ms,
                "avail_ms",
            )
            episode_scores = {
                timing: _score_episode_set(episodes_by_timing, horizons, label_set)
                for timing, episodes_by_timing in (
                    ("start", episode_start),
                    ("export", episode_export),
                )
            }

            results[rate][seed] = {
                "tau": tau,
                "calibration": calibration,
                "fixed": fixed,
                "sliding": method_scores["sliding"],
                "bayes": method_scores["bayes"],
                "bayes_raw": method_scores["bayes_raw"],
                "sprt": sprt,
                "fixed_episode": {
                    timing: {h: scores[h] for h in horizons}
                    for timing, scores in (
                        ("start", episode_scores["start"]["fixed"]),
                        ("export", episode_scores["export"]["fixed"]),
                    )
                },
                "bayes_episode": {
                    timing: {h: scores[h] for h in horizons}
                    for timing, scores in (
                        ("start", episode_scores["start"]["bayes"]),
                        ("export", episode_scores["export"]["bayes"]),
                    )
                },
                "sprt_export": {t: score_sprt(sprt_export[t], label_set) for t in thresholds},
            }
            tqdm.write(
                f"rate=1:{rate} seed={seed} tau={tau:.3f} "
                f"fixed(H=10)={fixed[10]['macro_f1']:.4f} "
                f"bayes(H=10)={method_scores['bayes'][10]['macro_f1']:.4f}"
            )

    summary_rows = _summary_rows(results, horizons)
    sprt_rows = _sprt_rows(results, thresholds)
    calibration_rows = _calibration_rows(results)
    t09_rows = _t09_rows(results, horizons, thresholds, float(go_cfg["target_f1"]))
    episode_rows = _episode_rows(results, horizons)
    sprt_export_rows = _sprt_export_rows(results, thresholds)
    go = _go_analysis(results, go_cfg, horizons, thresholds)
    same_episode = _same_episode_analysis(results, go_cfg, horizons, thresholds)
    # The Round 2 window metrics path is config-driven (see configs/accumulate.yaml).
    sanity = _sanity_check(
        results,
        _resolve(root, cfg.get("window_metrics_json", "results/window_metrics.json")),
        horizons,
    )

    # --final writes to a separate file set so development outputs survive.
    out_tag = final_tag(None, args.final)

    _plot_f1_vs_h(
        results,
        horizons,
        rates,
        tagged_path(_resolve(root, cfg["output"]["f1_figure"]), out_tag),
    )
    _plot_sprt(
        results,
        horizons,
        rates,
        thresholds,
        tagged_path(_resolve(root, cfg["output"]["sprt_figure"]), out_tag),
    )
    _plot_reliability(
        results, rates, tagged_path(_resolve(root, cfg["output"]["reliability_figure"]), out_tag)
    )
    _plot_episode(
        results,
        horizons,
        rates,
        thresholds,
        tagged_path(_resolve(root, cfg["output"]["episode_figure"]), out_tag),
    )

    output = cfg["output"]
    summary_csv = tagged_path(_resolve(root, output["summary_csv"]), out_tag)
    _write_csv(summary_rows, summary_csv)
    _write_csv(sprt_rows, tagged_path(_resolve(root, output["sprt_csv"]), out_tag))
    _write_csv(calibration_rows, tagged_path(_resolve(root, output["calibration_csv"]), out_tag))
    _write_csv(t09_rows, tagged_path(_resolve(root, output["t09_csv"]), out_tag))
    _write_csv(episode_rows, tagged_path(_resolve(root, output["episode_csv"]), out_tag))
    _write_csv(sprt_export_rows, tagged_path(_resolve(root, output["sprt_export_csv"]), out_tag))
    _write_report(
        results,
        horizons,
        rates,
        thresholds,
        summary_rows,
        sprt_rows,
        calibration_rows,
        t09_rows,
        episode_rows,
        sprt_export_rows,
        go,
        same_episode,
        sanity,
        {
            "rates": rates,
            "seed": base_seeds[0] if base_seeds else 0,
            "extra_rate": extra_rate,
            "extra_seeds": extra_seeds,
            "eps": eps,
            "bounds": bounds,
            "step_minutes": step_minutes,
            "model": model,
            "test_days": test_days,
            "reference_rate": reference_rate,
            "timeout_mode": timeout_mode,
            "idle_timeout_s": data_config.flows["idle_timeout_s"],
        },
        tagged_path(_resolve(root, output["report_md"]), out_tag),
    )

    # Provenance sidecar next to the summary CSV (Task J-b).
    meta_path = write_run_metadata(
        summary_csv,
        config_paths=[cfg_path, windows_cfg_path, data_cfg_path, baseline_cfg_path, split_cfg_path],
        seeds=base_seeds,
        extra={
            "final": bool(args.final),
            "model": model,
            "model_n_jobs": model_cfg.get("n_jobs"),
            "timeout_mode": timeout_mode,
            "window_rule": "start",
            "n_meters": int(data_config.flows.get("n_meters", 0)),
        },
    )
    print(f"Wrote {meta_path}")

    print("\n=== Round 2 sanity check (rate 1:100, seed 0) ===")
    for line in sanity["lines"]:
        print(line)
    print(f"all matched to 1e-9: {sanity['ok']}")

    print("\n=== tau per rate (seed 0) ===")
    for rate in rates:
        print(f"1:{rate}: tau={results[rate][0]['tau']:.4f}")

    print("\n=== T_0.9 (minutes) ===")
    for row in t09_rows:
        value = "not reached" if not row["reached"] else f"{row['t09_minutes']:.3f}"
        print(f"1:{row['rate']} seed={row['seed']} {row['method']:<9} {value}")

    print("\n=== GO block (pooled-window comparison, original) ===")
    for line in go["lines"]:
        print(line)

    print("\n=== Same-episode comparison (GO block) ===")
    for line in same_episode["lines"]:
        print(line)
    for timing, decision in same_episode["decisions"].items():
        print(f"same-episode decision ({timing}): {decision}")

    return 0


# --------------------------------------------------------------------------- #
# Row builders
# --------------------------------------------------------------------------- #
def _summary_rows(
    results: dict[int, dict[int, dict[str, Any]]],
    horizons: list[int],
) -> list[dict[str, Any]]:
    """One row per (rate, seed, method, horizon) with coverage and accuracy."""
    rows: list[dict[str, Any]] = []
    for rate, seeds in results.items():
        for seed, entry in seeds.items():
            for method in METHODS:
                for horizon in horizons:
                    score = entry[method][horizon]
                    rows.append(
                        {
                            "rate": rate,
                            "seed": seed,
                            "method": method,
                            "horizon": horizon,
                            "macro_f1": score["macro_f1"],
                            "coverage": score["coverage"],
                            "covered_macro_f1": score["covered_macro_f1"],
                            "accuracy": score["accuracy"],
                            "n_universe": score["n_universe"],
                            "n_covered": score["n_covered"],
                        }
                    )
    return rows


def _score_episode_set(
    episodes: dict[int, dict[str, np.ndarray]],
    horizons: list[int],
    label_set: list[str],
) -> dict[str, dict[int, dict[str, Any]]]:
    """Score the fixed and Bayesian fixed-budget baselines per horizon.

    Every episode decides at its budget ``H``, so ``stopped`` is all-False and
    ``mean_time`` equals ``H``; the score then follows ``score_sprt``.
    """
    out: dict[str, dict[int, dict[str, Any]]] = {"fixed": {}, "bayes": {}}
    for horizon in horizons:
        episode = episodes[horizon]
        stopped = np.zeros(len(episode["y_true"]), dtype=bool)
        for method in ("fixed", "bayes"):
            out[method][horizon] = score_sprt(
                {
                    "y_true": episode["y_true"],
                    "y_pred": episode[method],
                    "times": episode["times"],
                    "stopped": stopped,
                },
                label_set,
            )
    return out


def _sprt_rows(
    results: dict[int, dict[int, dict[str, Any]]],
    thresholds: list[float],
) -> list[dict[str, Any]]:
    """One SPRT row per (rate, seed, threshold)."""
    rows: list[dict[str, Any]] = []
    for rate, seeds in results.items():
        for seed, entry in seeds.items():
            for threshold in thresholds:
                score = entry[SPRT_METHOD][threshold]
                rows.append(
                    {
                        "rate": rate,
                        "seed": seed,
                        "threshold": threshold,
                        "macro_f1": score["macro_f1"],
                        "accuracy": score["accuracy"],
                        "mean_time_minutes": score["mean_time"],
                        "share_stopped": score["share_stopped"],
                        "n_episodes": score["n_episodes"],
                    }
                )
    return rows


def _sprt_export_rows(
    results: dict[int, dict[int, dict[str, Any]]],
    thresholds: list[float],
) -> list[dict[str, Any]]:
    """One export-timing SPRT row per (rate, seed, threshold) (same columns)."""
    rows: list[dict[str, Any]] = []
    for rate, seeds in results.items():
        for seed, entry in seeds.items():
            for threshold in thresholds:
                score = entry["sprt_export"][threshold]
                rows.append(
                    {
                        "rate": rate,
                        "seed": seed,
                        "threshold": threshold,
                        "macro_f1": score["macro_f1"],
                        "accuracy": score["accuracy"],
                        "mean_time_minutes": score["mean_time"],
                        "share_stopped": score["share_stopped"],
                        "n_episodes": score["n_episodes"],
                    }
                )
    return rows


def _episode_rows(
    results: dict[int, dict[int, dict[str, Any]]],
    horizons: list[int],
) -> list[dict[str, Any]]:
    """One row per (rate, seed, method, H, timing) on the episode universe."""
    rows: list[dict[str, Any]] = []
    for rate, seeds in results.items():
        for seed, entry in seeds.items():
            for method in ("fixed_episode", "bayes_episode"):
                for timing in ("start", "export"):
                    for horizon in horizons:
                        score = entry[method][timing][horizon]
                        rows.append(
                            {
                                "rate": rate,
                                "seed": seed,
                                "method": method,
                                "H": horizon,
                                "timing": timing,
                                "macro_f1": score["macro_f1"],
                                "accuracy": score["accuracy"],
                                "mean_time": score["mean_time"],
                                "n": score["n_episodes"],
                            }
                        )
    return rows


def _calibration_rows(
    results: dict[int, dict[int, dict[str, Any]]],
) -> list[dict[str, Any]]:
    """One row per (rate, seed, variant) with ECE and NLL on the test flows."""
    rows: list[dict[str, Any]] = []
    for rate, seeds in results.items():
        for seed, entry in seeds.items():
            for variant in ("raw", "scaled"):
                cell = entry["calibration"][variant]
                rows.append(
                    {
                        "rate": rate,
                        "seed": seed,
                        "variant": variant,
                        "ece": cell["ece"],
                        "nll": cell["nll"],
                        "n": cell["n"],
                    }
                )
    return rows


def _t09_rows(
    results: dict[int, dict[int, dict[str, Any]]],
    horizons: list[int],
    thresholds: list[float],
    target: float,
) -> list[dict[str, Any]]:
    """Smallest time to reach ``target`` macro-F1, per method (log interpolation)."""
    rows: list[dict[str, Any]] = []
    for rate, seeds in results.items():
        for seed, entry in seeds.items():
            for method in METHODS:
                curve = [entry[method][h]["macro_f1"] for h in horizons]
                t09 = reached_x(horizons, curve, target)
                rows.append(_t09_row(rate, seed, method, t09))
            times = [entry[SPRT_METHOD][t]["mean_time"] for t in thresholds]
            curve = [entry[SPRT_METHOD][t]["macro_f1"] for t in thresholds]
            env_x, env_y = monotone_envelope(times, curve)
            t09 = reached_x(env_x, env_y, target)
            rows.append(_t09_row(rate, seed, SPRT_METHOD, t09))
    return rows


def _t09_row(rate: int, seed: int, method: str, t09: float | None) -> dict[str, Any]:
    """Build one T_0.9 row."""
    return {
        "rate": rate,
        "seed": seed,
        "method": method,
        "reached": t09 is not None,
        "t09_minutes": float("nan") if t09 is None else float(t09),
    }


# --------------------------------------------------------------------------- #
# Sanity check against the Round 2 window metrics
# --------------------------------------------------------------------------- #
def _sanity_check(
    results: dict[int, dict[int, dict[str, Any]]],
    metrics_path: Path,
    horizons: list[int],
) -> dict[str, Any]:
    """Compare the fixed method with the Round 2 window metrics JSON.

    The JSON holds 1:100 seed-0 window macro-F1 for the 1, 10 and 60 minute
    bins; those are the horizons the comparison covers.  ``metrics_path`` comes
    from the config so a mirror can redirect it under results/final/.
    """
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    windows = metrics["per_rate"]["100"]["random_forest"]["windows"]

    lines: list[str] = []
    ok = True
    for horizon in horizons:
        key = str(horizon)
        if key not in windows:
            lines.append(f"H={horizon}: not in window_metrics.json (skipped)")
            continue
        expected = next(row["window_macro_f1"] for row in windows[key] if row["seed"] == 0)
        got = results[100][0]["fixed"][horizon]["macro_f1"]
        matched = abs(got - expected) <= 1e-9
        ok = ok and matched
        mark = "OK" if matched else "MISMATCH"
        lines.append(
            f"H={horizon}: accum={got:.12f} round2={expected:.12f} "
            f"diff={abs(got - expected):.2e} [{mark}]"
        )
    return {"ok": ok, "lines": lines}


# --------------------------------------------------------------------------- #
# GO / NO-GO analysis
# --------------------------------------------------------------------------- #
def _go_analysis(
    results: dict[int, dict[int, dict[str, Any]]],
    go_cfg: dict[str, Any],
    horizons: list[int],
    thresholds: list[float],
) -> dict[str, Any]:
    """Assemble the GO (a) saving and (b) gain checks at the configured rate."""
    rate = int(go_cfg["rate"])
    target = float(go_cfg["target_f1"])
    saving_target = float(go_cfg["saving"])
    gain_target = float(go_cfg["f1_gain"])
    min_h = int(go_cfg["min_h_for_gain"])
    match_horizons = [int(h) for h in go_cfg["match_horizons"]]

    per_seed: dict[int, dict[str, Any]] = {}
    lines: list[str] = [f"rate = 1:{rate}; target F1 = {target}", "T_0.9(sprt) uses log(time)."]
    for seed in sorted(results[rate]):
        entry = results[rate][seed]
        fixed_curve = {h: entry["fixed"][h]["macro_f1"] for h in horizons}
        t09_fixed = reached_x(horizons, [fixed_curve[h] for h in horizons], target)

        method_out: dict[str, Any] = {}
        for method in ("bayes", SPRT_METHOD):
            if method == SPRT_METHOD:
                curve_x = np.array([entry[SPRT_METHOD][t]["mean_time"] for t in thresholds])
                curve_y = np.array([entry[SPRT_METHOD][t]["macro_f1"] for t in thresholds])
                curve_x, curve_y = monotone_envelope(curve_x, curve_y)
            else:
                curve_x = np.array(horizons, dtype=float)
                curve_y = np.array([entry[method][h]["macro_f1"] for h in horizons])

            saving = saving_analysis(
                curve_x, curve_y, fixed_curve, match_horizons, t09_fixed, target
            )
            gains = {}
            for horizon in horizons:
                if horizon < min_h:
                    continue
                if method == SPRT_METHOD:
                    value = float(np.interp(np.log(horizon), np.log(curve_x), curve_y))
                else:
                    value = entry[method][horizon]["macro_f1"]
                gains[horizon] = value - fixed_curve[horizon]
            max_gain = max(gains.values()) if gains else float("nan")

            a_ok = (saving["saving_t09"] is not None and saving["saving_t09"] >= saving_target) or (
                not np.isnan(saving["median_saving_h"])
                and saving["median_saving_h"] >= saving_target
            )
            b_ok = bool(max_gain >= gain_target)
            method_out[method] = {
                "saving": saving,
                "gains": gains,
                "max_gain": float(max_gain),
                "a_ok": bool(a_ok),
                "b_ok": b_ok,
            }

        go = any(m["a_ok"] or m["b_ok"] for m in method_out.values())
        per_seed[seed] = {
            "t09_fixed": t09_fixed,
            "methods": method_out,
            "go": go,
        }
        lines.extend(_go_lines(seed, t09_fixed, method_out, saving_target, gain_target, min_h))

    decision = "GO" if per_seed[min(per_seed)]["go"] else "NO-GO"
    return {
        "rate": rate,
        "target": target,
        "per_seed": per_seed,
        "go": per_seed[min(per_seed)]["go"],
        "lines": [f"decision (seed {min(per_seed)}): {decision}", *lines],
    }


def _go_lines(
    seed: int,
    t09_fixed: float | None,
    method_out: dict[str, Any],
    saving_target: float,
    gain_target: float,
    min_h: int,
) -> list[str]:
    """Format the GO numbers for one seed."""
    fixed_text = "not reached" if t09_fixed is None else f"{t09_fixed:.3f}"
    lines = [f"seed={seed}: T_0.9(fixed)={fixed_text}"]
    for method, out in method_out.items():
        saving = out["saving"]
        t09 = saving["t09"]
        st09 = saving["saving_t09"]
        lines.append(
            f"  {method}: T_0.9={('not reached' if t09 is None else f'{t09:.3f}')} "
            f"saving_T09={('nan' if st09 is None else f'{st09:.3f}')} "
            f"median_saving_H={saving['median_saving_h']:.3f} "
            f"saving_H={[round(v, 3) if not np.isnan(v) else 'nan' for v in saving['saving_h']]}"
        )
        lines.append(
            f"    gains (H>={min_h}): "
            + ", ".join(f"H={h}:{v:+.3f}" for h, v in sorted(out["gains"].items()))
            + f"  max={out['max_gain']:+.3f}"
        )
        lines.append(
            f"    (a) saving>={saving_target}: {out['a_ok']}  "
            f"(b) gain>={gain_target}: {out['b_ok']}"
        )
    return lines


def _same_episode_analysis(
    results: dict[int, dict[int, dict[str, Any]]],
    go_cfg: dict[str, Any],
    horizons: list[int],
    thresholds: list[float],
) -> dict[str, Any]:
    """Apples-to-apples GO check: SPRT vs fixed-budget baselines, same episodes.

    The baseline is ``fixed_episode`` (fixed budget ``H`` on the SPRT episode
    universe), so ``saving_T09 = 1 - T09(sprt) / T09(fixed_episode)`` and the
    per-H savings/median use ``fixed_episode``'s F1(H).  Done separately for the
    start and export timings, for every available seed at the GO rate.
    """
    rate = int(go_cfg["rate"])
    target = float(go_cfg["target_f1"])
    saving_target = float(go_cfg["saving"])
    gain_target = float(go_cfg["f1_gain"])
    min_h = int(go_cfg["min_h_for_gain"])
    match_horizons = [int(h) for h in go_cfg["match_horizons"]]

    lines: list[str] = [
        f"rate = 1:{rate}; target F1 = {target}",
        "same episode universe as SPRT; fixed budget H vs adaptive stopping.",
        "saving_T09 = 1 - T09(sprt) / T09(fixed_episode); T_0.9 log-interpolated.",
    ]
    decisions: dict[str, str] = {}
    per_timing: dict[str, dict[int, dict[str, Any]]] = {}
    for timing in ("start", "export"):
        lines.append(f"-- timing = {timing} --")
        per_seed: dict[int, dict[str, Any]] = {}
        for seed in sorted(results[rate]):
            entry = results[rate][seed]
            fixed_curve = {h: entry["fixed_episode"][timing][h]["macro_f1"] for h in horizons}
            t09_fixed = reached_x(horizons, [fixed_curve[h] for h in horizons], target)

            method_out: dict[str, Any] = {}
            for method in ("bayes_episode", SPRT_METHOD):
                if method == SPRT_METHOD:
                    scores = entry["sprt"] if timing == "start" else entry["sprt_export"]
                    curve_x = np.array([scores[t]["mean_time"] for t in thresholds])
                    curve_y = np.array([scores[t]["macro_f1"] for t in thresholds])
                    curve_x, curve_y = monotone_envelope(curve_x, curve_y)
                else:
                    curve_x = np.array(horizons, dtype=float)
                    curve_y = np.array([entry[method][timing][h]["macro_f1"] for h in horizons])

                saving = saving_analysis(
                    curve_x, curve_y, fixed_curve, match_horizons, t09_fixed, target
                )
                gains = {}
                for horizon in horizons:
                    if horizon < min_h:
                        continue
                    if method == SPRT_METHOD:
                        value = float(np.interp(np.log(horizon), np.log(curve_x), curve_y))
                    else:
                        value = entry[method][timing][horizon]["macro_f1"]
                    gains[horizon] = value - fixed_curve[horizon]
                max_gain = max(gains.values()) if gains else float("nan")

                a_ok = (
                    saving["saving_t09"] is not None and saving["saving_t09"] >= saving_target
                ) or (
                    not np.isnan(saving["median_saving_h"])
                    and saving["median_saving_h"] >= saving_target
                )
                b_ok = bool(max_gain >= gain_target)
                method_out[method] = {
                    "saving": saving,
                    "gains": gains,
                    "max_gain": float(max_gain),
                    "a_ok": bool(a_ok),
                    "b_ok": b_ok,
                }

            go = any(m["a_ok"] or m["b_ok"] for m in method_out.values())
            per_seed[seed] = {"t09_fixed": t09_fixed, "methods": method_out, "go": go}
            lines.extend(_go_lines(seed, t09_fixed, method_out, saving_target, gain_target, min_h))
        per_timing[timing] = per_seed
        decisions[timing] = "GO" if per_seed[min(per_seed)]["go"] else "NO-GO"
    return {
        "rate": rate,
        "target": target,
        "per_timing": per_timing,
        "decisions": decisions,
        "lines": lines,
    }


# --------------------------------------------------------------------------- #
# Writers
# --------------------------------------------------------------------------- #
def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    """Write a list of dicts to CSV, creating the parent directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"Wrote {path}")


def _fmt(value: float, digits: int = 4) -> str:
    """Format a float, or ``n/a`` for NaN."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "n/a"
    return f"{value:.{digits}f}"


def _write_report(
    results: dict[int, dict[int, dict[str, Any]]],
    horizons: list[int],
    rates: list[int],
    thresholds: list[float],
    summary_rows: list[dict[str, Any]],
    sprt_rows: list[dict[str, Any]],
    calibration_rows: list[dict[str, Any]],
    t09_rows: list[dict[str, Any]],
    episode_rows: list[dict[str, Any]],
    sprt_export_rows: list[dict[str, Any]],
    go: dict[str, Any],
    same_episode: dict[str, Any],
    sanity: dict[str, Any],
    meta: dict[str, Any],
    path: Path,
) -> None:
    """Write the markdown report."""
    lines: list[str] = [
        "# Evidence-accumulation report (Task P0-2)",
        "",
        "## Setup",
        "",
        f"- Model: **{meta['model']}**; rates " + ", ".join(f"1:{r}" for r in meta["rates"]) + ".",
        f"- Train at the test rate (Round 2), chronological split, reference rate "
        f"1:{meta['reference_rate']} for the label set and the 1:1 universe.",
        f"- Seed {meta['seed']} for the go/no-go; extra seeds {meta['extra_seeds']} at "
        f"1:{meta['extra_rate']} for the spread.",
        "- Flow time uses the **start rule** (`flow_start_ms`); the device is the host key "
        "and the ground-truth label, never a feature.",
        f"- **Export rule** variant (preview of Phase 1): a flow is available at "
        f"`flow_end_ms + {meta['idle_timeout_s']} s` (the flow timeout); the SPRT/baseline "
        "then consume flows by availability time.",
        "- Episode universe (starts every 10 min, `s + 60 <= grid end`, >= 1 1:1 flow in "
        "`[s, s + 60)`) is defined from 1:1 flow **starts** and is unchanged by the timing.",
        f"- Grid step {meta['step_minutes']} min over the test days "
        + ", ".join(meta["test_days"])
        + " (00:00 UTC to 00:00 UTC).",
        f"- Smoothing eps = {meta['eps']}; temperature bounds {list(meta['bounds'])}; "
        f"flow timeouts: {meta['timeout_mode']}.",
        "",
        "## Sanity check vs Round 2",
        "",
        "The fixed method is `window_predictions(mean)` + `score_windows` on the same bins "
        "as Round 2. At 1:100, seed 0:",
        "",
        "```",
        *sanity["lines"],
        f"all matched to 1e-9: {sanity['ok']}",
        "```",
        "",
        "## tau per rate (seed " + str(meta["seed"]) + ")",
        "",
        "| rate | tau |",
        "|---:|---:|",
    ]
    for rate in meta["rates"]:
        lines.append(f"| 1:{rate} | {_fmt(results[rate][meta['seed']]['tau'])} |")

    lines += ["", "## Macro-F1 per method x H x rate (seed 0)", ""]
    for rate in meta["rates"]:
        entry = results[rate][meta["seed"]]
        lines += [
            f"### 1:{rate}",
            "",
            "| H | " + " | ".join(METHODS) + " |",
            "|---:|" + "---:|" * len(METHODS),
        ]
        for horizon in horizons:
            cells = []
            for method in METHODS:
                score = entry[method][horizon]
                cells.append(f"{_fmt(score['macro_f1'])} ({_fmt(score['coverage'], 3)})")
            lines.append(f"| {horizon} | " + " | ".join(cells) + " |")
        lines.append("")

    lines += ["## T_0.9 (minutes, log-interpolated; 'not reached' otherwise)", ""]
    lines += [
        "| rate | seed | method | T_0.9 |",
        "|---:|---:|---|---:|",
    ]
    for row in t09_rows:
        value = "not reached" if not row["reached"] else _fmt(row["t09_minutes"], 3)
        lines.append(f"| 1:{row['rate']} | {row['seed']} | {row['method']} | {value} |")

    lines += [
        "",
        "## SPRT",
        "",
        "| rate | seed | threshold | macro-F1 | accuracy | mean time (min) | stopped | n |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sprt_rows:
        lines.append(
            f"| 1:{row['rate']} | {row['seed']} | {row['threshold']:g} | {_fmt(row['macro_f1'])} | "
            f"{_fmt(row['accuracy'])} | {_fmt(row['mean_time_minutes'], 3)} | "
            f"{_fmt(row['share_stopped'], 3)} | {row['n_episodes']} |"
        )

    lines += [
        "",
        "## SPRT with export timing (availability = end + idle timeout)",
        "",
        "| rate | seed | threshold | macro-F1 | accuracy | mean time (min) | stopped | n |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sprt_export_rows:
        lines.append(
            f"| 1:{row['rate']} | {row['seed']} | {row['threshold']:g} | {_fmt(row['macro_f1'])} | "
            f"{_fmt(row['accuracy'])} | {_fmt(row['mean_time_minutes'], 3)} | "
            f"{_fmt(row['share_stopped'], 3)} | {row['n_episodes']} |"
        )

    lines += [
        "",
        "## Episode baselines (fixed budget H on the SPRT episode universe)",
        "",
        "Time to decision = H for every episode; `none` when no rate-N flow is in `[s, s + H)`.",
        "",
        "| rate | seed | method | H | timing | macro-F1 | accuracy | mean time | n |",
        "|---:|---:|---|---:|---|---:|---:|---:|---:|",
    ]
    for row in episode_rows:
        lines.append(
            f"| 1:{row['rate']} | {row['seed']} | {row['method']} | {row['H']} | {row['timing']} | "
            f"{_fmt(row['macro_f1'])} | {_fmt(row['accuracy'])} | {_fmt(row['mean_time'], 3)} | "
            f"{row['n']} |"
        )

    lines += [
        "",
        "## Calibration (test flows: smoothed raw vs temperature-scaled)",
        "",
        "| rate | seed | variant | ECE | NLL | n |",
        "|---:|---:|---|---:|---:|---:|",
    ]
    for row in calibration_rows:
        lines.append(
            f"| 1:{row['rate']} | {row['seed']} | {row['variant']} | {_fmt(row['ece'])} | "
            f"{_fmt(row['nll'])} | {row['n']} |"
        )

    lines += [
        "",
        "## GO / NO-GO — pooled-window comparison (original)",
        "",
        "```",
        *go["lines"],
        "```",
        "",
        "## Same-episode comparison",
        "",
        "SPRT vs fixed budget `H` on the **same** episode universe (no pooling over "
        "minutes), for the start and export timings. `saving_T09 = 1 - "
        "T09(sprt) / T09(fixed_episode)`.",
        "",
        "```",
        *same_episode["lines"],
        "```",
        "",
    ]

    lines += [
        "## Seed spread at 1:100 (macro-F1 mean ± std over seeds)",
        "",
    ]
    spread_seeds = sorted(results[meta["extra_rate"]])
    if len(spread_seeds) > 1:
        lines += ["| H | " + " | ".join(METHODS) + " |", "|---:|" + "---:|" * len(METHODS)]
        for horizon in horizons:
            cells = []
            for method in METHODS:
                values = np.array(
                    [
                        results[meta["extra_rate"]][seed][method][horizon]["macro_f1"]
                        for seed in spread_seeds
                    ]
                )
                cells.append(f"{values.mean():.4f} ± {values.std(ddof=1):.4f}")
            lines.append(f"| {horizon} | " + " | ".join(cells) + " |")
    else:
        lines.append("Only one seed available.")

    lines += [
        "",
        "## Caveats",
        "",
        "- The sliding and Bayesian universes contain every minute with a 1:1 flow in the "
        "window, so they are not directly comparable in size to the fixed-window universe.",
        "- 'none' is never a class of its own; a missed window only lowers recall.",
        "- No prior correction is applied to the Bayesian sum: the Random Forest uses "
        "`class_weight=balanced`, so the effective prior is uniform.",
    ]

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(str(line) for line in lines) + "\n", encoding="utf-8")
    print(f"Wrote {path}")


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def _plot_f1_vs_h(
    results: dict[int, dict[int, dict[str, Any]]],
    horizons: list[int],
    rates: list[int],
    path: Path,
) -> None:
    """One panel per rate: macro-F1 vs H, log x, methods as lines."""
    styles = {
        "fixed": dict(linestyle="-", marker="o", color="black"),
        "sliding": dict(linestyle="-", marker="s", color="tab:blue"),
        "bayes": dict(linestyle="-", marker="^", color="tab:green"),
        "bayes_raw": dict(linestyle="--", marker="v", color="tab:orange"),
    }
    order = [rate for rate in (10, 100, 1000, 1) if rate in rates]
    order += [rate for rate in rates if rate not in order]
    fig, axes = plt.subplots(1, len(order), figsize=(5.0 * len(order), 4.5), squeeze=False)
    for ax, rate in zip(axes[0], order, strict=True):
        entry = results[rate][0]
        for method in METHODS:
            values = [entry[method][horizon]["macro_f1"] for horizon in horizons]
            label = method.replace("_", " ")
            ax.plot(horizons, values, label=label, **styles[method])
        ax.axhline(0.9, color="grey", linestyle=":", linewidth=1.0)
        ax.set_xscale("log")
        ax.set_xticks(horizons)
        ax.set_xticklabels([str(h) for h in horizons])
        ax.set_xlabel("Decision horizon H (minutes, log scale)")
        ax.set_ylabel("Macro-F1 (missed = wrong)")
        ax.set_title(f"Sampling rate 1:{rate}")
        ax.set_ylim(0.0, 1.02)
        ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    _save(fig, path)


def _plot_sprt(
    results: dict[int, dict[int, dict[str, Any]]],
    horizons: list[int],
    rates: list[int],
    thresholds: list[float],
    path: Path,
) -> None:
    """Two panels: macro-F1 and accuracy vs mean time to decision."""
    rate_colors = {1: "tab:blue", 10: "tab:orange", 100: "tab:green", 1000: "tab:red"}
    markers = {"fixed": "o", "sliding": "s", "bayes": "^"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, metric in zip(axes, ["macro_f1", "accuracy"], strict=True):
        for rate in rates:
            entry = results[rate][0]
            color = rate_colors.get(rate, "grey")
            times = [entry[SPRT_METHOD][t]["mean_time"] for t in thresholds]
            values = [entry[SPRT_METHOD][t][metric] for t in thresholds]
            order = np.argsort(times)
            ax.plot(
                np.asarray(times)[order],
                np.asarray(values)[order],
                marker=".",
                color=color,
                linestyle="-",
                label=f"SPRT 1:{rate}",
            )
            for method, marker in markers.items():
                ys = [entry[method][h][metric] for h in horizons]
                ax.plot(horizons, ys, marker=marker, linestyle="none", color=color, alpha=0.7)
        ax.set_xscale("log")
        ax.set_xlabel("Mean time to decision (minutes, log scale)")
        ax.set_ylabel("Macro-F1" if metric == "macro_f1" else "Accuracy")
        ax.set_ylim(0.0, 1.02)
        ax.grid(alpha=0.3)
        rate_handles = [
            plt.Line2D([], [], color=rate_colors.get(r, "grey"), marker=".", label=f"1:{r}")
            for r in rates
        ]
        marker_handles = [
            plt.Line2D([], [], color="grey", marker=m, linestyle="none", label=name)
            for name, m in markers.items()
        ]
        ax.legend(handles=rate_handles + marker_handles, fontsize=7, ncol=2)
    fig.tight_layout()
    _save(fig, path)


def _plot_reliability(
    results: dict[int, dict[int, dict[str, Any]]],
    rates: list[int],
    path: Path,
) -> None:
    """One panel per rate: reliability diagram, raw vs scaled, ECE in legend."""
    fig, axes = plt.subplots(1, len(rates), figsize=(4.5 * len(rates), 4.2), squeeze=False)
    for ax, rate in zip(axes[0], rates, strict=True):
        entry = results[rate][0]["calibration"]
        for variant, color, marker in (("raw", "tab:orange", "o"), ("scaled", "tab:blue", "s")):
            bins = occupied_bins(entry[variant]["bins"])  # drop empty bins
            conf = [b["conf"] for b in bins]
            acc = [b["acc"] for b in bins]
            ax.plot(
                conf,
                acc,
                marker=marker,
                color=color,
                label=f"{variant} ECE={entry[variant]['ece']:.3f}",
            )
        ax.plot([0, 1], [0, 1], color="grey", linestyle=":", linewidth=1.0)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_xlabel("Mean confidence")
        ax.set_ylabel("Empirical accuracy")
        ax.set_title(f"Reliability 1:{rate}")
        ax.legend(fontsize=8)
    fig.tight_layout()
    _save(fig, path)


def _plot_episode(
    results: dict[int, dict[int, dict[str, Any]]],
    horizons: list[int],
    rates: list[int],
    thresholds: list[float],
    path: Path,
) -> None:
    """One panel per rate: macro-F1 vs mean time to decision (log x).

    Lines: fixed_episode, bayes_episode and sprt under the start rule (solid),
    the same three under the export rule (dashed).
    """
    panel_rates = [rate for rate in (10, 100, 1000) if rate in rates]
    styles = {
        "fixed_episode": dict(color="black", marker="o"),
        "bayes_episode": dict(color="tab:green", marker="^"),
        "sprt": dict(color="tab:blue", marker="."),
    }
    fig, axes = plt.subplots(
        1, len(panel_rates), figsize=(5.0 * len(panel_rates), 4.5), squeeze=False
    )
    for ax, rate in zip(axes[0], panel_rates, strict=True):
        entry = results[rate][0]
        for method, style in styles.items():
            for timing, linestyle in (("start", "-"), ("export", "--")):
                if method == "sprt":
                    scores = entry["sprt"] if timing == "start" else entry["sprt_export"]
                    xs = [scores[t]["mean_time"] for t in thresholds]
                    ys = [scores[t]["macro_f1"] for t in thresholds]
                else:
                    xs = [entry[method][timing][h]["mean_time"] for h in horizons]
                    ys = [entry[method][timing][h]["macro_f1"] for h in horizons]
                order = np.argsort(xs)
                label = f"{method.replace('_', ' ')} ({timing})"
                ax.plot(
                    np.asarray(xs)[order],
                    np.asarray(ys)[order],
                    linestyle=linestyle,
                    label=label,
                    markersize=4,
                    **style,
                )
        ax.axhline(0.9, color="grey", linestyle=":", linewidth=1.0)
        ax.set_xscale("log")
        ax.set_xlabel("Mean time to decision (minutes, log scale)")
        ax.set_ylabel("Macro-F1 (missed = wrong)")
        ax.set_title(f"Sampling rate 1:{rate}")
        ax.set_ylim(0.0, 1.02)
        ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    _save(fig, path)


def _save(fig: plt.Figure, path: Path) -> None:
    """Save a figure at dpi 150 and close it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {path}")


if __name__ == "__main__":
    raise SystemExit(main())
