#!/usr/bin/env python3
"""Round 5 (R5-3): anytime macro-F1 AUC, paired bootstrap and T_0.9 / T_0.8.

Post-processing only: reads the per-episode dumps of R5-1a (7-day,
``episodes_7day_r<rate>.parquet``) and R5-1b (long horizon,
``episodes_long_r<rate>.parquet``) and writes, per setup:

* ``curves_<setup>.csv``: seed-mean anytime F1(t) of every curve;
* ``auc_<setup>.csv``: AUC over log t with a paired stratified bootstrap CI;
* ``auc_diff_<setup>.csv``: AUC difference vs the best SPRT threshold of the cell;
* ``t_thresholds_<setup>.csv``: T_0.9 / T_0.8 per method.

A curve is one (method, param) of an adaptive method (first_flow point, each
SPRT threshold, each first_k / first_tau / Saidi point) or ONE curve per
fixed-budget method (fixed, bayes, ewma, hmm; their anytime decisions are the
fixed-window decisions).  The anytime decision of an adaptive method at budget t
is its own decision if it stopped by t, otherwise its forced arg-max at t
(already in the dumps).

Acceptance (before anything is written; exit 1 on a difference): the anytime F1
of fixed/bayes/ewma/hmm/first_flow reproduces ``results/final/accumulators/
summary.csv`` per seed and the T_0.9 values reproduce ``t09.csv`` (7-day); the
fixed/bayes F1 reproduces ``results/final/accumulators_long/summary.csv``
(long).  ``--check-only`` stops after the check.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from iotdrift.eval.round5_auc import F1Scorer, auc_log, t_family, t_fixed
from iotdrift.eval.sweep_report import draw_stratified_weights
from iotdrift.provenance import write_run_metadata

FIXED_BUDGET = ("fixed", "bayes", "ewma", "hmm", "gru")
ANYTIME_CURVE = (*FIXED_BUDGET, "first_flow")  # T via reached_x on the anytime curve
FAMILIES = (
    "sprt",
    "first_k",
    "first_tau",
    "saidi",
    "gru_adaptive",
)  # T via the envelope over params
TOL = 1e-9


def _project_root(cfg_path: Path) -> Path:
    for parent in cfg_path.parents:
        if (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd()


def _param_key(param: str) -> tuple[int, float, str]:
    try:
        return (0, float(param), param)
    except ValueError:
        return (1, 0.0, param)


def _curves(frame: pd.DataFrame) -> list[tuple[str, str]]:
    """(method, param) curves; one ``anytime`` curve per fixed-budget method."""
    out: list[tuple[str, str]] = []
    for method in sorted(frame["method"].unique()):
        if method in FIXED_BUDGET:
            out.append((method, "anytime"))
        else:
            params = frame.loc[frame["method"] == method, "param"].unique()
            out.extend((method, str(p)) for p in sorted(params, key=_param_key))
    return out


def _cell_arrays(
    frame: pd.DataFrame, budgets: list[int]
) -> tuple[np.ndarray, dict[tuple[str, str, int], dict[str, np.ndarray]]]:
    """Episode devices and, per (method, param, seed), the decision arrays.

    Every block is ordered by ``episode_id`` and must cover the same episodes.
    """
    cols = ["pred_final", "decision_time_min", *[f"pred_at_{b}" for b in budgets]]
    frame = frame.sort_values(["method", "param", "seed", "episode_id"], kind="stable")
    blocks: dict[tuple[str, str, int], dict[str, np.ndarray]] = {}
    universe: np.ndarray | None = None
    devices: np.ndarray | None = None
    for (method, param, seed), block in frame.groupby(["method", "param", "seed"], sort=False):
        method, param = str(method), str(param)
        if method in FIXED_BUDGET:
            if (method, "anytime", int(seed)) in blocks:
                continue
            param = "anytime"
        ids = block["episode_id"].to_numpy()
        if universe is None:
            universe = ids
            devices = block["device"].to_numpy(dtype=object)
        elif not np.array_equal(ids, universe):
            raise ValueError(f"episode set differs for {method}/{param}/seed {seed}")
        blocks[(method, param, int(seed))] = {
            c: block[c].to_numpy(dtype=float if c == "decision_time_min" else object) for c in cols
        }
    assert devices is not None
    return devices, blocks


def _score_cell(
    frame: pd.DataFrame,
    label_set: list[str],
    budgets: list[int],
    n_boot: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Point and bootstrap anytime F1 / AUC of every curve in one cell."""
    devices, blocks = _cell_arrays(frame, budgets)
    _, device_codes = np.unique(devices, return_inverse=True)
    weights = draw_stratified_weights(device_codes, n_boot, rng)
    scorer = F1Scorer(devices, label_set, weights)
    curves = _curves(frame)
    out: dict[str, Any] = {"n_episodes": len(devices), "curves": {}}
    for method, param in curves:
        seeds = sorted(s for (m, p, s) in blocks if m == method and p == param)
        point = np.zeros((len(seeds), len(budgets)))
        boot = np.zeros((len(seeds), n_boot, len(budgets)))
        final_f1 = np.zeros(len(seeds))
        mean_time = np.zeros(len(seeds))
        for i, seed in enumerate(seeds):
            arrays = blocks[(method, param, seed)]
            for j, budget in enumerate(budgets):
                point[i, j], boot[i, :, j] = scorer.score(arrays[f"pred_at_{budget}"])
            final_f1[i] = (
                scorer.score(arrays["pred_final"])[0] if method not in FIXED_BUDGET else np.nan
            )
            mean_time[i] = float(np.mean(arrays["decision_time_min"]))
        curve = point.mean(axis=0)
        boot_auc = auc_log(budgets, boot.mean(axis=0))
        out["curves"][(method, param)] = {
            "seeds": seeds,
            "per_seed": point,
            "curve": curve,
            "auc": float(auc_log(budgets, curve)),
            "boot_auc": boot_auc,
            "final_f1": float(final_f1.mean()),
            "mean_time": float(mean_time.mean()),
        }
    return out


def _cell_rows(
    keys: dict[str, Any],
    cell: dict[str, Any],
    budgets: list[int],
    targets: list[float],
    family_override: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """CSV rows (curves, auc, auc_diff, t_thresholds) of one cell.

    ``family_override`` maps an adaptive family (e.g. ``sprt``) to its seed-mean
    ``(mean times, macro-F1)`` points from another run; the T thresholds of that
    family then use those points instead of the dump's parameter grid.
    """
    family_override = family_override or {}
    rows: dict[str, list[dict[str, Any]]] = {"curves": [], "auc": [], "auc_diff": [], "t": []}
    curves = cell["curves"]
    for (method, param), c in curves.items():
        for budget, f1 in zip(budgets, c["curve"], strict=True):
            rows["curves"].append(
                {
                    **keys,
                    "method": method,
                    "param": param,
                    "budget": budget,
                    "f1": f1,
                    "n_seeds": len(c["seeds"]),
                }
            )
        lo, hi = np.percentile(c["boot_auc"], [2.5, 97.5])
        rows["auc"].append(
            {
                **keys,
                "method": method,
                "param": param,
                "auc": c["auc"],
                "ci_low": lo,
                "ci_high": hi,
                "n_episodes": cell["n_episodes"],
                "n_seeds": len(c["seeds"]),
            }
        )
    sprt = {p: c for (m, p), c in curves.items() if m == "sprt"}
    if sprt:
        ref_param = max(sprt, key=lambda p: sprt[p]["auc"])
        ref = sprt[ref_param]
        for (method, param), c in curves.items():
            if (method, param) == ("sprt", ref_param):
                continue
            diff = c["boot_auc"] - ref["boot_auc"]
            lo, hi = np.percentile(diff, [2.5, 97.5])
            rows["auc_diff"].append(
                {
                    **keys,
                    "method": method,
                    "param": param,
                    "reference": f"sprt/{ref_param}",
                    "auc_diff": c["auc"] - ref["auc"],
                    "ci_low": lo,
                    "ci_high": hi,
                    "share_positive": float(np.mean(diff > 0)),
                }
            )
    for target in targets:
        for method in sorted({m for m, _ in curves}):
            if method in ANYTIME_CURVE:
                param = "anytime" if method in FIXED_BUDGET else "point"
                t = t_fixed(budgets, curves[(method, param)]["curve"], target)
                rule = "anytime_curve"
                first_x = float(budgets[0])
            elif method in family_override:
                times, f1 = family_override[method]
                t = t_family(times, f1, target)
                rule = "envelope_override"
                first_x = float(np.min(times))
            else:
                members = sorted((p for m, p in curves if m == method), key=_param_key)
                t = t_family(
                    [curves[(method, p)]["mean_time"] for p in members],
                    [curves[(method, p)]["final_f1"] for p in members],
                    target,
                )
                rule = "envelope"
                first_x = min(curves[(method, p)]["mean_time"] for p in members)
            rows["t"].append(
                {
                    **keys,
                    "method": method,
                    "rule": rule,
                    "target": target,
                    "t_minutes": np.nan if t is None else t,
                    "reached": t is not None,
                    # reached already at the fastest point: the value is an upper bound
                    "at_first_point": t is not None and bool(np.isclose(t, first_x)),
                }
            )
    return rows


def _close(a: float, b: float) -> bool:
    if np.isnan(a) and np.isnan(b):
        return True
    return abs(a - b) <= TOL


def _accept_7day(cells: dict[int, dict[str, Any]], root: Path, budgets: list[int]) -> list[str]:
    """Differences vs results/final/accumulators/{summary,t09}.csv (empty = pass)."""
    errors: list[str] = []
    summary = pd.read_csv(root / "results/final/accumulators/summary.csv")
    n_checked = 0
    for row in summary.itertuples(index=False):
        if int(row.rate) not in cells or int(row.t) not in budgets:
            continue
        method = str(row.method)
        param = "anytime" if method in FIXED_BUDGET else "point"
        c = cells[int(row.rate)]["curves"].get((method, param))
        if c is None or int(row.seed) not in c["seeds"]:
            errors.append(f"summary: missing {row.rate}/{row.seed}/{method}")
            continue
        got = c["per_seed"][c["seeds"].index(int(row.seed)), budgets.index(int(row.t))]
        n_checked += 1
        if not _close(got, float(row.macro_f1)):
            errors.append(
                f"summary {row.rate}/{row.seed}/{method}/t={row.t}: {got} vs {row.macro_f1}"
            )
    t09 = pd.read_csv(root / "results/final/accumulators/t09.csv")
    for row in t09.itertuples(index=False):
        if int(row.rate) not in cells:
            continue
        curves = cells[int(row.rate)]["curves"]
        method = str(row.method)
        if method in ANYTIME_CURVE:
            param = "anytime" if method in FIXED_BUDGET else "point"
            t = t_fixed(budgets, curves[(method, param)]["curve"], 0.9)
        else:
            members = sorted((p for m, p in curves if m == method), key=_param_key)
            t = t_family(
                [curves[(method, p)]["mean_time"] for p in members],
                [curves[(method, p)]["final_f1"] for p in members],
                0.9,
            )
        got = np.nan if t is None else t
        n_checked += 1
        if not _close(got, float(row.t09_minutes)):
            errors.append(f"t09 {row.rate}/{method}: {got} vs {row.t09_minutes}")
    print(f"acceptance 7day: {n_checked} values compared, {len(errors)} differ")
    return errors


def _accept_long(cells: dict[tuple, dict[str, Any]], root: Path, budgets: list[int]) -> list[str]:
    """Differences vs results/final/accumulators_long/summary.csv (fixed/bayes)."""
    errors: list[str] = []
    summary = pd.read_csv(root / "results/final/accumulators_long/summary.csv")
    n_checked = 0
    for row in summary.itertuples(index=False):
        key = (int(row.rate), str(row.horizon), str(row.device_set))
        if key not in cells or int(row.t) not in budgets:
            continue
        c = cells[key]["curves"].get((str(row.method), "anytime"))
        if c is None:
            errors.append(f"long summary: missing {key}/{row.method}")
            continue
        got = c["curve"][budgets.index(int(row.t))]
        n_checked += 1
        if not _close(got, float(row.macro_f1)):
            errors.append(f"long summary {key}/{row.method}/t={row.t}: {got} vs {row.macro_f1}")
    print(f"acceptance long: {n_checked} values compared, {len(errors)} differ")
    return errors


def _rng(base: int, *parts: int) -> np.random.Generator:
    return np.random.default_rng([base, *parts])


def run_7day(cfg: dict[str, Any], root: Path) -> tuple[dict, dict[str, list]]:
    budgets = [int(b) for b in cfg["budgets_minutes"]]
    cells: dict[int, dict[str, Any]] = {}
    rows: dict[str, list] = {"curves": [], "auc": [], "auc_diff": [], "t": []}
    for rate in cfg["rates_7day"]:
        path = root / cfg["dump_dir"] / f"episodes_7day_r{rate}.parquet"
        frame = pd.read_parquet(path)
        # GRU decisions (scripts/run_round5_gru.py) on the same episodes, when present.
        gru_path = root / cfg["dump_dir"] / f"episodes_7day_gru_r{rate}.parquet"
        if gru_path.exists():
            frame = pd.concat([frame, pd.read_parquet(gru_path)], ignore_index=True)
        elif rate == cfg["rates_7day"][0]:
            print("GRU dumps not found; the 7-day AUC tables have no GRU rows")
        label_set = sorted(frame["device"].unique().tolist())
        started = time.perf_counter()
        cells[int(rate)] = _score_cell(
            frame, label_set, budgets, int(cfg["n_boot"]), _rng(int(cfg["rng_seed"]), int(rate))
        )
        print(
            f"7day rate 1:{rate}: {len(cells[int(rate)]['curves'])} curves, "
            f"{time.perf_counter() - started:.1f} s",
            flush=True,
        )
        for key, value in _cell_rows(
            {"rate": int(rate)},
            cells[int(rate)],
            budgets,
            [float(t) for t in cfg["targets"]],
            _sprt_override(cfg, root, int(rate)),
        ).items():
            rows[key].extend(value)
    return cells, rows


def _sprt_override(
    cfg: dict[str, Any], root: Path, rate: int
) -> dict[str, tuple[np.ndarray, np.ndarray]] | None:
    """SPRT seed-mean points from ``sprt_curve_csv`` (wider threshold grid), if configured."""
    if not cfg.get("sprt_curve_csv"):
        return None
    sprt = pd.read_csv(root / cfg["sprt_curve_csv"])
    cell = sprt[sprt["rate"] == rate].groupby("threshold")[["mean_time_minutes", "macro_f1"]]
    cell = cell.mean()
    return {"sprt": (cell["mean_time_minutes"].to_numpy(), cell["macro_f1"].to_numpy())}


def _accept_sprt_override(cfg: dict[str, Any], root: Path, t_rows: list[dict]) -> list[str]:
    """The overridden SPRT T_0.9 must equal the t09.csv of the run it came from."""
    if not cfg.get("sprt_t09_csv"):
        return []
    ref = pd.read_csv(root / cfg["sprt_t09_csv"])
    errors = []
    for row in ref[ref["method"] == "sprt"].itertuples(index=False):
        mine = [
            r
            for r in t_rows
            if r["rate"] == int(row.rate) and r["method"] == "sprt" and np.isclose(r["target"], 0.9)
        ]
        if len(mine) != 1 or not _close(float(mine[0]["t_minutes"]), float(row.t09_minutes)):
            errors.append(f"sprt override t09 1:{row.rate}: {mine} vs {row.t09_minutes}")
    print(
        f"acceptance sprt override: {len(ref[ref['method'] == 'sprt'])} values, "
        f"{len(errors)} differ"
    )
    return errors


def run_long(cfg: dict[str, Any], root: Path) -> tuple[dict, dict[str, list]]:
    budgets = [int(b) for b in cfg["budgets_minutes"]]
    cells: dict[tuple, dict[str, Any]] = {}
    rows: dict[str, list] = {"curves": [], "auc": [], "auc_diff": [], "t": []}
    for rate in cfg["rates_long"]:
        path = root / cfg["dump_dir"] / f"episodes_long_r{rate}.parquet"
        frame = pd.read_parquet(path)
        horizons = list(dict.fromkeys(frame["horizon"].tolist()))
        for h_index, horizon in enumerate(horizons):
            sub = frame[frame["horizon"] == horizon]
            for s_index, (device_set, column) in enumerate(
                (("per_horizon", "in_per_horizon"), ("core", "in_core"))
            ):
                cell_frame = sub[sub[column]]
                label_set = sorted(cell_frame["device"].unique().tolist())
                key = (int(rate), str(horizon), device_set)
                started = time.perf_counter()
                cells[key] = _score_cell(
                    cell_frame,
                    label_set,
                    budgets,
                    int(cfg["n_boot"]),
                    _rng(int(cfg["rng_seed"]), int(rate), h_index, s_index),
                )
                print(f"long {key}: {time.perf_counter() - started:.1f} s", flush=True)
                keys = {"rate": int(rate), "horizon": str(horizon), "device_set": device_set}
                for name, value in _cell_rows(
                    keys, cells[key], budgets, [float(t) for t in cfg["targets"]]
                ).items():
                    rows[name].extend(value)
    return cells, rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/round5_auc.yaml")
    parser.add_argument("--setup", choices=["7day", "long", "both"], default="both")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    started = time.perf_counter()
    cfg_path = Path(args.config).resolve()
    root = _project_root(cfg_path)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    budgets = [int(b) for b in cfg["budgets_minutes"]]
    out_dir = root / cfg["output_dir"]

    setups = ["7day", "long"] if args.setup == "both" else [args.setup]
    results: dict[str, dict[str, list]] = {}
    errors: list[str] = []
    for setup in setups:
        if setup == "7day":
            cells, rows = run_7day(cfg, root)
            errors += _accept_7day(cells, root, budgets)
            errors += _accept_sprt_override(cfg, root, rows["t"])
        else:
            missing = [
                r
                for r in cfg["rates_long"]
                if not (root / cfg["dump_dir"] / f"episodes_long_r{r}.parquet").exists()
            ]
            if missing:
                print(f"long dumps missing for rates {missing}; long setup skipped")
                continue
            cells, rows = run_long(cfg, root)
            errors += _accept_long(cells, root, budgets)
        results[setup] = rows

    if errors:
        print("acceptance FAILED; nothing written")
        for line in errors[:40]:
            print("  " + line)
        return 1
    print("acceptance passed")
    if args.check_only:
        print("--check-only: nothing written")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    for setup, rows in results.items():
        written = {}
        for name, stem in (
            ("curves", "curves"),
            ("auc", "auc"),
            ("auc_diff", "auc_diff"),
            ("t", "t_thresholds"),
        ):
            path = out_dir / f"{stem}_{setup}.csv"
            pd.DataFrame(rows[name]).to_csv(path, index=False)
            written[name] = path
            print(f"Wrote {path} ({len(rows[name])} rows)")
        write_run_metadata(
            written["auc"],
            config_paths=[cfg_path],
            seeds=[],
            extra={
                "setup": setup,
                "budgets_minutes": budgets,
                "n_boot": int(cfg["n_boot"]),
                "rng_seed": int(cfg["rng_seed"]),
                "targets": cfg["targets"],
            },
        )
    print(f"elapsed: {time.perf_counter() - started:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
