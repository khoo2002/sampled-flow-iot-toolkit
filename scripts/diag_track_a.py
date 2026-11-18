#!/usr/bin/env python3
"""Track A diagnostics on the long horizon (one run per dataset; same setup as run_accumulators_long.main).

Per (rate, seed, horizon), flow level, label-set devices of the horizon's per_horizon set:
  * calibration of the RF probabilities: ECE (15 equal-width bins on max-prob), mean max-prob, accuracy;
  * ONE pre-declared variant (owner, 2026-10-09): temperature-scaled log-probs for the SPRT, T fitted by
    minimising the NLL on the TRAINING-period validation split only (last 20 % of the train days, scored with an RF
    trained on the earlier train days); no test data, no further tuning; SPRT thresholds unchanged.  Reported for every rate / horizon.
Outputs (--out): calibration.csv, temperature.csv (seed means), *_seed.csv, temperature_fit.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_accumulators_long as al  # noqa: E402
from iotdrift.config import load_config  # noqa: E402
from iotdrift.data.labels import is_device_to_device  # noqa: E402
from iotdrift.data.load import load_flows  # noqa: E402
from iotdrift.eval.accumulate import availability_frame  # noqa: E402
from iotdrift.eval.accumulators import (  # noqa: E402
    MINUTE_MS,
    build_episodes,
    episode_flow_index,
    score_labels,
    sprt_capped,
)
from iotdrift.eval.windows import idle_timeout_ms_for  # noqa: E402
from iotdrift.features.build import split_xy  # noqa: E402
from iotdrift.models.calibration import smooth  # noqa: E402
from iotdrift.models.train import aligned_proba, build_model_configs, filter_to_label_set, fit_model  # noqa: E402
from iotdrift.splits.chrono import chronological_split  # noqa: E402

lh, ra = al.lh, al.ra


def ece_stats(p: np.ndarray, y: np.ndarray, bins: int = 15) -> tuple[float, float, float]:
    conf = p.max(axis=1)
    hit = (p.argmax(axis=1) == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(hit[m].mean() - conf[m].mean())
    return float(ece), float(conf.mean()), float(hit.mean())


def temp_logp(raw: np.ndarray, temperature: float) -> np.ndarray:
    z = np.log(raw) / temperature
    z -= z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def fit_temperature(raw: np.ndarray, y: np.ndarray) -> float:
    def nll(log_t: float) -> float:
        lp = temp_logp(raw, float(np.exp(log_t)))
        return float(-lp[np.arange(len(y)), y].mean())

    res = minimize_scalar(nll, bounds=(np.log(0.1), np.log(20.0)), method="bounded")
    return float(np.exp(res.x))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)  # accumulators_long config
    ap.add_argument("--out", required=True)
    ap.add_argument("--rates", type=int, nargs="+", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cfg_path = Path(args.config).resolve()
    root = lh._project_root(cfg_path)
    cfg = al._load_yaml(cfg_path)
    lh_cfg = al._load_yaml(lh._resolve(root, cfg["long_horizon_config"]))
    exp = lh_cfg["experiment"]
    acc_cfg = al._load_yaml(lh._resolve(root, cfg["accumulators_config"]))
    data_config = load_config(lh._resolve(root, exp["data_config"]))
    baseline_cfg = al._load_yaml(lh._resolve(root, exp["baseline_config"]))
    rates = [int(r) for r in (args.rates or cfg["rates"])]
    seeds = [int(s) for s in (args.seeds or cfg["seeds"])]
    model = str(cfg["model"])
    model_cfg = build_model_configs([model], baseline_cfg["models"], False)[model]
    step_ms = int(cfg["step_minutes"]) * MINUTE_MS
    episode_every = int(cfg["episode_every_minutes"])
    cap_minutes = int(cfg["cap_minutes"])
    cap_ms = cap_minutes * MINUTE_MS
    thresholds = [float(t) for t in cfg["sprt"]["thresholds"]]
    eps = float(acc_cfg.get("smoothing_eps", cfg["smoothing_eps"]))
    exclude = () if bool(exp.get("use_src_port", True)) else ("src_port",)
    cat = [str(c) for c in baseline_cfg["categorical_features"]]
    max_rows = int(baseline_cfg["max_train_rows_per_class"])
    drop_d2d = bool(exp.get("drop_device_to_device", False))
    timeout_mode = str(exp.get("timeout_mode", "fixed"))
    min_train = int(exp.get("min_train_flows", 20))
    idle = {
        int(r): idle_timeout_ms_for(data_config.flows, int(r), timeout_mode)
        for r in [*rates, lh.REFERENCE_RATE]
    }
    train_days = lh._day_range(exp["train_days"])
    plus0_days = lh._day_range(exp["plus0_days"])
    periods = lh._periods(exp, data_config)
    test_h = [str(h) for h in exp["horizons"]]
    hp = {h: periods[h] for h in test_h}
    order = ["plus0"] + test_h
    design = lh._design(exp, root)
    flows_dir = lh._flows_dir(root, exp, data_config, timeout_mode)
    tr = [d.isoformat() for d in train_days]
    p0 = [d.isoformat() for d in plus0_days]
    all_days = sorted({*train_days, *plus0_days, *[d for ds in hp.values() for d in ds]})
    day_strs = [d.isoformat() for d in all_days]
    cache: dict[int, pd.DataFrame] = {}

    def get_flows(rate: int) -> pd.DataFrame:
        if rate not in cache:
            f = load_flows(flows_dir, rate, day_strs)
            if drop_d2d:
                f = f.loc[~is_device_to_device(f, data_config.paths.devices_csv)].reset_index(drop=True)
            cache[rate] = f
        return cache[rate]

    setup = lh._reference_frames(get_flows, design, tr, p0, hp, test_h, min_train)
    label_set = setup["label_set"]
    dsets = setup["device_sets"]
    chrono_cfg = setup["chrono_cfg"]
    frames = setup["frames"]
    hdays = {"plus0": p0, **{h: [d.isoformat() for d in hp[h]] for h in test_h}}
    episodes = {}
    for h in order:
        ref = frames[h]
        ref = ref[ref["device"].isin(label_set)].reset_index(drop=True)
        av = availability_frame(ref, idle[lh.REFERENCE_RATE])
        dev_times = ra._device_times(av, "avail_ms")
        starts, grid_end = al.horizon_episode_grid(hdays[h], step_ms, episode_every)
        episodes[h] = build_episodes(starts, dev_times, cap_ms, grid_end)
    cls = {c: i for i, c in enumerate(label_set)}
    cal_rows, tmp_rows, fit_rows = [], [], []
    for rate in rates:
        prepared = lh._prepare_rate(get_flows(rate), tr, p0, chrono_cfg, label_set, hp, test_h)
        frame = get_flows(rate)
        # Training-period validation split: the last 20 % of the TRAIN days are held out (boundary drop,
        # same session gap); a second RF trained on the earlier train days gives the probabilities T is fitted on.
        n_val = max(2, round(0.2 * len(tr)))
        vcfg = {**chrono_cfg, "train_days": tr[:-n_val], "val_days": [], "test_days": tr[-n_val:]}
        vsplits, _ = chronological_split(frame[frame["day"].isin(tr)], vcfg)
        vsplits, _ = filter_to_label_set(vsplits, label_set)
        val = vsplits["test"]
        for seed in tqdm(seeds, desc=f"diag 1:{rate}"):
            pipe = fit_model(
                prepared["train"], label_set, model, model_cfg, cat, max_rows, seed,
                exclude_features=exclude,
            )
            pipe_v = fit_model(
                vsplits["train"], label_set, model, model_cfg, cat, max_rows, seed,
                exclude_features=exclude,
            )
            xv, _ = split_xy(val, label_set, exclude=exclude)
            rv = smooth(aligned_proba(pipe_v, xv, label_set), eps)
            yv = val["device"].map(cls).to_numpy()
            temp = fit_temperature(rv, yv)
            fit_rows.append({
                "rate": rate, "seed": seed, "T": temp, "n_val": len(yv),
                "val_ece_raw": ece_stats(rv, yv)[0],
                "val_ece_T": ece_stats(np.exp(temp_logp(rv, temp)), yv)[0],
            })
            for h in order:
                tl = prepared["test_frames"][h]
                if len(tl) == 0:
                    continue
                x, _ = split_xy(tl, label_set, exclude=exclude)
                raw = smooth(aligned_proba(pipe, x, label_set), eps)
                y = tl["device"].map(cls).to_numpy()
                keep = tl["device"].isin(dsets[h]).to_numpy()
                for variant, probs in (("raw", raw), ("temp", np.exp(temp_logp(raw, temp)))):
                    e, mp, acc = ece_stats(probs[keep], y[keep])
                    cal_rows.append({
                        "rate": rate, "seed": seed, "horizon": h, "variant": variant, "ece": e,
                        "mean_max_prob": mp, "accuracy": acc, "n_flows": int(keep.sum()),
                    })
                av = availability_frame(tl, idle[rate])
                fi = episode_flow_index(
                    av["device"].to_numpy(dtype=object), av["avail_ms"].to_numpy(dtype="int64")
                )
                y_ep = episodes[h]["device"].to_numpy(dtype=object)
                mask = np.isin(y_ep, dsets[h])
                devs = list(dsets[h])
                for variant, lp in (("raw", np.log(raw)), ("temp", temp_logp(raw, temp))):
                    res = sprt_capped(episodes[h], fi, lp, label_set, thresholds, cap_minutes)
                    for t in thresholds:
                        sc = score_labels(y_ep[mask], res[t]["y_pred"][mask], devs)
                        tmp_rows.append({
                            "rate": rate, "seed": seed, "horizon": h, "variant": variant,
                            "threshold": t, "macro_f1": sc["macro_f1"], "accuracy": sc["accuracy"],
                            "mean_time_minutes": float(np.mean(res[t]["time_minutes"][mask])),
                            "undecided_share": float(np.mean(res[t]["undecided"][mask])),
                        })
    cal = pd.DataFrame(cal_rows)
    tmp = pd.DataFrame(tmp_rows)
    cal.to_csv(out / "calibration_seed.csv", index=False)
    tmp.to_csv(out / "temperature_seed.csv", index=False)
    pd.DataFrame(fit_rows).to_csv(out / "temperature_fit.csv", index=False)
    cal.groupby(["rate", "horizon", "variant"], as_index=False).mean(numeric_only=True).drop(
        columns="seed"
    ).to_csv(out / "calibration.csv", index=False)
    tmp.groupby(["rate", "horizon", "variant", "threshold"], as_index=False).mean(
        numeric_only=True
    ).drop(columns="seed").to_csv(out / "temperature.csv", index=False)
    print("done", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
