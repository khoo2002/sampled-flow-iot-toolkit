#!/usr/bin/env python3
"""Primary test, paired estimate: Hodges-Lehmann shift (all n differences) + bootstrap CI (devices as unit), k improved / tied / worse.

Per-device paired differences are rebuilt from ``<dataset>/sprt_low/per_device.csv`` exactly as
``run_accumulators._sprt_matched_wilcoxon_rows`` builds them (SPRT recall at the threshold whose mean time is
nearest 30 min; fixed-window recall interpolated linear in log t at the SPRT's mean time), and CHECKED against the
Wilcoxon row in ``sprt_low/wilcoxon.csv`` (n, k improved, ties, median, p-value).

HL estimate = median of ALL Walsh averages (d_i + d_j)/2, i <= j, of all n paired differences, zeros included (the
Wilcoxon p-value still drops zeros, as scipy's zero_method='wilcox' does).  CI: percentile bootstrap over devices
(10 000 resamples, seed 0) of the same estimate; 95 % nominal.  ``hl_nonzero`` keeps the earlier estimate on the nonzero
differences for reference.
Writes results/final/primary_hl.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from iotdrift.eval.accumulators import interp_at_time  # noqa: E402

import os  # noqa: E402

# DIOT_ROOT / PRIMARY_HL_OUT let the same code score the pre-dedup D-IoT results (old_vs_new.md)
SRC = {"unsw": "results/final/round5/sprt_low", "diot": os.environ.get("DIOT_ROOT", "results/final/diot") + "/sprt_low"}
OUT = Path(os.environ.get("PRIMARY_HL_OUT", "results/final/primary_hl.csv"))
ALPHA = 0.05


def walsh_hl(d: np.ndarray) -> float:
    i, j = np.triu_indices(len(d))
    return float(np.median((d[i] + d[j]) / 2.0))


def hl(d: np.ndarray, boot: int = 10_000, seed: int = 0) -> tuple[float, float, float, int, float]:
    est = walsh_hl(d)
    rng = np.random.default_rng(seed)
    draws = np.array([walsh_hl(d[rng.integers(0, len(d), len(d))]) for _ in range(boot)])
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return est, float(lo), float(hi), int((d != 0).sum()), 1.0 - ALPHA


rows = []
for ds, root in SRC.items():
    w = pd.read_csv(f"{root}/wilcoxon.csv")
    w = w[(w.rate == 100) & (w.method_b == "fixed@matched")].iloc[0]
    threshold = float(w.method_a.split("@")[1])
    m = float(w.t)
    pdv = pd.read_csv(f"{root}/per_device.csv")
    pdv = pdv[pdv.rate == 100]
    sprt = pdv[(pdv.method == "sprt") & (pdv.threshold == threshold)].set_index("device").recall
    diffs = {}
    for dev, s in sprt.items():
        fx = pdv[(pdv.method == "fixed") & (pdv.device == dev)].sort_values("t")
        value, _ = interp_at_time(fx.t.to_numpy(), fx.recall.to_numpy(), m)
        diffs[dev] = s - value
    d = pd.Series(diffs)
    # --- check against the Wilcoxon row used elsewhere -------------------------------------------------
    assert len(d) == int(w.n_devices), (ds, len(d), w.n_devices)
    assert int((d > 0).sum()) == int(w.k_improved), (ds, int((d > 0).sum()), w.k_improved)
    assert int((d == 0).sum()) == int(w.n_tied), (ds, int((d == 0).sum()), w.n_tied)
    assert abs(float(np.median(d)) - float(w.median_difference)) < 1e-9, (ds, np.median(d), w.median_difference)
    p = float(wilcoxon(d.to_numpy(), zero_method="wilcox", alternative="two-sided").pvalue)
    assert abs(p - float(w.p_value)) < 1e-9, (ds, p, w.p_value)
    # SciPy's default method="auto" takes the exact null distribution for some samples and the normal approximation for others
    # (UNSW: approximation); the exact value is kept for the Implementation-details appendix.
    p_exact = float(wilcoxon(d.to_numpy(), zero_method="wilcox", alternative="two-sided", method="exact").pvalue)
    est, lo, hi, n_nz, conf = hl(d.to_numpy())
    rows.append({"dataset": ds, "t": m, "n_devices": len(d), "k_improved": int((d > 0).sum()), "k_tied": int((d == 0).sum()),
                 "k_worse": int((d < 0).sum()), "n_nonzero": n_nz, "p_exact": p_exact, "hl": est, "hl_lo": lo, "hl_hi": hi, "ci_level": conf, "p_value": p,
                 "median": float(np.median(d)), "hl_nonzero": walsh_hl(d[d != 0].to_numpy()) if (d != 0).any() else 0.0})
res = pd.DataFrame(rows)
res.to_csv(OUT, index=False)
print(res.round(4).to_string())
