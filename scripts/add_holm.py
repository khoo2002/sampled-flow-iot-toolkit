#!/usr/bin/env python3
"""Track A item 5: Holm-corrected p-values next to the raw ones.

For every results/final/**/wilcoxon*.csv (SPRT-vs-baseline paired tests) a sidecar
``<name>_holm.csv`` is written with an extra column ``p_holm``.  Family = all rows with a p-value in
that file (conservative; 12-14 devices, many ties).  The raw CSVs are not touched.
"""
from pathlib import Path

import numpy as np
import pandas as pd


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    if not ok.any():
        return out
    vals = p[ok]
    order = np.argsort(vals)
    m = len(vals)
    adj = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * vals[order]))
    res = np.empty(m)
    res[order] = adj
    out[ok] = res
    return out


def main() -> int:
    n = 0
    for f in sorted(Path("results/final").rglob("wilcoxon*.csv")):
        if f.stem.endswith("_holm") or "track_a" in str(f):
            continue
        d = pd.read_csv(f)
        if "p_value" not in d:
            continue
        d["p_holm"] = holm(d["p_value"].to_numpy())
        d.to_csv(f.with_name(f.stem + "_holm.csv"), index=False)
        n += 1
        print(f, len(d), "rows; p<0.05 raw:", int((d.p_value < 0.05).sum()), "holm:", int((d.p_holm < 0.05).sum()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
