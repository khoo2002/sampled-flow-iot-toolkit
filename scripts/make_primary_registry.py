"""Primary statistical family (owner decision 2026-10-09): SPRT vs fixed window at matched time, 1:100, 7-day,
one test per dataset; Holm over these 2 tests.  Everything else is exploratory (effect size, bootstrap CI,
k of n, raw p, never corrected).

Writes results/final/primary_family.csv (Holm) and primary_hl.csv (HL + bootstrap CI) and exposes the ``primary.*`` registry entries as ``E``.
1:100 was fixed as the primary rate before the second dataset was run (state this in Section 3.6).
"""
from pathlib import Path

import numpy as np
import pandas as pd

SRC = {"unsw": "results/final/round5/sprt_low/wilcoxon.csv", "diot": "results/final/diot/sprt_low/wilcoxon.csv"}
OUT = Path("results/final/primary_family.csv")


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    m = len(p)
    adj = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[order]))
    out = np.empty(m)
    out[order] = adj
    return out


rows = []
for ds, path in SRC.items():
    d = pd.read_csv(path)
    d = d[(d.rate == 100) & (d.method_b == "fixed@matched")]
    assert len(d) == 1, (ds, len(d))
    r = d.iloc[0].to_dict()
    r["dataset"] = ds
    rows.append(r)
fam = pd.DataFrame(rows)
# Deep Review follow-up: Holm is applied to the EXACT two-sided signed-rank p-values (zero differences dropped);
# scripts/primary_hl.py computes them (method="exact"); SciPy's default ("auto") value is kept as p_scipy_auto.
_hl = pd.read_csv("results/final/primary_hl.csv").set_index("dataset")
fam["p_scipy_auto"] = fam["p_value"]
fam["p_value"] = [float(_hl.loc[d, "p_exact"]) for d in fam["dataset"]]
fam["p_holm"] = holm(fam["p_value"].to_numpy())
fam.to_csv(OUT, index=False)

E = []
for _, r in fam.iterrows():
    for col, unit, rnd in (("p_value", "p", 3), ("p_holm", "p", 3), ("median_difference", "f1", 3), ("ci_lo", "f1", 3),
                           ("ci_hi", "f1", 3), ("p_scipy_auto", "p", 3), ("k_improved", "count", 0), ("n_devices", "count", 0), ("t", "min", 1)):
        name = {"p_value": "p_raw"}.get(col, col)
        E.append({"key": f"primary.{r.dataset}.{name}", "claim": "C4", "section": 6,
                  "description": f"Primary test ({r.dataset}): SPRT vs fixed window at matched time, 1:100, 7-day: {col}",
                  "note": "primary family = 2 tests, Holm over both (scripts/make_primary_registry.py)",
                  "path": "primary_family.csv", "filter": {"dataset": r.dataset}, "column": col, "agg": "single",
                  "unit": unit, "rule": "export", "round": rnd})

for ds in SRC:
    for col, unit, rnd in (("hl", "f1", 3), ("hl_lo", "f1", 3), ("hl_hi", "f1", 3), ("k_tied", "count", 0), ("k_worse", "count", 0),
                           ("n_nonzero", "count", 0), ("ci_level", "share", 3), ("p_exact", "p", 3)):
        E.append({"key": f"primary.{ds}.{col}", "claim": "C4", "section": 6,
                  "description": f"Primary test ({ds}): Hodges-Lehmann shift (SPRT minus fixed, per-device recall), bootstrap CI, k counts: {col}",
                  "note": "paired HL estimate over all differences incl. ties with a percentile bootstrap CI (scripts/primary_hl.py)",
                  "path": "primary_hl.csv", "filter": {"dataset": ds}, "column": col, "agg": "single", "unit": unit,
                  "rule": "export", "round": rnd})

if __name__ == "__main__":
    from build_registry import main

    raise SystemExit(main())
