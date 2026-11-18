"""Registry entries for the Saidi-style baseline details (endpoint-only arm, best-f check).  Exposes ``E``."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import saidi_arms_report  # noqa: F401,E402  (rebuilds results/final/saidi_arms_matched.csv and saidi_best_f.csv)

E = []


def entry(key, desc, path, filt, col, unit, rnd):
    return {"key": key, "claim": "C4", "section": 6, "description": desc, "note": "scripts/saidi_arms_report.py",
            "path": path, "filter": filt, "column": col, "agg": "single", "unit": unit, "rule": "export", "round": rnd}


for ds in ("unsw", "diot"):
    for r in (1, 10, 100, 1000):
        for arm in ("endpoint", "ports", "main"):
            for col, unit, rnd in (("delta_f1", "f1", 3), ("f1", "f1", 3), ("time_min", "min", 1)):
                E.append(entry(f"saidi.{ds}.{arm}.r{r}.{col}", f"Saidi-style {arm} arm ({ds}), f = 0.01, 1:{r}: {col}",
                               "saidi_arms_matched.csv", {"dataset": ds, "arm": arm, "rate": r}, col, unit, rnd))
        for col, unit, rnd in (("best_f", "share", 2), ("best_delta_f1", "f1", 3), ("delta_f1_at_f001", "f1", 3)):
            E.append(entry(f"saidi.{ds}.ports.bestf.r{r}.{col}", f"Saidi-style ports arm ({ds}), 1:{r}: best f of the sweep: {col}",
                           "saidi_best_f.csv", {"dataset": ds, "arm": "ports", "rate": r}, col, unit, rnd))

if __name__ == "__main__":
    from build_registry import main

    raise SystemExit(main())
