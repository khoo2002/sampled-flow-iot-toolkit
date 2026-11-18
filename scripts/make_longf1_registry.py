"""Registry entries for the long-horizon matched-time macro-F1 deltas (scripts/long_matched_f1.py).  Exposes ``E``."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import long_matched_f1  # noqa: F401,E402  (rebuilds results/final/long_matched_f1.csv)
import long_core_matched  # noqa: F401,E402  (results/final/long_core_matched.csv, only imported: main() writes it)

HZ = {"unsw": ["plus0", "test_p1", "test_p2", "test_p4", "test_latest"], "diot": ["plus0", "test_p1", "test_p8", "test_p9", "test_latest"]}
E = []
for ds, hs in HZ.items():
    for r in (1, 10, 100):
        for h in hs:
            for col, unit in (("delta_sprt_fixed", "f1"), ("delta_tau5", "f1"), ("delta_k3", "f1"), ("sprt_f1", "f1"), ("sprt_time", "min")):
                E.append({"key": f"longf1.{ds}.r{r}.{h}.{col}", "claim": "C5", "section": 7,
                          "description": f"{ds} long horizon {h}, 1:{r}: {col} (macro-F1, matched mean decision time)",
                          "note": "scripts/long_matched_f1.py", "path": "long_matched_f1.csv",
                          "filter": {"dataset": ds, "rate": r, "horizon": h}, "column": col, "agg": "single", "unit": unit,
                          "rule": "export", "round": 1 if unit == "min" else 3})

long_core_matched.main()  # the devices present in every horizon (Deep Review P2-1)
for ds, hs in HZ.items():
    for r in (1, 10, 100):
        for h in hs:
            for col, unit in (("n_devices", "count"), ("rf_window_f1", "f1"), ("delta_sprt_fixed", "f1"), ("delta_tau5", "f1"), ("sprt_f1", "f1"),
                              ("sprt_time", "min")):
                E.append({"key": f"longf1.core.{ds}.r{r}.{h}.{col}", "claim": "C5", "section": 7,
                          "description": f"{ds} long horizon {h}, 1:{r}, devices present in every horizon: {col}",
                          "note": "scripts/long_core_matched.py", "path": "long_core_matched.csv",
                          "filter": {"dataset": ds, "rate": r, "horizon": h}, "column": col, "agg": "single", "unit": unit,
                          "rule": "export", "round": 0 if unit == "count" else (1 if unit == "min" else 3)})

if __name__ == "__main__":
    from build_registry import main

    raise SystemExit(main())
