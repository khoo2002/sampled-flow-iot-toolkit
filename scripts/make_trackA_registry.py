"""Register Track A numbers (calibration, wrong-vs-correct decisions, temperature SPRT, Holm p) in paper/numbers.yaml.

Exposes the entries as ``E`` (collected by scripts/build_registry.py; never edit numbers.yaml by hand for these).
"""
from pathlib import Path

import yaml

DS = {"diot": ("diot/track_a/", "diot/track_a_wrong_vs_correct.csv", "D-IoT"),
      "unsw": ("track_a_unsw/", "track_a_unsw_wrong_vs_correct.csv", "UNSW")}
HZ = {"diot": ["plus0", "test_p1", "test_p8", "test_p9", "test_latest"],
      "unsw": ["plus0", "test_p1", "test_p2", "test_p4", "test_latest"]}


def entry(key, section, desc, path, filt, col, unit, rnd):
    return {"key": key, "claim": "C4", "section": section, "description": desc,
            "note": "Track A diagnostics, see results/final/track_a_report.md", "path": path,
            "filter": filt, "column": col, "agg": "single", "unit": unit, "rule": "export", "round": rnd}


E = []
for ds, (cal, wc, name) in DS.items():
    for rate in (1, 10, 100):
        for h in HZ[ds]:
            for col, unit in (("ece", "ece"), ("mean_max_prob", "share"), ("accuracy", "share")):
                E.append(entry(f"trackA.{ds}.cal.r{rate}.{h}.{col}", 4, f"{name} calibration (raw RF probs), 1:{rate}, {h}: {col}",
                               cal + "calibration.csv", {"rate": rate, "horizon": h, "variant": "raw"}, col, unit, 3))
            for col, unit, trnd in (("dF1", "f1", 3), ("dTime", "min", 1)):
                E.append(entry(f"trackA.{ds}.temp.r{rate}.{h}.{col}", 4,
                               f"{name} temperature-SPRT minus raw SPRT (threshold 5), 1:{rate}, {h}: {col}",
                               cal + "temperature_vs_raw.csv", {"rate": rate, "horizon": h, "threshold": 5.0}, col, unit, trnd))
            for m in ("sprt@5", "first_tau@5"):
                for col, unit, rnd in (("error_rate_decided", "share", 3), ("mean_time_wrong", "min", 1), ("mean_time_correct", "min", 1)):
                    if rate == 10:
                        continue
                    E.append(entry(f"trackA.{ds}.wc.{m.split('@')[0]}.r{rate}.{h}.{col}", 4,
                                   f"{name} {m}: {col}, 1:{rate}, {h}", wc, {"rate": rate, "horizon": h, "method": m}, col, unit, rnd))
if __name__ == "__main__":
    from build_registry import main

    raise SystemExit(main())
