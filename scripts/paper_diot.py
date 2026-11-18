"""D-IoT paper figures (offline): Fig 1b/2b, 3, 4, 5b, 6b.

The UNSW figure code reads fixed relative paths under one results root.  This script stages the D-IoT
files at those paths in results/final/diot/paper_root (copies/merges) and calls the same functions, writing
paper/figures_diot/<same names>.  Per-rate Round-5 runs (results/final/diot/round5_episodes/r<rate>,
long_r<rate>) are concatenated first and the merged CSVs are kept in round5_episodes/.
The GRU accumulator was run on D-IoT at 1:100 only: Fig 5b shows its curve in panel (c) and none in the other panels.
"""
import shutil
import sys
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_figures as pf  # noqa: E402
import paper_round5 as p5  # noqa: E402

SRC = Path("results/final/diot")
EP = SRC / "round5_episodes"
ROOT = SRC / "paper_root"
OUT = Path("paper/figures_diot")
pf.HORIZON_ORDER = ("plus0", "test_p1", "test_p8", "test_p9", "test_latest")  # D-IoT horizon names
RATES = (100, 1000, 10, 1)
MAP = {
    "round5/sweep7/summary.csv": "sweep7/summary.csv",
    "train_rate_summary.csv": "train_rate_summary.csv",
    "theory/coverage_fit.csv": "theory/coverage_fit.csv",
    "theory/tstar.csv": "theory/tstar.csv",
    "accumulators/sprt.csv": "accumulators/sprt.csv",
    "accumulators/summary.csv": "accumulators/summary.csv",
    "accumulators/first_flow.csv": "accumulators/first_flow.csv",
    "saidi/adaptive.csv": "saidi/adaptive.csv",
    "round5/saidi_services/adaptive.csv": "saidi_services/adaptive.csv",
    "accumulators_long/summary.csv": "accumulators_long/summary.csv",
    "accumulators_long/sprt.csv": "accumulators_long/sprt.csv",
    "accumulators_long/first_flow.csv": "accumulators_long/first_flow.csv",
}


def merge(pattern: str, name: str) -> Path | None:
    parts = [pd.read_csv(p) for r in RATES if (p := EP / pattern.format(r=r) / name).is_file()]
    if not parts:
        return None
    out = pd.concat(parts, ignore_index=True).sort_values(["rate"] + [c for c in parts[0].columns if c in ("method", "param", "horizon")], kind="stable")
    out.to_csv(EP / name, index=False)
    return EP / name


def main() -> int:
    for dst, src in MAP.items():
        (ROOT / dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(SRC / src, ROOT / dst)
    (ROOT / "round5").mkdir(parents=True, exist_ok=True)
    # GRU accumulator: run on D-IoT at 1:100 only; the other panels get no GRU points
    (ROOT / "gru_accumulator").mkdir(parents=True, exist_ok=True)
    gru_csv = SRC / "gru_accumulator/adaptive.csv"
    if gru_csv.is_file():
        shutil.copyfile(gru_csv, ROOT / "gru_accumulator/adaptive.csv")
    else:  # empty table with the UNSW header
        pd.DataFrame(columns=["rate", "seed", "p", "macro_f1", "accuracy", "mean_time_minutes",
                              "median_time_minutes", "undecided_share"]).to_csv(
            ROOT / "gru_accumulator/adaptive.csv", index=False)
    # +0..latest window F1 at T = 10 for the Fig 6 heatmap (sweep-shaped)
    lh = pd.read_csv(SRC / "long_horizon_summary_export.csv")
    lh = lh[lh.model == "random_forest"]
    (ROOT / "sweep").mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"model": lh.model, "horizon": lh.horizon, "bin_minutes": 10,
                  "device_set": lh.device_set, "rate": lh.rate,
                  "F1": lh.window_macro_f1_mean}).to_csv(ROOT / "sweep/summary.csv", index=False)
    for pattern, name, dst in (("r{r}", "adaptive_7day.csv", "round5/adaptive_7day.csv"),
                               ("r{r}", "matched_time_7day.csv", None),
                               ("r{r}", "wilcoxon_7day.csv", None),
                               ("long_r{r}", "adaptive_long.csv", "round5/adaptive_long.csv"),
                               ("long_r{r}", "matched_time_long.csv", None),
                               ("long_r{r}", "wilcoxon_long.csv", None)):
        m = merge(pattern, name)
        if m and dst:
            shutil.copyfile(m, ROOT / dst)
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [("fig1b+2b", p5.fig_7day_sweep), ("fig3", pf.fig3_train_rate)]
    if (ROOT / "round5/adaptive_7day.csv").is_file():
        jobs.append(("fig5b", p5.fig5b_adaptive_baselines))
    if (ROOT / "round5/adaptive_long.csv").is_file():
        jobs.append(("fig6b", p5.fig6b_long_horizon))
    import subprocess  # fig 4 uses the same out-of-sample script as the UNSW figure (predicted on x, measured on y)
    subprocess.run([sys.executable, str(Path(__file__).with_name("paper_fig4_oos.py")), "--theory", str(SRC / "theory"),
                    "--out", str(OUT / "fig4_coverage_theory.pdf")], check=True)
    for name, fn in jobs:
        try:
            fn(ROOT, OUT)
            print("ok", name)
        except Exception as exc:
            import traceback; traceback.print_exc()
            print("FAILED", name, type(exc).__name__, exc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
