#!/usr/bin/env python3
r"""Appendix C and Section 6 tables: LightGBM vs random forest, decomposition orders A/B/Shapley, fixed-window curve.

Reads results/final/window_summary_export.csv (+ diot/), round5/sweep7/summary.csv (+ diot/sweep7/summary.csv),
accumulators/summary.csv (+ diot/); writes paper/tables/table_lgbm.tex, table_orderA.tex, table_fixed_curve.tex.
Datasets whose files are missing are skipped.
"""
from pathlib import Path

import pandas as pd
from tex_fmt import typeset

R = Path("results/final")
OUT = Path("paper/tables")
DS = {
    "unsw": ("UNSW-IoTraffic", R / "window_summary_export.csv", R / "round5/sweep7/summary.csv"),
    "diot": ("D-IoT", R / "diot/window_summary_export.csv", R / "diot/sweep7/summary.csv"),
}
RATES = (1, 10, 100, 1000)


def lgbm() -> str:
    lines = [
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"dataset & rate & \multicolumn{2}{c}{window F1} & \multicolumn{2}{c}{coverage} & \multicolumn{2}{c}{covered F1}\\",
        r" & & RF & LightGBM & RF & LightGBM & RF & LightGBM\\",
        r"\midrule",
    ]
    for _ds, (name, win, _) in DS.items():
        if not win.is_file():
            continue
        d = pd.read_csv(win)
        d = d[
            (d.bin_minutes == 10)
            & (d.window_rule == "export")
            & (d.train_rate == "same")
            & d.use_src_port
            & ~d.drop_device_to_device
            & (d.timeout_mode == "fixed")
        ]
        first = True
        for rate in RATES:
            rf = d[(d.model == "random_forest") & (d.rate == rate)].iloc[0]
            lg = d[(d.model == "lightgbm") & (d.rate == rate)].iloc[0]
            cells = [
                rf.window_macro_f1_mean,
                lg.window_macro_f1_mean,
                rf.coverage,
                lg.coverage,
                rf.covered_macro_f1_mean,
                lg.covered_macro_f1_mean,
            ]
            lines.append(f"{name if first else ''} & 1:{rate} & " + " & ".join(f"{c:.3f}" for c in cells) + r"\\")
            first = False
        lines.append(r"\addlinespace")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n"


def orders() -> str:
    lines = [
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"dataset & rate & gap & \multicolumn{3}{c}{empty-window loss} & \multicolumn{2}{c}{misclassification loss}\\",
        r" & & & B (main) & A & Shapley & B & A\\",
        r"\midrule",
    ]
    for _ds, (name, _, sw) in DS.items():
        if not sw.is_file():
            continue
        d = pd.read_csv(sw)
        d = d[
            (d.bin_minutes == 10)
            & (d.horizon == "7day")
            & (d.device_set == "per_horizon")
            & (d.model == "random_forest")
        ]
        first = True
        for rate in RATES[1:]:
            r = d[d.rate == rate].iloc[0]
            cells = [r.gap, r.loss_empty_B, r.loss_empty_A, r.loss_empty_S, r.loss_misclass_B, r.loss_misclass_A]
            lines.append(f"{name if first else ''} & 1:{rate} & " + " & ".join(f"{c:.3f}" for c in cells) + r"\\")
            first = False
        lines.append(r"\addlinespace")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n"


def fixed_curve() -> str:
    """Section 6: fixed-window macro-F1 against window length (seed mean), cells >= 0.9 in bold."""
    ts = (10, 30, 60, 120, 240)
    srcs = {
        "unsw": ("UNSW-IoTraffic", R / "accumulators/summary.csv"),
        "diot": ("D-IoT", R / "diot/accumulators/summary.csv"),
    }
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering\small",
        r"\caption{Macro-F1 of the fixed window against its length $T$ (minutes), seed mean, 7-day window. Values of 0.9 or more in bold.}",
        r"\label{tab:fixedcurve}",
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        "dataset & rate & " + " & ".join(str(t) for t in ts) + r"\\",
        r"\midrule",
    ]
    for _ds, (name, path) in srcs.items():
        if not path.is_file():
            continue
        d = pd.read_csv(path)
        d = d[d.method == "fixed"].groupby(["rate", "t"]).macro_f1.mean()
        first = True
        for rate in (1, 10, 100):
            cells = [
                (rf"\textbf{{{d[(rate, t)]:.3f}}}" if d[(rate, t)] >= 0.9 else f"{d[(rate, t)]:.3f}") for t in ts
            ]
            lines.append(f"{name if first else ''} & 1:{rate} & " + " & ".join(cells) + r"\\")
            first = False
        lines.append(r"\addlinespace")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]) + "\n"


def saidi() -> str:
    """Section 6.5: Saidi-style rule minus SPRT at matched time (registry keys saidi.*.delta_f1)."""
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Saidi-style rule minus SPRT, macro-F1 at matched mean decision time, 7-day window, $f = 0.01$. "
        r"Negative values mean the Saidi-style rule is behind. Arms: main, ports (NTP and DNS endpoints removed), endpoint-only (no DNS names).}",
        r"\label{tab:saidi}",
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"dataset & rate & main & ports & endpoint\\",
        r"\midrule",
    ]
    for ds, name in (("unsw", "UNSW-IoTraffic"), ("diot", "D-IoT")):
        for i, rate in enumerate(RATES):
            cells = " & ".join("\\N{saidi.%s.%s.r%d.delta_f1}" % (ds, arm, rate) for arm in ("main", "ports", "endpoint"))
            lines.append(f"{name if i == 0 else ''} & \\rate{{{rate}}} & {cells}\\\\")
        lines.append(r"\addlinespace")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]) + "\n"


def main() -> int:
    OUT.mkdir(exist_ok=True)
    (OUT / "table_saidi.tex").write_text(typeset(saidi()), encoding="utf-8")
    (OUT / "table_fixed_curve.tex").write_text(typeset(fixed_curve()), encoding="utf-8")
    (OUT / "table_lgbm.tex").write_text(typeset(lgbm()), encoding="utf-8")
    (OUT / "table_orderA.tex").write_text(typeset(orders()), encoding="utf-8")
    print("wrote table_fixed_curve.tex, table_lgbm.tex, table_orderA.tex")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
