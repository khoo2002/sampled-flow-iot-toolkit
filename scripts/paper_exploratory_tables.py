#!/usr/bin/env python3
r"""Appendix A (exploratory comparisons): ONE summary table in the paper, the full lists as supplementary CSV files.

Reads the Wilcoxon CSVs (columns median_difference, ci_lo, ci_hi, k_improved, n_tied, n_devices, p_value) written by the
accumulator / Round-5 episode scripts and writes
  supplementary/exploratory_7day.csv, supplementary/exploratory_long.csv   (every row, numeric)
  paper/tables/table_appendix_a.tex                                          (the summary table)
Summary rows: dataset x (7-day rate | long-horizon horizon at 1:100).  Columns: SPRT-fixed, and the best and the worst
evidence-triggered rule minus SPRT (best/worst by the median difference), each as median [95 % CI] k/n.
Nothing is corrected for multiple comparisons; the caption says so.  Run after the accumulator / episode runs.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from tex_fmt import typeset

R = Path("results/final")
OUT = Path("paper/tables")
SUP = Path("supplementary")
DS = {"unsw": "UNSW-IoTraffic", "diot": "D-IoT"}
RATES = (1, 10, 100, 1000)
SHORT = {"unsw": "UNSW", "diot": "D-IoT"}
HORIZON = {
    "plus0": "+0",
    "test_p1": "+1 mo",
    "test_p2": "+2 mo",
    "test_p4": "+4 mo",
    "test_p8": "+8 mo",
    "test_p9": "+9 mo",
    "test_latest": "latest",
}


def need_ci(df: pd.DataFrame, name: str) -> pd.DataFrame:
    if "ci_lo" not in df.columns:
        raise SystemExit(f"{name}: no ci_lo/ci_hi (rerun the step with the CI code)")
    return df


def rule_label(method: str, param) -> str:
    if method == "first_k":
        return f"first-{int(float(param))}"
    if method == "first_tau":
        return f"first+{float(param):g}"
    raise ValueError(method)


def seven_day() -> pd.DataFrame:
    rows = []
    for ds in DS:
        base = R / ("round5" if ds == "unsw" else "diot")
        f = base / "sprt_low/wilcoxon.csv"
        if not f.is_file():
            continue
        d = need_ci(pd.read_csv(f), str(f))
        for r in d[d.method_b == "fixed@matched"].itertuples():
            rows.append((ds, int(r.rate), "SPRT-fixed", r))
        for rate in RATES:
            f = R / "round5/wilcoxon_7day.csv" if ds == "unsw" else R / f"diot/round5_episodes/r{rate}/wilcoxon_7day.csv"
            if not f.is_file():
                continue
            d = need_ci(pd.read_csv(f), str(f))
            for r in d[(d.rate == rate) & d.method.isin(["first_k", "first_tau"])].itertuples():
                rows.append((ds, rate, rule_label(r.method, r.param) + "-SPRT", r))
    return to_frame(rows, horizon=False)


def long_rows(rates=(1, 10, 100)) -> pd.DataFrame:
    rows = []
    for ds in DS:
        f = R / ("accumulators_long/wilcoxon.csv" if ds == "unsw" else "diot/accumulators_long/wilcoxon.csv")
        if not f.is_file():
            continue
        d = need_ci(pd.read_csv(f), str(f))
        d = d[(d.device_set == "per_horizon") & d.rate.isin(rates)]
        for r in d.itertuples():
            name = "SPRT-fixed" if r.method_b.startswith("fixed") else "SPRT-first"
            rows.append((ds, int(r.rate), name, r))
        for rate in rates:
            f = R / "round5/wilcoxon_long.csv" if ds == "unsw" else R / f"diot/round5_episodes/long_r{rate}/wilcoxon_long.csv"
            if not f.is_file():
                continue
            d = need_ci(pd.read_csv(f), str(f))
            d = d[(d.rate == rate) & (d.device_set == "per_horizon") & d.method.isin(["first_k", "first_tau"])]
            for r in d.itertuples():
                rows.append((ds, rate, rule_label(r.method, r.param) + "-SPRT", r))
    return to_frame(rows, horizon=True)


def to_frame(rows, horizon: bool) -> pd.DataFrame:
    out = []
    for ds, rate, comparison, r in rows:
        out.append(
            {
                "dataset": ds,
                "rate": rate,
                **({"horizon": r.horizon} if horizon else {}),
                "comparison": comparison,
                "median_difference": r.median_difference,
                "ci_lo": r.ci_lo,
                "ci_hi": r.ci_hi,
                "k_improved": int(r.k_improved),
                "n_tied": int(r.n_tied),
                "n_devices": int(r.n_devices),
                "p_value_uncorrected": r.p_value,
            }
        )
    return pd.DataFrame(out)


def fmt(r) -> str:
    return f"{r.median_difference:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}] {int(r.k_improved)}/{int(r.n_devices)}"


def summary_row(g: pd.DataFrame) -> list[str]:
    s = g[g.comparison.isin(["SPRT-fixed"])]
    rules = g[g.comparison.str.endswith("-SPRT") & ~g.comparison.str.startswith("SPRT")]
    cells = [fmt(s.iloc[0]) if len(s) else "--"]
    if len(rules):
        best = rules.loc[rules.median_difference.idxmax()]
        worst = rules.loc[rules.median_difference.idxmin()]
        cells += [f"{best.comparison.removesuffix('-SPRT')}: {fmt(best)}", f"{worst.comparison.removesuffix('-SPRT')}: {fmt(worst)}"]
    else:
        cells += ["--", "--"]
    return cells


def range_cell(g: pd.DataFrame) -> str:
    rules = g[g.comparison.str.endswith("-SPRT") & ~g.comparison.str.startswith("SPRT")]
    if rules.empty:
        return "--"
    return f"{rules.median_difference.min():.3f} to {rules.median_difference.max():.3f}"


def table_lines(rows: list[list[str]], first_header: str, caption: str, label: str) -> list[str]:
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering\footnotesize\setlength{\tabcolsep}{4pt}",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\begin{tabular}{llcc}",
        r"\toprule",
        rf"dataset & {first_header} & SPRT$-$fixed & rules$-$SPRT, range\\",
        r"\midrule",
    ]
    last = None
    for ds, setting, cell, rng in rows:
        if ds and last is not None:
            lines.append(r"\addlinespace")
        lines.append(f"{ds} & {setting} & {cell} & {rng}\\\\")
        last = ds or last
    return lines + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]


def main() -> int:
    SUP.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    s7 = seven_day()
    lg = long_rows()
    s7.to_csv(SUP / "exploratory_7day.csv", index=False)
    lg.to_csv(SUP / "exploratory_long.csv", index=False)
    full = []
    rows7: list[list[str]] = []
    rowsl: list[list[str]] = []
    for ds in DS:
        part = s7[s7.dataset == ds]
        first = True
        for rate in RATES:
            g = part[part.rate == rate]
            if g.empty:
                continue
            cells = summary_row(g)
            rows7.append([SHORT[ds] if first else "", f"1:{rate}", cells[0], range_cell(g)])
            full.append({"dataset": ds, "setting": "7-day", "rate": rate, "sprt_minus_fixed": cells[0], "best_rule": cells[1], "worst_rule": cells[2]})
            first = False
        part = lg[(lg.dataset == ds) & (lg.rate == 100)]
        first = True
        for h in [h for h in HORIZON if h in set(part.horizon)]:
            g = part[part.horizon == h]
            cells = summary_row(g)
            rowsl.append([SHORT[ds] if first else "", HORIZON[h], cells[0], range_cell(g)])
            full.append({"dataset": ds, "setting": "long", "rate": 100, "horizon": h, "sprt_minus_fixed": cells[0], "best_rule": cells[1], "worst_rule": cells[2]})
            first = False
    pd.DataFrame(full).to_csv(SUP / "exploratory_summary.csv", index=False)
    note = (r"Each cell is the median over devices of the per-device recall difference at matched mean decision time, [95\,\% paired bootstrap CI] and the number of "
            r"devices that improve out of the devices paired. SPRT$-$fixed: SPRT minus the fixed window. Last column: smallest to largest median of the "
            r"first-$k$ and first-flow-plus-wait rules minus the SPRT; the best and worst rule with their intervals are in \texttt{supplementary/exploratory\_summary.csv}, "
            r"all rows in \texttt{exploratory\_7day.csv} and \texttt{exploratory\_long.csv}. Uncorrected for multiple comparisons; no claim in the text rests on these intervals.")
    lines = table_lines(rows7, "rate", "Exploratory comparisons, 7-day window. " + note, "tab:exploratory")
    lines += [""] + table_lines(rowsl, "horizon", r"Exploratory comparisons, long horizon at \rate{100}. Same quantities as Table~\ref{tab:exploratory}.", "tab:exploratory-long")
    (OUT / "table_appendix_a.tex").write_text(typeset("\n".join(lines) + "\n"), encoding="utf-8")
    print(len(s7), "7-day rows;", len(lg), "long rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
