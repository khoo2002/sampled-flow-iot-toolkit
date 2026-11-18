#!/usr/bin/env python3
"""Round 5 (R5-5): paper figures and tables for the Round 5 results.

The Round 4 figures (``scripts/paper_figures.py``) are imported, not edited:
each Round 5 figure calls the Round 4 function, takes its figure before it is
saved, adds the Round 5 data and saves it under a new name.

* ``fig1b_f1_coverage_vs_T_7day`` / ``fig2b_decomposition_7day``: Fig 1 / Fig 2
  drawn from the 7-day sweep (``round5/sweep7/summary.csv``) instead of the +0
  long-horizon sweep (C1 from one setup).
* ``fig5b_adaptive_baselines``: Fig 5 plus first-k (k = 2, 3, 5) and first
  flow + tau (tau = 1, 2, 5, 10, 20 min) curves (``round5/adaptive_7day.csv``).
* ``fig6b_long_horizon``: Fig 6 plus first-k (k = 3) and first + tau (tau = 5 min)
  per horizon (``round5/adaptive_long.csv``, per-horizon device sets).

Tables (``paper/tables``): ``table_auc`` (anytime macro-F1 AUC with 95 %
bootstrap CI per method x rate, 7-day) and ``table_t_thresholds`` (T_0.9 and
T_0.8 per method x rate, 7-day; an upper bound is marked with "<=").
"""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tex_fmt import typeset

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_figures as pf  # noqa: E402
import paper_tables as pt  # noqa: E402

style = pf.style

SAIDI_FIG5_CSV = "round5/saidi_services/adaptive.csv"
SAIDI_FIG5_ARM = "ports"
FIG6_PARAMS = {"first_k": "3", "first_tau": "5"}
TABLE_METHODS = [
    ("sprt", None),
    ("fixed", "anytime"),
    ("bayes", "anytime"),
    ("ewma", "anytime"),
    ("hmm", "anytime"),
    ("gru", "anytime"),
    ("gru_adaptive", None),
    ("first_flow", "point"),
    ("first_k", None),
    ("first_tau", None),
    ("saidi", None),
]
METHOD_LABELS = {
    "sprt": "SPRT",
    "fixed": "fixed window",
    "bayes": "Bayes",
    "ewma": "EWMA",
    "hmm": "HMM",
    "gru": "GRU (budget)",
    "gru_adaptive": "GRU (adaptive)",
    "first_flow": "first flow",
    "first_k": "first-k vote",
    "first_tau": "first flow + wait",
    "saidi": "Saidi-style",
}
RATES = (1, 10, 100, 1000)


@contextmanager
def sweep_from_7day(root: Path):
    """Let the Round 4 code read the 7-day sweep where it reads the +0 sweep."""
    real = pf._read_csv

    def read(base: Path, relpath: str, sources: list[str]) -> pd.DataFrame:
        if relpath == "sweep/summary.csv":
            frame = real(base, "round5/sweep7/summary.csv", sources)
            return frame.assign(horizon=frame["horizon"].replace({"7day": "plus0"}))
        return real(base, relpath, sources)

    pf._read_csv = read
    try:
        yield
    finally:
        pf._read_csv = real


def fig_7day_sweep(root: Path, out_dir: Path) -> list[str]:
    """Fig 3 and Fig 4: the Round 4 Fig 1 / Fig 2 on the 7-day sweep."""
    sources: list[str] = []
    for function, name in (
        (pf.fig1_f1_coverage_vs_T, "fig1b_f1_coverage_vs_T_7day"),
        (pf.fig2_decomposition, "fig2b_decomposition_7day"),
    ):
        with sweep_from_7day(root):
            sources += function(root, out_dir, name)
    return sorted(set(sources))


@contextmanager
def saidi_ports_arm(root: Path):
    """Let the Round 4 Fig 5 draw the Saidi port-only arm as its Saidi-style baseline.

    The port-only arm (NTP / DNS endpoints removed) beats the Task M-b main arm at
    matched time at all 4 rates (``round5/saidi_services/report.md``), so by the
    owner's rule it is the Saidi baseline of Fig 5.
    """
    real = pf._read_csv

    def read(base: Path, relpath: str, sources: list[str]) -> pd.DataFrame:
        if relpath == "saidi/adaptive.csv":
            frame = real(base, SAIDI_FIG5_CSV, sources)
            return frame[frame["arm"] == SAIDI_FIG5_ARM].assign(arm="main")
        return real(base, relpath, sources)

    pf._read_csv = read
    try:
        yield
    finally:
        pf._read_csv = real


def fig5b_adaptive_baselines(root: Path, out_dir: Path) -> list[str]:
    sources: list[str] = []
    adaptive = pf._read_csv(root, "round5/adaptive_7day.csv", sources)
    with saidi_ports_arm(root):
        sources += pf.fig5_sprt_vs_time(
            root, out_dir, "fig5b_adaptive_baselines", adaptive=adaptive
        )
    return sources


def fig6b_long_horizon(root: Path, out_dir: Path) -> list[str]:
    sources: list[str] = []
    adaptive = pf._read_csv(root, "round5/adaptive_long.csv", sources)
    sources += pf.fig6_long_horizon(
        root, out_dir, "fig6b_long_horizon", adaptive=adaptive, params=FIG6_PARAMS
    )
    return sources


def _members(frame: pd.DataFrame, method: str, param: str | None) -> list[str]:
    params = frame.loc[frame["method"] == method, "param"].astype(str).unique().tolist()
    if param is not None:
        return [param] if param in params else []
    return sorted(params, key=lambda p: (float(p) if p.replace(".", "", 1).isdigit() else 0.0, p))


def table_auc(root: Path, out_dir: Path) -> list[str]:
    sources: list[str] = []
    auc = pf._read_csv(root, "round5/auc_7day.csv", sources)
    auc["param"] = auc["param"].astype(str)
    rows = []
    for method, fixed_param in TABLE_METHODS:
        for param in _members(auc, method, fixed_param):
            row: dict[str, Any] = {
                "method": METHOD_LABELS[method],
                "param": "" if fixed_param else param,
            }
            for rate in RATES:
                cell = auc[
                    (auc["rate"] == rate) & (auc["method"] == method) & (auc["param"] == param)
                ]
                if len(cell):
                    c = cell.iloc[0]
                    row[f"1:{rate}"] = f"{c['auc']:.3f} [{c['ci_low']:.3f}, {c['ci_high']:.3f}]"
                else:
                    row[f"1:{rate}"] = "--"
            rows.append(row)
    _write_table(
        pd.DataFrame(rows),
        out_dir,
        "table_auc",
        "Anytime quality of each method's score: area under the anytime macro-F1 curve over log "
        "time (1-240 min, 1 = perfect) with 95 \\% paired bootstrap CI, 7-day window. An adaptive "
        "method that has not stopped by t is scored on its forced arg-max at t, so this measures "
        "the score, not the stopping rule; stopping rules are compared at matched mean decision "
        "time (Fig. 5b).",
    )
    return sources


def table_t_thresholds(root: Path, out_dir: Path) -> list[str]:
    sources: list[str] = []
    t = pf._read_csv(root, "round5/t_thresholds_7day.csv", sources)
    rows = []
    for method, _ in TABLE_METHODS:
        if method not in set(t["method"]):
            continue
        row: dict[str, Any] = {"method": METHOD_LABELS[method]}
        for target in (0.9, 0.8):
            for rate in RATES:
                cell = t[
                    (t["method"] == method) & (t["rate"] == rate) & np.isclose(t["target"], target)
                ].iloc[0]
                if not bool(cell["reached"]):
                    text = "--"
                else:
                    bound = "<= " if bool(cell["at_first_point"]) else ""
                    text = f"{bound}{float(cell['t_minutes']):.1f}"
                row[f"T{int(target * 10)} 1:{rate}"] = text
        rows.append(row)
    _write_table(
        pd.DataFrame(rows),
        out_dir,
        "table_t_thresholds",
        "Minutes to reach macro-F1 0.9 / 0.8 (7-day window). Fixed-budget methods: log-time "
        "interpolation of the F1(t) curve; adaptive families: monotone envelope over their "
        "parameter grid. <= : already reached at the fastest grid point (upper bound); "
        "--: not reached by 240 min.",
    )
    return sources


def _write_table(frame: pd.DataFrame, out_dir: Path, name: str, caption: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_dir / f"{name}.csv", index=False)

    def tex(value: Any) -> str:
        return str(value).replace("<=", "$\\le$").replace("%", "\\%").replace("_", "\\_")

    lines = [
        "\\begin{table}[!htbp]",
        "\\centering",
        "\\small",
        f"\\caption{{{caption}}}",
        f"\\label{{tab:{name}}}",
        "\\begin{tabular}{" + "l" * len(frame.columns) + "}",
        "\\toprule",
        " & ".join(tex(c) for c in frame.columns) + " \\\\",
        "\\midrule",
        *[" & ".join(tex(v) for v in row) + " \\\\" for row in frame.itertuples(index=False)],
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ]
    (out_dir / f"{name}.tex").write_text(typeset("\n".join(lines) + "\n"), encoding="utf-8")
    print(f"Wrote {out_dir / name}.csv/.tex")


FIGURES = {
    "fig1b_f1_coverage_vs_T_7day+fig2b_decomposition_7day": fig_7day_sweep,
    "fig5b_adaptive_baselines": fig5b_adaptive_baselines,
    "fig6b_long_horizon": fig6b_long_horizon,
}


def table_t09(root: Path, out_dir: Path) -> list[str]:
    """The Round 4 ``table_t09``, with T_0.9 from the run with the lower SPRT thresholds.

    ``round5/sprt_low/t09.csv`` re-runs Task L with SPRT thresholds down to 0.02, so the
    SPRT T_0.9 is an interpolated crossing at every rate (owner item 2); the other
    methods are the same models and are checked equal in the Round 5 report.
    """
    real = pt._read_csv

    def read(base: Path, relpath: str, sources: list[str]) -> pd.DataFrame:
        if relpath == "accumulators/t09.csv":
            relpath = "round5/sprt_low/t09.csv"
        return real(base, relpath, sources)

    pt._read_csv = read
    try:
        ctx = pt.Context(
            results_root=root, flows_root=root, train_days=[], val_days=[], test_days=[]
        )
        return pt.table_t09(ctx, out_dir)
    finally:
        pt._read_csv = real


TABLES = {
    "table_auc": table_auc,
    "table_t_thresholds": table_t_thresholds,
    "table_t09": table_t09,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", default="results/final")
    parser.add_argument("--fig-dir", default="paper/figures")
    parser.add_argument("--table-dir", default="paper/tables")
    args = parser.parse_args()
    root, fig_dir, table_dir = Path(args.results_root), Path(args.fig_dir), Path(args.table_dir)
    style.apply()
    sources: dict[str, list[str]] = {}
    for name, function in FIGURES.items():
        sources[name] = function(root, fig_dir)
        print(f"Wrote {name}")
    for name, function in TABLES.items():
        sources[name] = function(root, table_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    path = fig_dir / "sources_round5.json"
    path.write_text(json.dumps(sources, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
