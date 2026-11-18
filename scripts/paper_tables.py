#!/usr/bin/env python3
"""F2c -- the paper tables as CSV + LaTeX (booktabs), reading a results root.

Every table reads only from the results root (default ``results/final``) and the
interim flows root (default ``data/interim/final``); no model is refitted and no
number is hard-coded.  Each table function writes ``<name>.csv`` (full precision)
and ``<name>.tex`` (booktabs: ``\\toprule`` / ``\\midrule`` / ``\\bottomrule``, no
vertical rules, numbers right-aligned and rounded, short headers) and returns the
list of files it read.  The tabular carries no ``\\begin{table}`` / caption, so the
paper controls the caption and the label.  The CLI writes ``sources.json``
(``{table: [source paths]}``) so every table can be traced to its inputs.

Tables:

* ``table1_datasets``    -- the 7-day window and the long-horizon data parts.
* ``table_rules``        -- window F1 / coverage / covered F1 per window rule.
* ``table_t09``          -- T_0.9 per rate x method (+ Saidi-style and GRU).
* ``table_long_horizon`` -- SPRT vs fixed and first flow over months.
* ``table_ablation``     -- the src_port / timeout / d2d ablations.
* ``table_bernoulli``    -- systematic vs Bernoulli (skipped until F3 runs).
* ``positioning``        -- the related-work positioning matrix (no results).

The positioning cells are filled only from what the repository states
(PAPER1_PLAN.md, the results reports, the configs and the Saidi baseline
docstrings); every other cell is "?".  :func:`positioning` also writes
``positioning_open_questions.md`` with exactly one question per "?" cell.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

import pandas as pd
import yaml

from iotdrift.eval.accumulators import interp_at_time
from tex_fmt import typeset
from iotdrift.eval.long_horizon_report import horizon_label

RATE_ORDER = (1, 10, 100, 1000)
HORIZON_ORDER = ("plus0", "test_p1", "test_p2", "test_p4", "test_latest")
# Long-horizon period -> row label (the paper's "+k months" wording).
LONG_PERIODS = (
    ("test_p1", "+1 month"),
    ("test_p2", "+2 months"),
    ("test_p4", "+4 months"),
    ("test_latest", "latest"),
)
# The ablation variants of configs/ablations.yaml (setting -> short label).
ABLATION_SETTINGS = (
    ("no-src-port", "no src port"),
    ("scaled-timeouts", "scaled timeouts"),
    ("d2d-dropped", "d2d dropped"),
)
MISSING = "—"  # em dash in both the CSV and the LaTeX cells


def _load_bernoulli_report() -> Any:
    """Import the sibling F3 report script (``scripts`` is not a package)."""
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    return importlib.import_module("bernoulli_report")


# Reuse the F3 headline list instead of copying it, so the two cannot drift.
bernoulli = _load_bernoulli_report()


class Context(NamedTuple):
    """The roots and the 7-day split the tables read."""

    results_root: Path
    flows_root: Path
    train_days: list[str]
    val_days: list[str]
    test_days: list[str]


class Column(NamedTuple):
    """One table column: a short header, a rounding and a LaTeX alignment."""

    key: str
    header: str
    digits: int | None = None  # None -> a text cell (never rounded)
    group: str | None = None  # a shared group header (two-row header)
    align: str = "r"  # "l" or "r" (numbers are right-aligned)


# --------------------------------------------------------------------------- #
# Small IO and formatting helpers
# --------------------------------------------------------------------------- #
def _read_csv(root: Path, relpath: str, sources: list[str]) -> pd.DataFrame:
    """Read one CSV under a root and record its path."""
    path = Path(root) / relpath
    if not path.is_file():
        raise FileNotFoundError(f"missing input for the paper tables: {path}")
    sources.append(str(path))
    return pd.read_csv(path)


def _read_json(root: Path, relpath: str, sources: list[str]) -> dict[str, Any]:
    """Read one JSON file under a root and record its path."""
    path = Path(root) / relpath
    if not path.is_file():
        raise FileNotFoundError(f"missing input for the paper tables: {path}")
    sources.append(str(path))
    return json.loads(path.read_text(encoding="utf-8"))


def _ordered_int(values: Any, order: tuple[int, ...]) -> list[int]:
    """Keep the values of ``order`` that are present in ``values``."""
    present = {int(value) for value in values}
    return [int(value) for value in order if int(value) in present]


def _day_span(days: Any) -> str | None:
    """A compact ``first..last`` span of ISO day strings, or None when empty."""
    days = sorted(str(day) for day in days)
    if not days:
        return None
    return days[0] if len(days) == 1 else f"{days[0]}..{days[-1]}"


def _is_missing(value: Any) -> bool:
    """True for None or NaN (the table writes "—" for both)."""
    return value is None or (isinstance(value, float) and math.isnan(value))


_TEX_SPECIAL = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def _tex_escape(value: Any) -> str:
    """Escape the LaTeX special characters in a text cell."""
    return "".join(_TEX_SPECIAL.get(char, char) for char in str(value))


def _format_cell(value: Any, column: Column) -> str:
    """One LaTeX cell: "—" when missing, a rounded number, else escaped text."""
    if _is_missing(value):
        return MISSING
    if (
        column.digits is not None
        and isinstance(value, (int, float))
        and not isinstance(value, bool)
    ):
        # ``+ 0.0`` turns a rounded -0.0 into 0.0 so the cell never reads "-0.000".
        return f"{round(float(value), column.digits) + 0.0:.{column.digits}f}"
    return _tex_escape(value)


def _csv_cell(value: Any) -> Any:
    """One CSV cell at full precision ("—" is not used in the CSV: empty)."""
    if _is_missing(value):
        return ""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    return value


def _write_csv(path: Path, columns: tuple[Column, ...], rows: list[dict[str, Any]]) -> None:
    """Write the full-precision CSV (short headers, empty cells when missing)."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([column.header for column in columns])
        for row in rows:
            writer.writerow([_csv_cell(row.get(column.key)) for column in columns])


def _group_header(columns: tuple[Column, ...]) -> list[str]:
    """The grouping header row and its ``\\cmidrule``s (empty when no group)."""
    cells: list[str] = []
    rules: list[str] = []
    index = 0
    while index < len(columns):
        group = columns[index].group
        end = index
        while end + 1 < len(columns) and columns[end + 1].group == group:
            end += 1
        span = end - index + 1
        if group is None:
            cells.extend([""] * span)
        else:
            cells.append(f"\\multicolumn{{{span}}}{{c}}{{{_tex_escape(group)}}}")
            rules.append(f"\\cmidrule(lr){{{index + 1}-{end + 1}}}")
        index = end + 1
    return [" & ".join(cells) + r" \\", " ".join(rules)]


def _write_tex(
    path: Path,
    columns: tuple[Column, ...],
    rows: list[dict[str, Any]],
    sources: list[str],
    comment: tuple[str, ...],
) -> None:
    """Write the booktabs tabular (source comment, no caption, no vertical rules)."""
    lines = [f"% source: {'; '.join(str(source) for source in sources)}"]
    lines += [f"% {text}" for text in comment]
    lines.append(f"\\begin{{tabular}}{{{''.join(column.align for column in columns)}}}")
    lines.append("\\toprule")
    if any(column.group for column in columns):
        lines += _group_header(columns)
    lines.append(" & ".join(_tex_escape(column.header) for column in columns) + r" \\")
    lines.append("\\midrule")
    for row in rows:
        cells = [_format_cell(row.get(column.key), column) for column in columns]
        lines.append(" & ".join(cells) + r" \\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    path.write_text(typeset("\n".join(lines) + "\n"), encoding="utf-8")


def _write_table(
    name: str,
    columns: tuple[Column, ...],
    rows: list[dict[str, Any]],
    out_dir: Path,
    sources: list[str],
    comment: tuple[str, ...] = (),
) -> list[str]:
    """Write ``<name>.csv`` and ``<name>.tex``; return the sources it read."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{name}.csv"
    tex_path = out_dir / f"{name}.tex"
    _write_csv(csv_path, columns, rows)
    _write_tex(tex_path, columns, rows, sources, comment)
    print(f"Wrote {csv_path}")
    print(f"Wrote {tex_path}")
    return sources


# --------------------------------------------------------------------------- #
# Table 1 - the data parts (7-day window and long horizon)
# --------------------------------------------------------------------------- #
def _period_flows(long_frame: pd.DataFrame, start: str, end: str, rate: int) -> int:
    """Labelled flows at ``rate`` whose export-log day is in ``[start, end]``."""
    sub = long_frame[(long_frame["rate"] == rate) & (long_frame["day"] >= start)]
    sub = sub[sub["day"] <= end]
    return int(sub["flows_labelled"].sum())


def table1_datasets(ctx: Context, out_dir: Path) -> list[str]:
    """One row per data part: the 7-day window and the long-horizon periods."""
    sources: list[str] = []
    seven = _read_csv(ctx.flows_root, "flows/export_log.csv", sources)
    long_frame = _read_csv(ctx.flows_root, "flows_long/export_log.csv", sources)
    sanity = _read_csv(ctx.results_root, "sampling_sanity_flows.csv", sources)
    design = _read_json(ctx.results_root, "long_horizon_design.json", sources)
    availability = _read_csv(ctx.results_root, "availability.csv", sources)

    train_days = [str(day) for day in ctx.train_days]
    # Label-set devices: active (>= 1 flow) on the training days at the reference
    # rate 1:1, exactly as the sampling sanity CSV records them.
    train_flows = sanity[(sanity["rate"] == 1) & (sanity["day"].isin(train_days))]
    label_set_size = int((train_flows.groupby("device")["flows"].sum() > 0).sum())

    # 1:1 packets and the flows at every rate come straight from the export log.
    packets_1to1 = int(seven.loc[seven["rate"] == 1, "packets_in"].sum())
    flows = {
        rate: int(seven.loc[seven["rate"] == rate, "flows_labelled"].sum()) for rate in RATE_ORDER
    }
    rows: list[dict[str, Any]] = [
        {
            "part": "7-day window",
            "train": _day_span(train_days),
            "val": _day_span(ctx.val_days),
            "test": _day_span(ctx.test_days),
            "devices": label_set_size,
            "packets_1to1": packets_1to1,
            "flows_1to1": flows[1],
            "flows_1to10": flows[10],
            "flows_1to100": flows[100],
            "flows_1to1000": flows[1000],
        }
    ]

    # Long horizon: train month and test weeks.  Dates and the per-week device
    # counts come from the design JSON, the train-month presence from
    # availability.csv, the flows from the long export log.
    design_cfg = design["design"]
    chosen = design["chosen"]
    train_month = str(chosen["train_month"])
    min_train_days = int(design_cfg["min_train_days"])
    month_days = sorted(
        str(day) for day in availability["day"].unique() if str(day).startswith(train_month)
    )
    month_present = (
        availability[availability["day"].isin(month_days)].groupby("device")["present"].sum()
    )
    rows.append(
        {
            "part": f"long train ({train_month})",
            "train": _day_span(month_days),
            "val": None,
            "test": None,
            "devices": int((month_present >= min_train_days).sum()),
            "packets_1to1": None,
            "flows_1to1": _period_flows(long_frame, month_days[0], month_days[-1], 1),
            "flows_1to10": None,
            "flows_1to100": _period_flows(long_frame, month_days[0], month_days[-1], 100),
            "flows_1to1000": None,
        }
    )
    for name, label in LONG_PERIODS:
        period = chosen["periods"][name]
        rows.append(
            {
                "part": f"long {label}",
                "train": None,
                "val": None,
                "test": f"{period['start']}..{period['end']}",
                "devices": int(period["n_devices"]),
                "packets_1to1": None,
                "flows_1to1": _period_flows(long_frame, period["start"], period["end"], 1),
                "flows_1to10": None,
                "flows_1to100": _period_flows(long_frame, period["start"], period["end"], 100),
                "flows_1to1000": None,
            }
        )

    columns = (
        Column("part", "part", align="l"),
        Column("train", "train", align="l"),
        Column("val", "val", align="l"),
        Column("test", "test", align="l"),
        Column("devices", "devices", digits=0),
        Column("packets_1to1", "pkts 1:1", digits=0),
        Column("flows_1to1", "flows 1:1", digits=0),
        Column("flows_1to10", "flows 1:10", digits=0),
        Column("flows_1to100", "flows 1:100", digits=0),
        Column("flows_1to1000", "flows 1:1000", digits=0),
    )
    comment = (
        "devices: the 7-day row is the label set (devices with a 1:1 flow on the "
        "training days, sampling_sanity_flows.csv); the long rows are devices present "
        "(availability.csv with >= min_train_days in the month, design JSON per test week).",
        "the 1:1 packets and the per-rate flows sum the export log over the period's days "
        "(flows/export_log.csv for the 7-day window, flows_long/export_log.csv long).",
    )
    return _write_table("table1_datasets", columns, rows, out_dir, sources, comment)


# --------------------------------------------------------------------------- #
# Window rules (RF, T = 10, fixed timeouts)
# --------------------------------------------------------------------------- #
def table_rules(ctx: Context, out_dir: Path) -> list[str]:
    """RF, T = 10, fixed timeouts: window / coverage / covered F1 per rule + scaled."""
    sources: list[str] = []
    rules = _read_csv(ctx.results_root, "rules_summary.csv", sources)
    sub = rules[(rules["model"] == "random_forest") & (rules["bin_minutes"] == 10)]
    fixed = sub[sub["mode"] == "fixed"]
    scaled = sub[sub["mode"] == "scaled"]
    rates = _ordered_int(rules["rate"].unique(), RATE_ORDER)

    def value(frame: pd.DataFrame, rate: int, rule: str, column: str) -> float:
        """One (rate, rule) cell of a mode's frame."""
        row = frame[(frame["rate"] == rate) & (frame["rule"] == rule)]
        return float(row.iloc[0][column])

    columns = [Column("rate", "rate", align="l")]
    for rule in ("start", "export", "span"):
        columns += [
            Column(f"{rule}_window", "win F1", digits=3, group=rule),
            Column(f"{rule}_coverage", "cov", digits=3, group=rule),
            Column(f"{rule}_covered", "cF1", digits=3, group=rule),
        ]
    for rule in ("start", "export", "span"):
        columns.append(Column(f"scaled_{rule}", rule, digits=3, group="scaled win F1"))

    rows: list[dict[str, Any]] = []
    for rate in rates:
        row: dict[str, Any] = {"rate": f"1:{rate}"}
        for rule in ("start", "export", "span"):
            row[f"{rule}_window"] = value(fixed, rate, rule, "window_macro_f1_mean")
            row[f"{rule}_coverage"] = value(fixed, rate, rule, "coverage")
            row[f"{rule}_covered"] = value(fixed, rate, rule, "covered_macro_f1_mean")
            row[f"scaled_{rule}"] = value(scaled, rate, rule, "window_macro_f1_mean")
        rows.append(row)
    comment = (
        "RF, T = 10 min, fixed timeouts; window F1 / coverage / covered-window F1 per "
        "window rule, plus the scaled-timeout window F1 per rule (3 decimals).",
    )
    return _write_table("table_rules", columns, rows, out_dir, sources, comment)


# --------------------------------------------------------------------------- #
# T_0.9 per rate x method (+ Saidi-style and GRU adaptive times)
# --------------------------------------------------------------------------- #
def _smallest_time_at_least(
    curve: pd.DataFrame, time_col: str, f1_col: str, target: float = 0.9
) -> float | None:
    """Smallest mean decision time on a curve whose macro-F1 reaches ``target``."""
    reached = curve[curve[f1_col] >= target]
    if reached.empty:
        return None
    return float(reached[time_col].min())


def table_t09(ctx: Context, out_dir: Path) -> list[str]:
    """T_0.9 (minutes) per rate x method, plus the Saidi-style and GRU adaptive times."""
    sources: list[str] = []
    t09 = _read_csv(ctx.results_root, "accumulators/t09.csv", sources)
    saidi = _read_csv(ctx.results_root, "saidi/adaptive.csv", sources)
    gru = _read_csv(ctx.results_root, "gru_accumulator/adaptive.csv", sources)
    rates = _ordered_int(t09["rate"].unique(), RATE_ORDER)
    methods = ("fixed", "bayes", "ewma", "hmm", "first_flow", "sprt")
    headers = {
        "fixed": "fixed",
        "bayes": "Bayes",
        "ewma": "EWMA",
        "hmm": "HMM",
        "first_flow": "first flow",
        "sprt": "SPRT",
    }
    columns = tuple(
        [Column("rate", "rate", align="l")]
        + [Column(method, headers[method], digits=1) for method in methods]
        + [Column("saidi", "Saidi-style", digits=1), Column("gru", "GRU", digits=1)]
    )

    # Saidi-style: the main arm over f; GRU: seed-mean per decision probability p.
    saidi_main = saidi[saidi["arm"] == "main"]
    gru_mean = gru.groupby(["rate", "p"], as_index=False).agg(
        macro_f1=("macro_f1", "mean"), mean_time_minutes=("mean_time_minutes", "mean")
    )
    rows: list[dict[str, Any]] = []
    for rate in rates:
        row: dict[str, Any] = {"rate": f"1:{rate}"}
        for method in methods:
            cell = t09[(t09["rate"] == rate) & (t09["method"] == method)].iloc[0]
            row[method] = float(cell["t09_minutes"]) if bool(cell["reached"]) else None
        row["saidi"] = _smallest_time_at_least(
            saidi_main[saidi_main["rate"] == rate], "mean_time_min", "macro_f1"
        )
        row["gru"] = _smallest_time_at_least(
            gru_mean[gru_mean["rate"] == rate], "mean_time_minutes", "macro_f1"
        )
        rows.append(row)
    comment = (
        "The fixed/Bayes/EWMA/HMM/first-flow/SPRT columns come from accumulators/t09.csv; "
        "its T_0.9 is the smallest time where the seed-mean curve reaches 0.9 (reached_x, "
        "interpolated in log-time).",
        "Saidi-style (saidi/adaptive.csv, arm main) and GRU (gru_accumulator/adaptive.csv, "
        "seed-mean per p) are instead the smallest mean decision time with macro-F1 >= 0.9 "
        "on the adaptive curve -- NOT interpolated like t09.csv.",
    )
    return _write_table("table_t09", columns, rows, out_dir, sources, comment)


# --------------------------------------------------------------------------- #
# Long horizon: SPRT vs fixed (matched time) and first flow
# --------------------------------------------------------------------------- #
def table_long_horizon(ctx: Context, out_dir: Path) -> list[str]:
    """Per-horizon SPRT@5 vs fixed-at-SPRT-time vs first flow (rates 1:10 and 1:100)."""
    sources: list[str] = []
    summary = _read_csv(ctx.results_root, "accumulators_long/summary.csv", sources)
    sprt = _read_csv(ctx.results_root, "accumulators_long/sprt.csv", sources)
    first_flow = _read_csv(ctx.results_root, "accumulators_long/first_flow.csv", sources)
    wilcoxon = _read_csv(ctx.results_root, "accumulators_long/wilcoxon.csv", sources)
    present = set(summary["horizon"])
    horizon_order = [horizon for horizon in HORIZON_ORDER if horizon in present]

    columns = (
        Column("rate", "rate", align="l"),
        Column("horizon", "horizon", align="l"),
        Column("devices", "n dev", digits=0),
        Column("fixed", "fixed@SPRT5 F1", digits=3),
        Column("first_flow", "first flow F1", digits=3),
        Column("sprt", "SPRT@5 F1", digits=3),
        Column("sprt_time", "SPRT t (min)", digits=1),
        Column("wilcoxon", "SPRT vs fixed (k/n)", align="l"),
        Column("p_value", "p", digits=3),
    )
    rows: list[dict[str, Any]] = []
    for rate in (10, 100):
        for horizon in horizon_order:
            cell = summary[
                (summary["rate"] == rate)
                & (summary["horizon"] == horizon)
                & (summary["device_set"] == "per_horizon")
                & (summary["method"] == "fixed")
            ]
            budgets = sorted(float(budget) for budget in cell["t"])
            curve = [float(cell[cell["t"] == budget]["macro_f1"].iloc[0]) for budget in budgets]
            sprt_cell = sprt[
                (sprt["rate"] == rate)
                & (sprt["horizon"] == horizon)
                & (sprt["device_set"] == "per_horizon")
                & (sprt["threshold"] == 5.0)
            ].iloc[0]
            mean_time = float(sprt_cell["mean_time_minutes"])
            fixed_at, _ = interp_at_time(budgets, curve, mean_time)
            flow_cell = first_flow[
                (first_flow["rate"] == rate)
                & (first_flow["horizon"] == horizon)
                & (first_flow["device_set"] == "per_horizon")
                & (first_flow["scope"] == "point")
            ].iloc[0]
            wil = wilcoxon[
                (wilcoxon["rate"] == rate)
                & (wilcoxon["horizon"] == horizon)
                & (wilcoxon["device_set"] == "per_horizon")
                & (wilcoxon["method_a"] == "sprt@5")
                & (wilcoxon["method_b"] == "fixed@SPRT5t")
            ].iloc[0]
            rows.append(
                {
                    "rate": f"1:{rate}",
                    "horizon": horizon_label(horizon),
                    "devices": int(sprt_cell["n_devices"]),
                    "fixed": fixed_at,
                    "first_flow": float(flow_cell["macro_f1"]),
                    "sprt": float(sprt_cell["macro_f1"]),
                    "sprt_time": mean_time,
                    "wilcoxon": f"{int(wil['k_improved'])}/{int(wil['n_devices'])}",
                    "p_value": float(wil["p_value"]),
                }
            )
    comment = (
        "per_horizon device set; fixed@SPRT5 is the fixed-window macro-F1 curve "
        "interpolated (log-time) at the SPRT@5 mean time, so the comparison is matched "
        "in mean time.",
        "Wilcoxon: paired per-device recall, SPRT@5 vs fixed@SPRT5t, over devices "
        "(k/n improved); p is the signed-rank p-value (3 decimals).",
    )
    return _write_table("table_long_horizon", columns, rows, out_dir, sources, comment)


# --------------------------------------------------------------------------- #
# Ablations (src_port, scaled timeouts, d2d), 7-day and long horizon
# --------------------------------------------------------------------------- #
def _ablation_value(frame: pd.DataFrame, rate: int, column: str, **filters: Any) -> float:
    """One RF ablation cell (rate + the given column filters)."""
    mask = (frame["model"] == "random_forest") & (frame["rate"] == rate)
    for name, wanted in filters.items():
        mask &= frame[name] == wanted
    return float(frame[mask].iloc[0][column])


def table_ablation(ctx: Context, out_dir: Path) -> list[str]:
    """RF, T = 10, rates 1:10 / 1:100: main window F1 and the ablation deltas (one row per setting and rate)."""
    sources: list[str] = []
    seven = _read_csv(ctx.results_root, "ablation_summary.csv", sources)
    long_frame = _read_csv(ctx.results_root, "ablation_summary_long.csv", sources)

    columns = [Column("setting", "setting", align="l"), Column("rate", "rate", align="l"), Column("f1", "F1", digits=3)]
    for key, short in ABLATION_SETTINGS:
        # "delta" keeps the header ASCII; the comment states delta = variant - main.
        columns.append(Column(key.replace("-", "_"), short, digits=3))

    def values(frame: pd.DataFrame, rate: int, **where: Any) -> tuple[float, dict[str, float]]:
        main = _ablation_value(frame, rate, "window_macro_f1_mean", setting="main", **where)
        deltas = {
            key.replace("-", "_"): _ablation_value(frame, rate, "window_macro_f1_mean", setting=key, **where) - main
            for key, _ in ABLATION_SETTINGS
        }
        return main, deltas

    rows: list[dict[str, Any]] = []
    for label, frame, where in (
        ("7-day", seven, {"bin_minutes": 10}),
        ("long +0", long_frame, {"device_set": "per_horizon", "horizon": "plus0"}),
        ("long latest", long_frame, {"device_set": "per_horizon", "horizon": "test_latest"}),
    ):
        for rate in (10, 100):
            main, deltas = values(frame, rate, **where)
            rows.append({"setting": label, "rate": f"1:{rate}", "f1": main, **deltas})
    comment = (
        "RF, T = 10 min, rates 1:10 / 1:100; F1 is the main window macro-F1, each delta "
        "is the variant minus main (3 decimals).  The long-horizon rows are the "
        "per_horizon device set at +0 and latest.",
    )
    return _write_table("table_ablation", columns, rows, out_dir, sources, comment)


# --------------------------------------------------------------------------- #
# Bernoulli sensitivity headlines (F3; skipped until the file exists)
# --------------------------------------------------------------------------- #
def table_bernoulli(ctx: Context, out_dir: Path) -> list[str]:
    """Systematic vs Bernoulli headline rows; skipped while the F3 file is missing."""
    path = Path(ctx.results_root) / "bernoulli_summary.csv"
    if not path.is_file():
        print(f"skip table_bernoulli: {path} is missing (written later)")
        return []
    frame = pd.read_csv(path)
    sources = [str(path)]
    rows: list[dict[str, Any]] = []
    for _, key in bernoulli.HEADLINES:
        match = frame[frame["key"] == key]
        if match.empty:
            continue
        cell = match.iloc[0]
        description = str(cell["description"])
        delta = str(cell["delta"])
        if description.startswith("T_0.9"):
            description = description.replace(", sprt", ", SPRT").replace(", fixed", ", fixed window")
        elif not description.startswith("T*") and delta == "0.0":
            delta = "0.000"  # F1-scale rows carry three decimals (minute rows keep one)
        rows.append(
            {
                "description": description,
                "systematic": str(cell["systematic"]),
                "bernoulli": str(cell["bernoulli"]),
                "delta": delta,
            }
        )
    columns = (
        Column("description", "quantity", align="l"),
        Column("systematic", "systematic"),
        Column("bernoulli", "Bernoulli"),
        Column("delta", "delta"),
    )
    comment = (
        "Cells are the formatted systematic / Bernoulli / delta columns of "
        "bernoulli_summary.csv (already rounded; the full-precision values are in the F3 report).",
    )
    return _write_table("table_bernoulli", columns, rows, out_dir, sources, comment)


# --------------------------------------------------------------------------- #
# Positioning matrix (no results; unknown cells are "?")
# --------------------------------------------------------------------------- #
POSITIONING_COLUMNS = (
    "input",
    "sampled_telemetry_studied",
    "train_vs_test_rate",
    "window_eval_missed_wrong",
    "adaptive_stopping",
    "drift_over_months",
    "datasets",
    "open_code",
)

POSITIONING_HEADERS = {
    "input": "input",
    "sampled_telemetry_studied": "sampled?",
    "train_vs_test_rate": "train/test rate",
    "window_eval_missed_wrong": "window eval",
    "adaptive_stopping": "adaptive",
    "drift_over_months": "drift",
    "datasets": "dataset(s)",
    "open_code": "code",
}

POSITIONING_DEFINITIONS = {
    "input": "the telemetry the method consumes (packets, flows, sampled flows, DNS, ...)",
    "sampled_telemetry_studied": "whether the work studies sampled telemetry (yes/no)",
    "train_vs_test_rate": "the training vs test sampling rate (same rate, or 1:1 train / sampled)",
    "window_eval_missed_wrong": "window-level evaluation, a window with no sampled flow is wrong",
    "adaptive_stopping": "adaptive / sequential stopping (yes/no)",
    "drift_over_months": "evaluation repeated over months of drift",
    "datasets": "the dataset(s) it is evaluated on",
    "open_code": "open code (yes/no, and where)",
}

POSITIONING_QUESTIONS = {
    "input": "what is the model input (packets, flows, sampled flows, DNS, ...)?",
    "sampled_telemetry_studied": "is sampled telemetry studied (yes/no)?",
    "train_vs_test_rate": (
        "are training and test at the same sampling rate, or is train/test rate mismatch studied?"
    ),
    "window_eval_missed_wrong": (
        "is the evaluation window-level with a window that has no sampled flow counted as wrong?"
    ),
    "adaptive_stopping": "does the method stop adaptively / sequentially (yes/no)?",
    "drift_over_months": "is drift over several months evaluated (how many)?",
    "datasets": "which dataset(s) is it evaluated on?",
    "open_code": "is the code open (yes/no, and where)?",
}

# One row per related work in PAPER1_PLAN.md section 3 (plus this paper); only the
# cells the repository states are filled, everything else stays "?".
PAPERS: tuple[dict[str, Any], ...] = (
    {
        "label": "This paper",
        "cells": {
            "input": "packets; flows (NFStream); 1-in-N sampled flows",
            "sampled_telemetry_studied": "yes",
            "train_vs_test_rate": "same rate; 1:1-train / sampled-test mismatch studied",
            "window_eval_missed_wrong": "yes",
            "adaptive_stopping": "yes (capped SPRT)",
            "drift_over_months": "yes (+0..+4 months and latest)",
            "datasets": "UNSW-IoTraffic",
            "open_code": "yes (this repository)",
        },
    },
    {
        "label": "Sivanathan et al. (?, ?)",
        "cells": {"datasets": "UNSW-IoTraffic (dataset descriptor co-author, configs/data.yaml)"},
    },
    {"label": "IoTDevID (?, ?)", "cells": {}},
    {"label": "GeMID (?, ?)", "cells": {}},
    # Maali input and Saidi input / adaptive were filled from OUR reimplementations
    # (dns_tfidf, the Saidi-style baseline), not from the papers; they are open
    # questions until the owner checks the papers (Round 5, owner request A).
    {"label": "Maali et al., NDSS 2025", "cells": {}},
    {"label": "DRID (?, ?)", "cells": {}},
    {"label": "Carela-Español et al. (?, ?)", "cells": {"sampled_telemetry_studied": "yes"}},
    {"label": "Saidi et al., IMC 2020", "cells": {"sampled_telemetry_studied": "yes"}},
    {"label": "Pashamokhtari et al. (?, ?)", "cells": {"sampled_telemetry_studied": "yes"}},
    {"label": "Azizi et al. (?, ?)", "cells": {"drift_over_months": "yes"}},
    {"label": "TESSERACT (?, ?)", "cells": {"drift_over_months": "yes"}},
    {
        "label": "Wald (SPRT) (?, ?)",
        "cells": {"adaptive_stopping": "yes (sequential probability ratio test)"},
    },
    {"label": "CUMAD (?, ?)", "cells": {"adaptive_stopping": "yes"}},
    {"label": "Ciechonski (?, 2026)", "cells": {}},
)


# Paper-specific questions (owner request, Round 5 A), written by hand.  A cell
# without an entry here falls back to the generic POSITIONING_QUESTIONS text.
# References in the questions are what we believe the paper is; each first
# question asks the owner to confirm it.
PAPER_QUESTIONS: dict[str, dict[str, str]] = {
    "Maali et al., NDSS 2025": {
        "input": (
            "full reference (title, authors) as cited?  What is the model input: packets, "
            "flows, sampled flow records, or DNS names?  (Our DNS TF-IDF baseline uses "
            "requested server names; is that what they use?)"
        ),
        "sampled_telemetry_studied": (
            "do they evaluate on packet-sampled flow telemetry (sampled NetFlow/IPFIX), and "
            "at which sampling rates?"
        ),
        "train_vs_test_rate": (
            "under sampling, were the models retrained on sampled data, or trained on 1:1 "
            "and tested on sampled?  (Decides whether our C2 explains their reported drop.)"
        ),
        "window_eval_missed_wrong": (
            "is accuracy reported per flow, per device-time window, or per device; are "
            "devices or windows with no sampled traffic counted as errors or left out?"
        ),
        "adaptive_stopping": (
            "does the method decide after a fixed observation time / number of flows, or "
            "does it keep accumulating evidence until confident?"
        ),
        "drift_over_months": (
            "is the model tested weeks or months after training (what horizon), or only on "
            "a split of the same capture?"
        ),
        "datasets": "which dataset(s) and how many devices (UNSW, own testbed, other)?",
        "open_code": "are code and/or features released (link)?",
    },
    "Carela-Español et al. (?, ?)": {
        "input": (
            "confirm the reference: Carela-Español, Barlet-Ros, Cabellos-Aparicio, "
            "Solé-Pareta, 'Analysis of the impact of sampling on NetFlow traffic "
            "classification', Computer Networks 2011?  Input = NetFlow features of "
            "(sampled) flows, task = application classification (not device ID)?"
        ),
        "train_vs_test_rate": (
            "they propose training on sampled data: is the training rate the SAME as the "
            "test rate, and how much accuracy does that recover at their heaviest rate?"
        ),
        "window_eval_missed_wrong": (
            "is accuracy per flow (and/or per byte) only, or is any time-window / per-host "
            "evaluation reported?"
        ),
        "adaptive_stopping": (
            "is there any early or sequential classification, or is each flow classified "
            "once from its final record?"
        ),
        "drift_over_months": (
            "do they test on traces from other dates or sites (temporal / spatial "
            "portability), and how far apart?"
        ),
        "datasets": "which traces (network, year, duration)?",
        "open_code": "is code or a labelled trace released?",
    },
    "Saidi et al., IMC 2020": {
        "input": (
            "confirm the reference: 'A Haystack Full of Needles: Scalable Detection of IoT "
            "Devices in the Wild' (IMC 2020)?  Our Saidi-style baseline uses training-period "
            "DNS names + destination IP:port: does the paper match on DNS names at all, or "
            "only on flow destination IP/port mapped to backend infrastructure offline?"
        ),
        "train_vs_test_rate": (
            "are signatures built from unsampled testbed traffic and then applied to "
            "sampled ISP/IXP flows?  Which sampling rate(s) do the ISP and IXP data have?"
        ),
        "window_eval_missed_wrong": (
            "is detection reported per subscriber line per time window (hour / day)?  How "
            "are lines whose device sent no sampled traffic in a window counted?"
        ),
        "adaptive_stopping": (
            "is a device declared once a threshold fraction of its signature is observed "
            "within a time window?  What threshold and window do they use (our baseline "
            "sweeps f = 1-100 %)?"
        ),
        "drift_over_months": (
            "how long after building the signatures is detection evaluated, and do they "
            "report signature decay as backend endpoints change?"
        ),
        "datasets": "which ISP / IXP data (country, duration) and how many testbed devices?",
        "open_code": "are the signatures or the code released?",
    },
    "Pashamokhtari et al. (?, ?)": {
        "input": (
            "which paper do we cite (e.g. 'Inferring Connected IoT Devices from IPFIX "
            "Records in Residential ISP Networks', LCN 2021, or another)?  Is the input IPFIX "
            "records exported at the ISP?"
        ),
        "train_vs_test_rate": (
            "are the IPFIX records packet-sampled, and are the models trained on the same "
            "kind of (sampled) records they are tested on?"
        ),
        "window_eval_missed_wrong": (
            "is inference per household per time window (hour / day)?  Are windows without "
            "any record of a device counted as misses?"
        ),
        "adaptive_stopping": (
            "is the decision made after a fixed observation period, or progressively as "
            "records arrive (with a stopping rule)?"
        ),
        "drift_over_months": "is the model tested months after training (what horizon)?",
        "datasets": (
            "which data: the UNSW IoT IPFIX records (the 2020 set in our MANIFEST) or another?"
        ),
        "open_code": "is code released?",
    },
    "Ciechonski (?, 2026)": {
        "input": (
            "full reference (title, venue)?  What is the input: packets, flows, or sampled "
            "flow records?"
        ),
        "sampled_telemetry_studied": "is packet-sampled telemetry studied at all (rates)?",
        "train_vs_test_rate": (
            "if sampling is studied: trained at the test sampling rate, or on full traffic?"
        ),
        "window_eval_missed_wrong": (
            "how is accuracy scored over time: per flow, per first-N packets/flows, or per "
            "device-time window with missed = wrong?"
        ),
        "adaptive_stopping": (
            "what does 'early identification' mean there: a fixed first-N packets/flows "
            "budget, or a sequential test with a stopping rule?  Do they report the time "
            "(minutes) to a decision?  (Our Round 5 first-k-flows baseline is close to the "
            "first case.)"
        ),
        "drift_over_months": "is drift over months evaluated?",
        "datasets": "which dataset(s) and how many devices?",
        "open_code": "is code released?",
    },
}


def _write_open_questions(out_dir: Path) -> None:
    """One question per "?" cell, grouped by paper, with the column definitions."""
    lines = [
        "# Positioning table -- open questions",
        "",
        'Every "?" in `positioning.csv` is a cell the repository does not state.  The',
        'bullets below (grouped by paper, one per "?" cell) phrase each as a question a',
        "yes/no or one-line answer can resolve.  Column definitions:",
        "",
    ]
    for key in POSITIONING_COLUMNS:
        lines.append(f"- `{key}`: {POSITIONING_DEFINITIONS[key]}")
    lines.append("")
    # Papers with hand-written questions first (the owner resolves those first).
    ordered = sorted(PAPERS, key=lambda paper: paper["label"] not in PAPER_QUESTIONS)
    for paper in ordered:
        cells = [key for key in POSITIONING_COLUMNS if paper["cells"].get(key, "?") == "?"]
        if not cells:
            continue
        lines += [f"## {paper['label']}", ""]
        specific = PAPER_QUESTIONS.get(paper["label"], {})
        for key in cells:
            question = specific.get(key, POSITIONING_QUESTIONS[key])
            lines.append(f"- **{paper['label']}** — `{key}`: {question}")
        lines.append("")
    path = Path(out_dir) / "positioning_open_questions.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip("\n") + "\n", encoding="utf-8")
    print(f"Wrote {path}")


def positioning(ctx: Context, out_dir: Path) -> list[str]:
    """The related-work positioning matrix (no results; unknown cells are "?")."""
    columns = tuple(
        [Column("paper", "paper", align="l")]
        + [Column(key, POSITIONING_HEADERS[key], align="l") for key in POSITIONING_COLUMNS]
    )
    rows = [
        {
            "paper": paper["label"],
            **{key: paper["cells"].get(key, "?") for key in POSITIONING_COLUMNS},
        }
        for paper in PAPERS
    ]
    sources = [
        "PAPER1_PLAN.md",
        "results/README.md",
        "scripts/run_saidi.py",
        "src/iotdrift/eval/saidi.py",
        "src/iotdrift/models/dns_tfidf.py",
        "src/iotdrift/eval/aut.py",
        "configs/data.yaml",
    ]
    comment = (
        "Rows: this paper and every related work named in PAPER1_PLAN.md section 3.  Only "
        'cells the repository states are filled; every other cell is "?" -- see',
        'positioning_open_questions.md for exactly one question per "?" cell.',
    )
    _write_table("positioning", columns, rows, out_dir, sources, comment)
    _write_open_questions(out_dir)
    return sources


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
TABLES: dict[str, Callable[[Context, Path], list[str]]] = {
    "table1_datasets": table1_datasets,
    "table_rules": table_rules,
    "table_t09": table_t09,
    "table_long_horizon": table_long_horizon,
    "table_ablation": table_ablation,
    "table_bernoulli": table_bernoulli,
    "positioning": positioning,
}


def load_context(
    config_path: str | Path, results_root: str | None, out_dir: str | None
) -> tuple[Context, Path]:
    """Build the Context (roots + 7-day split) and the output directory from a config."""
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    split = yaml.safe_load(Path(cfg["split_config"]).read_text(encoding="utf-8")) or {}
    context = Context(
        results_root=Path(results_root or cfg["results_root"]),
        flows_root=Path(cfg["flows_root"]),
        train_days=[str(day) for day in split["train_days"]],
        val_days=[str(day) for day in split["val_days"]],
        test_days=[str(day) for day in split["test_days"]],
    )
    return context, Path(out_dir or cfg["out_dir"])


def main() -> int:
    """CLI entry point: build every selected table and write sources.json."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/paper_tables.yaml", help="Table config")
    parser.add_argument("--results-root", default=None, help="Results root (default: config)")
    parser.add_argument("--out-dir", default=None, help="Output directory (default: config)")
    parser.add_argument(
        "--only", default=None, help="Build only tables whose name starts with this"
    )
    args = parser.parse_args()

    if args.only and not any(name.startswith(args.only) for name in TABLES):
        parser.error(f"--only {args.only!r} matches no table ({', '.join(TABLES)})")

    context, out_dir = load_context(args.config, args.results_root, args.out_dir)
    sources: dict[str, list[str]] = {}
    for name, function in TABLES.items():
        if args.only and not name.startswith(args.only):
            continue
        sources[name] = function(context, out_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    sources_path = out_dir / "sources.json"
    sources_path.write_text(json.dumps(sources, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {sources_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
