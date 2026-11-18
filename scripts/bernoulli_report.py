#!/usr/bin/env python3
"""F3 -- systematic vs Bernoulli (random) 1-in-N sampling sensitivity (7-day).

The final deterministic run writes ``results/final/`` and a Bernoulli twin writes
``results/final/bernoulli/`` with the *same* file names (both produced by
``export_flows``, ``run_windows`` (export rule), ``coverage_fit`` and
``run_accumulators``).  This script compares the two roots side by side for

1. the 7-day window evaluation (``window_summary_export.csv``),
2. the coverage theory (``theory/``): MAE of predictor A at the packet and flow
   level, and T* (90 % coverage) at 1:10 / 1:100 / 1:1000,
3. adaptive stopping (``accumulators/t09.csv`` and ``sprt.csv``).

Systematic 1-in-N keeps packet ``i`` iff ``i % N == 0``; Bernoulli 1-in-N draws
one uniform ``u`` per packet from ``default_rng([0, YYYYMMDD])`` (seed 0) and
keeps it iff ``u < 1/N``.  Everything else is shared: the same flow timeouts, the
same export window rule and the same model seeds.

The packet-level coverage numbers do not depend on the flow files: a single
``coverage_fit`` run already measures both masks, so there ``systematic`` and
``bernoulli`` compare the two *masks* of the systematic run, not the two roots.
Missing files become ``pending`` rows; the script never raises while the runs are
still in progress.  The flag rule reuses ``scripts/diff_vs_dev.py``:
``|delta| > 0.01`` for F1 / coverage / MAE and ``> 1.0 min`` for times.
"""

from __future__ import annotations

import argparse
import importlib
import math
import sys
from pathlib import Path
from typing import NamedTuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from iotdrift.theory.coverage import tstar_from_grid  # noqa: E402


def _load_diff_vs_dev():
    """Import the sibling diff_vs_dev script (``scripts`` is not a package)."""
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    return importlib.import_module("diff_vs_dev")


# Reuse the diff_vs_dev extractor and flag helpers instead of copying them.
diff = _load_diff_vs_dev()

TSTAR_TARGET = 0.9  # configs/theory.yaml: tstar_target

WINDOW_FILE = "window_summary_export.csv"
WINDOW_MODELS = ("random_forest", "lightgbm")
WINDOW_RATES = (1, 10, 100, 1000)
WINDOW_BINS = (1, 10, 60)
WINDOW_METRICS = (
    ("window_macro_f1_mean", "window macro-F1", "f1"),
    ("coverage", "coverage", "share"),
    ("covered_macro_f1_mean", "covered-window macro-F1", "f1"),
)
MODEL_LABELS = {"random_forest": "RF", "lightgbm": "LightGBM"}

THEORY_RATES = (10, 100, 1000)

ACC_FILE = "accumulators/t09.csv"
# The SPRT T_0.9 rows use the extended threshold grid (0.02-0.3 added), as Table 5 does.
SPRT_LOW_FILE = {"systematic": "round5/sprt_low/t09.csv", "bernoulli": "sprt_low/t09.csv"}
SPRT_FILE = "accumulators/sprt.csv"
ACC_METHODS = ("sprt", "fixed", "bayes", "hmm")
ACC_RATES = (1, 10, 100, 1000)
SPRT_RATE = 100

SUMMARY_COLUMNS = [
    "section",
    "key",
    "description",
    "unit",
    "systematic",
    "bernoulli",
    "delta",
    "flag",
]

# The paper headlines this sensitivity check must not move (PAPER1_PLAN section 2).
HEADLINES = (
    ("C1 window F1, RF 1:100 T=10", "window/random_forest/100/10/window_macro_f1_mean"),
    ("C1 covered-window F1, RF 1:100 T=10", "window/random_forest/100/10/covered_macro_f1_mean"),
    ("C1 coverage, RF 1:100 T=10", "window/random_forest/100/10/coverage"),
    ("C3 packet MAE (A vs measured)", "theory/mae_A_packet"),
    ("C3 T* 1:100 (predicted)", "theory/tstar/pred_A/100"),
    ("C3 T* 1:100 (measured packet)", "theory/tstar/measured_packet/100"),
    ("C4 T_0.9 SPRT 1:100", "acc/t09/sprt/100"),
    ("C4 T_0.9 fixed 1:100", "acc/t09/fixed/100"),
)


class Row(NamedTuple):
    """One summary line: systematic vs Bernoulli value, delta and flag."""

    section: str
    key: str
    description: str
    unit: str
    systematic: float | None
    bernoulli: float | None
    delta: float | None
    flag: bool


def _clean(value: float | None) -> float | None:
    """Return a float value, or None for a missing / NaN cell."""
    if value is None:
        return None
    value = float(value)
    return None if math.isnan(value) else value


def _row(
    section: str,
    key: str,
    description: str,
    unit: str,
    systematic: float | None,
    bernoulli: float | None,
) -> Row:
    """Build one summary row; delta = Bernoulli - systematic, flag like diff_vs_dev."""
    sys_value = _clean(systematic)
    ber_value = _clean(bernoulli)
    delta = None if (sys_value is None or ber_value is None) else ber_value - sys_value
    return Row(
        section,
        key,
        description,
        unit,
        sys_value,
        ber_value,
        delta,
        diff.flag_value(unit, sys_value, ber_value),
    )


def _csv(root: Path, relpath: str) -> pd.DataFrame | None:
    """Read a CSV under ``root`` or return None when the file is missing."""
    path = root / relpath
    return pd.read_csv(path) if path.is_file() else None


def _cell(frame: pd.DataFrame | None, filters: dict[str, object], column: str) -> float | None:
    """One single-row cell, or None when the frame or the row is absent."""
    if frame is None:
        return None
    entry = {"key": "bernoulli_report", "filter": filters, "column": column, "agg": "single"}
    try:
        return diff.scalar_from_frame(frame, entry)
    except diff.DiffError:
        return None


def _mae(frame: pd.DataFrame | None, a: str, b: str) -> float | None:
    """Unweighted MAE between two coverage columns over device != ALL rows."""
    if frame is None:
        return None
    selected = frame[frame["device"] != "ALL"]
    if selected.empty:
        return None
    return float(np.mean(np.abs(selected[a].to_numpy() - selected[b].to_numpy())))


def window_rows(systematic_root: Path, bernoulli_root: Path) -> list[Row]:
    """7-day window evaluation: F1 / coverage / covered F1 per model, rate, T."""
    sys_frame = _csv(systematic_root, WINDOW_FILE)
    ber_frame = _csv(bernoulli_root, WINDOW_FILE)
    rows: list[Row] = []
    for model in WINDOW_MODELS:
        for rate in WINDOW_RATES:
            for t_minutes in WINDOW_BINS:
                filters = {"model": model, "rate": rate, "bin_minutes": t_minutes}
                for column, label, unit in WINDOW_METRICS:
                    rows.append(
                        _row(
                            "window",
                            f"window/{model}/{rate}/{t_minutes}/{column}",
                            f"{MODEL_LABELS[model]} 1:{rate}, T = {t_minutes} min, {label}",
                            unit,
                            _cell(sys_frame, filters, column),
                            _cell(ber_frame, filters, column),
                        )
                    )
    return rows


def _tstar_cell(frame: pd.DataFrame | None, n: int, method: str) -> float | None:
    """T* cell of tstar.csv for device ALL / rate N / method, or None."""
    return _cell(frame, {"device": "ALL", "N": n, "method": method}, "tstar_minutes")


def _bernoulli_mask_tstar(coverage: pd.DataFrame | None, n: int) -> float | None:
    """T* of the Bernoulli-mask packet coverage on the coverage_fit window grid.

    ``tstar.csv`` only holds the systematic-mask curve, so the Bernoulli-mask T*
    is recomputed here with the same :func:`tstar_from_grid` helper that
    ``coverage_fit.py`` uses.  Both masks come from the systematic run.
    """
    if coverage is None:
        return None
    sub = coverage[(coverage["device"] == "ALL") & (coverage["N"] == n)].sort_values("T")
    if sub.empty:
        return None
    value, _ = tstar_from_grid(
        sub["T"].to_numpy(), sub["measured_bernoulli"].to_numpy(), TSTAR_TARGET
    )
    return _clean(value)


def theory_rows(systematic_root: Path, bernoulli_root: Path) -> list[Row]:
    """Coverage theory: MAE(A, packet / flow) and T* at 1:10 / 1:100 / 1:1000."""
    rows: list[Row] = []
    # Packet level: one run holds BOTH masks, so compare the masks (not the roots).
    sys_coverage = _csv(systematic_root, "theory/coverage_fit.csv")
    rows.append(
        _row(
            "theory",
            "theory/mae_A_packet",
            "MAE(A, packet coverage): systematic mask vs Bernoulli mask (same run)",
            "f1",
            _mae(sys_coverage, "pred_A", "measured_packet"),
            _mae(sys_coverage, "pred_A", "measured_bernoulli"),
        )
    )
    # Flow level under the export rule: the number that depends on the flow files.
    sys_flow = _csv(systematic_root, "theory/coverage_fit_export.csv")
    ber_flow = _csv(bernoulli_root, "theory/coverage_fit_export.csv")
    rows.append(
        _row(
            "theory",
            "theory/mae_A_flow_export",
            "MAE(A, flow coverage), export rule (each root)",
            "f1",
            _mae(sys_flow, "pred_A", "measured_flow"),
            _mae(ber_flow, "pred_A", "measured_flow"),
        )
    )
    sys_tstar = _csv(systematic_root, "theory/tstar.csv")
    ber_tstar = _csv(bernoulli_root, "theory/tstar.csv")
    for n in THEORY_RATES:
        rows.append(
            _row(
                "theory",
                f"theory/tstar/pred_A/{n}",
                f"T* at 90 % coverage, 1:{n}, predicted (predictor A, in-sample)",
                "min",
                _tstar_cell(sys_tstar, n, "pred_A"),
                _tstar_cell(ber_tstar, n, "pred_A"),
            )
        )
        rows.append(
            _row(
                "theory",
                f"theory/tstar/measured_packet/{n}",
                f"T* at 90 % coverage, 1:{n}, measured packet (systematic vs Bernoulli mask)",
                "min",
                _tstar_cell(sys_tstar, n, "measured_packet"),
                # Same fine T grid as the systematic mask when tstar.csv has the
                # measured_bernoulli rows (coverage_fit.py, Round 4); else the coarse grid.
                _tstar_cell(sys_tstar, n, "measured_bernoulli")
                if _tstar_cell(sys_tstar, n, "measured_bernoulli") is not None
                else _bernoulli_mask_tstar(sys_coverage, n),
            )
        )
        rows.append(
            _row(
                "theory",
                f"theory/tstar/measured_flow/{n}",
                f"T* at 90 % coverage, 1:{n}, measured flow (each root)",
                "min",
                _tstar_cell(sys_tstar, n, "measured_flow"),
                _tstar_cell(ber_tstar, n, "measured_flow"),
            )
        )
    return rows


def _sprt_threshold_means(
    frame: pd.DataFrame | None, rate: int
) -> dict[float, tuple[float | None, float | None]]:
    """Seed-mean (macro_f1, mean_time_minutes) per SPRT threshold at one rate."""
    if frame is None:
        return {}
    sub = frame[frame["rate"] == rate]
    if sub.empty:
        return {}
    grouped = sub.groupby("threshold")[["macro_f1", "mean_time_minutes"]].mean()
    return {
        float(threshold): (float(row["macro_f1"]), float(row["mean_time_minutes"]))
        for threshold, row in grouped.iterrows()
    }


def accumulator_rows(systematic_root: Path, bernoulli_root: Path) -> list[Row]:
    """Adaptive stopping: T_0.9 per method/rate and SPRT F1/time per threshold."""
    rows: list[Row] = []
    sys_low = _csv(systematic_root, SPRT_LOW_FILE["systematic"])
    ber_low = _csv(bernoulli_root, SPRT_LOW_FILE["bernoulli"])
    for method in ACC_METHODS:
        for rate in ACC_RATES:
            if method == "sprt":
                sys_t09, ber_t09 = sys_low, ber_low
            else:
                sys_t09 = _csv(systematic_root, ACC_FILE)
                ber_t09 = _csv(bernoulli_root, ACC_FILE)
            rows.append(
                _row(
                    "accumulators",
                    f"acc/t09/{method}/{rate}",
                    f"T_0.9, 1:{rate}, {method}",
                    "min",
                    _cell(sys_t09, {"rate": rate, "method": method}, "t09_minutes"),
                    _cell(ber_t09, {"rate": rate, "method": method}, "t09_minutes"),
                )
            )
    sys_sprt = _sprt_threshold_means(_csv(systematic_root, SPRT_FILE), SPRT_RATE)
    ber_sprt = _sprt_threshold_means(_csv(bernoulli_root, SPRT_FILE), SPRT_RATE)
    for threshold in sorted(set(sys_sprt) | set(ber_sprt)):
        sys_f1, sys_time = sys_sprt.get(threshold, (None, None))
        ber_f1, ber_time = ber_sprt.get(threshold, (None, None))
        rows.append(
            _row(
                "accumulators",
                f"acc/sprt/macro_f1/{threshold:g}",
                f"SPRT macro-F1, threshold {threshold:g}, 1:{SPRT_RATE}",
                "f1",
                sys_f1,
                ber_f1,
            )
        )
        rows.append(
            _row(
                "accumulators",
                f"acc/sprt/time/{threshold:g}",
                f"SPRT mean time (min), threshold {threshold:g}, 1:{SPRT_RATE}",
                "min",
                sys_time,
                ber_time,
            )
        )
    return rows


def build_rows(systematic_root: Path, bernoulli_root: Path) -> list[Row]:
    """Every summary row of the report, in section order."""
    return (
        window_rows(systematic_root, bernoulli_root)
        + theory_rows(systematic_root, bernoulli_root)
        + accumulator_rows(systematic_root, bernoulli_root)
    )


def write_summary(rows: list[Row], path: Path) -> None:
    """Write the flat summary CSV (formatted like diff_vs_dev.csv)."""
    data = [
        {
            "section": row.section,
            "key": row.key,
            "description": row.description,
            "unit": row.unit,
            "systematic": diff.format_value(row.systematic, row.unit),
            "bernoulli": diff.format_value(row.bernoulli, row.unit),
            "delta": diff.format_delta(row.delta, row.unit),
            "flag": "FLAG" if row.flag else "",
        }
        for row in rows
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(data, columns=SUMMARY_COLUMNS).to_csv(path, index=False)


SECTION_TITLES = {
    "window": "1. Window evaluation (7-day, export rule)",
    "theory": "2. Coverage theory",
    "accumulators": "3. Adaptive stopping",
}

INTRO = (
    "Bernoulli (random) 1-in-N sampling keeps every packet independently: one "
    "uniform draw `u` per packet from `numpy.random.default_rng([0, YYYYMMDD])` "
    "(seed 0, one generator per day) and the packet is kept iff `u < 1/N`. The "
    "systematic sampler instead keeps packet `i` iff `i % N == 0`. Everything "
    "else is shared between the two runs: the same flow timeouts, the same export "
    "window rule and the same model seeds, so any difference below is the sampling "
    "draw alone. For the window metrics and the flow-level coverage the two sides "
    "are the two roots; the packet-level coverage numbers live in the systematic "
    "run alone (one `coverage_fit` call measures both masks), so there systematic "
    "and Bernoulli compare the two masks rather than the two roots.  "
    "`coverage_fit.py` prints `MAE(measured_packet, measured_bernoulli)` but not "
    "`MAE(A, measured_bernoulli)`, so the packet-level rows are computed from its "
    "`coverage_fit.csv`."
)


def _md_table(header: list[str], body: list[list[str]]) -> list[str]:
    """Render one markdown table."""
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines += ["| " + " | ".join(cells) + " |" for cells in body]
    return lines


def _section_table(rows: list[Row]) -> list[str]:
    """The value / delta table shared by all three sections."""
    body = [
        [
            row.key,
            row.description,
            diff.format_value(row.systematic, row.unit),
            diff.format_value(row.bernoulli, row.unit),
            diff.format_delta(row.delta, row.unit),
            "**FLAG**" if row.flag else "",
        ]
        for row in rows
    ]
    return _md_table(["key", "description", "systematic", "bernoulli", "delta", "flag"], body)


def _movement_lines(rows: list[Row]) -> list[str]:
    """The largest |delta| per section, then the paper headlines."""
    lines = ["## How much each headline number moves", ""]
    for section in ("window", "theory", "accumulators"):
        sub = [row for row in rows if row.section == section and row.delta is not None]
        if not sub:
            lines.append(f"- {SECTION_TITLES[section]}: pending (no comparable rows yet).")
            continue
        largest = max(sub, key=lambda row: abs(row.delta))
        lines.append(
            f"- {SECTION_TITLES[section]}: largest |delta| is "
            f"{diff.format_delta(largest.delta, largest.unit)} {largest.unit} at "
            f"`{largest.key}` ({largest.description})."
        )
    lines += ["", "### Paper headlines", ""]
    by_key = {row.key: row for row in rows}
    body: list[list[str]] = []
    for label, key in HEADLINES:
        row = by_key.get(key)
        if row is None:
            body.append([label, "pending", "pending", "", ""])
            continue
        body.append(
            [
                label,
                diff.format_value(row.systematic, row.unit),
                diff.format_value(row.bernoulli, row.unit),
                diff.format_delta(row.delta, row.unit),
                "**FLAG**" if row.flag else "",
            ]
        )
    lines += _md_table(["headline", "systematic", "bernoulli", "delta", "flag"], body)
    return lines


def render_markdown(rows: list[Row], cfg: dict[str, object]) -> str:
    """Render the full bernoulli_report.md."""
    lines = [
        "# Bernoulli (random) 1-in-N sampling sensitivity (F3)",
        "",
        f"Systematic root: `{cfg['systematic_root']}`; Bernoulli root: `{cfg['bernoulli_root']}`.",
        "",
        INTRO,
        "",
    ]
    for section in ("window", "theory", "accumulators"):
        lines += [f"## {SECTION_TITLES[section]}", ""]
        lines += _section_table([row for row in rows if row.section == section])
        lines.append("")
    lines += _movement_lines(rows)
    return "\n".join(lines).rstrip("\n") + "\n"


def write_figure(systematic_root: Path, bernoulli_root: Path, path: Path) -> bool:
    """Window F1 and coverage vs rate (RF, T = 10): systematic vs Bernoulli.

    Systematic is solid, Bernoulli is dashed; no title.  Returns False (and draws
    nothing) when a window summary file is missing.
    """
    sys_frame = _csv(systematic_root, WINDOW_FILE)
    ber_frame = _csv(bernoulli_root, WINDOW_FILE)
    if sys_frame is None or ber_frame is None:
        return False
    fig, (ax_f1, ax_cov) = plt.subplots(2, 1, sharex=True, figsize=(6.0, 7.0))
    for frame, linestyle, label in ((sys_frame, "-", "systematic"), (ber_frame, "--", "Bernoulli")):
        sub = frame[(frame["model"] == "random_forest") & (frame["bin_minutes"] == 10)].sort_values(
            "rate"
        )
        ax_f1.plot(sub["rate"], sub["window_macro_f1_mean"], linestyle, marker="o", label=label)
        ax_cov.plot(sub["rate"], sub["coverage"], linestyle, marker="o", label=label)
    ax_f1.set_ylabel("window macro-F1")
    ax_cov.set_ylabel("coverage")
    ax_cov.set_xlabel("sampling rate (1:N, log scale)")
    for ax in (ax_f1, ax_cov):
        ax.set_xscale("log")
        ax.set_ylim(0.0, 1.0)
    ax_f1.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return True


def main() -> int:
    """CLI entry point for the Bernoulli sensitivity report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/bernoulli_report.yaml",
        help="Path to the report config (default: configs/bernoulli_report.yaml)",
    )
    args = parser.parse_args()

    cfg_path = Path(args.config).resolve()
    root = diff.project_root(cfg_path)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    systematic_root = diff.resolve(root, cfg["systematic_root"])
    bernoulli_root = diff.resolve(root, cfg["bernoulli_root"])
    output = cfg["output"]

    rows = build_rows(systematic_root, bernoulli_root)
    summary_csv = diff.resolve(root, output["summary_csv"])
    report_md = diff.resolve(root, output["report_md"])
    figure = diff.resolve(root, output["figure"])

    write_summary(rows, summary_csv)
    report_md.parent.mkdir(parents=True, exist_ok=True)
    report_md.write_text(render_markdown(rows, cfg), encoding="utf-8")
    drew_figure = write_figure(systematic_root, bernoulli_root, figure)

    flagged = [row for row in rows if row.flag]
    print(f"Wrote {summary_csv}")
    print(f"Wrote {report_md}")
    if drew_figure:
        print(f"Wrote {figure} and {figure.with_suffix('.pdf')}")
    else:
        print("Figure skipped: window_summary_export.csv missing in one root")
    print(f"{len(rows)} rows, {len(flagged)} flagged")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
