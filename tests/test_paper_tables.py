"""Tests for the F2c paper tables: synthetic tables, LaTeX checks, positioning.

The synthetic tests build a small results root and flows root and call every table
function; each must write ``<name>.csv`` and ``<name>.tex`` with booktabs rules, a
``% source:`` comment and no ``|`` column separators.  The positioning table is
checked cell by cell against the open-questions markdown (exactly one question per
``?``).  The last test smoke-builds every table from the DEV results root into
``tmp_path``, skipping the tables whose inputs are missing.
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from types import ModuleType
from typing import Any

import pandas as pd
import pytest
import yaml

_PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Horizons used by the long-horizon accumulators fixtures.
_HORIZONS = ("plus0", "test_p1", "test_p2", "test_p4", "test_latest")


def _load_script(name: str) -> ModuleType:
    """Import a scripts/*.py module without turning scripts/ into a package."""
    spec = importlib.util.spec_from_file_location(
        f"{name}_under_test", _PROJECT_ROOT / "scripts" / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


paper = _load_script("paper_tables")


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write a list of dicts to a CSV, creating the parent directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def _synthetic_tree(root: Path) -> None:
    """Write every synthetic input the tables read under ``root``."""
    results = root / "results"
    interim = root / "interim"

    # Window rules: two modes x three rules x four rates.
    rows = []
    for mode, base in (("fixed", 0.7), ("scaled", 0.5)):
        for rule in ("start", "export", "span"):
            for rate in (1, 10, 100, 1000):
                rows.append(
                    {
                        "mode": mode,
                        "rule": rule,
                        "model": "random_forest",
                        "rate": rate,
                        "bin_minutes": 10,
                        "window_macro_f1_mean": base,
                        "covered_macro_f1_mean": base + 0.1,
                        "coverage": base - 0.2,
                    }
                )
    _write(results / "rules_summary.csv", rows)

    # T_0.9: one not-reached cell (1:1000 first flow) exercises the em dash.
    rows = []
    for rate in (1, 10, 100, 1000):
        for method in ("fixed", "bayes", "ewma", "hmm", "first_flow", "sprt"):
            reached = not (rate == 1000 and method == "first_flow")
            rows.append(
                {
                    "rate": rate,
                    "method": method,
                    "t09_minutes": 10.0 + rate / 100 if reached else float("nan"),
                    "reached": reached,
                }
            )
    _write(results / "accumulators" / "t09.csv", rows)

    # Saidi-style adaptive curve (arm main is the one the table reads).
    rows = []
    for rate in (1, 10, 100, 1000):
        rows.append({"arm": "main", "rate": rate, "f": 0.01, "macro_f1": 0.8, "mean_time_min": 5.0})
        rows.append(
            {"arm": "main", "rate": rate, "f": 0.5, "macro_f1": 0.95, "mean_time_min": 20.0}
        )
        rows.append(
            {"arm": "domain", "rate": rate, "f": 0.5, "macro_f1": 0.99, "mean_time_min": 1.0}
        )
    _write(results / "saidi" / "adaptive.csv", rows)

    # GRU adaptive curve, per seed; the table uses the seed mean per p.
    rows = []
    for rate in (1, 10, 100, 1000):
        for seed in (0, 1):
            rows.append(
                {"rate": rate, "seed": seed, "p": 0.5, "macro_f1": 0.85, "mean_time_minutes": 3.0}
            )
            rows.append(
                {"rate": rate, "seed": seed, "p": 0.9, "macro_f1": 0.95, "mean_time_minutes": 12.0}
            )
    _write(results / "gru_accumulator" / "adaptive.csv", rows)

    # Long-horizon accumulators.
    summary, sprt, first_flow, wilcoxon = [], [], [], []
    for rate in (10, 100):
        for horizon in _HORIZONS:
            for budget in (5, 10, 30):
                summary.append(
                    {
                        "rate": rate,
                        "horizon": horizon,
                        "device_set": "per_horizon",
                        "method": "fixed",
                        "t": budget,
                        "macro_f1": 0.5 + budget / 100,
                        "n_devices": 4,
                    }
                )
            sprt.append(
                {
                    "rate": rate,
                    "horizon": horizon,
                    "device_set": "per_horizon",
                    "threshold": 5.0,
                    "macro_f1": 0.8,
                    "mean_time_minutes": 12.0,
                    "n_devices": 4,
                }
            )
            first_flow.append(
                {
                    "rate": rate,
                    "horizon": horizon,
                    "device_set": "per_horizon",
                    "scope": "point",
                    "t": float("nan"),
                    "macro_f1": 0.6,
                }
            )
            wilcoxon.append(
                {
                    "rate": rate,
                    "horizon": horizon,
                    "device_set": "per_horizon",
                    "method_a": "sprt@5",
                    "method_b": "fixed@SPRT5t",
                    "t": 12.0,
                    "n_devices": 4,
                    "k_improved": 3,
                    "n_tied": 0,
                    "statistic": 1.0,
                    "p_value": 0.05,
                }
            )
    _write(results / "accumulators_long" / "summary.csv", summary)
    _write(results / "accumulators_long" / "sprt.csv", sprt)
    _write(results / "accumulators_long" / "first_flow.csv", first_flow)
    _write(results / "accumulators_long" / "wilcoxon.csv", wilcoxon)

    # Ablations (7-day and long horizon).
    rows = []
    for setting in ("main", "no-src-port", "scaled-timeouts", "d2d-dropped"):
        for rate in (10, 100):
            rows.append(
                {
                    "setting": setting,
                    "model": "random_forest",
                    "rate": rate,
                    "bin_minutes": 10,
                    "window_macro_f1_mean": 0.7,
                }
            )
    _write(results / "ablation_summary.csv", rows)
    rows = []
    for setting in ("main", "no-src-port", "scaled-timeouts", "d2d-dropped"):
        for rate in (10, 100):
            for horizon in ("plus0", "test_latest"):
                rows.append(
                    {
                        "setting": setting,
                        "model": "random_forest",
                        "rate": rate,
                        "horizon": horizon,
                        "device_set": "per_horizon",
                        "window_macro_f1_mean": 0.8,
                    }
                )
    _write(results / "ablation_summary_long.csv", rows)

    # Bernoulli headlines: one formatted row per F3 headline key.
    rows = [
        {
            "key": key,
            "description": description,
            "unit": "f1",
            "systematic": "0.700",
            "bernoulli": "0.710",
            "delta": "+0.010",
        }
        for description, key in paper.bernoulli.HEADLINES
    ]
    _write(results / "bernoulli_summary.csv", rows)

    # Table 1 inputs.
    _write(
        results / "sampling_sanity_flows.csv",
        [
            {"device": "A", "day": "2016-11-18", "rate": 1, "flows": 5},
            {"device": "B", "day": "2016-11-18", "rate": 1, "flows": 0},
        ],
    )
    _write(
        results / "availability.csv",
        [
            {"device": "A", "day": "2016-11-01", "packets": 500, "present": 1},
            {"device": "A", "day": "2016-11-02", "packets": 500, "present": 1},
            {"device": "A", "day": "2016-11-03", "packets": 500, "present": 1},
            {"device": "B", "day": "2016-11-01", "packets": 10, "present": 0},
            {"device": "B", "day": "2016-11-02", "packets": 0, "present": 0},
            {"device": "B", "day": "2016-11-03", "packets": 0, "present": 0},
        ],
    )
    design = {
        "design": {"min_train_days": 2},
        "chosen": {
            "train_month": "2016-11",
            "periods": {
                "test_p1": {"start": "2016-12-24", "end": "2016-12-30", "n_devices": 2},
                "test_p2": {"start": "2017-01-22", "end": "2017-01-28", "n_devices": 2},
                "test_p4": {"start": "2017-03-22", "end": "2017-03-28", "n_devices": 2},
                "test_latest": {"start": "2017-04-07", "end": "2017-04-13", "n_devices": 1},
            },
        },
    }
    (results / "long_horizon_design.json").write_text(json.dumps(design), encoding="utf-8")

    rows = []
    for day in ("2016-11-18", "2016-11-22", "2016-11-23"):
        for rate in (1, 10, 100, 1000):
            rows.append(
                {
                    "day": day,
                    "rate": rate,
                    "packets_in": 1000,
                    "packets_labelled": 1000,
                    "flows_labelled": 100 if rate == 1 else 100 // rate,
                }
            )
    _write(interim / "flows" / "export_log.csv", rows)
    rows = []
    for day in ("2016-11-01", "2016-11-02", "2016-12-24", "2017-01-22", "2017-03-22", "2017-04-07"):
        for rate in (1, 100):
            rows.append(
                {
                    "day": day,
                    "rate": rate,
                    "packets_in": 1000,
                    "packets_labelled": 1000,
                    "flows_labelled": 50,
                }
            )
    _write(interim / "flows_long" / "export_log.csv", rows)


def _context(root: Path) -> paper.Context:
    """A Context pointing at the synthetic results and flows roots."""
    return paper.Context(
        results_root=root / "results",
        flows_root=root / "interim",
        train_days=["2016-11-18"],
        val_days=["2016-11-22"],
        test_days=["2016-11-23"],
    )


def test_every_table_writes_booktabs_csv_and_tex(tmp_path: Path) -> None:
    """Each table writes <name>.csv and a booktabs <name>.tex with a source line."""
    _synthetic_tree(tmp_path)
    out = tmp_path / "out"
    for name, function in paper.TABLES.items():
        sources = function(_context(tmp_path), out)
        assert sources, name
        assert (out / f"{name}.csv").is_file(), name
        tex = (out / f"{name}.tex").read_text(encoding="utf-8")
        assert tex.startswith("% source:"), name
        for rule in ("\\toprule", "\\midrule", "\\bottomrule"):
            assert rule in tex, name
        assert "|" not in tex, name
        assert "\\begin{table}" not in tex, name


def test_t09_not_reached_cell_is_em_dash(tmp_path: Path) -> None:
    """A not-reached T_0.9 is written as an em dash in the LaTeX."""
    _synthetic_tree(tmp_path)
    out = tmp_path / "out"
    paper.table_t09(_context(tmp_path), out)
    tex = (out / "table_t09.tex").read_text(encoding="utf-8")
    assert paper.MISSING in tex


def test_rules_table_is_grouped_and_right_aligned(tmp_path: Path) -> None:
    """The rules table has a grouped header, cmidrules and 3-decimal numbers."""
    _synthetic_tree(tmp_path)
    out = tmp_path / "out"
    paper.table_rules(_context(tmp_path), out)
    tex = (out / "table_rules.tex").read_text(encoding="utf-8")
    assert "\\cmidrule" in tex
    assert "\\begin{tabular}{l" in tex
    assert "0.700" in tex  # rounded to 3 decimals


def test_table1_reads_the_expected_numbers(tmp_path: Path) -> None:
    """Table 1 has one row per data part with the synthetic sums."""
    _synthetic_tree(tmp_path)
    out = tmp_path / "out"
    paper.table1_datasets(_context(tmp_path), out)
    frame = pd.read_csv(out / "table1_datasets.csv")
    assert list(frame["part"]) == [
        "7-day window",
        "long train (2016-11)",
        "long +1 month",
        "long +2 months",
        "long +4 months",
        "long latest",
    ]
    assert int(frame.loc[0, "devices"]) == 1  # only device A is active in training
    assert int(frame.loc[0, "pkts 1:1"]) == 3000  # three 1:1 days x 1000
    assert int(frame.loc[1, "devices"]) == 1  # only device A present >= 2 days


def test_positioning_every_unknown_cell_has_one_question(tmp_path: Path) -> None:
    """Every "?" cell of positioning.csv has exactly one question in the md."""
    _synthetic_tree(tmp_path)
    out = tmp_path / "out"
    paper.positioning(_context(tmp_path), out)
    frame = pd.read_csv(out / "positioning.csv")
    markdown = (out / "positioning_open_questions.md").read_text(encoding="utf-8")

    pattern = re.compile(
        r"^- \*\*(?P<label>.+?)\*\* — `(?P<column>[a-z_]+)`: (?P<question>.+)$", re.MULTILINE
    )
    bullets = [(match["label"], match["column"]) for match in pattern.finditer(markdown)]
    assert len(bullets) == len(set(bullets))  # exactly one question per cell

    key_by_header = {paper.POSITIONING_HEADERS[key]: key for key in paper.POSITIONING_COLUMNS}
    unknowns: set[tuple[str, str]] = set()
    for _, row in frame.iterrows():
        for header, key in key_by_header.items():
            if str(row[header]) == "?":
                unknowns.add((str(row["paper"]), key))
    assert set(bullets) == unknowns


def test_smoke_dev_results(tmp_path: Path) -> None:
    """Build every table from the DEV results root, skipping missing inputs."""
    results = _PROJECT_ROOT / "results"
    flows = _PROJECT_ROOT / "data" / "interim"
    if not results.is_dir():
        pytest.skip("dev results root is missing")
    split = yaml.safe_load((_PROJECT_ROOT / "configs" / "split.yaml").read_text(encoding="utf-8"))
    context = paper.Context(
        results_root=results,
        flows_root=flows,
        train_days=[str(day) for day in split["train_days"]],
        val_days=[str(day) for day in split["val_days"]],
        test_days=[str(day) for day in split["test_days"]],
    )
    out = tmp_path / "out"
    built = []
    for name, function in paper.TABLES.items():
        try:
            function(context, out)
        except FileNotFoundError:
            continue  # a table whose inputs are missing is skipped
        built.append(name)
    if not built:
        pytest.skip("no table could be built from the dev results")
    assert "positioning" in built
