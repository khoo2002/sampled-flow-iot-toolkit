"""Tests for the Round 5 R5-1b long-horizon helpers (synthetic data only).

``scripts/run_round5_long.py`` builds the new ``first_k`` / ``first_tau`` seed
means, tags the per-episode dump frames for the two device sets and re-uses the
R5-1a matched-time logic on a per-(rate, horizon, device_set) slice.  These tests
exercise those pure helpers on tiny synthetic inputs (no data loading).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
MINUTE_MS = 60_000


def _load_script() -> ModuleType:
    """Import scripts/run_round5_long.py without turning scripts into a package."""
    spec = importlib.util.spec_from_file_location(
        "run_round5_long_under_test",
        _PROJECT_ROOT / "scripts" / "run_round5_long.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = _load_script()


def _record(
    macro_f1: float,
    accuracy: float,
    mean_time: float,
    median_time: float,
    undecided: float = 0.0,
    n: int = 10,
) -> dict:
    return {
        "macro_f1": macro_f1,
        "accuracy": accuracy,
        "coverage": 1.0,
        "mean_time": mean_time,
        "median_time": median_time,
        "undecided_share": undecided,
        "recall": {},
        "n_episodes": n,
    }


# --------------------------------------------------------------------------- #
# Scoring a new point
# --------------------------------------------------------------------------- #
def test_score_new_point_masks_to_the_device_set() -> None:
    """Episodes outside the device set are dropped; 'none' counts as undecided."""
    y_true = np.array(["a", "a", "b", "c"], dtype=object)
    pred = np.array(["a", "none", "b", "none"], dtype=object)
    times = np.array([1.0, 2.0, 3.0, 40.0], dtype=float)

    record = script._score_new_point(pred, times, y_true, ["a", "b"])

    assert record["n_episodes"] == 3  # device "c" is not in the device set
    assert record["undecided_share"] == pytest.approx(1.0 / 3.0)
    assert record["mean_time"] == pytest.approx(2.0)
    assert record["median_time"] == pytest.approx(2.0)
    assert set(record["recall"]) == {"a", "b"}
    recall_a, count_a = record["recall"]["a"]
    assert recall_a == pytest.approx(0.5)  # one of A's two episodes is "none"
    assert count_a == 2
    assert record["recall"]["b"] == (1.0, 1)


# --------------------------------------------------------------------------- #
# Adaptive summary rows
# --------------------------------------------------------------------------- #
def test_adaptive_rows_seed_mean() -> None:
    """Each (rate, horizon, device_set, method, param) row averages over seeds."""
    key = (10, "plus0", "core", "first_k", "2")
    new_records = {
        key: [
            _record(0.5, 0.6, 1.0, 1.0, undecided=0.0),
            _record(0.7, 0.8, 3.0, 5.0, undecided=0.4),
        ]
    }

    rows = script._adaptive_rows(new_records, ["plus0"])

    assert len(rows) == 1
    row = rows[0]
    assert row["rate"] == 10
    assert row["horizon"] == "plus0"
    assert row["device_set"] == "core"
    assert row["method"] == "first_k"
    assert row["param"] == "2"
    assert row["macro_f1"] == pytest.approx(0.6)
    assert row["accuracy"] == pytest.approx(0.7)
    assert row["mean_time_minutes"] == pytest.approx(2.0)
    assert row["median_time_minutes"] == pytest.approx(3.0)
    assert row["undecided_share"] == pytest.approx(0.2)
    assert row["n_episodes"] == 10


def test_adaptive_rows_orders_horizons_and_numeric_params() -> None:
    """Horizons follow the run order and numeric params sort numerically (2 < 10)."""
    new_records = {
        (1, "test_p1", "core", "first_k", "10"): [_record(0.1, 0.1, 1.0, 1.0)],
        (1, "plus0", "core", "first_k", "2"): [_record(0.2, 0.2, 1.0, 1.0)],
        (1, "test_p1", "core", "first_k", "2"): [_record(0.3, 0.3, 1.0, 1.0)],
    }

    rows = script._adaptive_rows(new_records, ["plus0", "test_p1"])

    assert [(row["horizon"], row["param"]) for row in rows] == [
        ("plus0", "2"),
        ("test_p1", "2"),
        ("test_p1", "10"),
    ]


# --------------------------------------------------------------------------- #
# Dump frame tagging and per-cell SPRT slicing
# --------------------------------------------------------------------------- #
def test_tag_dump_frame_sets_membership_flags() -> None:
    """The three extra columns mark the horizon and the two device-set memberships."""
    frame = pd.DataFrame({"device": ["a", "b", "c"]})

    out = script._tag_dump_frame(frame, "plus0", ["a", "b"], ["b"])

    assert out["horizon"].tolist() == ["plus0", "plus0", "plus0"]
    assert out["in_per_horizon"].tolist() == [True, True, False]
    assert out["in_core"].tolist() == [False, True, False]


def test_sub_new_points_restricts_to_one_cell() -> None:
    """Only the records of the requested (rate, horizon, device_set) survive."""
    new_records = {
        (1, "plus0", "core", "first_k", "2"): [1],
        (1, "plus0", "per_horizon", "first_k", "2"): [2],
    }

    sub = script._sub_new_points(new_records, 1, "plus0", "core")

    assert sub == {(1, "first_k", "2"): [1]}


def test_sprt_curve_results_shape() -> None:
    """The R5-1a ``results`` shape carries the metrics, per-device recall and time."""
    records = {
        (1, 0, "plus0", "core"): {
            "sprt": {5.0: {"macro_f1": 0.5, "accuracy": 0.6, "mean_time_minutes": 3.0}},
            "per_device": {"sprt": {5.0: {"a": (1.0, 2)}}},
        }
    }
    sprt_pdt = {(1, 0, "plus0", "core"): {5.0: {"a": (3.0, 0.0)}}}

    out = script._sprt_curve_results(1, [0], records, sprt_pdt, "plus0", "core", [5.0])

    cell = out[1][0]["sprt"][5.0]
    assert cell["mean_time_minutes"] == 3.0
    assert cell["macro_f1"] == 0.5
    assert cell["per_device"] == {"a": (1.0, 2)}
    assert cell["per_device_time"] == {"a": (3.0, 0.0)}


# --------------------------------------------------------------------------- #
# Dump points
# --------------------------------------------------------------------------- #
def test_dump_points_covers_every_method_and_budget() -> None:
    """One point per fixed/bayes budget plus first_flow, SPRT, first_k and first_tau."""
    episodes = pd.DataFrame({"device": ["d1"], "start_ms": [0]})
    flow_index = {
        "d1": (
            np.array([2 * MINUTE_MS], dtype="int64"),
            np.array([0], dtype="int64"),
        )
    }
    raw = np.array([[0.9, 0.1]])
    logp_raw = np.log(raw)
    label_set = ["A", "B"]
    budgets = [1, 5]
    budgets_ms = [b * MINUTE_MS for b in budgets]
    methods = {"sprt": {5.0: {"pred": np.array(["A"], dtype=object), "time": np.array([2.0])}}}
    first_k_points = {
        2: {
            "method": "first_k",
            "param": 2,
            "pred": np.array(["A"], dtype=object),
            "time_min": np.array([2.0]),
            "anytime": {
                1: np.array(["none"], dtype=object),
                5: np.array(["A"], dtype=object),
            },
        }
    }
    first_tau_points = {
        1: {
            "method": "first_tau",
            "param": 1,
            "pred": np.array(["A"], dtype=object),
            "time_min": np.array([3.0]),
            "anytime": {
                1: np.array(["none"], dtype=object),
                5: np.array(["A"], dtype=object),
            },
        }
    }

    points = script._dump_points(
        episodes,
        flow_index,
        raw,
        logp_raw,
        label_set,
        methods,
        first_k_points,
        first_tau_points,
        budgets,
        budgets_ms,
        10 * MINUTE_MS,
        [5.0],
    )

    methods_seen = {point["method"] for point in points}
    assert methods_seen == {"fixed", "bayes", "first_flow", "sprt", "first_k", "first_tau"}
    # fixed + bayes at each of the two budgets, then the four adaptive points.
    assert sum(1 for point in points if point["method"] == "fixed") == 2
    assert sum(1 for point in points if point["method"] == "bayes") == 2
    for point in points:
        assert len(point["pred"]) == 1
        assert set(point["anytime"]) == set(budgets)
