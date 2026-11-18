"""Tests for the Task K window-length sweep join (synthetic frames only).

``run_sweep.join_universe`` is the piece that turns the raw per-window
predictions into the fixed-universe rows Task K-b consumes, so it must keep
exactly the universe rows, label a miss ``"none"`` and count the predictions
that fall outside the universe (``n_extra``).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_sweep_script() -> ModuleType:
    """Import scripts/run_sweep.py without turning scripts/ into a package."""
    spec = importlib.util.spec_from_file_location(
        "run_sweep_under_test", _PROJECT_ROOT / "scripts" / "run_sweep.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = _load_sweep_script()


def _universe(records: list[tuple[str, int]]) -> pd.DataFrame:
    """Build a universe frame from ``(device, bin)`` pairs."""
    return pd.DataFrame(
        {"device": [device for device, _ in records], "bin": [b for _, b in records]}
    )


def test_join_universe_keeps_exactly_the_universe_rows() -> None:
    """The result has one row per universe window, in universe order."""
    universe = _universe([("A", 0), ("A", 1), ("B", 0)])
    preds = pd.DataFrame({"device": ["A"], "bin": [0], "pred": ["A"], "n_flows": [3]})

    merged, n_extra = script.join_universe(universe, preds)

    assert len(merged) == 3
    assert list(merged.columns) == ["device", "bin", "pred"]
    assert list(merged["device"]) == ["A", "A", "B"]
    assert list(merged["bin"]) == [0, 1, 0]
    assert list(merged["pred"]) == ["A", "none", "none"]
    assert n_extra == 0


def test_join_universe_fills_every_miss_with_none() -> None:
    """A window with no prediction is the "none" label, never dropped."""
    universe = _universe([("A", 0), ("B", 5)])
    preds = pd.DataFrame({"device": ["B"], "bin": [5], "pred": ["B"]})

    merged, n_extra = script.join_universe(universe, preds)

    assert list(merged["pred"]) == ["none", "B"]
    assert n_extra == 0


def test_join_universe_counts_and_drops_extra_predictions() -> None:
    """Predictions outside the universe are dropped and reported in n_extra."""
    universe = _universe([("A", 0)])
    preds = pd.DataFrame(
        {"device": ["A", "A", "B", "Z"], "bin": [0, 7, 0, 9], "pred": ["A", "A", "B", "Z"]}
    )

    merged, n_extra = script.join_universe(universe, preds)

    assert len(merged) == 1
    assert list(merged["pred"]) == ["A"]
    assert n_extra == 3


def test_join_universe_empty_predictions_gives_all_none() -> None:
    """An empty prediction frame leaves every universe row uncovered."""
    universe = _universe([("A", 0), ("B", 1)])
    preds = pd.DataFrame({"device": [], "bin": [], "pred": []})

    merged, n_extra = script.join_universe(universe, preds)

    assert list(merged["pred"]) == ["none", "none"]
    assert n_extra == 0
