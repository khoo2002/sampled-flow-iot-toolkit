"""Tests for the Task L-fix accumulator reporting (synthetic data only).

The T_0.9 reconciliation row 4 must reproduce the regular Task L SPRT
computation on the same toy episode set: the script's ``_reconcile_row`` builds
the universe, the SPRT and the seed-0 curve exactly as the main run does.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

from iotdrift.eval.accumulate import availability_frame, monotone_envelope, reached_x
from iotdrift.eval.accumulators import (
    build_episodes,
    episode_flow_index,
    score_labels,
    sprt_capped,
)

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
MINUTE_MS = 60_000
THRESHOLDS = [1.0, 5.0]
TARGET = 0.9


def _load_script() -> ModuleType:
    """Import scripts/run_accumulators.py without turning scripts into a package."""
    spec = importlib.util.spec_from_file_location(
        "run_accumulators_under_test",
        _PROJECT_ROOT / "scripts" / "run_accumulators.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = _load_script()


def _toy_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray]:
    """A two-device 1:1 frame and rate frame, their availability frames and log-probs."""
    ref = pd.DataFrame(
        {
            "device": ["A", "B"],
            "flow_start_ms": [5 * MINUTE_MS, 5 * MINUTE_MS],
            "flow_end_ms": [6 * MINUTE_MS, 6 * MINUTE_MS],
        }
    )
    rate = pd.DataFrame(
        {
            "device": ["A", "A", "B", "B"],
            "flow_start_ms": [5 * MINUTE_MS, 7 * MINUTE_MS, 6 * MINUTE_MS, 8 * MINUTE_MS],
            "flow_end_ms": [6 * MINUTE_MS, 8 * MINUTE_MS, 7 * MINUTE_MS, 9 * MINUTE_MS],
        }
    )
    avail_ref = availability_frame(ref, 0)
    avail_rate = availability_frame(rate, 0)
    logp = np.log(np.array([[0.9, 0.1], [0.9, 0.1], [0.1, 0.9], [0.1, 0.9]]))
    return ref, avail_ref, rate, avail_rate, logp


def test_reconcile_row4_matches_the_regular_task_l_sprt() -> None:
    """Reconciliation row 4 == the plain build_episodes + sprt_capped computation."""
    ref, avail_ref, rate, avail_rate, logp = _toy_frames()
    classes = ["A", "B"]
    cap_ms = 240 * MINUTE_MS
    grid_end_ms = 300 * MINUTE_MS
    cand_ms = np.arange(0, 300, 10) * MINUTE_MS

    # The regular Task L computation (build_episodes + sprt_capped + T_0.9).
    device_times = {
        device: np.sort(avail_ref.loc[avail_ref["device"] == device, "avail_ms"].to_numpy())
        for device in classes
    }
    episodes = build_episodes(cand_ms, device_times, cap_ms, grid_end_ms)
    index = episode_flow_index(
        avail_rate["device"].to_numpy(dtype=object),
        avail_rate["avail_ms"].to_numpy(dtype="int64"),
    )
    sprt = sprt_capped(episodes, index, logp, classes, THRESHOLDS, 240)
    y_true = episodes["device"].to_numpy(dtype=object)
    times = np.array([float(np.mean(sprt[t]["time_minutes"])) for t in THRESHOLDS])
    f1s = np.array(
        [score_labels(y_true, sprt[t]["y_pred"], classes)["macro_f1"] for t in THRESHOLDS]
    )
    t09_regular = reached_x(*monotone_envelope(times, f1s), TARGET)

    entry = {
        "test_label": rate,
        "avail_test": avail_rate,
        "logp_raw": logp,
        "logp_scaled": logp,
    }
    row = script._reconcile_row(
        script.T09_RECONCILE_ROWS[4],
        100,
        ref,
        avail_ref,
        entry,
        classes,
        cand_ms,
        grid_end_ms,
        THRESHOLDS,
        TARGET,
    )

    assert row["reached"] is True
    assert row["t09_minutes"] == pytest.approx(t09_regular)
    assert row["n_episodes"] == len(episodes)
    # The reported undecided share is the operating threshold's share.
    operating = float(row["operating_threshold"])
    assert row["undecided_share"] == pytest.approx(float(np.mean(sprt[operating]["undecided"])))
