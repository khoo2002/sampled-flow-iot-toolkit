"""Tests for the Task O GRU accumulator (synthetic data only).

Covers the pure-numpy feature builder, the "none before the first flow" budget
rule, the adaptive stop time and the undecided-at-cap rule, the parameter budget
and the causality of the GRU head.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from iotdrift.eval.accumulators import episode_flow_index
from iotdrift.models.gru_accumulator import (
    CAP_MINUTES,
    GruAccumulator,
    count_parameters,
    predict_adaptive,
    predict_budgets,
    step_features,
    time_per_step,
)

MINUTE_MS = 60_000
CLASSES = ["A", "B"]
K = len(CLASSES)


def _toy_frames():
    """One episode with two flows in step 0, one in step 1 and one in step 3."""
    episodes = pd.DataFrame({"device": ["A"], "start_ms": [0]})
    times = np.array([0, 30_000, MINUTE_MS, 3 * MINUTE_MS], dtype="int64")
    rows = np.array([0, 1, 2, 3], dtype="int64")
    proba = np.array([[0.8, 0.2], [0.4, 0.6], [0.6, 0.4], [0.5, 0.5]])
    flow_index = {"A": (times, rows)}
    return episodes, flow_index, proba


def test_step_features_layout_and_values() -> None:
    """Mean/max/count/empty/gap land in the right columns and the right steps."""
    episodes, flow_index, proba = _toy_frames()
    feat = step_features(episodes, flow_index, proba)

    assert feat.shape == (1, CAP_MINUTES, 2 * K + 3)
    assert feat.dtype == np.float32
    mean, maxs = feat[0, :, :K], feat[0, :, K : 2 * K]
    logcount, empty, gap = feat[0, :, 2 * K], feat[0, :, 2 * K + 1], feat[0, :, 2 * K + 2]

    # Step 0 holds two flows: the mean and the max differ.
    assert mean[0] == pytest.approx([0.6, 0.4])
    assert maxs[0] == pytest.approx([0.8, 0.6])
    assert logcount[0] == pytest.approx(np.log1p(2))
    assert empty[0] == 0.0
    assert gap[0] == 0.0

    # A flow at avail_ms = s + 60000 lands in step 1.
    assert mean[1] == pytest.approx([0.6, 0.4])
    assert maxs[1] == pytest.approx([0.6, 0.4])
    assert logcount[1] == pytest.approx(np.log1p(1))
    assert empty[1] == 0.0

    # Step 2 is empty: zeros, count 0, flag 1, one minute since the last flow.
    assert mean[2] == pytest.approx([0.0, 0.0])
    assert maxs[2] == pytest.approx([0.0, 0.0])
    assert logcount[2] == pytest.approx(0.0)
    assert empty[2] == 1.0
    assert gap[2] == pytest.approx(np.log1p(1))

    # Step 3 holds a flow again, so the gap resets.
    assert logcount[3] == pytest.approx(np.log1p(1))
    assert gap[3] == pytest.approx(0.0)


def test_step_features_all_empty() -> None:
    """An episode with no flow is all zeros except the empty flag."""
    episodes = pd.DataFrame({"device": ["A"], "start_ms": [0]})
    flow_index = {"A": (np.zeros(0, dtype="int64"), np.zeros(0, dtype="int64"))}
    feat = step_features(episodes, flow_index, np.zeros((0, K)))
    assert np.all(feat[0, :, 2 * K + 1] == 1.0)
    assert np.all(feat[0, :, : 2 * K + 1] == 0.0)
    assert np.all(feat[0, :, 2 * K + 2] == 0.0)


def test_step_features_from_flow_index() -> None:
    """The builder works with the shared episode_flow_index output."""
    episodes = pd.DataFrame({"device": ["A", "A"], "start_ms": [0, 10 * MINUTE_MS]})
    device = np.array(["A", "A"], dtype=object)
    avail = np.array([30_000, 20 * MINUTE_MS], dtype="int64")
    proba = np.array([[0.9, 0.1], [0.2, 0.8]])
    index = episode_flow_index(device, avail)
    feat = step_features(episodes, index, proba)
    assert feat[0, 0, :K] == pytest.approx([0.9, 0.1])
    assert feat[1, 10, :K] == pytest.approx([0.2, 0.8])
    assert feat[1, 11, 2 * K + 1] == 1.0


class _Constant(nn.Module):
    """A stub that returns the same logits at every step (ignores the features)."""

    def __init__(self, logits: list[float]) -> None:
        super().__init__()
        self.register_buffer("logits", torch.tensor(logits, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.logits.view(1, 1, -1).expand(x.shape[0], x.shape[1], -1)


def _empty_until(step: int) -> np.ndarray:
    """One episode, empty before ``step`` and non-empty from ``step`` on."""
    feat = np.zeros((1, CAP_MINUTES, 2 * K + 3), dtype=np.float32)
    feat[0, :step, 2 * K + 1] = 1.0
    return feat


def test_budget_prediction_none_before_first_flow() -> None:
    """Budgets that end before the first flow are ``none``."""
    model = _Constant([2.0, 0.0])
    feat = _empty_until(2)  # first flow in step 2 -> first evidence at budget 3
    preds = predict_budgets(model, feat, [1, 2, 3, 4], CLASSES)
    assert preds[1][0] == "none"
    assert preds[2][0] == "none"
    assert preds[3][0] == CLASSES[0]
    assert preds[4][0] == CLASSES[0]


def test_adaptive_stop_time_and_undecided() -> None:
    """Stop at the first confident step after a flow; else undecided at the cap."""
    model = _Constant([1.0, 0.0])  # softmax max ~= 0.731
    feat = _empty_until(2)
    out = predict_adaptive(model, feat, [0.5, 0.7, 0.9], CLASSES)
    # p below the confidence: stop at step 2 -> decision at minute 3.
    assert out[0.5]["y_pred"][0] == CLASSES[0]
    assert out[0.5]["time_minutes"][0] == pytest.approx(3.0)
    assert not bool(out[0.5]["undecided"][0])
    assert out[0.7]["time_minutes"][0] == pytest.approx(3.0)
    # p above the confidence: never stops -> undecided, forced to the arg-max at the cap.
    assert out[0.9]["y_pred"][0] == CLASSES[0]
    assert out[0.9]["time_minutes"][0] == pytest.approx(float(CAP_MINUTES))
    assert bool(out[0.9]["undecided"][0])


def test_adaptive_all_empty_is_undecided() -> None:
    """No flow at all means every p is undecided at the cap."""
    model = _Constant([5.0, 0.0])
    feat = np.zeros((1, CAP_MINUTES, 2 * K + 3), dtype=np.float32)
    feat[0, :, 2 * K + 1] = 1.0
    out = predict_adaptive(model, feat, [0.5, 0.99], CLASSES)
    for p in (0.5, 0.99):
        assert out[p]["y_pred"][0] == "none"
        assert out[p]["time_minutes"][0] == pytest.approx(float(CAP_MINUTES))
        assert bool(out[p]["undecided"][0])


def test_parameter_count_under_budget() -> None:
    """The real model for 16 classes stays far below 100k parameters."""
    model = GruAccumulator(2 * 16 + 3, 16, hidden=64)
    n_params = count_parameters(model)
    assert 0 < n_params < 100_000


def test_model_is_causal() -> None:
    """Changing inputs after step k does not change the outputs up to step k."""
    torch.manual_seed(0)
    model = GruAccumulator(2 * K + 3, K, hidden=8)
    x = torch.randn(2, 12, 2 * K + 3)
    with torch.no_grad():
        first = model(x)
        changed = x.clone()
        changed[:, 5:, :] = changed[:, 5:, :] + 10.0
        second = model(changed)
    assert torch.allclose(first[:, :5, :], second[:, :5, :])
    assert not torch.allclose(first[:, 5:, :], second[:, 5:, :])


def test_time_per_step_reports_timing() -> None:
    """The timing probe returns positive microseconds and the parameter count."""
    model = GruAccumulator(2 * K + 3, K, hidden=8)
    result = time_per_step(model, 2 * K + 3, repetitions=50)
    assert result["median_us"] > 0.0
    assert result["p95_us"] >= result["median_us"]
    assert result["repetitions"] == 50
    assert result["n_params"] == count_parameters(model)
