"""Tests for the Round 5 anytime-F1 AUC helpers (iotdrift.eval.round5_auc)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from iotdrift.eval.accumulators import score_labels
from iotdrift.eval.round5_auc import F1Scorer, auc_log, t_family, t_fixed
from iotdrift.eval.sweep_report import draw_stratified_weights

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_round5_auc as r5auc  # noqa: E402

BUDGETS = [1, 2, 5, 10, 20, 30, 60, 120, 240]


def test_auc_of_constant_curve_is_the_constant() -> None:
    assert auc_log(BUDGETS, np.full(len(BUDGETS), 0.7)) == pytest.approx(0.7)
    stack = np.vstack([np.full(len(BUDGETS), 0.2), np.ones(len(BUDGETS))])
    np.testing.assert_allclose(auc_log(BUDGETS, stack), [0.2, 1.0])


def test_auc_of_known_piecewise_curve() -> None:
    # F1 = 0 at t=1, 1 at t=e and after: area over ln t = 0.5 + (ln 240 - 1).
    budgets = [1.0, np.e, 240.0]
    expected = (0.5 + (np.log(240.0) - 1.0)) / np.log(240.0)
    assert auc_log(budgets, np.array([0.0, 1.0, 1.0])) == pytest.approx(expected)


def _synthetic(n: int = 60, seed: int = 0) -> tuple[np.ndarray, np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    labels = ["a", "b", "c", "d"]
    y = rng.choice(labels[:3], size=n)
    # predictions include "none" and a label ("d") that is never a true class
    pred = rng.choice([*labels, "none"], size=n)
    return y.astype(object), pred.astype(object), labels


def test_weighted_f1_matches_score_labels_at_unit_weights() -> None:
    for seed in range(5):
        y, pred, labels = _synthetic(seed=seed)
        point, boot = F1Scorer(y, labels).score(pred)
        assert boot is None
        assert point == pytest.approx(score_labels(y, pred, labels)["macro_f1"], abs=1e-12)


def test_weights_equal_duplicated_rows() -> None:
    y, pred, labels = _synthetic(n=30, seed=3)
    w = np.ones((1, len(y)))
    w[0, :10] = 2.0
    _, boot = F1Scorer(y, labels, w).score(pred)
    y2 = np.concatenate([y, y[:10]])
    p2 = np.concatenate([pred, pred[:10]])
    assert boot[0] == pytest.approx(score_labels(y2, p2, labels)["macro_f1"], abs=1e-12)


def test_bootstrap_is_paired_and_stratified() -> None:
    y, pred, labels = _synthetic(n=50, seed=1)
    _, codes = np.unique(y, return_inverse=True)
    w = draw_stratified_weights(codes, 20, np.random.default_rng(0))
    for code in np.unique(codes):
        np.testing.assert_array_equal(w[:, codes == code].sum(axis=1), (codes == code).sum())
    scorer = F1Scorer(y, labels, w)
    # a perfect predictor scores 1 in every resample; the same weights serve every curve
    _, perfect = scorer.score(y)
    np.testing.assert_allclose(perfect, 1.0)
    _, b1 = scorer.score(pred)
    _, b2 = scorer.score(pred)
    np.testing.assert_array_equal(b1, b2)


def test_t_thresholds() -> None:
    assert t_fixed(BUDGETS, [0.1, 0.2, 0.5, 0.8, 0.95, 1, 1, 1, 1], 0.9) == pytest.approx(
        np.exp(np.log(10) + (0.1 / 0.15) * (np.log(20) - np.log(10)))
    )
    assert t_fixed(BUDGETS, np.full(9, 0.5), 0.9) is None
    # envelope: the slow worse point does not undo the earlier reach
    assert t_family([5.0, 20.0, 40.0], [0.85, 0.95, 0.9], 0.9) == pytest.approx(
        np.exp(np.log(5) + 0.5 * (np.log(20) - np.log(5)))
    )


def _dump(adaptive_times: list[float]) -> pd.DataFrame:
    """Two-device synthetic dump: one fixed curve (two params) and one SPRT point."""
    devices = np.array(["a", "a", "b", "b"], dtype=object)
    rows = []
    for method, param, final, times, anytime in (
        ("fixed", "1", ["none"] * 4, [1.0] * 4, {1: ["none"] * 4, 240: list(devices)}),
        ("fixed", "240", list(devices), [240.0] * 4, {1: ["none"] * 4, 240: list(devices)}),
        ("sprt", "5", list(devices), adaptive_times, {1: ["a", "a", "a", "b"], 240: list(devices)}),
    ):
        for i in range(4):
            rows.append(
                {
                    "rate": 1,
                    "seed": 0,
                    "episode_id": i,
                    "device": devices[i],
                    "method": method,
                    "param": param,
                    "decision_time_min": times[i],
                    "pred_final": final[i],
                    "pred_at_1": anytime[1][i],
                    "pred_at_240": anytime[240][i],
                }
            )
    return pd.DataFrame(rows)


def test_score_cell_on_synthetic_dump() -> None:
    frame = _dump([1.0, 1.0, 1.0, 1.0])
    cell = r5auc._score_cell(frame, ["a", "b"], [1, 240], 10, np.random.default_rng(0))
    assert set(cell["curves"]) == {("fixed", "anytime"), ("sprt", "5")}
    fixed = cell["curves"][("fixed", "anytime")]
    np.testing.assert_allclose(fixed["curve"], [0.0, 1.0])
    assert fixed["auc"] == pytest.approx(0.5)
    sprt = cell["curves"][("sprt", "5")]
    f1_at_1 = score_labels(
        frame["device"][:4].to_numpy(), np.array(["a", "a", "a", "b"]), ["a", "b"]
    )["macro_f1"]
    np.testing.assert_allclose(sprt["curve"], [f1_at_1, 1.0])
    assert sprt["mean_time"] == pytest.approx(1.0)
    rows = r5auc._cell_rows({"rate": 1}, cell, [1, 240], [0.9])
    diff = [r for r in rows["auc_diff"] if r["method"] == "fixed"][0]
    assert diff["reference"] == "sprt/5"
    assert diff["auc_diff"] == pytest.approx(0.5 - sprt["auc"])


def test_score_cell_rejects_mismatched_episodes() -> None:
    frame = _dump([1.0] * 4)
    frame = frame[~((frame["method"] == "sprt") & (frame["episode_id"] == 3))]
    with pytest.raises(ValueError):
        r5auc._score_cell(frame, ["a", "b"], [1, 240], 5, np.random.default_rng(0))


def test_family_override_replaces_the_sprt_grid() -> None:
    frame = _dump([1.0, 1.0, 1.0, 1.0])
    cell = r5auc._score_cell(frame, ["a", "b"], [1, 240], 5, np.random.default_rng(0))
    override = {"sprt": (np.array([2.0, 5.0]), np.array([0.8, 0.95]))}
    rows = r5auc._cell_rows({"rate": 1}, cell, [1, 240], [0.9], override)
    sprt = [r for r in rows["t"] if r["method"] == "sprt"][0]
    expected = np.exp(np.log(2.0) + (0.1 / 0.15) * (np.log(5.0) - np.log(2.0)))
    assert sprt["rule"] == "envelope_override"
    assert sprt["t_minutes"] == pytest.approx(expected)
    assert not sprt["at_first_point"]
    # other families are unaffected
    assert [r for r in rows["t"] if r["method"] == "fixed"][0]["rule"] == "anytime_curve"
