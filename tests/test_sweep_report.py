"""Tests for the Task K-b sweep decomposition and bootstrap helpers.

The bootstrap must not call sklearn, so ``macro_f1_from_codes`` is checked
against ``f1_score`` on random data (with and without integer weights); the loss
decomposition identity, the stratified resample and the "fill only none" helper
are checked on small synthetic cases.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from iotdrift.eval.sweep_report import (
    compute_group,
    decompose,
    draw_stratified_weights,
    fill_missing,
    macro_f1_from_codes,
)


def _random_problem(n_classes: int, n_rows: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return integer true/pred codes with every class present and some misses."""
    rng = np.random.default_rng(seed)
    true = rng.integers(0, n_classes, size=n_rows)
    true[:n_classes] = np.arange(n_classes)  # every class has support
    pred = rng.integers(0, n_classes + 1, size=n_rows)  # may predict "none"
    return true, pred


def test_macro_f1_matches_sklearn_unweighted() -> None:
    """The unweighted macro-F1 equals sklearn with the classes as labels."""
    true, pred = _random_problem(n_classes=4, n_rows=250, seed=0)
    got = macro_f1_from_codes(true, pred, 4)
    expected = f1_score(true, pred, labels=[0, 1, 2, 3], average="macro", zero_division=0)
    assert got == pytest.approx(expected)


def test_macro_f1_matches_sklearn_weighted() -> None:
    """Weights equal explicit row repetition for sklearn."""
    true, pred = _random_problem(n_classes=3, n_rows=120, seed=1)
    rng = np.random.default_rng(7)
    weights = rng.integers(1, 4, size=true.size)  # positive: every class survives
    got = macro_f1_from_codes(true, pred, 3, weights=weights)
    repeated = np.repeat(np.arange(true.size), weights)
    expected = f1_score(
        true[repeated], pred[repeated], labels=[0, 1, 2], average="macro", zero_division=0
    )
    assert got == pytest.approx(expected)


def test_macro_f1_excludes_a_class_absent_from_the_rows() -> None:
    """A class with no support is excluded; ``include_all`` counts it as 0."""
    true = np.array([0, 0, 2, 2])
    pred = np.array([0, 2, 2, 2])
    got = macro_f1_from_codes(true, pred, 3)
    present = f1_score(true, pred, labels=[0, 2], average="macro", zero_division=0)
    all_labels = f1_score(true, pred, labels=[0, 1, 2], average="macro", zero_division=0)
    assert got == pytest.approx(present)
    assert macro_f1_from_codes(true, pred, 3, include_all=True) == pytest.approx(all_labels)
    assert got > all_labels


def test_none_prediction_is_never_a_class() -> None:
    """A window predicted "none" is a miss for its device, not its own class."""
    true = np.array([0, 0, 1, 1])
    pred = np.array([0, 2, 1, 1])  # code 2 is "none"
    got = macro_f1_from_codes(true, pred, 2)
    expected = f1_score(true, pred, labels=[0, 1], average="macro", zero_division=0)
    assert got == pytest.approx(expected)


def test_decomposition_identity_order_b_and_shapley_average() -> None:
    """gap == loss_misclass + loss_empty; reported parts = order B; _S = the average."""
    parts = decompose(0.8, 0.5, 0.7, 0.65)
    assert parts["gap"] == pytest.approx(parts["loss_misclass"] + parts["loss_empty"])
    assert parts["loss_empty"] == pytest.approx(parts["loss_empty_B"])
    assert parts["loss_misclass"] == pytest.approx(parts["loss_misclass_B"])
    assert parts["loss_empty_S"] == pytest.approx(
        (parts["loss_empty_A"] + parts["loss_empty_B"]) / 2
    )
    assert parts["loss_misclass_S"] == pytest.approx(
        (parts["loss_misclass_A"] + parts["loss_misclass_B"]) / 2
    )
    assert parts["gap"] == pytest.approx(parts["loss_misclass_S"] + parts["loss_empty_S"])
    full = decompose(0.9, 0.9, 0.9, 0.9)
    assert full["loss_empty"] == pytest.approx(0.0)
    assert full["gap"] == pytest.approx(0.0)
    assert full["loss_misclass"] == pytest.approx(0.0)


def test_stratified_resample_keeps_per_device_counts() -> None:
    """Each resample keeps every device's row count."""
    codes = np.array([0, 0, 0, 1, 1, 2])
    rng = np.random.default_rng(1)
    weights = draw_stratified_weights(codes, n_resamples=10, rng=rng)
    assert weights.shape == (10, codes.size)
    for code, n_d in ((0, 3), (1, 2), (2, 1)):
        counts = weights[:, codes == code].sum(axis=1)
        assert np.all(counts == n_d)


def test_fill_missing_replaces_only_none() -> None:
    """Only the missing entries change, and they take the replacement (1:1) code."""
    reference = np.array([0, 1, 2, 0])
    pred = np.array([2, 1, 0, 2])
    filled = fill_missing(reference, pred, 2)
    assert list(filled) == [0, 1, 0, 0]
    kept = pred != 2
    assert np.array_equal(filled[kept], pred[kept])
    assert np.array_equal(filled[pred == 2], reference[pred == 2])


def _toy_universe() -> pd.DataFrame:
    """A two-device, three-window universe."""
    return pd.DataFrame({"device": ["A", "A", "A", "B", "B", "B"], "bin": [0, 1, 2, 0, 1, 2]})


def _toy_preds() -> pd.DataFrame:
    """Perfect 1:1 predictions and a lossy sampled one."""
    records = []
    for device in ("A", "B"):
        for bin_index in (0, 1, 2):
            records.append(
                {"rate": 1, "seed": 0, "device": device, "bin": bin_index, "pred": device}
            )
    for bin_index in (0, 1, 2):
        records.append({"rate": 100, "seed": 0, "device": "A", "bin": bin_index, "pred": "A"})
    records.append({"rate": 100, "seed": 0, "device": "B", "bin": 0, "pred": "none"})
    records.append({"rate": 100, "seed": 0, "device": "B", "bin": 1, "pred": "A"})
    records.append({"rate": 100, "seed": 0, "device": "B", "bin": 2, "pred": "B"})
    return pd.DataFrame(records)


def test_compute_group_decomposition_on_a_toy_case() -> None:
    """The group decomposition holds and rate 1 is fully covered and lossless."""
    group = compute_group(
        _toy_universe(), _toy_preds(), "per_horizon", n_resamples=50, rng=np.random.default_rng(0)
    )
    reference = group["metrics"][1]
    sampled = group["metrics"][100]
    assert reference["coverage"][0] == pytest.approx(1.0)
    assert reference["gap"][0] == pytest.approx(0.0)
    assert reference["loss_empty"][0] == pytest.approx(0.0)
    assert reference["loss_misclass"][0] == pytest.approx(0.0)
    # At the reference rate F1_mask is just F1(1:1) and both orders are 0.
    assert reference["F1_mask"][0] == pytest.approx(reference["F1"][0])
    assert reference["loss_empty_B"][0] == pytest.approx(0.0)
    assert reference["loss_misclass_B"][0] == pytest.approx(0.0)
    # Shapley identity holds for the sampled rate.
    assert sampled["gap"][0] == pytest.approx(
        sampled["loss_misclass"][0] + sampled["loss_empty"][0]
    )
    assert sampled["coverage"][0] == pytest.approx(5 / 6)
    assert sampled["loss_empty"][0] > 0.0
    assert sampled["loss_empty_B"][0] > 0.0


def test_f1_mask_and_empty_loss_b_when_sampled_is_fully_covered() -> None:
    """A fully covered rate leaves the 1:1 predictions untouched."""
    universe = pd.DataFrame({"device": ["A", "A", "B", "B"], "bin": [0, 1, 0, 1]})
    preds = pd.DataFrame(
        [
            {"rate": 1, "seed": 0, "device": "A", "bin": 0, "pred": "A"},
            {"rate": 1, "seed": 0, "device": "A", "bin": 1, "pred": "B"},
            {"rate": 1, "seed": 0, "device": "B", "bin": 0, "pred": "B"},
            {"rate": 1, "seed": 0, "device": "B", "bin": 1, "pred": "A"},
            {"rate": 100, "seed": 0, "device": "A", "bin": 0, "pred": "B"},
            {"rate": 100, "seed": 0, "device": "A", "bin": 1, "pred": "A"},
            {"rate": 100, "seed": 0, "device": "B", "bin": 0, "pred": "A"},
            {"rate": 100, "seed": 0, "device": "B", "bin": 1, "pred": "B"},
        ]
    )
    group = compute_group(
        universe, preds, "per_horizon", n_resamples=20, rng=np.random.default_rng(0)
    )
    reference = group["metrics"][1]
    sampled = group["metrics"][100]
    assert sampled["coverage"][0] == pytest.approx(1.0)
    # No "none" at rate 100, so masking changes nothing: F1_mask == F1(1:1).
    assert sampled["F1_mask"][0] == pytest.approx(reference["F1"][0])
    assert sampled["loss_empty_B"][0] == pytest.approx(0.0)


def test_order_a_fills_empty_windows_with_the_1to1_prediction() -> None:
    """Order A answers the empty windows with the 1:1 predictions, not with the true device.

    Rate 1 errs exactly on the windows rate 100 leaves empty.  Filling those with
    the TRUE device would make F1_fill exceed F1(1:1); filling them with the 1:1
    prediction reproduces the 1:1 errors, so with the covered windows predicted
    like rate 1 F1_fill equals F1(1:1) and ``loss_misclass_A`` is 0.  Every order
    still sums to the gap.
    """
    universe = pd.DataFrame({"device": ["A", "A", "B", "B"], "bin": [0, 1, 2, 3]})
    preds = pd.DataFrame(
        [
            {"rate": 1, "seed": 0, "device": "A", "bin": 0, "pred": "A"},
            {"rate": 1, "seed": 0, "device": "A", "bin": 1, "pred": "B"},
            {"rate": 1, "seed": 0, "device": "B", "bin": 2, "pred": "B"},
            {"rate": 1, "seed": 0, "device": "B", "bin": 3, "pred": "A"},
            {"rate": 100, "seed": 0, "device": "A", "bin": 0, "pred": "A"},
            {"rate": 100, "seed": 0, "device": "A", "bin": 1, "pred": "none"},
            {"rate": 100, "seed": 0, "device": "B", "bin": 2, "pred": "B"},
            {"rate": 100, "seed": 0, "device": "B", "bin": 3, "pred": "none"},
        ]
    )
    group = compute_group(
        universe, preds, "per_horizon", n_resamples=5, rng=np.random.default_rng(0)
    )
    sampled = group["metrics"][100]
    assert sampled["F1_fill"][0] == pytest.approx(group["metrics"][1]["F1"][0])
    assert sampled["loss_misclass_A"][0] == pytest.approx(0.0)
    # here the 1:1 fill and the 1:1 mask give the same split
    assert sampled["loss_empty_A"][0] == pytest.approx(sampled["loss_empty_B"][0])
    for suffix in ("", "_A", "_B", "_S"):
        assert sampled["gap"][0] == pytest.approx(
            sampled[f"loss_empty{suffix}"][0] + sampled[f"loss_misclass{suffix}"][0]
        )


def test_out_of_group_prediction_counts_as_covered() -> None:
    """A prediction of a device outside the group is a miss, but still covered."""
    universe = pd.DataFrame({"device": ["A", "A", "B", "B"], "bin": [0, 1, 0, 1]})
    preds = pd.DataFrame(
        [
            {"rate": 1, "seed": 0, "device": "A", "bin": 0, "pred": "C"},
            {"rate": 1, "seed": 0, "device": "A", "bin": 1, "pred": "A"},
            {"rate": 1, "seed": 0, "device": "B", "bin": 0, "pred": "B"},
            {"rate": 1, "seed": 0, "device": "B", "bin": 1, "pred": "B"},
        ]
    )
    group = compute_group(
        universe, preds, "per_horizon", n_resamples=20, rng=np.random.default_rng(0)
    )
    metrics = group["metrics"][1]
    assert metrics["coverage"][0] == pytest.approx(1.0)
    # "C" is a miss for device A, so A scores 2/3 and B scores 1.
    assert metrics["F1"][0] == pytest.approx((2 / 3 + 1) / 2)
    assert metrics["gap"][0] == pytest.approx(0.0)
