"""Task K-b: sweep loss decomposition, stratified bootstrap CIs, figures, report.

Task K-a (``scripts/run_sweep.py``) writes one per-window prediction per
``(rate, model, seed, horizon, bin_minutes, device, bin)`` on a fixed 1:1
universe.  This module turns those raw predictions into a loss decomposition of
the macro-F1 gap, paired device-stratified bootstrap confidence intervals, a
per-device table, the three sweep figures and the markdown report.

A *group* is ``(model, horizon, bin_minutes, device_set)`` with ``device_set`` in
``{per_horizon, core}``; the universe rows are restricted with the
``in_per_horizon`` / ``in_core`` flags and the classes are the devices still
present afterwards.  "none" (an uncovered window) is never a class, exactly like
``iotdrift.eval.windows.score_windows``.

Definitions, for one ``(group, rate, seed)``:

* ``F1`` = macro-F1(device, pred), "missed = wrong".
* ``coverage`` = share of windows with ``pred != "none"``.
* ``covered_F1`` = macro-F1 over the covered windows only (0 when none covered).
* ``F1_fill`` = macro-F1 after replacing every "none" by the *1:1 prediction* of
  the same window (same seed), so the empty windows are answered by the classifier
  that is held fixed and only the sampled-rate classifier's own errors remain.
* ``F1_mask`` = macro-F1 of the *1:1* predictions after setting to "none" every
  window the rate-N prediction leaves empty, so the coverage loss is measured
  with the 1:1 classifier (and its errors stay errors).

The gap ``gap = F1(1) - F1(N)`` against the 1:1 reference of the same
``(group, seed)`` is split into an empty-window loss and a misclassification
loss in two orders; because the two effects interact, the split depends on the
order in which they are removed, so both are reported:

* order A (fill the empty windows first):
  ``loss_misclass_A = F1(1) - F1_fill(N)``, ``loss_empty_A = F1_fill(N) - F1(N)``;
* order B (remove the coverage first, with the 1:1 classifier):
  ``loss_empty_B = F1(1) - F1_mask(N)``, ``loss_misclass_B = F1_mask(N) - F1(N)``.

(Before the Deep Review the fill used the *true* device, which handed the empty
windows a perfect answer and let ``loss_misclass_A`` go clearly negative; the 1:1
fill keeps both losses on the scale of the 1:1 classifier.)  Order B is the main
one by meaning: its empty-window part is the loss
caused by emptiness with the classifier held fixed (the 1:1 classifier's own
predictions, with the windows the sampled rate leaves empty set to ``none``),
and the rest is the extra misclassification of the sampled-rate classifier.
Order B reads as "coverage loss with the 1:1 classifier, then the
extra misclassification of the sampled classifier"; under macro-F1 its parts
can also dip below 0 (masking a wrong 1:1 prediction removes a false positive),
but on the sweep data that only happens by a few thousandths.  The reported
``loss_empty`` / ``loss_misclass`` are therefore order B; order A
and the Shapley average ``(A + B) / 2`` (``_S``) are kept as sensitivity
columns.  Every order satisfies ``gap == loss_misclass + loss_empty`` exactly.
At rate 1 the coverage is 1 (rate-1 windows are all covered) and every loss is 0.

The bootstrap draws resamples of the universe rows stratified by device, once
per group, and reuses the *same* resample indices for every rate and seed of
that group so the confidence intervals of the gaps and losses are paired.  The
macro-F1 is computed from weighted confusion matrices built with ``np.bincount``
so no sklearn call is needed inside the bootstrap loop.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from iotdrift.eval.long_horizon_report import horizon_label

MISSING_LABEL = "none"
REFERENCE_RATE = 1
NAN = float("nan")
PERCENTILES = (2.5, 97.5)
# Metrics with a full bootstrap CI, plus the decomposition columns.  ``F1_mask``
# is the order-B metric (the 1:1 predictions with the rate-N empty mask applied);
# ``loss_empty``/``loss_misclass`` hold order B; ``_A``/``_B`` are the per-order
# values and ``_S`` their Shapley average (sensitivity).
METRIC_NAMES = ("F1", "coverage", "covered_F1", "F1_fill", "F1_mask")
DECOMP_NAMES = (
    "gap",
    "loss_misclass",
    "loss_empty",
    "loss_empty_A",
    "loss_misclass_A",
    "loss_empty_B",
    "loss_misclass_B",
    "loss_empty_S",
    "loss_misclass_S",
)

# The horizon rows in the canonical long-horizon order; "latest" is always last.
HORIZON_ORDER = ["plus0", "test_p1", "test_p2", "test_p4", "test_latest"]

# Fixed column order for results/sweep/summary.csv.
SUMMARY_COLUMNS = [
    "model",
    "horizon",
    "bin_minutes",
    "device_set",
    "rate",
    "n_universe",
    "n_classes",
    "n_seeds",
    "F1",
    "coverage",
    "covered_F1",
    "F1_fill",
    "F1_mask",
    "gap",
    "loss_misclass",
    "loss_empty",
    "loss_empty_A",
    "loss_misclass_A",
    "loss_empty_B",
    "loss_misclass_B",
    "loss_empty_S",
    "loss_misclass_S",
    "F1_lo",
    "F1_hi",
    "coverage_lo",
    "coverage_hi",
    "covered_F1_lo",
    "covered_F1_hi",
    "F1_fill_lo",
    "F1_fill_hi",
    "F1_mask_lo",
    "F1_mask_hi",
    "gap_lo",
    "gap_hi",
    "loss_misclass_lo",
    "loss_misclass_hi",
    "loss_empty_lo",
    "loss_empty_hi",
    "loss_empty_A_lo",
    "loss_empty_A_hi",
    "loss_misclass_A_lo",
    "loss_misclass_A_hi",
    "loss_empty_B_lo",
    "loss_empty_B_hi",
    "loss_misclass_B_lo",
    "loss_misclass_B_hi",
    "loss_empty_S_lo",
    "loss_empty_S_hi",
    "loss_misclass_S_lo",
    "loss_misclass_S_hi",
]

# Fixed column order for results/sweep/per_device.csv.
PER_DEVICE_COLUMNS = [
    "model",
    "horizon",
    "bin_minutes",
    "rate",
    "device",
    "n_windows",
    "F1",
    "F1_lo",
    "F1_hi",
    "recall",
    "coverage",
]

_MODEL_LABELS = {
    "random_forest": "random forest",
    "lightgbm": "LightGBM",
    "dns_tfidf": "DNS TF-IDF",
}
_RATE_CMAP = plt.get_cmap("viridis")


# --------------------------------------------------------------------------- #
# Small pure helpers
# --------------------------------------------------------------------------- #


def order_horizons(horizons: list[str]) -> list[str]:
    """Return the horizons in the canonical +0, +1, +2, +4, latest order."""
    rank = {name: index for index, name in enumerate(HORIZON_ORDER)}
    return sorted(horizons, key=lambda name: (rank.get(name, len(rank)), name))


def fill_missing(replacement: np.ndarray, pred: np.ndarray, missing_code: int) -> np.ndarray:
    """Replace the missing code by ``replacement`` (the 1:1 prediction); leave every other entry alone."""
    replacement = np.asarray(replacement)
    pred = np.asarray(pred)
    return np.where(pred == missing_code, replacement, pred)


def decompose(
    f1_ref: float,
    f1: float,
    f1_fill: float,
    f1_mask: float,
) -> dict[str, float]:
    """Split the F1 gap of one (group, seed) into its two components.

    ``f1_ref`` is the 1:1 reference F1, ``f1`` the sampled F1, ``f1_fill`` the
    sampled F1 with the empty windows filled by the 1:1 predictions (order A) and
    ``f1_mask`` the sampled F1 after masking the 1:1 predictions wherever the
    sampled prediction is empty (order B).

    Returns the order-A and order-B parts, their Shapley average (``_S``) and
    the reported ``loss_empty`` / ``loss_misclass`` (= order B); every order
    satisfies ``gap == loss_empty + loss_misclass`` exactly.
    """
    loss_empty_a = float(f1_fill - f1)
    loss_misclass_a = float(f1_ref - f1_fill)
    loss_empty_b = float(f1_ref - f1_mask)
    loss_misclass_b = float(f1_mask - f1)
    return {
        "gap": float(f1_ref - f1),
        "loss_empty": loss_empty_b,
        "loss_misclass": loss_misclass_b,
        "loss_empty_S": (loss_empty_a + loss_empty_b) / 2.0,
        "loss_misclass_S": (loss_misclass_a + loss_misclass_b) / 2.0,
        "loss_empty_A": loss_empty_a,
        "loss_misclass_A": loss_misclass_a,
        "loss_empty_B": loss_empty_b,
        "loss_misclass_B": loss_misclass_b,
    }


def draw_stratified_weights(
    device_codes: np.ndarray,
    n_resamples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return a ``(n_resamples, n_rows)`` multiplicity matrix, stratified by device.

    Each device's rows are resampled with replacement keeping its row count, so
    every resample has the same per-device totals as the observed universe.
    """
    device_codes = np.asarray(device_codes)
    n_rows = device_codes.size
    weights = np.zeros((n_resamples, n_rows), dtype=np.int64)
    for code in np.unique(device_codes):
        idx = np.flatnonzero(device_codes == code)
        n_d = idx.size
        weights[:, idx] = rng.multinomial(n_d, np.full(n_d, 1.0 / n_d), size=n_resamples)
    return weights


def _confusion_from_codes(
    true: np.ndarray,
    pred: np.ndarray,
    n_codes: int,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Return the ``(n_codes, n_codes)`` confusion matrix of integer codes.

    ``true`` and ``pred`` hold codes in ``0..n_codes-1`` (the last code is
    ``"none"``).  ``weights`` are per-row multiplicities of a resample.
    """
    true = np.asarray(true, dtype=np.int64)
    pred = np.asarray(pred, dtype=np.int64)
    flat = true * n_codes + pred
    counts = np.bincount(flat, weights=weights, minlength=n_codes * n_codes)
    return counts.reshape(n_codes, n_codes).astype(np.float64)


def _per_class_f1(confusion: np.ndarray, n_classes: int) -> np.ndarray:
    """Return the one-vs-rest F1 of every class from a confusion matrix.

    Works on a ``(K+1, K+1)`` matrix or a ``(B, K+1, K+1)`` stack.  The last
    confusion column is the "none" prediction: it is never a class, but a "none"
    is a false negative for the true class, so it enters ``fn`` (not ``fp``).
    """
    block = confusion[..., :n_classes, :n_classes]
    tp = np.diagonal(block, axis1=-2, axis2=-1)
    fp = block.sum(axis=-2) - tp
    fn = confusion[..., :n_classes, :].sum(axis=-1) - tp
    denom = 2.0 * tp + fp + fn
    out = np.zeros_like(tp)
    return np.divide(2.0 * tp, denom, out=out, where=denom > 0)


def _per_class_recall(confusion: np.ndarray, n_classes: int) -> np.ndarray:
    """Return the one-vs-rest recall of every class from a confusion matrix."""
    block = confusion[..., :n_classes, :]
    tp = np.diagonal(confusion[..., :n_classes, :n_classes], axis1=-2, axis2=-1)
    support = block.sum(axis=-1)
    out = np.zeros_like(tp)
    return np.divide(tp, support, out=out, where=support > 0)


def macro_f1_from_codes(
    true: np.ndarray,
    pred: np.ndarray,
    n_classes: int,
    weights: np.ndarray | None = None,
    *,
    include_all: bool = False,
) -> float:
    """Macro-F1 over the ``n_classes`` classes coded ``0..n_classes-1``.

    ``pred`` codes at or above ``n_classes`` are not classes: a window predicted
    "none" (or any label outside the group) is a false negative for its true
    class, never a class of its own and never a false positive.  By default the
    macro averages over the classes with positive support in ``true`` (the classes
    present in the universe, as ``score_windows`` does), so a class absent from
    the rows is excluded.  With ``include_all=True`` every class is averaged in,
    and a class with no support scores 0 (this is what the covered-only F1 needs,
    since a device may lose all its covered windows in a resample).  ``weights``
    are per-row multiplicities of a resample.
    """
    true = np.asarray(true, dtype=np.int64)
    pred = np.asarray(pred, dtype=np.int64)
    weighted = None if weights is None else np.asarray(weights, dtype=np.float64)
    tp = np.zeros(n_classes)
    predicted = np.zeros(n_classes)
    support = np.zeros(n_classes)
    for class_code in range(n_classes):
        is_true = true == class_code
        is_pred = pred == class_code
        if weighted is None:
            support[class_code] = float(np.count_nonzero(is_true))
            predicted[class_code] = float(np.count_nonzero(is_pred))
            tp[class_code] = float(np.count_nonzero(is_true & is_pred))
        else:
            support[class_code] = float(weighted[is_true].sum())
            predicted[class_code] = float(weighted[is_pred].sum())
            tp[class_code] = float(weighted[is_true & is_pred].sum())
    fp = predicted - tp
    fn = support - tp
    denom = 2.0 * tp + fp + fn
    f1 = np.divide(2.0 * tp, denom, out=np.zeros(n_classes), where=denom > 0)
    mask = np.ones(n_classes, dtype=bool) if include_all else (support > 0)
    if not mask.any():
        return 0.0
    return float(f1[mask].mean())


def _aggregate_weights(
    weights: np.ndarray,
    codes: np.ndarray,
    n_codes: int,
) -> np.ndarray:
    """Sum per-row resample weights by prediction code: ``(B, n_codes)``.

    ``weights`` is ``(B, n_rows)``, ``codes`` is ``(n_rows,)``.  Rows are grouped
    by code and their weights summed for every resample, so one device's rows
    contribute one ``(B, n_codes)`` block of a confusion matrix.
    """
    out = np.zeros((weights.shape[0], n_codes), dtype=np.float64)
    if codes.size == 0:
        return out
    order = np.argsort(codes, kind="stable")
    unique, starts = np.unique(codes[order], return_index=True)
    summed = np.add.reduceat(weights[:, order], starts, axis=1)
    out[:, unique] = summed
    return out


def _macro_f1_from_confusion(
    confusion: np.ndarray,
    n_classes: int,
    *,
    include_all: bool = False,
) -> np.ndarray:
    """Return the macro-F1 of every resample from a ``(B, K+1, K+1)`` confusion."""
    block = confusion[:, :n_classes, :n_classes]
    tp = np.einsum("bii->bi", block)
    fp = block.sum(axis=1) - tp
    fn = confusion[:, :n_classes, :].sum(axis=2) - tp
    denom = 2.0 * tp + fp + fn
    f1 = np.divide(2.0 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    if include_all:
        return f1.mean(axis=1)
    support = confusion[:, :n_classes, :].sum(axis=2)
    present = support > 0
    counts = present.sum(axis=1)
    total = np.where(present, f1, 0.0).sum(axis=1)
    return np.divide(total, counts, out=np.zeros_like(total), where=counts > 0)


# --------------------------------------------------------------------------- #
# The per-group computation
# --------------------------------------------------------------------------- #


def _prediction_codes(
    universe_group: pd.DataFrame,
    preds_group: pd.DataFrame,
    code_of: dict[str, int],
    n_classes: int,
    rates: list[int],
    seeds: list[int],
) -> dict[tuple[int, int], np.ndarray]:
    """Return the aligned prediction codes per ``(rate, seed)``.

    The coding is ``0..K-1`` for the group's classes, ``K`` for an uncovered
    window ("none") and ``K+1`` for a prediction of a label-set device outside
    the restricted universe.  The two non-class codes both behave like a miss in
    the confusion matrix (matching ``score_windows``), but only ``K`` counts as
    *uncovered*: ``K+1`` is a (wrong) prediction and stays covered.
    """
    none_code = n_classes
    other_code = n_classes + 1
    codes: dict[tuple[int, int], np.ndarray] = {}
    for rate in rates:
        for seed in seeds:
            subset = preds_group[(preds_group["rate"] == rate) & (preds_group["seed"] == seed)]
            merged = universe_group[["device", "bin"]].merge(
                subset[["device", "bin", "pred"]], on=["device", "bin"], how="left", sort=False
            )
            labels = merged["pred"].fillna(MISSING_LABEL).astype(str)

            def to_code(label: str) -> int:
                value = code_of.get(label)
                if value is not None:
                    return value
                return none_code if label == MISSING_LABEL else other_code

            codes[(rate, seed)] = np.fromiter(
                (to_code(label) for label in labels), dtype=np.int64, count=len(labels)
            )
    return codes


def _assert_universe_order(
    preds_group: pd.DataFrame,
    rates: list[int],
    seeds: list[int],
) -> None:
    """Assert the raw rows are in the same order for every ``(rate, seed)``.

    The order-B mask indexes the rate-1 codes against the rate-N codes row by
    row, so the group's parquet rows must list the same ``(device, bin)`` pairs in
    the same order for every rate and seed.  Checked against the reference rate;
    a no-op when the reference rate is absent (the decomposition is missing then).
    """
    if REFERENCE_RATE not in rates:
        return
    reference: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for seed in seeds:
        subset = preds_group[
            (preds_group["rate"] == REFERENCE_RATE) & (preds_group["seed"] == seed)
        ]
        reference[seed] = (
            subset["device"].astype(str).to_numpy(),
            subset["bin"].to_numpy(),
        )
    for rate in rates:
        if rate == REFERENCE_RATE:
            continue
        for seed in seeds:
            subset = preds_group[(preds_group["rate"] == rate) & (preds_group["seed"] == seed)]
            devices = subset["device"].astype(str).to_numpy()
            bins = subset["bin"].to_numpy()
            reference_devices, reference_bins = reference[seed]
            assert np.array_equal(devices, reference_devices) and np.array_equal(
                bins, reference_bins
            ), (
                f"rate {rate} seed {seed} rows are not in the same universe order as "
                f"rate {REFERENCE_RATE}; the order-B mask would be misaligned"
            )


def _masked_codes(
    codes_by_seed: dict[tuple[int, int], np.ndarray],
    none_code: int,
) -> dict[tuple[int, int], np.ndarray]:
    """Return the order-B codes ``F1_mask`` per ``(rate, seed)``.

    For ``(REFERENCE_RATE, seed)`` this is the identity (masking a "none" with
    "none").  For any other ``(rate, seed)`` every row the sampled prediction
    leaves empty is set to ``none`` in the reference (1:1) codes, while the other
    rows keep the reference prediction.  Returns an empty mapping when the
    reference rate is absent.
    """
    if REFERENCE_RATE not in {rate for rate, _ in codes_by_seed}:
        return {}
    masked: dict[tuple[int, int], np.ndarray] = {}
    for (rate, seed), codes in codes_by_seed.items():
        if rate == REFERENCE_RATE:
            masked[(rate, seed)] = codes
        else:
            reference = codes_by_seed[(REFERENCE_RATE, seed)]
            masked[(rate, seed)] = np.where(codes == none_code, none_code, reference).astype(
                np.int64
            )
    return masked


def compute_group(
    universe_group: pd.DataFrame,
    preds_group: pd.DataFrame,
    device_set: str,
    n_resamples: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Compute every metric and bootstrap CI for one sweep group.

    ``universe_group`` holds the group's ``(device, bin)`` rows after the
    device-set restriction; ``preds_group`` holds that group's predictions with
    ``rate, seed, device, bin, pred``.  One set of resample indices (stratified by
    device) is drawn and reused for every rate and seed, so gaps and losses are
    paired.  Returns the point estimates with CIs and, for the per-horizon set,
    the per-device rows.
    """
    classes = sorted(str(device) for device in universe_group["device"].unique())
    code_of = {device: index for index, device in enumerate(classes)}
    n_classes = len(classes)
    # Codes: 0..K-1 classes, K = "none" (uncovered), K+1 = a label-set device that
    # is outside this group's restricted universe (covered but not a class).
    n_codes = n_classes + 2
    true = np.asarray(universe_group["device"].map(code_of), dtype=np.int64)
    n_rows = true.size

    rates = sorted(int(rate) for rate in preds_group["rate"].unique())
    seeds = sorted(int(seed) for seed in preds_group["seed"].unique())
    _assert_universe_order(preds_group, rates, seeds)
    codes_by_seed = _prediction_codes(universe_group, preds_group, code_of, n_classes, rates, seeds)
    keys = list(codes_by_seed)
    masked_by_key = _masked_codes(codes_by_seed, n_classes)
    # Order A: every "none" is replaced by the 1:1 prediction of the same window (same
    # seed); the reference rate keeps its own codes.  Without a reference rate there is
    # nothing to fill with and F1_fill is NaN.
    fill_by_key = (
        {
            key: fill_missing(codes_by_seed[(REFERENCE_RATE, key[1])], codes_by_seed[key], n_classes)
            for key in keys
        }
        if REFERENCE_RATE in rates
        else {}
    )

    conf_main = {key: np.zeros((n_resamples, n_codes, n_codes)) for key in keys}
    conf_covered = {key: np.zeros((n_resamples, n_codes, n_codes)) for key in keys}
    conf_mask = {key: np.zeros((n_resamples, n_codes, n_codes)) for key in masked_by_key}
    conf_fill = {key: np.zeros((n_resamples, n_codes, n_codes)) for key in fill_by_key}
    for class_code in range(n_classes):
        idx = np.flatnonzero(true == class_code)
        n_d = idx.size
        if n_d == 0:
            continue
        weights = rng.multinomial(n_d, np.full(n_d, 1.0 / n_d), size=n_resamples)
        for key in keys:
            codes = codes_by_seed[key][idx]
            conf_main[key][:, class_code, :] += _aggregate_weights(weights, codes, n_codes)
            covered = codes != n_classes
            if covered.any():
                conf_covered[key][:, class_code, :] += _aggregate_weights(
                    weights[:, covered], codes[covered], n_codes
                )
            if key in masked_by_key:
                conf_mask[key][:, class_code, :] += _aggregate_weights(
                    weights, masked_by_key[key][idx], n_codes
                )
            if key in fill_by_key:
                conf_fill[key][:, class_code, :] += _aggregate_weights(
                    weights, fill_by_key[key][idx], n_codes
                )

    observed: dict[tuple[int, int], dict[str, Any]] = {}
    boot: dict[tuple[int, int], dict[str, np.ndarray]] = {}
    for key in keys:
        codes = codes_by_seed[key]
        covered = codes != n_classes
        confusion = _confusion_from_codes(true, codes, n_codes)
        observed[key] = {
            "F1": macro_f1_from_codes(true, codes, n_classes),
            "coverage": float(covered.mean()),
            "covered_F1": (
                macro_f1_from_codes(true[covered], codes[covered], n_classes, include_all=True)
                if covered.any()
                else 0.0
            ),
            "F1_fill": (
                macro_f1_from_codes(true, fill_by_key[key], n_classes)
                if key in fill_by_key
                else NAN
            ),
            "F1_mask": (
                macro_f1_from_codes(true, masked_by_key[key], n_classes)
                if key in masked_by_key
                else NAN
            ),
            "device_f1": _per_class_f1(confusion, n_classes),
            "device_recall": _per_class_recall(confusion, n_classes),
            "device_coverage": np.array(
                [float(covered[true == code].mean()) for code in range(n_classes)]
            ),
        }
        boot[key] = {
            "F1": _macro_f1_from_confusion(conf_main[key], n_classes),
            "coverage": conf_covered[key].sum(axis=(1, 2)) / n_rows,
            "covered_F1": _macro_f1_from_confusion(conf_covered[key], n_classes, include_all=True),
            "F1_fill": (
                _macro_f1_from_confusion(conf_fill[key], n_classes)
                if key in fill_by_key
                else np.full(n_resamples, NAN)
            ),
            "F1_mask": (
                _macro_f1_from_confusion(conf_mask[key], n_classes)
                if key in masked_by_key
                else np.full(n_resamples, NAN)
            ),
            "device_f1": _per_class_f1(conf_main[key], n_classes),
        }

    metrics: dict[int, dict[str, tuple[float, float, float]]] = {}
    for rate in rates:
        seed_keys = [key for key in keys if key[0] == rate]
        rate_metrics: dict[str, tuple[float, float, float]] = {}
        for name in METRIC_NAMES:
            point = float(np.mean([observed[key][name] for key in seed_keys]))
            resampled = np.mean([boot[key][name] for key in seed_keys], axis=0)
            lo, hi = (float(value) for value in np.percentile(resampled, PERCENTILES))
            rate_metrics[name] = (point, lo, hi)
        metrics[rate] = rate_metrics

    _add_decomposition(metrics, boot, keys, rates)

    if REFERENCE_RATE in rates and not np.isclose(metrics[REFERENCE_RATE]["coverage"][0], 1.0):
        warnings.warn(
            f"rate-{REFERENCE_RATE} coverage is {metrics[REFERENCE_RATE]['coverage'][0]:.4f}, "
            "expected 1.0; the decomposition assumes the reference is fully covered",
            stacklevel=2,
        )

    per_device: list[dict[str, Any]] = []
    if device_set == "per_horizon":
        for rate in rates:
            seed_keys = [key for key in keys if key[0] == rate]
            for class_code, device in enumerate(classes):
                f1_point = float(
                    np.mean([observed[key]["device_f1"][class_code] for key in seed_keys])
                )
                f1_resampled = np.mean(
                    [boot[key]["device_f1"][:, class_code] for key in seed_keys], axis=0
                )
                f1_lo, f1_hi = (float(value) for value in np.percentile(f1_resampled, PERCENTILES))
                per_device.append(
                    {
                        "device": device,
                        "rate": rate,
                        "n_windows": int((true == class_code).sum()),
                        "F1": f1_point,
                        "F1_lo": f1_lo,
                        "F1_hi": f1_hi,
                        "recall": float(
                            np.mean(
                                [observed[key]["device_recall"][class_code] for key in seed_keys]
                            )
                        ),
                        "coverage": float(
                            np.mean(
                                [observed[key]["device_coverage"][class_code] for key in seed_keys]
                            )
                        ),
                    }
                )

    return {
        "device_set": device_set,
        "classes": classes,
        "n_universe": n_rows,
        "n_classes": n_classes,
        "n_seeds": len(seeds),
        "rates": rates,
        "metrics": metrics,
        "per_device": per_device,
    }


def _add_decomposition(
    metrics: dict[int, dict[str, tuple[float, float, float]]],
    boot: dict[tuple[int, int], dict[str, np.ndarray]],
    keys: list[tuple[int, int]],
    rates: list[int],
) -> None:
    """Add the gap / loss decomposition to ``metrics`` in place.

    The reference is rate 1; the seed-averaged F1 / F1_fill / F1_mask arrays are
    combined per resample so the CI of every gap and loss is paired.  Both orders
    are stored (``_A`` / ``_B``) with their Shapley average (``_S``); the
    reported ``loss_empty`` / ``loss_misclass`` are order B.
    """
    if REFERENCE_RATE not in rates:
        for rate in rates:
            for name in DECOMP_NAMES:
                metrics[rate][name] = (NAN, NAN, NAN)
        return
    ref_point = metrics[REFERENCE_RATE]["F1"][0]
    ref_keys = [key for key in keys if key[0] == REFERENCE_RATE]
    ref_boot = np.mean([boot[key]["F1"] for key in ref_keys], axis=0)
    for rate in rates:
        seed_keys = [key for key in keys if key[0] == rate]
        f1_arr = np.mean([boot[key]["F1"] for key in seed_keys], axis=0)
        fill_arr = np.mean([boot[key]["F1_fill"] for key in seed_keys], axis=0)
        mask_arr = np.mean([boot[key]["F1_mask"] for key in seed_keys], axis=0)
        point = decompose(
            ref_point,
            metrics[rate]["F1"][0],
            metrics[rate]["F1_fill"][0],
            metrics[rate]["F1_mask"][0],
        )
        loss_empty_a = fill_arr - f1_arr
        loss_misclass_a = ref_boot - fill_arr
        loss_empty_b = ref_boot - mask_arr
        loss_misclass_b = mask_arr - f1_arr
        resampled = {
            "gap": ref_boot - f1_arr,
            "loss_empty_A": loss_empty_a,
            "loss_misclass_A": loss_misclass_a,
            "loss_empty_B": loss_empty_b,
            "loss_misclass_B": loss_misclass_b,
            "loss_empty": loss_empty_b,
            "loss_misclass": loss_misclass_b,
            "loss_empty_S": (loss_empty_a + loss_empty_b) / 2.0,
            "loss_misclass_S": (loss_misclass_a + loss_misclass_b) / 2.0,
        }
        for name in DECOMP_NAMES:
            lo, hi = (float(value) for value in np.percentile(resampled[name], PERCENTILES))
            metrics[rate][name] = (point[name], lo, hi)


def summary_rows_for_group(
    model: str,
    horizon: str,
    bin_minutes: int,
    group: dict[str, Any],
) -> list[dict[str, Any]]:
    """Turn one group's result into one summary row per rate."""
    rows: list[dict[str, Any]] = []
    for rate in group["rates"]:
        row: dict[str, Any] = {
            "model": model,
            "horizon": horizon,
            "bin_minutes": int(bin_minutes),
            "device_set": group["device_set"],
            "rate": int(rate),
            "n_universe": group["n_universe"],
            "n_classes": group["n_classes"],
            "n_seeds": group["n_seeds"],
        }
        for name in (*METRIC_NAMES, *DECOMP_NAMES):
            point, lo, hi = group["metrics"][rate][name]
            row[name] = point
            row[f"{name}_lo"] = lo
            row[f"{name}_hi"] = hi
        rows.append(row)
    return rows


def per_device_rows_for_group(
    model: str,
    horizon: str,
    bin_minutes: int,
    group: dict[str, Any],
) -> list[dict[str, Any]]:
    """Turn one group's per-device results into CSV rows."""
    rows: list[dict[str, Any]] = []
    for record in group["per_device"]:
        rows.append(
            {
                "model": model,
                "horizon": horizon,
                "bin_minutes": int(bin_minutes),
                **record,
            }
        )
    return rows


# --------------------------------------------------------------------------- #
# Writers
# --------------------------------------------------------------------------- #


def write_summary_csv(rows: list[dict[str, Any]], path: str) -> None:
    """Write the sweep summary CSV with the fixed column order."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=SUMMARY_COLUMNS).to_csv(path, index=False)


def write_per_device_csv(rows: list[dict[str, Any]], path: str) -> None:
    """Write the per-device CSV with the fixed column order."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=PER_DEVICE_COLUMNS).to_csv(path, index=False)


def _rate_color(rate: int, rates: list[int]) -> Any:
    """Return a consistent colour for a rate across figures."""
    position = rates.index(rate) / max(len(rates) - 1, 1)
    return _RATE_CMAP(position)


def write_f1_vs_T_figure(
    summary: pd.DataFrame,
    model: str,
    horizons: list[str],
    path: str,
) -> None:
    """Plot window macro-F1 and coverage against T for the figure horizons.

    Top row: macro-F1 with the bootstrap CI, one line per rate.  Bottom row:
    coverage with the bootstrap CI.  The x-axis is the window length in minutes
    on a log scale with ticks at 1, 2, 5, 10, 30, 60.
    """
    subset = summary[(summary["model"] == model) & (summary["device_set"] == "per_horizon")]
    present = [horizon for horizon in order_horizons(horizons) if horizon in set(subset["horizon"])]
    if not present:
        raise ValueError(f"no per_horizon rows for model {model!r}")
    rates = sorted(int(rate) for rate in subset["rate"].unique())
    bins = sorted(int(value) for value in subset["bin_minutes"].unique())
    ticks = [tick for tick in (1, 2, 5, 10, 30, 60) if tick in bins]

    fig, axes = plt.subplots(2, len(present), figsize=(4.8 * len(present), 7.0), squeeze=False)
    for column, horizon in enumerate(present):
        ax_f1, ax_cov = axes[0][column], axes[1][column]
        for rate in rates:
            rows = subset[(subset["horizon"] == horizon) & (subset["rate"] == rate)].sort_values(
                "bin_minutes"
            )
            if rows.empty:
                continue
            color = _rate_color(rate, rates)
            xs = rows["bin_minutes"].to_numpy()
            ys = rows["F1"].to_numpy()
            ax_f1.errorbar(
                xs,
                ys,
                yerr=np.vstack([ys - rows["F1_lo"].to_numpy(), rows["F1_hi"].to_numpy() - ys]),
                marker="o",
                markersize=4,
                capsize=3,
                color=color,
                label=f"1:{rate}",
            )
            cov = rows["coverage"].to_numpy()
            ax_cov.errorbar(
                xs,
                cov,
                yerr=np.vstack(
                    [cov - rows["coverage_lo"].to_numpy(), rows["coverage_hi"].to_numpy() - cov]
                ),
                marker="s",
                markersize=4,
                capsize=3,
                color=color,
            )
        for axis in (ax_f1, ax_cov):
            axis.set_xscale("log")
            axis.set_xticks(ticks)
            axis.set_xticklabels([str(tick) for tick in ticks])
            axis.set_ylim(-0.02, 1.02)
            axis.axhline(0.0, color="grey", linewidth=0.5)
        ax_f1.set_title(horizon_label(horizon))
        ax_cov.set_xlabel("window length T (minutes)")
        if column == 0:
            ax_f1.set_ylabel("window macro-F1 (missed = wrong)")
            ax_cov.set_ylabel("coverage")
            ax_f1.legend(fontsize=8)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_decomposition_figure(
    summary: pd.DataFrame,
    model: str,
    horizon: str,
    rates: list[int],
    path: str,
) -> None:
    """Stack the empty-window and misclassification losses for each (rate, T)."""
    subset = summary[
        (summary["model"] == model)
        & (summary["device_set"] == "per_horizon")
        & (summary["horizon"] == horizon)
    ]
    present_rates = [rate for rate in rates if rate in set(subset["rate"])]
    if not present_rates:
        raise ValueError(f"no rows for decomposition rates {rates} at {horizon!r}")
    bins = sorted(int(value) for value in subset["bin_minutes"].unique())
    positions = np.arange(len(bins))
    width = 0.8 / len(present_rates)

    fig, ax = plt.subplots(figsize=(1.1 * len(bins) + 3.0, 4.6))
    for index, rate in enumerate(present_rates):
        rows = subset[subset["rate"] == rate].set_index("bin_minutes")
        offset = (index - (len(present_rates) - 1) / 2.0) * width
        xs = positions + offset
        empty = np.array([rows.loc[value, "loss_empty"] for value in bins])
        misclass = np.array([rows.loc[value, "loss_misclass"] for value in bins])
        color = _rate_color(rate, present_rates)
        ax.bar(xs, empty, width, color=color, label=f"1:{rate}")
        ax.bar(xs, misclass, width, bottom=empty, color=color, alpha=0.45)
        gap_lo = np.array([rows.loc[value, "gap_lo"] for value in bins])
        gap_hi = np.array([rows.loc[value, "gap_hi"] for value in bins])
        total = empty + misclass
        ax.errorbar(
            xs,
            total,
            yerr=np.vstack([total - gap_lo, gap_hi - total]),
            fmt="none",
            ecolor="black",
            elinewidth=0.8,
            capsize=3,
        )
    ax.set_xticks(positions)
    ax.set_xticklabels([str(value) for value in bins])
    ax.set_xlabel("window length T (minutes)")
    ax.set_ylabel("macro-F1 gap vs 1:1")
    ax.set_title(f"{_MODEL_LABELS.get(model, model)} window loss at {horizon_label(horizon)}")
    total_patch = plt.Rectangle((0, 0), 1, 1, color="grey")
    light_patch = plt.Rectangle((0, 0), 1, 1, color="grey", alpha=0.45)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        [*handles, total_patch, light_patch],
        [*labels, "loss (empty windows)", "loss (misclassification)"],
        fontsize=8,
    )
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_heatmap_figure(
    summary: pd.DataFrame,
    model: str,
    bin_minutes: int,
    path: str,
) -> None:
    """Heatmap of macro-F1 (horizon rows x rate columns) with CI cell text."""
    subset = summary[
        (summary["model"] == model)
        & (summary["device_set"] == "per_horizon")
        & (summary["bin_minutes"] == bin_minutes)
    ]
    if subset.empty:
        raise ValueError(f"no rows for model {model!r} at T={bin_minutes}")
    horizons = order_horizons(sorted(set(subset["horizon"])))
    rates = sorted(int(rate) for rate in subset["rate"].unique())
    values = np.full((len(horizons), len(rates)), np.nan)
    for row_index, horizon in enumerate(horizons):
        for column, rate in enumerate(rates):
            match = subset[(subset["horizon"] == horizon) & (subset["rate"] == rate)]
            if not match.empty:
                values[row_index, column] = float(match["F1"].iloc[0])

    fig, ax = plt.subplots(figsize=(1.4 * len(rates) + 2.0, 0.9 * len(horizons) + 2.0))
    image = ax.imshow(values, cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(rates)))
    ax.set_xticklabels([f"1:{rate}" for rate in rates])
    ax.set_yticks(range(len(horizons)))
    ax.set_yticklabels([horizon_label(horizon) for horizon in horizons])
    ax.set_title(f"{_MODEL_LABELS.get(model, model)}: F1 at T={bin_minutes} min (per_horizon)")
    for row_index, horizon in enumerate(horizons):
        for column, rate in enumerate(rates):
            match = subset[(subset["horizon"] == horizon) & (subset["rate"] == rate)]
            if match.empty:
                continue
            value = float(match["F1"].iloc[0])
            lo = float(match["F1_lo"].iloc[0])
            hi = float(match["F1_hi"].iloc[0])
            ax.text(
                column,
                row_index,
                f"{value:.3f}\n[{lo:.3f}, {hi:.3f}]",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if value < 0.5 else "black",
            )
    fig.colorbar(image, ax=ax, label="window macro-F1")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _fmt(value: Any, digits: int = 4) -> str:
    """Format one value to a fixed number of decimals, ``-`` when missing."""
    if value is None or pd.isna(value):
        return "-"
    return f"{float(value):.{digits}f}"


def _fmt_ci(point: Any, lo: Any, hi: Any, digits: int = 3) -> str:
    """Format ``point [lo, hi]``, or just the point when the CI is missing."""
    if point is None or pd.isna(point):
        return "-"
    if lo is None or hi is None or pd.isna(lo) or pd.isna(hi):
        return _fmt(point, digits)
    return f"{float(point):.{digits}f} [{float(lo):.{digits}f}, {float(hi):.{digits}f}]"


def _md_table(header: list[str], rows: list[list[str]]) -> str:
    """Render a list of string rows as a Markdown table."""
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def _metric_table(
    summary: pd.DataFrame,
    model: str,
    horizon: str,
    device_set: str,
) -> list[str]:
    """Return the T x rate metric table for one (model, horizon, device set)."""
    subset = summary[
        (summary["model"] == model)
        & (summary["horizon"] == horizon)
        & (summary["device_set"] == device_set)
    ]
    if subset.empty:
        return ["-", ""]
    header = [
        "T (min)",
        "rate",
        "F1 [95% CI]",
        "coverage [95% CI]",
        "covered F1",
        "gap",
        "loss_empty",
        "loss_misclass",
    ]
    rows = []
    for _, row in subset.sort_values(["bin_minutes", "rate"]).iterrows():
        rows.append(
            [
                str(int(row["bin_minutes"])),
                f"1:{int(row['rate'])}",
                _fmt_ci(row["F1"], row["F1_lo"], row["F1_hi"]),
                _fmt_ci(row["coverage"], row["coverage_lo"], row["coverage_hi"]),
                _fmt(row["covered_F1"]),
                _fmt_ci(row["gap"], row["gap_lo"], row["gap_hi"]),
                _fmt_ci(row["loss_empty"], row["loss_empty_lo"], row["loss_empty_hi"]),
                _fmt_ci(row["loss_misclass"], row["loss_misclass_lo"], row["loss_misclass_hi"]),
            ]
        )
    return [_md_table(header, rows), ""]


def _order_table(
    summary: pd.DataFrame,
    model: str,
    horizon: str,
    device_set: str,
) -> list[str]:
    """T x rate table of the order-A parts and the Shapley averages.

    Order B is the main decomposition in (a) and (c); this appendix keeps the
    other two orders visible (``_A`` and ``_S`` columns of summary.csv).
    """
    subset = summary[
        (summary["model"] == model)
        & (summary["horizon"] == horizon)
        & (summary["device_set"] == device_set)
    ]
    if subset.empty:
        return ["-", ""]
    header = [
        "T (min)",
        "rate",
        "loss_empty_A",
        "loss_misclass_A",
        "loss_empty_S (Shapley)",
        "loss_misclass_S (Shapley)",
    ]
    rows = []
    for _, row in subset.sort_values(["bin_minutes", "rate"]).iterrows():
        rows.append(
            [
                str(int(row["bin_minutes"])),
                f"1:{int(row['rate'])}",
                _fmt(row["loss_empty_A"]),
                _fmt(row["loss_misclass_A"]),
                _fmt(row["loss_empty_S"]),
                _fmt(row["loss_misclass_S"]),
            ]
        )
    return [_md_table(header, rows), ""]


def write_report(
    summary: pd.DataFrame,
    per_device: pd.DataFrame,
    config: dict[str, Any],
    path: str,
    figure_rel: dict[str, str],
) -> None:
    """Write the markdown report (method + the requested tables + figure links)."""
    main_model = str(config["main_model"])
    main_bin = int(config["main_bin"])
    main_horizon = str(config["main_horizon"])
    models = sorted(set(summary["model"]))
    horizons = order_horizons(sorted(set(summary["horizon"])))
    rates_cfg = int(config["bootstrap"]["n_resamples"])
    seed_cfg = int(config["bootstrap"]["seed"])

    lines: list[str] = ["# Window-length sweep report (Task K-b)", "", "## Method", ""]
    lines += [
        "- **Universe.** Every rate is scored on the fixed 1:1 reference universe of its "
        "(horizon, window length): one row per device x window. A window with no prediction "
        "is labelled `none` and counts as a miss for its device.",
        "- **Group.** A group is `(model, horizon, T, device_set)`. The rows are restricted "
        "with `in_per_horizon` (the devices found in that horizon week) or `in_core` (the "
        "devices present in every week); the classes are the devices still present after the "
        "restriction. `none` is never a class.",
        "- **F1.** Macro-F1 over the group's classes, `missed = wrong`.",
        "- **Coverage.** Share of the group's windows with `pred != none`.",
        "- **Covered F1.** Macro-F1 over the covered windows only, same classes (0 when none "
        "is covered).",
        "- **F1 (filled).** Macro-F1 after replacing every `none` with the 1:1 prediction of "
        "the same window, so only the sampled-rate classifier's own errors remain.",
        "- **F1 (masked).** Macro-F1 of the 1:1 predictions after labelling `none` every "
        "window the rate's prediction leaves empty: the coverage loss measured with the "
        "1:1 classifier, with its errors left in place.",
        "- **Decomposition.** The gap `gap = F1(1:1) - F1(rate)` splits into an empty-window "
        "loss and a misclassification loss. The two effects interact, so the split depends "
        "on the order in which they are removed and both orders are reported. Order A fills "
        "the empty windows with the 1:1 predictions first: `loss_misclass_A = F1(1:1) - "
        "F1_fill(rate)` and `loss_empty_A = F1_fill(rate) - F1(rate)`. Order B removes the "
        "coverage first, using the 1:1 classifier: `loss_empty_B = F1(1:1) - F1_mask(rate)` "
        "and `loss_misclass_B = F1_mask(rate) - F1(rate)`. Before the Deep Review `F1_fill` "
        "used the true device, which handed the empty windows a perfect answer; the 1:1 fill "
        "does not. Order B "
        "can dip slightly below 0 under macro-F1 (masking a wrong 1:1 prediction also "
        "removes a false positive), but on this data only by a few thousandths, and it reads "
        "as a coverage loss followed by an extra misclassification loss. Order B is the main "
        "one by meaning: `loss_empty` is the loss caused by **emptiness with the classifier "
        "held fixed** -- the 1:1 classifier's own predictions, with the windows the sampled "
        "rate leaves empty set to `none` -- and the rest (`loss_misclass`) is the extra "
        "misclassification of the sampled-rate classifier. The reported "
        "`loss_empty` and "
        "`loss_misclass` are **order B**; order A and the Shapley average `(A + B) / 2` "
        "(`_S` columns in summary.csv) are kept as sensitivity values. Every order satisfies "
        "`gap = loss_empty + loss_misclass` exactly. At 1:1 coverage "
        "is 1 and every loss is 0.",
        f"- **Bootstrap.** B = {rates_cfg} device-stratified resamples per group "
        f"(seed {seed_cfg}), drawn once and reused for every rate and seed of the group "
        "(paired). Point estimates are means over seeds; the CI is the 2.5 / 97.5 percentile "
        "of the per-resample seed-averaged metric.",
        "",
        "## (a) Main model, per_horizon, main horizon",
        "",
        f"`{main_model}`, `{horizon_label(main_horizon)}`, per-horizon device set. "
        "One row per (T, rate).",
        "",
    ]
    lines += _metric_table(summary, main_model, main_horizon, "per_horizon")

    lines += [f"## (b) Heatmap numbers (per_horizon, T = {main_bin} min)", ""]
    for model in models:
        subset = summary[
            (summary["model"] == model)
            & (summary["device_set"] == "per_horizon")
            & (summary["bin_minutes"] == main_bin)
        ]
        if subset.empty:
            continue
        rates = sorted(int(rate) for rate in subset["rate"].unique())
        header = ["horizon"] + [f"1:{rate}" for rate in rates]
        rows = []
        for horizon in order_horizons(sorted(set(subset["horizon"]))):
            cells = [horizon_label(horizon)]
            for rate in rates:
                match = subset[(subset["horizon"] == horizon) & (subset["rate"] == rate)]
                if match.empty:
                    cells.append("-")
                else:
                    row = match.iloc[0]
                    cells.append(_fmt_ci(row["F1"], row["F1_lo"], row["F1_hi"]))
            rows.append(cells)
        lines += [f"### {_MODEL_LABELS.get(model, model)}", "", _md_table(header, rows), ""]

    lines += ["## (c) Core device set (main model)", ""]
    for horizon in [name for name in ["plus0", "test_latest"] if name in horizons]:
        lines += [f"### {horizon_label(horizon)} (core)", ""]
        lines += _metric_table(summary, main_model, horizon, "core")

    lines += ["## (d) Per-device table", ""]
    lines += [
        f"`{main_model}`, `{horizon_label(main_horizon)}`, T = {main_bin} min, rate 1:100, "
        "per-horizon device set. F1 is the one-vs-rest F1 of the device's class.",
        "",
    ]
    subset = per_device[
        (per_device["model"] == main_model)
        & (per_device["horizon"] == main_horizon)
        & (per_device["bin_minutes"] == main_bin)
        & (per_device["rate"] == 100)
    ]
    if subset.empty:
        lines += ["-", ""]
    else:
        header = ["device", "n_windows", "F1 [95% CI]", "recall", "coverage"]
        rows = [
            [
                str(row["device"]),
                str(int(row["n_windows"])),
                _fmt_ci(row["F1"], row["F1_lo"], row["F1_hi"]),
                _fmt(row["recall"]),
                _fmt(row["coverage"]),
            ]
            for _, row in subset.sort_values("device").iterrows()
        ]
        lines += [_md_table(header, rows), ""]

    lines += ["## (e) Figures", ""]
    for name in ("f1_vs_T", "decomposition", "heatmap"):
        if name in figure_rel:
            lines += [f"![{name}]({figure_rel[name]})", ""]

    lines += [
        "## Appendix: other decomposition orders",
        "",
        "Order B is the main decomposition in (a) and (c) (the loss caused by emptiness "
        "with the 1:1 classifier held fixed, then the extra misclassification of the "
        f"sampled-rate classifier). This appendix reports the other two orders for "
        f"`{main_model}` at `{horizon_label(main_horizon)}` (per-horizon device set): "
        "order A (`loss_empty_A`, `loss_misclass_A`, the empty windows filled with the "
        "1:1 predictions first) and the Shapley average `(A + B) / 2` (`_S`).",
        "",
    ]
    lines += _order_table(summary, main_model, main_horizon, "per_horizon")

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(str(line) for line in lines) + "\n", encoding="utf-8")
