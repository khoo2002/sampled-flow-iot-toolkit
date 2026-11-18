"""Flow-level probability calibration for the evidence-accumulation test.

Random Forest probabilities are over-confident and often exactly zero, so two
cheap row-wise fixes are applied before any score is accumulated:

* :func:`smooth` adds a small floor so that ``log(p)`` is always finite;
* :func:`fit_temperature` fits one temperature ``tau`` on the validation day.

Every function treats a row as one flow and the columns in the label-set order
the caller passes in, so it lines up with ``aligned_proba``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar


def smooth(p: np.ndarray, eps: float) -> np.ndarray:
    """Return ``(p + eps) / (1 + K*eps)``.

    ``K`` is the number of classes (``p.shape[1]``).  Adding the floor and
    renormalising keeps every row summing to 1 and removes exact zeros, so the
    logarithms used by the Bayesian and SPRT scores never hit ``-inf``.
    """
    p = np.asarray(p, dtype=float)
    k = p.shape[1]
    return (p + float(eps)) / (1.0 + k * float(eps))


def apply_temperature(p: np.ndarray, tau: float) -> np.ndarray:
    """Row-wise temperature scaling, ``softmax(log(p) / tau)``.

    ``tau == 1`` is the identity on any strictly positive matrix, so it is the
    "raw" calibration.
    """
    p = np.asarray(p, dtype=float)
    logits = np.log(p) / float(tau)
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def nll(p: np.ndarray, y_idx: np.ndarray) -> float:
    """Mean negative log-likelihood of the true class (column ``y_idx``)."""
    p = np.asarray(p, dtype=float)
    y_idx = np.asarray(y_idx, dtype=int)
    picked = np.clip(p[np.arange(len(y_idx)), y_idx], 1e-12, None)
    return float(-np.mean(np.log(picked)))


def fit_temperature(p_val: np.ndarray, y_val_idx: np.ndarray, bounds: Any) -> float:
    """Fit ``tau`` on validation rows by minimising the mean NLL.

    The one-dimensional search runs on ``log(tau)`` (bounded) so both ends of
    ``bounds`` are reachable, and returns ``exp(best log tau)``.
    """
    p_val = np.asarray(p_val, dtype=float)
    y_val_idx = np.asarray(y_val_idx, dtype=int)
    lo, hi = float(bounds[0]), float(bounds[1])

    def objective(log_tau: float) -> float:
        return nll(apply_temperature(p_val, float(np.exp(log_tau))), y_val_idx)

    result = minimize_scalar(objective, bounds=(np.log(lo), np.log(hi)), method="bounded")
    return float(np.exp(result.x))


def ece(p: np.ndarray, y_idx: np.ndarray, n_bins: int) -> tuple[float, list[dict[str, float]]]:
    """Top-label ECE with ``n_bins`` equal-width confidence bins.

    Returns ``(ece, bins)`` where each bin is ``{"conf", "acc", "count"}`` for
    the reliability diagram.  Empty bins keep conf/acc 0 and never contribute.
    """
    p = np.asarray(p, dtype=float)
    y_idx = np.asarray(y_idx, dtype=int)
    n = len(y_idx)
    conf = p.max(axis=1)
    correct = (p.argmax(axis=1) == y_idx).astype(float)

    # Interior edges split [0, 1] into n_bins equal-width bins; confidence 1.0
    # lands in the last bin.
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    which = np.clip(np.digitize(conf, edges[1:-1], right=False), 0, int(n_bins) - 1)

    bins: list[dict[str, float]] = []
    total = 0.0
    for index in range(int(n_bins)):
        mask = which == index
        count = int(mask.sum())
        mean_conf = float(conf[mask].mean()) if count else 0.0
        acc = float(correct[mask].mean()) if count else 0.0
        if n:
            total += count / n * abs(acc - mean_conf)
        bins.append({"conf": mean_conf, "acc": acc, "count": count})
    return float(total), bins
