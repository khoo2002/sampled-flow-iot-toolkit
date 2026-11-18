"""Round 5 (R5-3): anytime macro-F1, its AUC over log time, and the paired bootstrap.

Everything here works on the per-episode dumps written by
``scripts/run_round5_episodes.py`` / ``scripts/run_round5_long.py``
(``iotdrift.eval.round5.assemble_dump``): one row per (seed, episode, method,
param) with the final decision and the anytime decisions ``pred_at_<t>``.

* Anytime F1(t): macro-F1 of ``pred_at_<t>``, defined exactly as
  ``iotdrift.eval.accumulators.score_labels`` (classes = the devices present in
  the episodes and in the label set; ``"none"`` and labels outside those classes
  only lower recall).
* AUC: trapezoid of F1(t) over ``ln t``, divided by ``ln t_max - ln t_min``, so a
  perfect method scores 1.
* Bootstrap: episodes are resampled within device
  (``iotdrift.eval.sweep_report.draw_stratified_weights``); the same weights are
  used for every curve and seed of a resample, so differences are paired.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import sparse

from iotdrift.eval.accumulate import monotone_envelope, reached_x


def auc_log(budgets: Sequence[float], f1: np.ndarray) -> np.ndarray:
    """Normalised area under F1(t) over ``ln t``.

    ``f1`` has the budgets on its LAST axis, so a ``(B, n_budgets)`` stack gives
    ``B`` AUCs.  A constant curve ``c`` has AUC ``c``.
    """
    x = np.log(np.asarray(budgets, dtype=float))
    f1 = np.asarray(f1, dtype=float)
    widths = np.diff(x)
    area = ((f1[..., 1:] + f1[..., :-1]) / 2.0 * widths).sum(axis=-1)
    return area / (x[-1] - x[0])


class F1Scorer:
    """Weighted macro-F1 of many prediction vectors against one fixed truth.

    ``y_true`` / ``label_set`` fix the classes as ``score_labels`` does.  Each
    call to :meth:`score` takes one prediction vector and returns the macro-F1
    at unit weights (a float) and, when ``weights`` (``(B, n)``) was given, the
    macro-F1 of every resample (``(B,)``).
    """

    def __init__(
        self,
        y_true: np.ndarray,
        label_set: Sequence[str],
        weights: np.ndarray | None = None,
    ) -> None:
        y_true = np.asarray(y_true, dtype=object)
        self.classes = sorted(set(y_true.tolist()) & {str(c) for c in label_set})
        self.code = {label: i for i, label in enumerate(self.classes)}
        self.k = len(self.classes)
        self.n = len(y_true)
        # Truth outside the classes cannot happen with the dumps (every device is in
        # the label set); code it -1 so it never matches a prediction.
        self.y = np.array([self.code.get(str(v), -1) for v in y_true], dtype=np.int64)
        self.weights = None if weights is None else np.asarray(weights, dtype=np.float64)
        ones = np.ones(self.n)
        self.support = self._sum(self.y, ones)
        self.support_boot = None if self.weights is None else self._sum_boot(self.y, ones)

    def _onehot(self, codes: np.ndarray, mask: np.ndarray) -> sparse.csr_matrix:
        rows = np.flatnonzero(mask & (codes >= 0))
        return sparse.csr_matrix((np.ones(rows.size), (rows, codes[rows])), shape=(self.n, self.k))

    def _sum(self, codes: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Per-class count of the rows in ``mask`` (unit weights)."""
        sel = (mask > 0) & (codes >= 0)
        return np.bincount(codes[sel], minlength=self.k).astype(np.float64)

    def _sum_boot(self, codes: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Per-class weighted count for every resample, ``(B, k)``."""
        onehot = self._onehot(codes, mask > 0)
        return np.asarray((onehot.T @ self.weights.T).T)

    def encode(self, y_pred: np.ndarray) -> np.ndarray:
        """Prediction codes; ``"none"`` and labels outside the classes are -1."""
        return np.array([self.code.get(str(v), -1) for v in np.asarray(y_pred, dtype=object)])

    @staticmethod
    def _macro(tp: np.ndarray, fp: np.ndarray, support: np.ndarray) -> np.ndarray:
        # 2tp + fp + fn = tp + fp + support
        denom = tp + fp + support
        with np.errstate(invalid="ignore", divide="ignore"):
            f1 = np.where(denom > 0, 2.0 * tp / denom, 0.0)
        return f1.mean(axis=-1)

    def score(self, y_pred: np.ndarray) -> tuple[float, np.ndarray | None]:
        """Macro-F1 at unit weights and per resample (``None`` without weights)."""
        if self.k == 0:
            return 0.0, None if self.weights is None else np.zeros(len(self.weights))
        p = self.encode(y_pred)
        correct = (p == self.y) & (p >= 0)
        wrong = (p != self.y) & (p >= 0)
        point = float(self._macro(self._sum(p, correct), self._sum(p, wrong), self.support))
        if self.weights is None:
            return point, None
        boot = self._macro(self._sum_boot(p, correct), self._sum_boot(p, wrong), self.support_boot)
        return point, boot


def t_fixed(budgets: Sequence[float], curve: Sequence[float], target: float) -> float | None:
    """Time to target on a fixed-budget curve (``reached_x``, log interpolation)."""
    return reached_x(np.asarray(budgets, dtype=float), np.asarray(curve, dtype=float), target)


def t_family(times: Sequence[float], f1: Sequence[float], target: float) -> float | None:
    """Time to target for an adaptive family (monotone envelope, then ``reached_x``)."""
    env_x, env_y = monotone_envelope(np.asarray(times, dtype=float), np.asarray(f1, dtype=float))
    return reached_x(env_x, env_y, target)
