"""Task O: compact learned accumulator (GRU) over per-minute episode features.

A CPU-only, < 100k-parameter GRU reads one feature vector per minute of an
episode and is applied causally: the output after step ``t - 1`` is the decision
for budget ``t`` minutes.  Every episode follows the Task L convention (export
timing, a step every minute, a cap of 240 steps); empty steps are real inputs,
never skipped.

The per-step feature vector has ``2K + 3`` entries for ``K`` label-set classes:

* the mean and the max of the device's flow-probability vectors in the step
  (zeros when the step is empty) -- ``2K``;
* ``log1p`` of the flow count in the step -- 1;
* an empty flag (1 when the step holds no flow) -- 1;
* ``log1p`` of the minutes since the last non-empty step (0 before the first
  flow, capped at the cap) -- 1.

:func:`step_features` is pure numpy; :func:`train_gru` fits the module with
sampling augmentation (the union of several rates, mixed in every batch) and
early stopping on a time-ordered validation slice; :func:`predict_budgets` and
:func:`predict_adaptive` turn the causal outputs into Task L decisions;
:func:`time_per_step` measures single-step CPU inference.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

CAP_MINUTES = 240
STEP_MS = 60_000
NONE_LABEL = "none"
DEFAULT_HIDDEN = 64
CPU_THREADS = 4


# --------------------------------------------------------------------------- #
# Features
# --------------------------------------------------------------------------- #
def step_features(
    episodes,
    flow_index: dict[str, tuple[np.ndarray, np.ndarray]],
    proba: np.ndarray,
    cap_minutes: int = CAP_MINUTES,
    step_ms: int = STEP_MS,
) -> np.ndarray:
    """Build the ``[n_episodes, cap, 2K + 3]`` feature tensor (pure numpy).

    ``episodes`` has ``device`` and ``start_ms`` columns.  ``flow_index`` maps a
    device to its sorted availability times (ms) and the aligned positional rows
    into ``proba`` (see :func:`iotdrift.eval.accumulators.episode_flow_index`).
    Step ``k`` covers ``avail_ms`` in ``[s + k * step_ms, s + (k + 1) * step_ms)``;
    a flow at ``avail_ms = s + step_ms`` therefore lands in step 1.
    """
    proba = np.asarray(proba, dtype=float)
    cap = int(cap_minutes)
    k = proba.shape[1]
    n = len(episodes)
    feat = np.zeros((n, cap, 2 * k + 3), dtype=np.float32)
    if n == 0:
        return feat
    devices = episodes["device"].to_numpy(dtype=object)
    starts = episodes["start_ms"].to_numpy(dtype="int64")
    empty = (np.zeros(0, dtype="int64"), np.zeros(0, dtype="int64"))
    span = cap * int(step_ms)
    for i in range(n):
        times, rows = flow_index.get(str(devices[i]), empty)
        s = int(starts[i])
        j0 = int(np.searchsorted(times, s, side="left"))
        j1 = int(np.searchsorted(times, s + span, side="left"))
        if j1 <= j0:
            # The whole episode is empty: the empty flag stays 1 on every step.
            feat[i, :, 2 * k + 1] = 1.0
            continue
        steps = ((times[j0:j1] - s) // int(step_ms)).astype("int64")
        values = proba[rows[j0:j1]]
        counts = np.bincount(steps, minlength=cap)[:cap]
        sums = np.zeros((cap, k), dtype=float)
        maxs = np.zeros((cap, k), dtype=float)
        np.add.at(sums, steps, values)
        np.maximum.at(maxs, steps, values)
        nonempty = counts > 0
        # Mean per step; empty steps keep 0 (the flag already marks them).
        mean = np.divide(sums, counts[:, None], out=np.zeros_like(sums), where=counts[:, None] > 0)
        feat[i, :, :k] = mean
        feat[i, :, k : 2 * k] = maxs
        feat[i, :, 2 * k] = np.log1p(counts)
        feat[i, :, 2 * k + 1] = (~nonempty).astype(float)
        feat[i, :, 2 * k + 2] = np.log1p(_minutes_since_last(nonempty, cap))
    return feat


def _minutes_since_last(nonempty: np.ndarray, cap: int) -> np.ndarray:
    """Minutes since the last non-empty step, 0 before the first flow."""
    gap = np.zeros(cap, dtype=float)
    last = -1
    for step in range(cap):
        if nonempty[step]:
            last = step
        elif last >= 0:
            gap[step] = float(min(step - last, cap))
    return gap


def _seen_mask(features: np.ndarray) -> np.ndarray:
    """``[n, cap]`` bool: a flow has been seen at or before each step."""
    k = (features.shape[2] - 3) // 2
    nonempty = features[:, :, 2 * k + 1] == 0.0
    return np.cumsum(nonempty, axis=1) > 0


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class GruAccumulator(nn.Module):
    """One-layer GRU plus a linear head to ``n_classes`` classes (causal)."""

    def __init__(self, input_size: int, n_classes: int, hidden: int = DEFAULT_HIDDEN) -> None:
        super().__init__()
        self.gru = nn.GRU(int(input_size), int(hidden), num_layers=1, batch_first=True)
        self.head = nn.Linear(int(hidden), int(n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return ``[batch, steps, n_classes]`` logits, left to right."""
        out, _ = self.gru(x)
        return self.head(out)


def count_parameters(model: nn.Module) -> int:
    """Number of trainable scalar parameters."""
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def _masked_ce(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Cross-entropy averaged over the positions where ``mask`` is true."""
    batch, steps, classes = logits.shape
    flat = logits.reshape(-1, classes)
    target = targets[:, None].expand(batch, steps).reshape(-1)
    weight = mask.reshape(-1).float()
    loss = F.cross_entropy(flat, target, reduction="none")
    return (loss * weight).sum() / weight.sum().clamp(min=1.0)


def _batch_loss(model: nn.Module, x: torch.Tensor, y: torch.Tensor, batch: int) -> float:
    """Mean masked cross-entropy over ``x`` in forward-only batches."""
    model.eval()
    total = 0.0
    seen = 0
    with torch.no_grad():
        for start in range(0, len(x), batch):
            xb = x[start : start + batch]
            yb = y[start : start + batch]
            mask = torch.as_tensor(_seen_mask(xb.numpy()))
            loss = _masked_ce(model(xb), yb, mask)
            total += float(loss) * len(xb)
            seen += len(xb)
    return total / max(seen, 1)


def train_gru(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    n_classes: int,
    seed: int,
    hidden: int = DEFAULT_HIDDEN,
    lr: float = 1e-3,
    batch: int = 64,
    max_epochs: int = 30,
    patience: int = 4,
    threads: int = CPU_THREADS,
) -> tuple[GruAccumulator, list[tuple[int, float, float]]]:
    """Fit the GRU with early stopping; return the model and the epoch history.

    ``x_train``/``y_train`` are the union of the augmented sequences (already
    stacked, so shuffling mixes the rates in every batch); ``x_val``/``y_val``
    the time-ordered validation slice.  The loss is the cross-entropy averaged
    over the steps after the first seen flow.  The best validation state is
    restored before returning; the history is ``[(epoch, train_loss, val_loss)]``.
    """
    torch.set_num_threads(int(threads))
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    input_size = int(x_train.shape[2])
    model = GruAccumulator(input_size, int(n_classes), hidden=hidden)
    optimiser = torch.optim.Adam(model.parameters(), lr=float(lr))
    rng = np.random.default_rng(int(seed))

    x_t = torch.as_tensor(x_train, dtype=torch.float32)
    y_t = torch.as_tensor(y_train, dtype=torch.long)
    x_v = torch.as_tensor(x_val, dtype=torch.float32)
    y_v = torch.as_tensor(y_val, dtype=torch.long)

    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    history: list[tuple[int, float, float]] = []
    stale = 0
    for epoch in range(1, int(max_epochs) + 1):
        model.train()
        order = rng.permutation(len(x_t))
        total = 0.0
        for start in range(0, len(order), int(batch)):
            index = order[start : start + int(batch)]
            xb = x_t[index]
            yb = y_t[index]
            mask = torch.as_tensor(_seen_mask(xb.numpy()))
            optimiser.zero_grad()
            loss = _masked_ce(model(xb), yb, mask)
            loss.backward()
            optimiser.step()
            total += float(loss.detach()) * len(index)
        train_loss = total / max(len(x_t), 1)
        val_loss = _batch_loss(model, x_v, y_v, int(batch))
        history.append((epoch, train_loss, val_loss))
        if val_loss < best_loss - 1e-6:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= int(patience):
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, history


# --------------------------------------------------------------------------- #
# Prediction
# --------------------------------------------------------------------------- #
def _logits(model: nn.Module, features: np.ndarray, batch: int = 256) -> np.ndarray:
    """Run ``model`` over ``features`` in batches and return the logits."""
    model.eval()
    parts: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(features), int(batch)):
            xb = torch.as_tensor(features[start : start + int(batch)], dtype=torch.float32)
            parts.append(model(xb).cpu().numpy())
    if not parts:
        return np.zeros((0, features.shape[1], 1), dtype=float)
    return np.concatenate(parts, axis=0)


def predict_budgets(
    model: nn.Module,
    features: np.ndarray,
    budgets_minutes: Sequence[int],
    classes: Sequence[str],
    cap_minutes: int = CAP_MINUTES,
) -> dict[int, np.ndarray]:
    """Per-budget task decisions for every episode.

    The decision at budget ``t`` is the arg-max of the head output after step
    ``t - 1``; it is ``"none"`` when the episode has had no flow in ``[s, s + t)``.
    """
    logits = _logits(model, features)
    seen = _seen_mask(features)
    classes_arr = np.asarray([str(c) for c in classes], dtype=object)
    cap = min(int(cap_minutes), features.shape[1])
    out: dict[int, np.ndarray] = {}
    for budget in budgets_minutes:
        budget = int(budget)
        position = min(max(budget - 1, 0), cap - 1)
        arg = logits[:, position, :].argmax(axis=1)
        labels = np.where(seen[:, position], classes_arr[arg], np.asarray(NONE_LABEL))
        out[budget] = labels.astype(object)
    return out


def predict_adaptive(
    model: nn.Module,
    features: np.ndarray,
    p_values: Sequence[float],
    classes: Sequence[str],
    cap_minutes: int = CAP_MINUTES,
) -> dict[float, dict[str, np.ndarray]]:
    """Adaptive stopping for every confidence threshold ``p``.

    Stop at the first step whose softmax max is ``>= p``, but only once at least
    one flow has been seen; the time to decision is the end of that step in
    minutes.  Without a stop by the cap the episode is ``undecided`` and the
    time is the cap; its prediction is forced to the arg-max at the last step
    (the same rule as the capped SPRT), or ``"none"`` when no flow was seen.
    """
    logits = _logits(model, features)
    shifted = logits - logits.max(axis=2, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=2, keepdims=True)
    peak = probs.max(axis=2)
    arg = probs.argmax(axis=2)
    seen = _seen_mask(features)
    n = features.shape[0]
    cap = int(cap_minutes)
    classes_arr = np.asarray([str(c) for c in classes], dtype=object)
    index = np.arange(n)
    last = min(cap, features.shape[1]) - 1
    forced = np.where(seen[:, last], classes_arr[arg[:, last]], np.asarray(NONE_LABEL))
    out: dict[float, dict[str, np.ndarray]] = {}
    for p in p_values:
        ok = (peak >= float(p)) & seen
        any_ok = ok.any(axis=1)
        first = ok.argmax(axis=1)
        pred = np.where(any_ok, classes_arr[arg[index, first]], forced)
        times = np.where(any_ok, first + 1, cap).astype(float)
        out[float(p)] = dict(y_pred=pred.astype(object), time_minutes=times, undecided=~any_ok)
    return out


# --------------------------------------------------------------------------- #
# Inference timing
# --------------------------------------------------------------------------- #
def time_per_step(
    model: nn.Module,
    input_size: int,
    repetitions: int = 10_000,
) -> dict[str, float]:
    """Median/p95 microseconds of one single-step GRU update on 1 CPU thread.

    Batch 1, the hidden state is carried between calls, all work under
    ``torch.no_grad()``.  Also reports the parameter count.
    """
    torch.set_num_threads(1)
    model.eval()
    x = torch.zeros(1, 1, int(input_size))
    hidden = torch.zeros(model.gru.num_layers, 1, model.gru.hidden_size)
    durations = np.empty(int(repetitions), dtype=float)
    with torch.no_grad():
        for step in range(int(repetitions)):
            start = time.perf_counter()
            out, hidden = model.gru(x, hidden)
            model.head(out)
            durations[step] = (time.perf_counter() - start) * 1e6
            hidden = hidden.detach()
    return dict(
        median_us=float(np.median(durations)),
        p95_us=float(np.percentile(durations, 95)),
        repetitions=int(repetitions),
        n_params=count_parameters(model),
    )
