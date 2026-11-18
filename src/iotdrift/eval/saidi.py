"""Saidi-style set-overlap baseline (a simplified Saidi et al., IMC 2020).

For every device a *signature* is the set of items it talks to during the
training period.  Items come in two kinds:

* ``dom:<name>``  -- the lower-cased, stripped ``requested_server_name`` of one of
  the device's DNS flows (``iotdrift.models.dns_tfidf.is_dns_flow``);
* ``ep:<ip>:<port>`` -- the destination ``id_dst_ip``/``dst_port`` pair of a flow.

At test time an episode of device ``d`` starting at ``s`` observes the items of
``d``'s rate-N test flows whose ``avail_ms`` falls in ``[s, s + t)`` (the export
rule -- exactly the Task L episode universe).  Candidate device ``c`` scores

    score_c = |observed & sig_c| / |sig_c|

and the decision at fraction ``f`` is the highest-scoring candidate among those
with ``score_c >= f`` (ties: larger overlap ``|observed & sig_c|``, then
alphabetical); if no candidate reaches ``f`` the prediction is ``"none"`` and the
episode counts as wrong, as in Task L.

This module is data-agnostic (frames and arrays in, frames/arrays out) and is a
*simplified* re-implementation of Saidi et al. (IMC 2020): there is no
IP-to-domain resolution and the signature is just the training-period item set
(subject to the optional ``drop_shared`` rule).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from iotdrift.eval.accumulators import MINUTE_MS, MISSING_LABEL
from iotdrift.models.dns_tfidf import is_dns_flow

# The two item kinds a signature can be built from.
ITEM_KINDS = ("domain", "endpoint")


def _endpoint_item(ip: Any, port: Any) -> str:
    """Format one ``ep:<id_dst_ip>:<dst_port>`` item (port as an integer when it can be)."""
    try:
        port_text = str(int(port))
    except (TypeError, ValueError):
        port_text = str(port)
    return f"ep:{ip}:{port_text}"


def flow_items(df: pd.DataFrame, kinds: Iterable[str]) -> list[frozenset[str]]:
    """Return the item set of every flow row, as a list of frozensets.

    ``kinds`` is any subset of ``{"domain", "endpoint"}``.  A flow contributes a
    ``dom:`` item only when it is a DNS flow with a non-empty
    ``requested_server_name`` (the name is stripped and lower-cased), and an
    ``ep:`` item whenever ``"endpoint"`` is requested.  The returned list is
    aligned row-by-row with ``df``.
    """
    wanted = {str(kind) for kind in kinds}
    unknown = wanted - set(ITEM_KINDS)
    if unknown:
        raise ValueError(f"unknown item kinds: {sorted(unknown)}")

    n_rows = len(df)
    items: list[set[str]] = [set() for _ in range(n_rows)]
    if "domain" in wanted:
        dns = is_dns_flow(df).to_numpy()
        names = df["requested_server_name"].astype(str).str.strip().str.lower().to_numpy()
        for row in np.flatnonzero(dns):
            name = names[int(row)]
            if name:
                items[int(row)].add("dom:" + name)
    if "endpoint" in wanted:
        ips = df["id_dst_ip"].astype(str).to_numpy()
        ports = df["dst_port"].to_numpy()
        for row in range(n_rows):
            items[row].add(_endpoint_item(ips[row], ports[row]))
    return [frozenset(item_set) for item_set in items]


def build_signatures(
    train_df: pd.DataFrame,
    label_set: Iterable[str],
    kinds: Iterable[str],
    drop_shared: bool,
) -> dict[str, frozenset[str]]:
    """Build one signature per label-set device from the training period.

    The signature is the union of the device's item sets over ``train_df``.  With
    ``drop_shared`` an item that appears in the signatures of >= 2 devices is
    removed from all of them (Saidi keep device-specific endpoints; shared items
    such as public NTP pools carry no identity).  Every label-set device is kept,
    even when its signature ends up empty; such a device can never be declared.
    """
    signatures: dict[str, set[str]] = {str(device): set() for device in label_set}
    devices = train_df["device"].to_numpy(dtype=object)
    rows = flow_items(train_df, kinds)
    for device, item_set in zip(devices, rows, strict=True):
        name = str(device)
        if name in signatures:
            signatures[name].update(item_set)

    if drop_shared:
        appearances: dict[str, int] = {}
        for item_set in signatures.values():
            for item in item_set:
                appearances[item] = appearances.get(item, 0) + 1
        shared = {item for item, count in appearances.items() if count >= 2}
        for name in signatures:
            signatures[name] -= shared
    return {name: frozenset(item_set) for name, item_set in signatures.items()}


def _select_candidates(counts: np.ndarray, sizes: np.ndarray, f: float) -> np.ndarray:
    """Pick the winning candidate index per row (``-1`` when none reaches ``f``).

    ``counts`` is ``(n_rows, n_candidates)`` overlap counts and ``sizes`` the
    aligned signature sizes.  The score of a candidate is ``count / size`` (0 for
    an empty signature, which can therefore never be declared for ``f > 0``).
    Among the candidates with score >= ``f`` the winner has the largest score,
    then the largest overlap count, then the smallest (alphabetical) index.
    """
    counts = np.asarray(counts, dtype=float)
    sizes = np.asarray(sizes, dtype=float)
    single = counts.ndim == 1
    if single:
        counts = counts[None, :]
    _n_rows, n_candidates = counts.shape
    safe_sizes = np.maximum(sizes, 1.0)[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        scores = np.where(sizes[None, :] > 0, counts / safe_sizes, 0.0)

    eligible = scores >= float(f) - 1e-12
    masked = np.where(eligible, scores, -np.inf)
    best = masked.max(axis=1)
    any_ok = np.isfinite(best)
    tied = eligible & (masked >= best[:, None] - 1e-12)
    tied_counts = np.where(tied, counts, -1.0)
    best_count = tied_counts.max(axis=1)
    final = tied & (counts >= best_count[:, None] - 1e-9)
    # Smaller candidate index (alphabetical) wins a remaining tie.
    preference = np.where(final, -np.arange(n_candidates, dtype=float)[None, :], -np.inf)
    chosen = preference.argmax(axis=1)
    return np.where(any_ok, chosen, -1)


def _labels_for(
    counts: np.ndarray,
    sizes: np.ndarray,
    names: np.ndarray,
    f: float,
) -> np.ndarray:
    """Candidate names per row, ``"none"`` where no candidate reaches ``f``."""
    chosen = _select_candidates(counts, sizes, f)
    labels = names[np.clip(chosen, 0, None)]
    return np.where(chosen >= 0, labels, np.asarray(MISSING_LABEL, dtype=object)).astype(object)


def decide(
    observed_counts: Mapping[str, float],
    sig_sizes: Mapping[str, float],
    f: float,
) -> str:
    """Winning candidate label for one episode, or ``"none"``.

    ``observed_counts`` maps a candidate to ``|observed & sig_c|`` and
    ``sig_sizes`` to ``|sig_c|`` (the same keys).  Candidates are compared in
    alphabetical order, so the tie-break is deterministic.
    """
    names = sorted(observed_counts)
    counts = np.array([observed_counts[name] for name in names], dtype=float)
    sizes = np.array([sig_sizes[name] for name in names], dtype=float)
    index = int(_select_candidates(counts, sizes, float(f))[0])
    return names[index] if index >= 0 else MISSING_LABEL


def episode_decisions(
    episodes: pd.DataFrame,
    flow_index: Mapping[str, tuple[np.ndarray, np.ndarray]],
    flow_item_ids: Sequence[Iterable[Any]],
    signatures: Mapping[str, frozenset],
    budgets_ms: Sequence[int],
    fractions: Sequence[float],
    cap_ms: int,
) -> dict[str, Any]:
    """Saidi decisions for every episode at every fixed budget and adaptively.

    ``flow_index`` maps a device to its availability times (sorted, ms) and the
    aligned positional ``rows`` into ``flow_item_ids`` (the same layout
    ``episode_flow_index`` returns).  ``flow_item_ids[r]`` is the set of items
    (mapped to hashable ids by the caller) of flow row ``r``; ``signatures`` maps
    a candidate device to its set of items in the **same id space**.

    Each episode walks its device's flows once in availability order, keeping the
    set of items observed so far (an item counts once, however many flows carry
    it) and the resulting overlap count of every candidate:

    * for a fixed budget ``t`` the observed items are those with ``avail_ms`` in
      ``[s, s + t)``;
    * the adaptive decision is the first ``avail_ms`` in ``[s, s + cap)`` at which
      some candidate reaches ``f``; its time to decision is
      ``(avail_ms - s) / 60000`` minutes.  Without a crossing by the cap the
      episode is ``undecided``, the time is the cap and the prediction is forced
      to the best-scoring candidate at the cap (any overlap; ``"none"`` only
      when no signature item was seen) -- the same rule as the capped SPRT,
      which takes its arg-max at the cap.

    Returns ``{"y_true", "budget_pred", "adaptive_pred", "adaptive_time_minutes",
    "adaptive_undecided", "budgets_ms", "fractions"}`` with
    ``budget_pred[budget][f]`` a label array, and the adaptive entries keyed by
    ``f``.
    """
    candidates = sorted(str(device) for device in signatures)
    names = np.asarray(candidates, dtype=object)
    n_candidates = len(candidates)
    sizes = np.array([len(signatures[name]) for name in candidates], dtype=float)

    # item id -> the candidate indices whose signature contains it.
    item_to_candidates: dict[Any, list[int]] = {}
    for index, name in enumerate(candidates):
        for item in signatures[name]:
            item_to_candidates.setdefault(item, []).append(index)
    item_candidates = {
        item: np.asarray(idx, dtype=np.intp) for item, idx in item_to_candidates.items()
    }

    budgets = sorted(int(b) for b in budgets_ms)
    fractions = [float(f) for f in fractions]
    cap_ms = int(cap_ms)
    n_fractions = len(fractions)
    n_budgets = len(budgets)

    # For every candidate: the overlap count at which each fraction is reached.
    triggers: list[dict[int, list[int]]] = []
    for index in range(n_candidates):
        size = float(sizes[index])
        table: dict[int, list[int]] = {}
        if size > 0.0:
            for f_index, f in enumerate(fractions):
                need = max(int(np.ceil(f * size - 1e-12)), 1)
                table.setdefault(need, []).append(f_index)
        triggers.append(table)

    devices = episodes["device"].to_numpy(dtype=object)
    starts_all = episodes["start_ms"].to_numpy(dtype="int64")
    n_episodes = len(episodes)

    budget_counts = {b: np.zeros((n_episodes, n_candidates), dtype=float) for b in budgets}
    adaptive_counts = {f: np.zeros((n_episodes, n_candidates), dtype=float) for f in fractions}
    adaptive_time = {f: np.full(n_episodes, cap_ms / MINUTE_MS, dtype=float) for f in fractions}
    adaptive_valid = {f: np.zeros(n_episodes, dtype=bool) for f in fractions}
    # Overlap counts with every flow before the cap (the forced decision of an
    # undecided episode).
    cap_counts = np.zeros((n_episodes, n_candidates), dtype=float)

    empty = (np.zeros(0, dtype="int64"), np.zeros(0, dtype=np.intp))
    for device in np.unique(devices):
        mask = devices == device
        positions = np.flatnonzero(mask)
        starts = starts_all[mask]
        times, rows = flow_index.get(str(device), empty)
        per_flow = [flow_item_ids[int(row)] for row in rows]

        for episode_index, start in enumerate(starts):
            s = int(start)
            global_index = positions[episode_index]
            j0 = int(np.searchsorted(times, s, side="left"))
            j_cap = int(np.searchsorted(times, s + cap_ms, side="left"))
            seen: set[Any] = set()
            counts = np.zeros(n_candidates, dtype=float)
            ready = [False] * n_fractions
            budget_pointer = 0

            for flow_position in range(j0, j_cap):
                timestamp = int(times[flow_position])
                # Fixed budgets whose window ended at or before this flow.
                while budget_pointer < n_budgets and s + budgets[budget_pointer] <= timestamp:
                    budget_counts[budgets[budget_pointer]][global_index] = counts
                    budget_pointer += 1
                newly_ready: list[int] = []
                for item in per_flow[flow_position]:
                    if item in seen:
                        continue  # an item counts once per observed set
                    seen.add(item)
                    matched = item_candidates.get(item)
                    if matched is None:
                        continue
                    for candidate in matched:
                        counts[candidate] += 1.0
                        fired = triggers[candidate].get(int(counts[candidate]))
                        if fired:
                            for f_index in fired:
                                if not ready[f_index]:
                                    ready[f_index] = True
                                    newly_ready.append(f_index)
                for f_index in newly_ready:
                    f = fractions[f_index]
                    adaptive_counts[f][global_index] = counts
                    adaptive_time[f][global_index] = (timestamp - s) / MINUTE_MS
                    adaptive_valid[f][global_index] = True

            while budget_pointer < n_budgets:
                budget_counts[budgets[budget_pointer]][global_index] = counts
                budget_pointer += 1
            cap_counts[global_index] = counts

    budget_pred = {
        b: {f: _labels_for(budget_counts[b], sizes, names, f) for f in fractions} for b in budgets
    }
    adaptive_pred: dict[float, np.ndarray] = {}
    adaptive_undecided: dict[float, np.ndarray] = {}
    # Forced decision at the cap: the best candidate with any overlap (a positive
    # score clears a tiny threshold), else "none".
    forced = _labels_for(cap_counts, sizes, names, 1e-9)
    for f in fractions:
        labels = _labels_for(adaptive_counts[f], sizes, names, f)
        adaptive_pred[f] = np.where(adaptive_valid[f], labels, forced).astype(object)
        adaptive_undecided[f] = ~adaptive_valid[f]

    return {
        "y_true": devices.copy(),
        "budget_pred": budget_pred,
        "adaptive_pred": adaptive_pred,
        "adaptive_time_minutes": adaptive_time,
        "adaptive_undecided": adaptive_undecided,
        "budgets_ms": budgets,
        "fractions": fractions,
    }
