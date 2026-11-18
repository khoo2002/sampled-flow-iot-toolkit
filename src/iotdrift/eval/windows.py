"""Device x time-window evaluation for the sampling study.

Every sampling rate is scored on the SAME set of (device, time-window) pairs,
called the reference universe.  The universe is defined at 1:1 and reused for
every rate, so the windows that lose all their flows under sampling stay in the
score and count as failures ("missed = wrong") instead of silently disappearing.

A flow is mapped to one or more windows by a *rule*:

* ``start``  -- the bin of ``flow_start_ms`` (one window per flow).  This is
  Round 2's rule, so configs that ask for it reproduce the Round 2 numbers.
* ``export`` -- the bin of the flow's *export time*.  A flow reaches a collector
  only once its exporter has closed and emitted it: for an idle-expired flow
  (``expiration_id == 0``) the export time is ``flow_end_ms`` plus the idle
  timeout, for an active expiry (``1``) or an end-of-file flow (``-1``) it is
  ``flow_end_ms``.  A window is therefore "covered" when a flow record is
  EXPORTED in it, which is what a collector actually sees.  This is the main
  rule from Round 3 Phase 1 on.
* ``span``   -- every bin the flow touches, from its start bin to its end bin
  inclusive (one row per bin).  A flow with several windows adds its
  probabilities to each of them.

``window_keys`` returns ``["device", "bin", "_row"]`` where ``_row`` is the
positional row of the input frame, so a flow can map to several windows.

The ``device`` column is the label.  It was derived upstream from the MAC join
only to know which host a flow belongs to; it is never used as a feature.  No
``id_*`` column is read here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from iotdrift.data.flows import flow_timeouts

MISSING_LABEL = "none"
RULES = ("start", "export", "span")


def idle_timeout_ms_for(
    data_config_flows: dict,
    rate: int,
    timeout_mode: str,
) -> int:
    """Return the idle timeout (ms) that ``rate`` uses under ``timeout_mode``.

    The export time of an idle-expired flow is its end plus this timeout, so the
    rule depends on the run's timeout mode.  ``scaled`` multiplies the base idle
    timeout by the rate and caps it, so every rate has its own value; a 1:1
    universe always uses the rate-1 timeout.  ``flow_timeouts`` owns the rule.
    """
    idle_s, _ = flow_timeouts(
        int(rate),
        int(data_config_flows["idle_timeout_s"]),
        int(data_config_flows["active_timeout_s"]),
        str(timeout_mode),
        int(data_config_flows.get("idle_timeout_cap_s", 3600)),
        int(data_config_flows.get("active_timeout_cap_s", 7200)),
    )
    return int(idle_s) * 1000


def window_keys(
    df: pd.DataFrame,
    bin_minutes: int,
    rule: str = "start",
    idle_timeout_ms: int | None = None,
) -> pd.DataFrame:
    """Return ``["device", "bin", "_row"]`` mapping every flow to its window(s).

    ``_row`` is the positional row of ``df``, so a flow that spans several bins
    appears several times and a probability matrix stays aligned with the rows.
    Only ``device``, ``flow_start_ms``, ``flow_end_ms`` and ``expiration_id`` are
    read; no ``id_*`` column is touched.  ``idle_timeout_ms`` is required for the
    ``export`` rule.
    """
    if rule not in RULES:
        raise ValueError(f"unknown window rule {rule!r}")
    if rule == "export" and idle_timeout_ms is None:
        raise ValueError('window rule "export" needs idle_timeout_ms')

    bin_ms = int(bin_minutes) * 60_000
    row = np.arange(len(df), dtype="int64")
    device = df["device"].to_numpy()
    start = (df["flow_start_ms"].to_numpy() // bin_ms).astype("int64")

    if rule == "start":
        # Exactly today's behaviour: one row per flow, in the input order.
        return pd.DataFrame({"device": device, "bin": start, "_row": row})

    end_ms = np.asarray(df["flow_end_ms"], dtype="int64")
    if rule == "export":
        # Idle expiry waits for the idle timeout; active/end-of-file do not.
        expiration = np.asarray(df["expiration_id"], dtype="int64")
        export_ms = end_ms + np.where(expiration == 0, int(idle_timeout_ms), 0)
        bins = (export_ms // bin_ms).astype("int64")
        return pd.DataFrame({"device": device, "bin": bins, "_row": row})

    # span: every bin from the start bin to the end bin, inclusive.
    end = (end_ms // bin_ms).astype("int64")
    counts = np.maximum(end - start + 1, 1)
    # Offset of each output row inside its flow's run of bins.
    offsets = np.arange(int(counts.sum()), dtype="int64") - np.repeat(
        np.cumsum(counts) - counts, counts
    )
    return pd.DataFrame(
        {
            "device": np.repeat(device, counts),
            "bin": np.repeat(start, counts) + offsets,
            "_row": np.repeat(row, counts),
        }
    )


def reference_universe(
    df_rate1: pd.DataFrame,
    bin_minutes: int,
    label_set: list[str],
    rule: str = "start",
    idle_timeout_ms: int | None = None,
) -> pd.DataFrame:
    """Return the unique ``["device", "bin"]`` pairs that hold a 1:1 flow.

    Rows are restricted to devices in ``label_set`` (the label set is chosen at
    the reference rate) and sorted by ``(device, bin)``.  The result is the
    universe every rate is scored against; it is built under the same window
    ``rule`` as the scored flows.
    """
    keys = window_keys(df_rate1, bin_minutes, rule=rule, idle_timeout_ms=idle_timeout_ms)
    mask = keys["device"].isin(label_set)
    universe = keys.loc[mask, ["device", "bin"]].drop_duplicates()
    return universe.sort_values(["device", "bin"]).reset_index(drop=True)


def restrict_universe(universe: pd.DataFrame, device_set: list[str]) -> pd.DataFrame:
    """Return the universe rows whose device is in ``device_set``.

    A horizon is scored twice: once against its own per-horizon devices and once
    against the devices that survive every horizon (the ``core`` set).  Restricting
    the reference universe to the scored devices means a prediction of an unscored
    label-set class is a mistake, not a window that quietly drops out of the score.
    """
    mask = universe["device"].isin(list(device_set))
    return universe.loc[mask].reset_index(drop=True)


def window_predictions(
    df: pd.DataFrame,
    proba: np.ndarray,
    classes: list[str],
    bin_minutes: int,
    method: str,
    rule: str = "start",
    idle_timeout_ms: int | None = None,
) -> pd.DataFrame:
    """Aggregate flow-level probabilities into one prediction per window.

    ``df`` holds the scored test flows and row ``i`` of ``proba`` follows
    ``classes[i]``.  ``method`` is ``"mean"`` (average the window's probability
    rows, then take the arg-max class) or ``"vote"`` (most frequent flow-level
    arg-max label, ties broken by the highest mean probability among the tied
    classes).

    A flow is added to every window it maps to under ``rule`` (see
    :func:`window_keys`), so under ``span`` a spanning flow contributes its
    probabilities and its vote to each window.  ``n_flows`` counts the mapped
    flow rows per window.  Returns ``["device", "bin", "pred", "n_flows"]``.
    """
    if method not in ("mean", "vote"):
        raise ValueError(f"unknown aggregation method {method!r}")

    classes = [str(cls) for cls in classes]
    proba = np.asarray(proba, dtype=float)
    if proba.ndim != 2 or proba.shape != (len(df), len(classes)):
        raise ValueError("proba must have shape (len(df), len(classes))")

    keys = window_keys(df, bin_minutes, rule=rule, idle_timeout_ms=idle_timeout_ms)
    rows = keys["_row"].to_numpy()
    frame = keys.copy()
    flow_labels = np.asarray(classes, dtype=object)[np.argmax(proba, axis=1)][rows]
    frame["_label"] = flow_labels
    for index in range(len(classes)):
        frame[f"_p{index}"] = proba[rows, index]

    grouped = frame.groupby(["device", "bin"], sort=True)
    n_flows = grouped.size().rename("n_flows")
    proba_cols = [f"_p{index}" for index in range(len(classes))]
    mean_prob = grouped[proba_cols].mean()
    mean_best = np.asarray(classes, dtype=object)[np.argmax(mean_prob.to_numpy(), axis=1)]

    if method == "mean":
        pred = mean_best
    else:
        pred = _vote_labels(frame, mean_prob, classes)

    result = pd.DataFrame({"n_flows": n_flows.to_numpy(), "pred": pred}, index=n_flows.index)
    return result.reset_index()[["device", "bin", "pred", "n_flows"]]


def _vote_labels(
    frame: pd.DataFrame,
    mean_prob: pd.DataFrame,
    classes: list[str],
) -> np.ndarray:
    """Return the per-window majority label, ties broken by mean probability."""
    votes = frame.groupby(["device", "bin", "_label"], sort=True).size().rename("n_votes")
    votes = votes.reset_index()

    # Mean probability of the *voted* class inside that window.
    label_to_pos = {cls: index for index, cls in enumerate(classes)}
    window_pos = {key: index for index, key in enumerate(mean_prob.index)}
    positions = np.array(
        [
            window_pos[(device, bin_)]
            for device, bin_ in zip(votes["device"], votes["bin"], strict=True)
        ]
    )
    column = votes["_label"].map(label_to_pos).to_numpy()
    votes["mean_p"] = mean_prob.to_numpy()[positions, column]

    votes = votes.sort_values(
        ["device", "bin", "n_votes", "mean_p"],
        ascending=[True, True, False, False],
    )
    best = votes.drop_duplicates(subset=["device", "bin"], keep="first")
    best = best.set_index(["device", "bin"])["_label"]
    return best.reindex(mean_prob.index).to_numpy()


def score_windows(
    universe: pd.DataFrame,
    preds: pd.DataFrame,
    label_set: list[str],
) -> dict[str, object]:
    """Score predictions on the fixed universe ("missed = wrong").

    Predictions are left-joined onto the universe on ``(device, bin)``; a
    universe window with no prediction gets the label ``"none"`` and lowers the
    recall of its true device.  Macro-F1 averages over the label-set classes
    present in the universe, so ``"none"`` is never a class of its own and can
    only ever hurt.  Predicted windows outside the universe are dropped and
    counted in ``n_extra``.
    """
    universe = universe[["device", "bin"]].copy()
    preds = preds[["device", "bin", "pred"]].copy()
    merged = universe.merge(preds, on=["device", "bin"], how="left")
    merged["pred"] = merged["pred"].fillna(MISSING_LABEL)

    classes = sorted(set(universe["device"]) & set(label_set))
    window_macro_f1 = float(
        f1_score(merged["device"], merged["pred"], labels=classes, average="macro", zero_division=0)
    )

    covered_mask = merged["pred"] != MISSING_LABEL
    covered = merged[covered_mask]
    if len(covered) > 0:
        covered_macro_f1 = float(
            f1_score(
                covered["device"],
                covered["pred"],
                labels=classes,
                average="macro",
                zero_division=0,
            )
        )
    else:
        covered_macro_f1 = 0.0

    n_universe = int(len(universe))
    n_covered = int(covered_mask.sum())
    coverage = n_covered / n_universe if n_universe else 0.0

    universe_keys = set(zip(universe["device"], universe["bin"], strict=True))
    pred_keys = set(zip(preds["device"], preds["bin"], strict=True))
    n_extra = len(pred_keys - universe_keys)

    per_device = merged.assign(_covered=covered_mask).groupby("device")["_covered"].mean()
    per_device_coverage = {str(device): float(value) for device, value in per_device.items()}

    return {
        "window_macro_f1": window_macro_f1,
        "coverage": float(coverage),
        "covered_macro_f1": covered_macro_f1,
        "n_universe": n_universe,
        "n_covered": n_covered,
        "n_extra": n_extra,
        "per_device_coverage": per_device_coverage,
    }
