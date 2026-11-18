"""Chronological train/validation/test split with a session boundary policy."""

from __future__ import annotations

from typing import Any

import pandas as pd

from iotdrift.splits.groups import session_id


def chronological_split(
    df: pd.DataFrame,
    split_cfg: dict[str, Any],
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Split ``df`` into train/val/test by ``day`` and return ``(splits, counts)``.

    Session ids are computed once on the full frame, so a session that spans a
    boundary keeps the same id on both sides.  With ``boundary_policy: drop``,
    val rows whose session also appears in train are dropped, and test rows
    whose session appears in train or the kept val are dropped.  Earlier splits
    always win; train rows are never dropped.  With ``keep`` no rows are
    removed.  ``counts`` reports rows per split before and after the policy,
    how many were dropped, and how many sessions span a boundary.
    """
    train_days = list(split_cfg["train_days"])
    val_days = list(split_cfg["val_days"])
    test_days = list(split_cfg["test_days"])
    policy = split_cfg.get("boundary_policy", "drop")
    gap_s = int(split_cfg.get("session_gap_s", 120))

    sessions = session_id(df, gap_s)

    train = df[df["day"].isin(train_days)].copy()
    val = df[df["day"].isin(val_days)].copy()
    test = df[df["day"].isin(test_days)].copy()
    train["_session"] = sessions.reindex(train.index)
    val["_session"] = sessions.reindex(val.index)
    test["_session"] = sessions.reindex(test.index)

    if not train.empty and not val.empty:
        assert train["flow_start_ms"].max() <= val["flow_start_ms"].min(), (
            "train and val days overlap in time"
        )
    if not train.empty and not test.empty:
        assert train["flow_start_ms"].max() <= test["flow_start_ms"].min(), (
            "train and test days overlap in time"
        )

    before = {"train": len(train), "val": len(val), "test": len(test)}

    train_sessions = set(train["_session"])
    val_sessions = set(val["_session"])
    test_sessions = set(test["_session"])
    sessions_spanning_boundary = len(
        (train_sessions & val_sessions)
        | (train_sessions & test_sessions)
        | (val_sessions & test_sessions)
    )

    if policy == "drop":
        val_keep = ~val["_session"].isin(train_sessions)
        kept_val_sessions = set(val.loc[val_keep, "_session"])
        val = val.loc[val_keep].reset_index(drop=True)
        test_keep = ~test["_session"].isin(train_sessions | kept_val_sessions)
        test = test.loc[test_keep].reset_index(drop=True)
    elif policy == "keep":
        pass
    else:
        raise ValueError(f"unknown boundary_policy {policy!r}")

    splits = {
        "train": train.drop(columns="_session").reset_index(drop=True),
        "val": val.drop(columns="_session").reset_index(drop=True),
        "test": test.drop(columns="_session").reset_index(drop=True),
    }
    counts: dict[str, Any] = {}
    for split_name in ("train", "val", "test"):
        after = len(splits[split_name])
        counts[split_name] = {
            "before": before[split_name],
            "after": after,
            "dropped": before[split_name] - after,
        }
    counts["sessions_spanning_boundary"] = sessions_spanning_boundary
    return splits, counts
