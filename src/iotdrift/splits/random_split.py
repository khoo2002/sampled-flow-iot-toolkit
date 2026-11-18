"""Flow-level random split, deliberately leaky (no conversation grouping)."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split


def _stratified_split(
    frame: pd.DataFrame,
    test_size: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split ``frame`` stratified by device, falling back to unstratified.

    Scikit-learn cannot stratify a class with fewer than two rows and the
    train/test sizes can misbehave for very small classes, so when any device
    has fewer than 3 rows the whole split is unstratified.  This is documented
    rather than silently dropping rare devices.
    """
    counts = frame["device"].value_counts()
    stratify = None if (counts < 3).any() else frame["device"]
    return train_test_split(
        frame,
        test_size=test_size,
        random_state=seed,
        stratify=stratify,
    )


def random_split(
    df: pd.DataFrame,
    fractions: dict[str, float],
    seed: int,
) -> dict[str, pd.DataFrame]:
    """Return a train/val/test split stratified by device at flow level.

    No conversation grouping is applied: this is the common practice in the
    literature that the leakage-safe chronological split is contrasted against.
    Two stratified ``train_test_split`` calls are chained: first test, then
    val from the remaining train/val portion.  ``val`` may be 0: scikit-learn
    cannot split off an empty val, so the val frame is returned empty instead.
    """
    train_frac = float(fractions["train"])
    val_frac = float(fractions["val"])
    test_frac = float(fractions["test"])
    if abs(train_frac + val_frac + test_frac - 1.0) > 1e-9:
        raise ValueError("random_split fractions must sum to 1.0")

    trainval, test = _stratified_split(df, test_size=test_frac, seed=seed)
    if val_frac == 0.0:
        train = trainval.reset_index(drop=True)
        val = trainval.iloc[0:0].copy()
    else:
        val_size = val_frac / (train_frac + val_frac)
        train, val = _stratified_split(trainval, test_size=val_size, seed=seed)
        train = train.reset_index(drop=True)
        val = val.reset_index(drop=True)

    return {
        "train": train,
        "val": val,
        "test": test.reset_index(drop=True),
    }
