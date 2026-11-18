"""Turn a labelled flow frame into a feature matrix and target."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from iotdrift.features.blocklist import assert_no_identifiers, feature_columns


def split_xy(
    df: pd.DataFrame,
    label_set: list[str],
    exclude: Sequence[str] = (),
) -> tuple[pd.DataFrame, pd.Series]:
    """Return ``(X, y)`` for rows whose ``device`` is in ``label_set``.

    ``X`` contains only the non-blocked feature columns and ``y`` is the
    ``device`` column.  Both are reset to a clean integer index.  ``exclude``
    lists feature columns to drop from ``X`` as well (e.g. ``["src_port"]``
    when the source-port ablation is on); the default keeps every feature.
    """
    mask = df["device"].isin(label_set)
    dropped = set(exclude)
    columns = [column for column in feature_columns(df) if column not in dropped]
    X = df.loc[mask, columns].reset_index(drop=True)
    y = df.loc[mask, "device"].reset_index(drop=True)
    assert_no_identifiers(X.columns)
    return X, y


def numeric_and_categorical(
    X: pd.DataFrame,
    categorical_features: list[str],
) -> tuple[list[str], list[str]]:
    """Return ``(numeric_cols, categorical_cols)`` present in ``X``."""
    categorical_cols = [column for column in categorical_features if column in X.columns]
    numeric_cols = [column for column in X.columns if column not in categorical_cols]
    return numeric_cols, categorical_cols
