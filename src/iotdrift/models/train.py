"""Shared model-training helpers for the baseline and window scripts.

These helpers were moved out of scripts/run_baseline.py so that Tasks F, H
and I fit models through one code path.  fit_model runs the exact same
steps as the baseline script did, so the Task D outputs stay unchanged.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from iotdrift.features.build import numeric_and_categorical, split_xy
from iotdrift.models.baselines import make_pipeline


def build_model_configs(
    models: list[str],
    baseline_models: dict[str, dict[str, Any]],
    final: bool = False,
) -> dict[str, dict[str, Any]]:
    """Return one model config per model, applying the ``--final`` overrides.

    Without ``--final`` the configs are plain copies of the baseline ones, so
    development runs are unchanged.  With ``--final`` every model runs
    single-threaded (``n_jobs=1``) and LightGBM is made deterministic
    (``deterministic: true``), the settings Task J-b pins the paper numbers to.
    Models that are not in ``baseline_models`` (e.g. ``dns_tfidf``) are skipped,
    exactly as before.
    """
    configs = {model: dict(baseline_models[model]) for model in models if model in baseline_models}
    if final:
        for model, config in configs.items():
            config["n_jobs"] = 1
            if model == "lightgbm":
                config["deterministic"] = True
    return configs


def filter_to_label_set(
    splits: dict[str, pd.DataFrame],
    label_set: list[str],
) -> tuple[dict[str, pd.DataFrame], dict[str, int]]:
    """Drop rows whose device is not in label_set and count them per split."""
    filtered: dict[str, pd.DataFrame] = {}
    dropped: dict[str, int] = {}
    for split_name, frame in splits.items():
        mask = frame["device"].isin(label_set)
        dropped[split_name] = int((~mask).sum())
        filtered[split_name] = frame.loc[mask].reset_index(drop=True)
    return filtered, dropped


def cap_training_rows(
    X: pd.DataFrame,
    y: pd.Series,
    max_rows: int,
    seed: int,
    classes: list[str],
) -> tuple[pd.DataFrame, pd.Series]:
    """Sample at most max_rows training rows per class, using seed."""
    if not max_rows or max_rows <= 0:
        return X, y

    rng = np.random.default_rng(seed)
    y_values = y.to_numpy()
    keep_parts = []
    for cls in classes:
        positions = np.flatnonzero(y_values == cls)
        if len(positions) > max_rows:
            positions = rng.choice(positions, size=max_rows, replace=False)
        keep_parts.append(positions)

    keep = np.sort(np.concatenate(keep_parts))
    return X.iloc[keep].reset_index(drop=True), y.iloc[keep].reset_index(drop=True)


def aligned_proba(pipeline: Pipeline, X: pd.DataFrame, classes: list[str]) -> np.ndarray:
    """Return predict_proba columns reindexed to classes order.

    A label-set class that never appeared in training gets a zero probability
    column, so the returned matrix always lines up with classes.
    """
    proba = pipeline.predict_proba(X)
    frame = pd.DataFrame(proba, columns=pipeline.classes_)
    frame = frame.reindex(columns=classes, fill_value=0.0)
    return frame.to_numpy()


def fit_model(
    train_df: pd.DataFrame,
    label_set: list[str],
    model_name: str,
    model_cfg: dict[str, Any],
    categorical_features: list[str],
    max_train_rows: int,
    seed: int,
    exclude_features: Sequence[str] = (),
) -> Pipeline:
    """Fit one sklearn pipeline on the training rows and return it.

    The steps are exactly the baseline ones: select the feature matrix,
    cap the rows per class, split numeric/categorical columns, build the
    pipeline and fit it.  exclude_features drops columns (e.g. src_port)
    from the feature matrix before the fit.
    """
    X_train, y_train = split_xy(train_df, label_set, exclude=exclude_features)
    X_train, y_train = cap_training_rows(X_train, y_train, max_train_rows, seed, label_set)
    numeric_cols, categorical_cols = numeric_and_categorical(X_train, categorical_features)
    pipeline = make_pipeline(model_name, model_cfg, numeric_cols, categorical_cols, seed)
    pipeline.fit(X_train, y_train)
    return pipeline
