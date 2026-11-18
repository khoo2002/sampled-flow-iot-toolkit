"""Sklearn pipelines for the Random Forest and LightGBM baselines."""

from __future__ import annotations

from typing import Any

from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


def _numeric_pipeline() -> Pipeline:
    """Impute numeric values with the median, then standardise.

    Tree models do not need scaling; the scaler is here so the fit-on-train-only
    rule is visible and testable.
    """
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )


def _categorical_pipeline() -> Pipeline:
    """Impute missing categories, cast to str, then one-hot encode.

    Unknown categories at predict time go to the encoder's ``infrequent``
    bucket; categories seen fewer than 5 times in training are grouped there
    as well.
    """
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            ("to_str", FunctionTransformer(lambda frame: frame.astype(str))),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=5,
                    sparse_output=False,
                ),
            ),
        ]
    )


def make_pipeline(
    model_name: str,
    model_cfg: dict[str, Any],
    numeric_cols: list[str],
    categorical_cols: list[str],
    seed: int,
) -> Pipeline:
    """Build a preprocessor + classifier pipeline for one baseline model.

    The whole pipeline is fit on training rows only; no preprocessing is ever
    learned from validation or test rows.
    """
    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric_cols:
        transformers.append(("num", _numeric_pipeline(), numeric_cols))
    if categorical_cols:
        transformers.append(("cat", _categorical_pipeline(), categorical_cols))
    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

    if model_name == "random_forest":
        model = RandomForestClassifier(random_state=seed, **dict(model_cfg))
    elif model_name == "lightgbm":
        model = LGBMClassifier(random_state=seed, **dict(model_cfg))
    else:
        raise ValueError(f"unknown model {model_name!r}")

    return Pipeline(steps=[("features", preprocessor), ("model", model)])
