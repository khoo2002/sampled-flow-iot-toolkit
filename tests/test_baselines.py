"""Tests for the Random Forest / LightGBM sklearn pipelines."""

from __future__ import annotations

import pandas as pd

from iotdrift.models.baselines import make_pipeline

RF_CFG = {"n_estimators": 5, "min_samples_leaf": 1, "n_jobs": 1, "class_weight": None}
LGBM_CFG = {
    "n_estimators": 5,
    "learning_rate": 0.1,
    "num_leaves": 4,
    "n_jobs": 1,
    "verbose": -1,
}


def _tiny_frame() -> tuple[pd.DataFrame, pd.Series]:
    X = pd.DataFrame(
        {
            "num1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "num2": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "cat1": ["x", "y", "x", "y", "x", "y"],
            "protocol": [6, 17, 6, 17, 6, 17],
        }
    )
    y = pd.Series(["a", "b", "a", "b", "a", "b"])
    return X, y


def test_both_pipelines_fit_and_predict() -> None:
    X, y = _tiny_frame()
    for model_name, model_cfg in (("random_forest", RF_CFG), ("lightgbm", LGBM_CFG)):
        pipeline = make_pipeline(
            model_name,
            model_cfg,
            numeric_cols=["num1", "num2"],
            categorical_cols=["cat1", "protocol"],
            seed=0,
        )
        pipeline.fit(X, y)
        pred = pipeline.predict(X)
        assert len(pred) == len(y)
        assert set(pred).issubset(set(y))


def test_onehot_handles_unseen_category_at_predict_time() -> None:
    X, y = _tiny_frame()
    X_new = X.copy()
    X_new["cat1"] = ["z", "w", "z", "w", "z", "w"]

    for model_name, model_cfg in (("random_forest", RF_CFG), ("lightgbm", LGBM_CFG)):
        pipeline = make_pipeline(
            model_name,
            model_cfg,
            numeric_cols=["num1", "num2"],
            categorical_cols=["cat1", "protocol"],
            seed=0,
        )
        pipeline.fit(X, y)
        pred = pipeline.predict(X_new)
        assert len(pred) == len(y)
