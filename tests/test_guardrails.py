"""Guard-rail tests for the four data-leakage traps in the baseline pipeline.

1. No blocklisted column (ids, raw timestamps, day, sampling rate, label and
   the *_scaled copies) ever reaches a fitted model feature matrix.
2. In the chronological split no training flow ends after the val or test
   window starts, so no future information is used to train.
3. No conversation session id or flow id is shared between train, val and
   test: a conversation cannot be memorised on one side and scored on another.
4. Scalers and encoders are fitted on training rows only, so no test statistic
   leaks back into the preprocessing state.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from iotdrift.data.load import load_flows
from iotdrift.eval.windows import window_keys
from iotdrift.features.blocklist import is_blocked
from iotdrift.features.build import numeric_and_categorical, split_xy
from iotdrift.models.baselines import make_pipeline
from iotdrift.models.dns_tfidf import fit_dns, predict_dns
from iotdrift.splits.chrono import chronological_split
from iotdrift.splits.groups import session_id
from iotdrift.splits.random_split import random_split

ROOT = Path(__file__).resolve().parents[1]
FLOWS_DIR = ROOT / "data" / "interim" / "flows"
REAL_FLOW_FILE = FLOWS_DIR / "rate1" / "2016-11-18.parquet"

WINDOW_DAYS = [
    "2016-11-18",
    "2016-11-19",
    "2016-11-20",
    "2016-11-21",
    "2016-11-22",
    "2016-11-23",
    "2016-11-24",
]
DAY_MS = 24 * 60 * 60 * 1000
BASE_MS = 1_479_427_200_000  # 2016-11-18 00:00:00 UTC

CATEGORICAL = ["application_name", "application_category_name", "protocol"]

RF_CFG = {"n_estimators": 5, "min_samples_leaf": 1, "n_jobs": 1, "class_weight": None}
LGBM_CFG = {"n_estimators": 5, "learning_rate": 0.1, "num_leaves": 4, "n_jobs": 1, "verbose": -1}


def _flow_row(
    device: str,
    day: str,
    start_ms: int,
    conversation: tuple[str, str, int, int],
    app: str,
    index: int,
    flow_id: str,
) -> dict:
    """Return one synthetic row carrying every column a real flow table has."""
    src_ip, dst_ip, src_port, dst_port = conversation
    end_ms = start_ms + 1_000
    return {
        "device": device,
        "day": day,
        "sampling_rate": 1,
        "flow_start_ms": start_ms,
        "flow_end_ms": end_ms,
        "label_side": "src",
        "protocol": 6 if app == "http" else 17,
        "src_port": src_port,
        "dst_port": dst_port,
        "duration_ms": end_ms - start_ms,
        "packets": float(index % 7 + 1),
        "bytes": float((index % 5 + 1) * 100),
        "bidirectional_mean_ps": float("nan") if index % 11 == 0 else float(index % 4 + 1),
        "application_name": app,
        "application_category_name": "web" if app == "http" else "network",
        "requested_server_name": "example.test",
        "expiration_id": -1,
        "packets_scaled": float(index % 7 + 1),
        "bytes_scaled": float((index % 5 + 1) * 100),
        "id_src_mac": "aa:bb:cc:00:00:0" + device[-1],
        "id_dst_mac": "aa:bb:cc:00:00:99",
        "id_src_ip": src_ip,
        "id_dst_ip": dst_ip,
        "id_flow_id": flow_id,
        "id_session": f"sess-{flow_id}",
    }


def _synthetic_flows(rows_per_day: int = 10) -> pd.DataFrame:
    """Return a 7-day synthetic flow frame with real columns and sessions.

    Two fixed 5-tuples per device repeat on every day, so a flow-level random
    split scatters one conversation session over train and test.  Four extra
    records on their own 5-tuples straddle the train->val and val->test
    midnights so the boundary policy has something to drop.
    """
    devices = ["dev_a", "dev_b"]
    conversations = {
        "dev_a": ("10.0.0.1", "8.8.8.8", 40000, 443),
        "dev_b": ("10.0.0.2", "9.9.9.9", 40001, 53),
    }
    apps = ["http", "dns"]
    rows = []
    for day_index, day in enumerate(WINDOW_DAYS):
        for i in range(rows_per_day):
            device = devices[i % 2]
            start = BASE_MS + day_index * DAY_MS + (i + 1) * 60_000
            rows.append(
                _flow_row(
                    device,
                    day,
                    start,
                    conversations[device],
                    apps[i % 2],
                    len(rows),
                    f"flow-{len(rows)}",
                )
            )

    boundary = [
        (
            "dev_a",
            "2016-11-21",
            BASE_MS + 3 * DAY_MS + (DAY_MS - 30_000),
            ("10.0.0.7", "7.7.7.7", 50_000, 443),
            "http",
            "bnd-train",
        ),
        (
            "dev_a",
            "2016-11-22",
            BASE_MS + 4 * DAY_MS + 30_000,
            ("10.0.0.7", "7.7.7.7", 50_000, 443),
            "http",
            "bnd-val",
        ),
        (
            "dev_b",
            "2016-11-22",
            BASE_MS + 4 * DAY_MS + (DAY_MS - 30_000),
            ("10.0.0.8", "6.6.6.6", 50_001, 53),
            "dns",
            "bnd-val-kept",
        ),
        (
            "dev_b",
            "2016-11-23",
            BASE_MS + 5 * DAY_MS + 30_000,
            ("10.0.0.8", "6.6.6.6", 50_001, 53),
            "dns",
            "bnd-test",
        ),
    ]
    for device, day, start, conversation, app, flow_id in boundary:
        rows.append(_flow_row(device, day, start, conversation, app, len(rows), flow_id))
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def synthetic_flows() -> pd.DataFrame:
    """A 7-day synthetic frame with the same columns as a real flow table."""
    return _synthetic_flows()


@pytest.fixture(scope="module")
def split_cfg() -> dict:
    """The real chronological split config (day window, gap, boundary policy)."""
    return yaml.safe_load((ROOT / "configs" / "split.yaml").read_text(encoding="utf-8"))


def _all_days(split_cfg: dict) -> list[str]:
    """Return the 7 configured window days in order."""
    return (
        list(split_cfg["train_days"]) + list(split_cfg["val_days"]) + list(split_cfg["test_days"])
    )


def _load_real_flows(rate: int, split_cfg: dict) -> pd.DataFrame:
    """Load all 7 real days at rate, or skip if the exports are absent."""
    if not REAL_FLOW_FILE.exists():
        pytest.skip("real exported flows not available (data/interim/flows/rate1/...)")
    return load_flows(FLOWS_DIR, rate, _all_days(split_cfg))


@pytest.fixture(scope="module")
def real_rate1_flows(split_cfg: dict) -> pd.DataFrame:
    """All 7 real days sampled at rate 1."""
    return _load_real_flows(1, split_cfg)


@pytest.fixture(scope="module")
def real_rate1000_flows(split_cfg: dict) -> pd.DataFrame:
    """All 7 real days sampled at rate 1000 (small)."""
    return _load_real_flows(1000, split_cfg)


@pytest.fixture(scope="module")
def real_rate1_split(real_rate1_flows: pd.DataFrame, split_cfg: dict):
    """The real chronological split of the rate-1 flows (computed once)."""
    return chronological_split(real_rate1_flows, split_cfg)


@pytest.fixture(scope="module")
def real_rate1000_split(real_rate1000_flows: pd.DataFrame, split_cfg: dict):
    """The real chronological split of the rate-1000 flows."""
    return chronological_split(real_rate1000_flows, split_cfg)


@pytest.fixture(scope="module")
def real_rate1_sessions(real_rate1_flows: pd.DataFrame, split_cfg: dict) -> pd.Series:
    """Session ids for the full rate-1 frame (computed once, session_gap_s)."""
    return session_id(real_rate1_flows, int(split_cfg["session_gap_s"]))


@pytest.fixture(scope="module")
def real_rate1000_sessions(real_rate1000_flows: pd.DataFrame, split_cfg: dict) -> pd.Series:
    """Session ids for the full rate-1000 frame."""
    return session_id(real_rate1000_flows, int(split_cfg["session_gap_s"]))


def _assert_no_blocked_features(pipeline) -> None:
    """Assert every fitted feature name passes the blocklist (and the literals)."""
    fitted = list(pipeline.feature_names_in_)
    assert not any(is_blocked(column) for column in fitted), fitted
    forbidden = {
        "day",
        "sampling_rate",
        "device",
        "flow_start_ms",
        "flow_end_ms",
        "requested_server_name",
        "expiration_id",
    }
    for column in fitted:
        assert column not in forbidden, column
        assert not column.startswith("id_"), column
        assert not column.endswith("_scaled"), column
    assert "device" not in fitted


def test_no_blocked_column_reaches_model_inputs(synthetic_flows: pd.DataFrame) -> None:
    """Guard rail 1: neither model is fitted on a blocked/id/timestamp/scaled column."""
    label_set = sorted(synthetic_flows["device"].unique())
    for model_name, model_cfg in (("random_forest", RF_CFG), ("lightgbm", LGBM_CFG)):
        X, y = split_xy(synthetic_flows, label_set)
        numeric_cols, categorical_cols = numeric_and_categorical(X, CATEGORICAL)
        pipeline = make_pipeline(model_name, model_cfg, numeric_cols, categorical_cols, seed=0)
        pipeline.fit(X, y)
        _assert_no_blocked_features(pipeline)


def test_no_blocked_column_reaches_model_inputs_real() -> None:
    """Guard rail 1 (real flows): same check on a 2000-row rate-1 day subsample."""
    if not REAL_FLOW_FILE.exists():
        pytest.skip("real exported flows not available")
    frame = pd.read_parquet(REAL_FLOW_FILE).sample(n=2000, random_state=0)
    label_set = sorted(frame["device"].unique())
    X, y = split_xy(frame, label_set)
    numeric_cols, categorical_cols = numeric_and_categorical(X, CATEGORICAL)
    cfg = {"n_estimators": 10, "min_samples_leaf": 1, "n_jobs": 1, "class_weight": None}
    pipeline = make_pipeline("random_forest", cfg, numeric_cols, categorical_cols, seed=0)
    pipeline.fit(X, y)
    _assert_no_blocked_features(pipeline)


def _assert_no_future_training_flows(splits: dict[str, pd.DataFrame]) -> None:
    """Assert train ends before val starts and before test starts (end vs start)."""
    train, val, test = splits["train"], splits["val"], splits["test"]
    assert train["flow_end_ms"].max() <= val["flow_start_ms"].min()
    assert train["flow_end_ms"].max() <= test["flow_start_ms"].min()
    assert val["flow_end_ms"].max() <= test["flow_start_ms"].min()


def test_chronological_split_never_trains_on_future_timestamps(
    synthetic_flows: pd.DataFrame, split_cfg: dict
) -> None:
    """Guard rail 2: no training flow ends after a val/test flow starts."""
    splits, _ = chronological_split(synthetic_flows, split_cfg)
    _assert_no_future_training_flows(splits)


def test_chronological_split_never_trains_on_future_timestamps_real(
    real_rate1_split, real_rate1000_split
) -> None:
    """Guard rail 2 (real flows): strict end-vs-start ordering at rates 1 and 1000."""
    for splits, _ in (real_rate1_split, real_rate1000_split):
        _assert_no_future_training_flows(splits)


def _assert_pairwise_disjoint(
    flows: pd.DataFrame, sessions: pd.Series, splits: dict[str, pd.DataFrame]
) -> None:
    """Assert session-id and flow-id sets are pairwise disjoint across splits."""
    by_flow = dict(zip(flows["id_flow_id"], sessions, strict=True))
    session_sets = {name: set(frame["id_flow_id"].map(by_flow)) for name, frame in splits.items()}
    flow_sets = {name: set(frame["id_flow_id"]) for name, frame in splits.items()}
    for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not (session_sets[first] & session_sets[second]), (first, second)
        assert not (flow_sets[first] & flow_sets[second]), (first, second)


def test_chronological_split_sessions_and_flows_are_disjoint(
    synthetic_flows: pd.DataFrame, split_cfg: dict
) -> None:
    """Guard rail 3: session and flow ids never appear in two splits at once."""
    sessions = session_id(synthetic_flows, int(split_cfg["session_gap_s"]))
    splits, _ = chronological_split(synthetic_flows, split_cfg)
    _assert_pairwise_disjoint(synthetic_flows, sessions, splits)

    train_ids = set(splits["train"]["id_flow_id"])
    val_ids = set(splits["val"]["id_flow_id"])
    test_ids = set(splits["test"]["id_flow_id"])
    assert "bnd-train" in train_ids
    assert "bnd-val" not in val_ids
    assert "bnd-val-kept" in val_ids
    assert "bnd-test" not in test_ids


def test_chronological_split_sessions_and_flows_are_disjoint_real(
    real_rate1_flows: pd.DataFrame,
    real_rate1_sessions: pd.Series,
    real_rate1_split,
    real_rate1000_flows: pd.DataFrame,
    real_rate1000_sessions: pd.Series,
    real_rate1000_split,
) -> None:
    """Guard rail 3 (real flows): disjoint session/flow ids at rates 1 and 1000."""
    _assert_pairwise_disjoint(real_rate1_flows, real_rate1_sessions, real_rate1_split[0])
    _assert_pairwise_disjoint(real_rate1000_flows, real_rate1000_sessions, real_rate1000_split[0])


def test_random_split_shares_sessions_between_train_and_test(
    synthetic_flows: pd.DataFrame, split_cfg: dict
) -> None:
    """Guard rail 3 contrast: the random split is leaky, sharing sessions across splits."""
    sessions = session_id(synthetic_flows, int(split_cfg["session_gap_s"]))
    by_flow = dict(zip(synthetic_flows["id_flow_id"], sessions, strict=True))
    splits = random_split(synthetic_flows, split_cfg["random_split"], seed=0)
    train_sessions = set(splits["train"]["id_flow_id"].map(by_flow))
    test_sessions = set(splits["test"]["id_flow_id"].map(by_flow))
    assert train_sessions & test_sessions


def test_window_columns_never_reach_the_feature_matrix(synthetic_flows: pd.DataFrame) -> None:
    """Guard rail 5: the windowing columns are dropped before the model sees them."""
    frame = synthetic_flows.copy()
    frame["bin"] = (frame["flow_start_ms"] // 600_000).astype("int64")
    label_set = sorted(frame["device"].unique())

    X, _ = split_xy(frame, label_set)

    for column in ("flow_start_ms", "device", "bin"):
        assert column not in X.columns, column
    assert not any(column.startswith("id_") for column in X.columns)


@pytest.mark.parametrize("rule", ["start", "export", "span"])
def test_window_keys_ignores_identifier_columns(synthetic_flows: pd.DataFrame, rule: str) -> None:
    """Guard rail 5: window_keys does not read any id_* column, under every rule."""
    id_columns = [column for column in synthetic_flows.columns if column.startswith("id_")]
    stripped = synthetic_flows.drop(columns=id_columns)
    idle_timeout_ms = 120_000  # the configs/data.yaml idle timeout in ms

    full = window_keys(synthetic_flows, 10, rule=rule, idle_timeout_ms=idle_timeout_ms)
    without_ids = window_keys(stripped, 10, rule=rule, idle_timeout_ms=idle_timeout_ms)

    pd.testing.assert_frame_equal(full, without_ids)


def test_scaler_and_encoder_are_fitted_on_train_only(
    synthetic_flows: pd.DataFrame, split_cfg: dict
) -> None:
    """Guard rail 4: scaling and encoding statistics are learned from train rows only."""
    splits, _ = chronological_split(synthetic_flows, split_cfg)
    train = splits["train"]
    test = splits["test"].copy()
    test.loc[test.index[:3], "application_name"] = "ONLY_IN_TEST"

    label_set = sorted(train["device"].unique())
    X_train, y_train = split_xy(train, label_set)
    X_test, _ = split_xy(test, label_set)
    numeric_cols, categorical_cols = numeric_and_categorical(X_train, CATEGORICAL)

    pipeline = make_pipeline("random_forest", RF_CFG, numeric_cols, categorical_cols, seed=0)
    pipeline.fit(X_train, y_train)

    preprocessor = pipeline.named_steps["features"]
    scaler = preprocessor.named_transformers_["num"].named_steps["scaler"]
    encoder = preprocessor.named_transformers_["cat"].named_steps["onehot"]

    imputed = X_train[numeric_cols].fillna(X_train[numeric_cols].median())
    assert np.allclose(scaler.mean_, imputed.mean().to_numpy())
    assert scaler.n_samples_seen_ == len(X_train)

    assert (X_test["application_name"] == "ONLY_IN_TEST").any()
    assert all("ONLY_IN_TEST" not in set(categories) for categories in encoder.categories_)

    mean_before = scaler.mean_.copy()
    categories_before = [categories.copy() for categories in encoder.categories_]
    pipeline.predict(X_test)
    assert np.array_equal(scaler.mean_, mean_before)
    assert all(
        np.array_equal(after, before)
        for after, before in zip(encoder.categories_, categories_before, strict=True)
    )


def test_requested_server_name_still_blocked_for_split_xy(
    synthetic_flows: pd.DataFrame,
) -> None:
    """Guard rail 6: the DNS-only column stays blocked for the RF/LightGBM path."""
    assert is_blocked("requested_server_name")
    X, _ = split_xy(synthetic_flows, sorted(synthetic_flows["device"].unique()))
    assert "requested_server_name" not in X.columns


def _dns_frame() -> pd.DataFrame:
    """Return a tiny frame with two devices, DNS names and identifier columns."""
    rows = []
    for device, name in (("dev_a", "cam.home.arpa"), ("dev_b", "printer.office.net")):
        for index in range(4):
            rows.append(
                {
                    "device": device,
                    "flow_start_ms": index * 600_000,
                    "application_name": "DNS",
                    "dst_port": 53,
                    "requested_server_name": name,
                    "id_src_mac": f"aa:bb:cc:00:00:0{device[-1]}",
                    "id_flow_id": f"{device}-{index}",
                }
            )
    return pd.DataFrame(rows)


def test_dns_model_never_reads_identifier_columns() -> None:
    """Guard rail 6: the DNS model's output is identical without the id_* columns."""
    cfg = {
        "analyzer": "char_wb",
        "ngram_min": 1,
        "ngram_max": 3,
        "min_df": 1,
        "C": 1.0,
        "max_iter": 1000,
        "class_weight": "balanced",
    }
    frame = _dns_frame()
    label_set = ["dev_a", "dev_b"]
    id_columns = [column for column in frame.columns if column.startswith("id_")]
    stripped = frame.drop(columns=id_columns)

    full_pipeline = fit_dns(frame, label_set, 10, cfg)
    stripped_pipeline = fit_dns(stripped, label_set, 10, cfg)
    full_preds = predict_dns(full_pipeline, frame, 10)
    stripped_preds = predict_dns(stripped_pipeline, stripped, 10)

    pd.testing.assert_frame_equal(full_preds, stripped_preds)
    assert not any(column.startswith("id_") for column in full_preds.columns)
