"""DNS TF-IDF + logistic-regression baseline (Maali et al.).

The task is domestic IoT device identification from the DNS lookups a device
makes.  For every ``(device, bin)`` window the document is the space-joined,
lower-cased ``requested_server_name`` values of that window's DNS flows, in
time order.  A TF-IDF vectoriser over character n-grams feeds a logistic
regression; Maali et al. found this the most stable baseline across networks.

Scope of ``requested_server_name``: it stays **BLOCKED** for the Random Forest
and LightGBM baselines (``iotdrift.features.blocklist`` is unchanged) because it
is a near-identifier.  This model is the only reader, and it reads it at window
level only -- the flow-level feature matrix never sees it.  The ``device``
column is the label throughout; no ``id_*`` column is read.

Only windows that contain at least one DNS flow with a non-empty server name
get a prediction.  A window with no DNS simply has no prediction, so
``score_windows`` counts it as missed; its coverage is reported next to the
window macro-F1, and the covered-only macro-F1 is the "skip windows without DNS"
number.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from iotdrift.eval.windows import window_keys


def is_dns_flow(df: pd.DataFrame) -> pd.Series:
    """Return ``True`` where a flow looks like a DNS query with a name.

    A flow is DNS when ``application_name`` starts with ``DNS`` (case
    insensitive) or ``dst_port`` is 53, and it carries a non-empty
    ``requested_server_name`` (an empty or missing name cannot be a document).
    """
    app = df["application_name"].astype(str).str.upper().str.startswith("DNS")
    port = df["dst_port"] == 53
    names = df["requested_server_name"]
    has_name = names.notna() & (names.astype(str).str.strip() != "")
    return (app | port) & has_name


def window_documents(
    df: pd.DataFrame,
    bin_minutes: int,
    rule: str = "start",
    idle_timeout_ms: int | None = None,
) -> pd.DataFrame:
    """Return one DNS document per ``(device, bin)``, in time order.

    A flow is binned with :func:`iotdrift.eval.windows.window_keys` under
    ``rule`` (the same mapping the window evaluation uses), so under ``span`` a
    spanning DNS flow contributes to every bin it touches.  The document joins
    the lower-cased requested server names of the window's DNS flows with single
    spaces, ordered by flow start.  Returns ``["device", "bin", "doc"]``.
    """
    empty = pd.DataFrame({"device": [], "bin": [], "doc": []})
    dns = df[is_dns_flow(df)].reset_index(drop=True)
    if dns.empty:
        return empty

    keys = window_keys(dns, bin_minutes, rule=rule, idle_timeout_ms=idle_timeout_ms)
    rows = keys["_row"].to_numpy()
    frame = keys.assign(
        _name=dns["requested_server_name"].astype(str).str.lower().to_numpy()[rows],
        _start=dns["flow_start_ms"].to_numpy()[rows],
    ).sort_values("_start", kind="stable")

    grouped = frame.groupby(["device", "bin"], sort=True)["_name"].apply(" ".join)
    documents = grouped.reset_index()
    documents.columns = empty.columns
    return documents


def make_dns_pipeline(cfg: dict[str, Any]) -> Pipeline:
    """Build the TF-IDF + logistic-regression pipeline from a config dict.

    ``cfg`` holds ``analyzer``, ``ngram_min``/``ngram_max``, ``min_df``, ``C``,
    ``max_iter`` and ``class_weight``.  The vectoriser lower-cases text (the
    documents are already lower-cased, so this is a safety net).
    """
    vectorizer = TfidfVectorizer(
        analyzer=str(cfg.get("analyzer", "char_wb")),
        ngram_range=(int(cfg.get("ngram_min", 3)), int(cfg.get("ngram_max", 5))),
        min_df=int(cfg.get("min_df", 2)),
        lowercase=True,
    )
    classifier = LogisticRegression(
        C=float(cfg.get("C", 1.0)),
        max_iter=int(cfg.get("max_iter", 2000)),
        class_weight=cfg.get("class_weight", "balanced"),
    )
    return Pipeline(steps=[("tfidf", vectorizer), ("clf", classifier)])


def fit_dns(
    train_df: pd.DataFrame,
    label_set: list[str],
    bin_minutes: int,
    cfg: dict[str, Any],
    rule: str = "start",
    idle_timeout_ms: int | None = None,
) -> Pipeline:
    """Fit the DNS pipeline on the training windows of the label-set devices."""
    documents = window_documents(train_df, bin_minutes, rule=rule, idle_timeout_ms=idle_timeout_ms)
    documents = documents[documents["device"].isin(label_set)]
    if documents.empty:
        raise ValueError("no DNS training documents for the label set")
    pipeline = make_dns_pipeline(cfg)
    pipeline.fit(documents["doc"], documents["device"])
    return pipeline


def predict_dns(
    pipeline: Pipeline,
    test_df: pd.DataFrame,
    bin_minutes: int,
    rule: str = "start",
    idle_timeout_ms: int | None = None,
) -> pd.DataFrame:
    """Return window-level DNS predictions ``["device", "bin", "pred"]``.

    Only windows that have a DNS document get a prediction; every other window
    is absent and ``score_windows`` will count it as missed.
    """
    documents = window_documents(test_df, bin_minutes, rule=rule, idle_timeout_ms=idle_timeout_ms)
    if documents.empty:
        return pd.DataFrame({"device": [], "bin": [], "pred": []})
    predictions = pipeline.predict(documents["doc"])
    return pd.DataFrame(
        {
            "device": documents["device"].to_numpy(),
            "bin": documents["bin"].to_numpy(),
            "pred": predictions,
        }
    )
