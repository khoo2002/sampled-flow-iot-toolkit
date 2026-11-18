"""Tests for the DNS TF-IDF baseline (synthetic frames only)."""

from __future__ import annotations

import pandas as pd

from iotdrift.models.dns_tfidf import (
    fit_dns,
    is_dns_flow,
    predict_dns,
    window_documents,
)

# Small fast settings: short n-grams and min_df=1 so toy documents are kept.
CFG = {
    "analyzer": "char_wb",
    "ngram_min": 1,
    "ngram_max": 3,
    "min_df": 1,
    "C": 1.0,
    "max_iter": 1000,
    "class_weight": "balanced",
}


def _frame(records: list[tuple[str, int, str, int, str | None]]) -> pd.DataFrame:
    """Build a flow frame with the five columns the DNS model reads."""
    return pd.DataFrame(
        {
            "device": [record[0] for record in records],
            "flow_start_ms": [record[1] for record in records],
            "application_name": [record[2] for record in records],
            "dst_port": [record[3] for record in records],
            "requested_server_name": [record[4] for record in records],
        }
    )


def test_is_dns_flow_rule() -> None:
    """DNS = (app starts with DNS or dst_port 53) AND a non-empty server name."""
    frame = _frame(
        [
            ("A", 0, "DNS", 53, "example.com"),
            ("A", 0, "HTTP", 53, "example.com"),  # port 53 alone is enough
            ("A", 0, "DNS", 1234, "example.com"),  # app name alone is enough
            ("A", 0, "HTTP", 443, "example.com"),  # neither
            ("A", 0, "DNS", 53, None),  # no name
            ("A", 0, "DNS", 53, ""),  # empty name
        ]
    )
    assert list(is_dns_flow(frame)) == [True, True, True, False, False, False]


def test_window_documents_join_in_time_order() -> None:
    """One document per (device, bin) in flow-start order; non-DNS rows ignored."""
    frame = _frame(
        [
            ("A", 0, "DNS", 53, "B.com"),
            ("A", 60_000, "DNS", 53, "a.com"),
            ("A", 11 * 60_000, "DNS", 53, "c.com"),
            ("B", 0, "HTTP", 443, "x.com"),
        ]
    )
    documents = window_documents(frame, 10).set_index(["device", "bin"])

    assert documents.loc[("A", 0), "doc"] == "b.com a.com"
    assert documents.loc[("A", 1), "doc"] == "c.com"
    assert ("B", 0) not in documents.index


def test_window_documents_empty_without_dns() -> None:
    """A frame with no DNS flow yields no documents."""
    frame = _frame([("A", 0, "HTTP", 443, "x.com")])
    documents = window_documents(frame, 10)

    assert list(documents.columns) == ["device", "bin", "doc"]
    assert documents.empty


def test_fit_predict_two_devices_distinct_domains() -> None:
    """Two devices with different domains get the right window predictions."""
    train = _frame(
        [
            ("A", 0, "DNS", 53, "cam-a.home.arpa"),
            ("A", 10 * 60_000, "DNS", 53, "cam-a.home.arpa"),
            ("B", 0, "DNS", 53, "printer-b.office.net"),
            ("B", 10 * 60_000, "DNS", 53, "printer-b.office.net"),
        ]
    )
    pipeline = fit_dns(train, ["A", "B"], 10, CFG)
    test = _frame(
        [
            ("A", 0, "DNS", 53, "cam-a.home.arpa"),
            ("B", 0, "DNS", 53, "printer-b.office.net"),
            ("A", 20 * 60_000, "HTTP", 443, "no-dns.example"),  # no DNS -> no prediction
        ]
    )
    predictions = predict_dns(pipeline, test, 10)
    by_window = {(row.device, row.bin): row.pred for row in predictions.itertuples()}

    assert by_window[("A", 0)] == "A"
    assert by_window[("B", 0)] == "B"
    assert ("A", 2) not in by_window
    assert len(predictions) == 2
