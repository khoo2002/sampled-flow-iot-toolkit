"""Tests for the Task J-b determinism switches and helpers.

Covers the NFStream ``n_meters`` default (the historical kwargs), the
canonicalise/hash helper, the ``--final`` model-config builder and the output
tag helper.
"""

from __future__ import annotations

from types import SimpleNamespace

import nfstream
import pandas as pd

from iotdrift.data import flows
from iotdrift.eval.report import final_tag
from iotdrift.models.train import build_model_configs

EXPECTED_KWARGS = {
    "source": "x.pcap",
    "decode_tunnels": True,
    "idle_timeout": 120,
    "active_timeout": 1800,
    "accounting_mode": 1,
    "n_dissections": 20,
    "statistical_analysis": True,
    "splt_analysis": 0,
    "n_meters": 0,
}


class _FakeStreamer:
    """Capture the NFStreamer kwargs and return an empty frame."""

    calls: list[dict] = []

    def __init__(self, **kwargs) -> None:
        _FakeStreamer.calls.append(kwargs)

    def to_pandas(self, columns_to_anonymize=None) -> pd.DataFrame:
        return pd.DataFrame({"a": [1]})


def _cfg(**flows_overrides) -> SimpleNamespace:
    return SimpleNamespace(
        flows={
            "idle_timeout_s": 120,
            "active_timeout_s": 1800,
            "n_dissections": 20,
            **flows_overrides,
        }
    )


def test_export_flows_default_keeps_historical_kwargs(monkeypatch) -> None:
    """With no n_meters setting the NFStreamer kwargs are unchanged (0)."""
    _FakeStreamer.calls = []
    monkeypatch.setattr(nfstream, "NFStreamer", _FakeStreamer)

    flows.export_flows("x.pcap", _cfg())

    assert _FakeStreamer.calls[0] == EXPECTED_KWARGS


def test_export_flows_n_meters_config_and_override(monkeypatch) -> None:
    """The config value is used, and an explicit argument overrides it."""
    _FakeStreamer.calls = []
    monkeypatch.setattr(nfstream, "NFStreamer", _FakeStreamer)

    flows.export_flows("x.pcap", _cfg(n_meters=1))
    flows.export_flows("x.pcap", _cfg(n_meters=1), n_meters=4)

    assert _FakeStreamer.calls[0]["n_meters"] == 1
    assert _FakeStreamer.calls[1]["n_meters"] == 4


def _canonical_frame() -> pd.DataFrame:
    """A two-row flow table with the canonical sort columns and id_flow_id."""
    return pd.DataFrame(
        {
            "id_flow_id": ["x-0", "x-1"],
            "flow_start_ms": [10, 20],
            "flow_end_ms": [11, 21],
            "id_src_ip": ["b", "a"],
            "id_dst_ip": ["d", "c"],
            "src_port": [1, 2],
            "dst_port": [3, 4],
            "protocol": [6, 6],
            "packets": [1, 2],
            "bytes": [100, 200],
        }
    )


def test_canonical_frame_ignores_id_flow_id_and_row_order() -> None:
    """Reordered tables with different id_flow_id canonicalise and hash equal."""
    frame = _canonical_frame()
    reordered = frame.iloc[::-1].copy()
    reordered["id_flow_id"] = ["y-0", "y-1"]

    canonical = flows.canonical_flow_frame(frame)
    assert "id_flow_id" not in canonical.columns
    assert canonical.equals(flows.canonical_flow_frame(reordered))
    assert flows.flow_table_hash(frame) == flows.flow_table_hash(reordered)


def test_canonical_frame_changes_with_the_flows() -> None:
    """A different flow set hashes differently."""
    frame = _canonical_frame()
    changed = frame.copy()
    changed.loc[0, "bytes"] = 999

    assert flows.flow_table_hash(frame) != flows.flow_table_hash(changed)


BASELINE_MODELS = {
    "random_forest": {"n_estimators": 300, "n_jobs": 8},
    "lightgbm": {"n_estimators": 400, "n_jobs": 8, "verbose": -1},
}


def test_build_model_configs_without_final_is_unchanged() -> None:
    """No --final returns copies of the baseline configs, untouched."""
    configs = build_model_configs(["random_forest", "lightgbm"], BASELINE_MODELS, final=False)

    assert configs == BASELINE_MODELS
    configs["random_forest"]["n_jobs"] = 3
    assert BASELINE_MODELS["random_forest"]["n_jobs"] == 8


def test_build_model_configs_final_sets_single_threaded() -> None:
    """--final pins n_jobs=1 and makes LightGBM deterministic."""
    configs = build_model_configs(["random_forest", "lightgbm"], BASELINE_MODELS, final=True)

    assert configs["random_forest"]["n_jobs"] == 1
    assert "deterministic" not in configs["random_forest"]
    assert configs["lightgbm"]["n_jobs"] == 1
    assert configs["lightgbm"]["deterministic"] is True
    assert BASELINE_MODELS["lightgbm"]["n_jobs"] == 8


def test_build_model_configs_skips_unknown_models() -> None:
    """Models without a baseline config (e.g. dns_tfidf) are skipped."""
    configs = build_model_configs(["random_forest", "dns_tfidf"], BASELINE_MODELS)

    assert set(configs) == {"random_forest"}


def test_final_tag() -> None:
    """--final appends a tag and leaves development tags alone."""
    assert final_tag(None, False) is None
    assert final_tag("smoke", False) == "smoke"
    assert final_tag(None, True) == "final"
    assert final_tag("smoke", True) == "smoke_final"
