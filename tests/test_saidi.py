"""Tests for the Task M-b Saidi-style rule baseline (synthetic data only)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from iotdrift.eval.accumulators import episode_flow_index
from iotdrift.eval.saidi import build_signatures, decide, episode_decisions, flow_items

MINUTE_MS = 60_000


def _item_frame() -> pd.DataFrame:
    """Four flows: a DNS name, a blank DNS name and two non-DNS flows."""
    return pd.DataFrame(
        {
            "application_name": ["DNS", "DNS", "TLS", "HTTP"],
            "dst_port": [53, 53, 443, 80],
            "requested_server_name": ["Google.COM", "   ", "x", ""],
            "id_dst_ip": ["1.1.1.1", "1.1.1.1", "2.2.2.2", "3.3.3.3"],
        }
    )


# --------------------------------------------------------------------------- #
# Item extraction
# --------------------------------------------------------------------------- #
def test_flow_items_lowercases_names_and_formats_endpoints() -> None:
    """A DNS name is stripped/lower-cased; a blank name is ignored; endpoints are ``ep:ip:port``."""
    items = flow_items(_item_frame(), {"domain", "endpoint"})

    assert items[0] == frozenset({"dom:google.com", "ep:1.1.1.1:53"})
    # The blank server name is dropped, the endpoint stays.
    assert items[1] == frozenset({"ep:1.1.1.1:53"})
    assert items[2] == frozenset({"ep:2.2.2.2:443"})
    assert items[3] == frozenset({"ep:3.3.3.3:80"})


def test_flow_items_respects_the_requested_kinds() -> None:
    """Domain-only keeps just DNS names; endpoint-only keeps just IP:port pairs."""
    domains = flow_items(_item_frame(), {"domain"})
    assert domains[0] == frozenset({"dom:google.com"})
    assert domains[2] == frozenset()

    endpoints = flow_items(_item_frame(), {"endpoint"})
    assert endpoints[0] == frozenset({"ep:1.1.1.1:53"})


# --------------------------------------------------------------------------- #
# Signatures
# --------------------------------------------------------------------------- #
def _signature_frame() -> pd.DataFrame:
    """A shared DNS name plus a device-specific endpoint for each of A and B."""
    return pd.DataFrame(
        {
            "device": ["A", "B", "A"],
            "application_name": ["DNS", "DNS", "DNS"],
            "dst_port": [53, 53, 53],
            "requested_server_name": ["shared.com", "shared.com", "a-only.com"],
            "id_dst_ip": ["9.9.9.9", "8.8.8.8", "7.7.7.7"],
        }
    )


def test_build_signatures_drop_shared_removes_the_shared_item_from_both() -> None:
    """drop_shared removes an item held by >= 2 devices; it stays without the flag."""
    kept = build_signatures(_signature_frame(), ["A", "B"], {"domain", "endpoint"}, False)
    assert "dom:shared.com" in kept["A"]
    assert "dom:shared.com" in kept["B"]

    dropped = build_signatures(_signature_frame(), ["A", "B"], {"domain", "endpoint"}, True)
    assert "dom:shared.com" not in dropped["A"]
    assert "dom:shared.com" not in dropped["B"]
    assert dropped["A"] == frozenset({"dom:a-only.com", "ep:9.9.9.9:53", "ep:7.7.7.7:53"})
    assert dropped["B"] == frozenset({"ep:8.8.8.8:53"})


def test_build_signatures_keeps_a_device_with_an_empty_signature() -> None:
    """A label-set device with no training flows stays with an empty signature."""
    signatures = build_signatures(_signature_frame(), ["A", "B", "C"], {"domain"}, True)
    assert signatures["C"] == frozenset()


# --------------------------------------------------------------------------- #
# decide
# --------------------------------------------------------------------------- #
def test_decide_threshold_and_tie_break() -> None:
    """Highest score wins; ties go to the larger overlap, then alphabetically."""
    # Different scores: B scores 1.0, A scores 0.75.
    assert decide({"A": 3, "B": 3}, {"A": 4, "B": 3}, 0.5) == "B"
    # Equal score and equal overlap: alphabetical.
    assert decide({"A": 2, "B": 2}, {"A": 4, "B": 4}, 0.5) == "A"
    # Equal score, larger overlap wins.
    assert decide({"A": 2, "B": 3}, {"A": 4, "B": 6}, 0.4) == "B"
    # Equal perfect scores: alphabetical.
    assert decide({"A": 4, "B": 4}, {"A": 4, "B": 4}, 1.0) == "A"


def test_decide_below_threshold_or_empty_signature_is_none() -> None:
    """No candidate reaching f, or an empty signature (score 0), predicts ``none``."""
    assert decide({"A": 1}, {"A": 4}, 0.5) == "none"
    assert decide({"A": 0}, {"A": 0}, 0.5) == "none"


# --------------------------------------------------------------------------- #
# Episodes
# --------------------------------------------------------------------------- #
def _index(devices: list[str], avail_ms: list[int]):
    """Build an ``episode_flow_index`` from a tiny device/availability list."""
    return episode_flow_index(
        np.asarray(devices, dtype=object), np.asarray(avail_ms, dtype="int64")
    )


def test_adaptive_time_is_the_first_crossing_flow() -> None:
    """The adaptive decision stops at the avail time of the first flow that reaches f."""
    index = _index(["A", "A"], [30_000, 90_000])
    flow_ids = [frozenset({1}), frozenset({2})]
    signatures = {"A": frozenset({1}), "B": frozenset({2})}
    episodes = pd.DataFrame({"device": ["A"], "start_ms": [0]})

    out = episode_decisions(episodes, index, flow_ids, signatures, [60_000], [1.0], 240 * MINUTE_MS)

    assert out["adaptive_pred"][1.0][0] == "A"
    # A's signature is fully observed at the first flow, 30 s after the start.
    assert out["adaptive_time_minutes"][1.0][0] == pytest.approx(0.5)
    assert bool(out["adaptive_undecided"][1.0][0]) is False


def test_adaptive_undecided_at_the_cap_is_none() -> None:
    """A candidate never observed by the cap gives ``none`` and time = cap."""
    index = _index(["A"], [30_000])
    signatures = {"A": frozenset({9})}
    episodes = pd.DataFrame({"device": ["A"], "start_ms": [0]})

    out = episode_decisions(
        episodes, index, [frozenset({1})], signatures, [60_000], [1.0], 240 * MINUTE_MS
    )

    assert out["adaptive_pred"][1.0][0] == "none"
    assert out["adaptive_time_minutes"][1.0][0] == pytest.approx(240.0)
    assert bool(out["adaptive_undecided"][1.0][0]) is True


def test_adaptive_undecided_with_overlap_is_forced_at_the_cap() -> None:
    """Below f by the cap but with some overlap: undecided, forced to the best candidate."""
    index = _index(["A"], [30_000])
    signatures = {"A": frozenset({1, 2, 3, 4}), "B": frozenset({5})}
    episodes = pd.DataFrame({"device": ["A"], "start_ms": [0]})

    out = episode_decisions(
        episodes, index, [frozenset({1})], signatures, [60_000], [0.5], 240 * MINUTE_MS
    )

    assert out["adaptive_pred"][0.5][0] == "A"
    assert out["adaptive_time_minutes"][0.5][0] == pytest.approx(240.0)
    assert bool(out["adaptive_undecided"][0.5][0]) is True


def test_budget_excludes_a_flow_at_or_after_s_plus_t() -> None:
    """A flow with avail_ms >= s + t does not count at budget t (but does later)."""
    index = _index(["A"], [30_000])
    flow_ids = [frozenset({1})]
    signatures = {"A": frozenset({1})}
    episodes = pd.DataFrame({"device": ["A"], "start_ms": [0]})

    out = episode_decisions(
        episodes, index, flow_ids, signatures, [30_000, 60_000], [1.0], 240 * MINUTE_MS
    )

    assert out["budget_pred"][30_000][1.0][0] == "none"
    assert out["budget_pred"][60_000][1.0][0] == "A"
