"""Tests for the shared-service Saidi arm (iotdrift.eval.saidi_services)."""

from __future__ import annotations

from iotdrift.eval.saidi_services import (
    drop_shared_services,
    endpoint_ip_port,
    shared_destination_ips,
)


def test_endpoint_ip_port_handles_ipv4_ipv6_and_domains() -> None:
    assert endpoint_ip_port("ep:1.2.3.4:443") == ("1.2.3.4", "443")
    assert endpoint_ip_port("ep:fe80::1:123") == ("fe80::1", "123")
    assert endpoint_ip_port("dom:example.com") is None


def test_shared_destination_ips_counts_devices_not_ports() -> None:
    train = {
        "a": {"ep:9.9.9.9:443", "ep:9.9.9.9:80", "ep:1.1.1.1:443"},
        "b": {"ep:9.9.9.9:8443", "dom:x.com"},
        "c": {"ep:1.1.1.1:443"},
    }
    # 9.9.9.9 is seen by a and b (different ports), 1.1.1.1 by a and c
    assert shared_destination_ips(train) == {"9.9.9.9", "1.1.1.1"}
    assert shared_destination_ips(train, min_devices=3) == set()


def test_drop_shared_services_removes_ports_and_shared_ips_only() -> None:
    signatures = {
        "a": frozenset({"ep:5.5.5.5:123", "ep:7.7.7.7:443", "ep:9.9.9.9:80", "dom:a.example"}),
        "b": frozenset({"ep:6.6.6.6:53", "ep:8.8.4.4:8080"}),
        "c": frozenset(),
    }
    train = {
        "a": {"ep:5.5.5.5:123", "ep:7.7.7.7:443", "ep:9.9.9.9:80", "dom:a.example"},
        "b": {"ep:6.6.6.6:53", "ep:8.8.4.4:8080", "ep:9.9.9.9:443"},
        "c": set(),
    }
    out = drop_shared_services(signatures, train)
    # NTP (123) and DNS (53) endpoints go; 9.9.9.9 is shared by a and b (other port)
    assert out["a"] == frozenset({"ep:7.7.7.7:443", "dom:a.example"})
    assert out["b"] == frozenset({"ep:8.8.4.4:8080"})
    assert out["c"] == frozenset()  # every device is kept


def test_drop_shared_services_is_a_subset_of_the_input() -> None:
    signatures = {"a": frozenset({"ep:1.2.3.4:443"}), "b": frozenset({"ep:4.3.2.1:22"})}
    out = drop_shared_services(signatures, {"a": {"ep:1.2.3.4:443"}, "b": {"ep:4.3.2.1:22"}})
    assert all(out[d] <= signatures[d] for d in signatures)
    assert out == signatures  # nothing shared, no service port


def test_ports_only_keeps_shared_ips() -> None:
    signatures = {
        "a": frozenset({"ep:5.5.5.5:123", "ep:9.9.9.9:80"}),
        "b": frozenset({"ep:6.6.6.6:53"}),
    }
    train = {"a": {"ep:5.5.5.5:123", "ep:9.9.9.9:80"}, "b": {"ep:6.6.6.6:53", "ep:9.9.9.9:443"}}
    out = drop_shared_services(signatures, train, drop_shared_ips=False)
    assert out["a"] == frozenset({"ep:9.9.9.9:80"})  # shared IP kept, NTP dropped
    assert out["b"] == frozenset()
