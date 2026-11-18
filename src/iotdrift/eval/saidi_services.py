"""Round 5 follow-up (owner item 4): Saidi-style signatures without well-known shared services.

The main Saidi arm drops an item that appears in >= 2 devices' signatures.  An
NTP pool server that only one device happened to use during training survives
that filter and later causes false declarations (``saidi_diagnosis.md``).  This
arm additionally drops, from every signature:

* every endpoint item whose destination port is a shared service (NTP 123,
  DNS 53 by default), and
* every endpoint item whose destination IP was seen (on any port) for >= 2
  devices across the whole training period.

Domain items are left as the main arm leaves them (shared names are already
dropped there).  Items have the forms ``ep:<ip>:<port>`` and ``dom:<name>``
(``iotdrift.eval.saidi.flow_items``); IPv6 addresses contain ``:``, so the port
is split off at the LAST colon.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

SHARED_SERVICE_PORTS = (123, 53)


def endpoint_ip_port(item: str) -> tuple[str, str] | None:
    """``(ip, port)`` of an ``ep:`` item, or None for any other item."""
    if not item.startswith("ep:"):
        return None
    ip, _, port = item[3:].rpartition(":")
    return ip, port


def _port_number(port: str) -> int | None:
    try:
        return int(float(port))
    except ValueError:
        return None


def shared_destination_ips(
    train_items: Mapping[str, Iterable[str]], min_devices: int = 2
) -> set[str]:
    """Destination IPs that occur (any port) in the training items of >= ``min_devices`` devices."""
    owners: dict[str, set[str]] = {}
    for device, items in train_items.items():
        for item in items:
            parts = endpoint_ip_port(item)
            if parts is not None:
                owners.setdefault(parts[0], set()).add(str(device))
    return {ip for ip, devices in owners.items() if len(devices) >= min_devices}


def drop_shared_services(
    signatures: Mapping[str, frozenset[str]],
    train_items: Mapping[str, Iterable[str]],
    ports: Iterable[int] = SHARED_SERVICE_PORTS,
    min_devices: int = 2,
    drop_shared_ips: bool = True,
) -> dict[str, frozenset[str]]:
    """Remove shared-service endpoints and shared destination IPs from every signature.

    ``signatures`` are the main-arm signatures (``build_signatures``) and
    ``train_items`` the per-device item sets of the training period BEFORE the
    shared-item filter.  With ``drop_shared_ips=False`` only the service ports are
    removed (the "ports" arm).  Every device is kept, even with an empty signature.
    """
    port_set = {int(port) for port in ports}
    shared_ips = shared_destination_ips(train_items, min_devices) if drop_shared_ips else set()
    out: dict[str, frozenset[str]] = {}
    for device, items in signatures.items():
        kept = set()
        for item in items:
            parts = endpoint_ip_port(item)
            if parts is not None:
                ip, port = parts
                if _port_number(port) in port_set or ip in shared_ips:
                    continue
            kept.add(item)
        out[device] = frozenset(kept)
    return out
