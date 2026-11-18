"""Map flow endpoint MAC addresses to IoT device labels."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_device_macs(devices_csv: str | Path) -> dict[str, str]:
    """Read ``devices.csv`` and return a ``{mac: device}`` dict."""
    frame = pd.read_csv(devices_csv, encoding="utf-8")
    frame["mac"] = frame["mac"].astype(str).str.strip().str.lower()
    return dict(zip(frame["mac"], frame["device"], strict=True))


def is_device_to_device(df: pd.DataFrame, devices_csv: str | Path) -> pd.Series:
    """Return ``True`` where both flow endpoints are IoT devices.

    ``devices_csv`` is the device catalogue; MAC matching is case-insensitive.
    The returned Series is aligned with ``df.index``.
    """
    device_macs = set(load_device_macs(devices_csv))
    src = df["id_src_mac"].astype(str).str.strip().str.lower()
    dst = df["id_dst_mac"].astype(str).str.strip().str.lower()
    return src.isin(device_macs) & dst.isin(device_macs)


def label_flow(
    src_mac: str,
    dst_mac: str,
    mac_to_device: dict[str, str],
) -> tuple[str | None, str | None]:
    """Return ``(device, side)`` for a flow.

    ``side`` is ``"src"`` or ``"dst"`` depending on which endpoint matched.
    If both endpoints are devices, the source wins.  Returns ``(None, None)``
    when neither endpoint is a device.
    """
    src_mac = str(src_mac).strip().lower()
    dst_mac = str(dst_mac).strip().lower()
    if src_mac in mac_to_device:
        return mac_to_device[src_mac], "src"
    if dst_mac in mac_to_device:
        return mac_to_device[dst_mac], "dst"
    return None, None
