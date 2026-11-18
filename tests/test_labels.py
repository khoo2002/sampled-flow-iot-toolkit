"""Tests for device MAC lookup and flow endpoint labelling."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from iotdrift.data import labels

DEVICE_A = "aa:bb:cc:dd:ee:ff"
DEVICE_B = "11:22:33:44:55:66"
GATEWAY = "02:00:00:00:00:01"


def _macs() -> dict[str, str]:
    return {DEVICE_A: "Alpha", DEVICE_B: "Beta"}


def _devices_csv(tmp_path: Path) -> Path:
    path = tmp_path / "devices.csv"
    path.write_text(
        "device,mac,summary_name,first_seen,last_seen\n"
        f"Alpha,{DEVICE_A.upper()},Alpha,2016-01-01,2016-02-01\n"
        f"Beta,{DEVICE_B},Beta,2016-01-01,2016-02-01\n",
        encoding="utf-8",
    )
    return path


def test_load_device_macs_reads_and_lowercases(tmp_path: Path) -> None:
    assert labels.load_device_macs(_devices_csv(tmp_path)) == {DEVICE_A: "Alpha", DEVICE_B: "Beta"}


def test_is_device_to_device_flags_only_two_device_flows(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {
            "id_src_mac": [DEVICE_A, DEVICE_A.upper(), DEVICE_A, GATEWAY, GATEWAY],
            "id_dst_mac": [DEVICE_B, DEVICE_B, GATEWAY, DEVICE_B.upper(), "02:00:00:00:00:02"],
        }
    )

    flags = labels.is_device_to_device(frame, _devices_csv(tmp_path))

    assert list(flags) == [True, True, False, False, False]


def test_src_device_wins_when_both_are_devices() -> None:
    assert labels.label_flow(DEVICE_A, DEVICE_B, _macs()) == ("Alpha", "src")


def test_dst_only_device_is_labelled_with_dst_side() -> None:
    assert labels.label_flow(GATEWAY, DEVICE_B, _macs()) == ("Beta", "dst")


def test_neither_endpoint_is_a_device() -> None:
    assert labels.label_flow(GATEWAY, "02:00:00:00:00:02", _macs()) == (None, None)


def test_mac_lookup_is_case_insensitive() -> None:
    assert labels.label_flow(DEVICE_A.upper(), GATEWAY, _macs()) == ("Alpha", "src")
