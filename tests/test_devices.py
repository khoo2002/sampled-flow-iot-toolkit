"""Tests for parsing pcaps.zip members and building the device table."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd
import pytest

from iotdrift.data import devices

SUMMARY_CSV = (
    "﻿Device Name,Device MAC Address,First Seen,Last Seen,Number of Packets,Number of Flows\n"
    'AmazonEcho,44:65:0d:56:cc:d3,30/9/2016,24/3/2017,"4,667k",246k\n'
    "NestProtect,18:b4:30:25:be:e4,30/9/2016,13/4/2017,703k,257k\n"
    "HelloBarbie,28:c2:dd:ff:a5:2d,2/3/2017,13/4/2017,5k,<1k\n"
)


def _make_zip(zip_path: Path, members: dict[str, bytes]) -> None:
    with zipfile.ZipFile(zip_path, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)


@pytest.fixture()
def summary_csv(tmp_path: Path) -> Path:
    path = tmp_path / "device_pcap_summary.csv"
    path.write_text(SUMMARY_CSV, encoding="utf-8")
    return path


@pytest.fixture()
def pcaps_zip(tmp_path: Path) -> Path:
    path = tmp_path / "pcaps.zip"
    _make_zip(
        path,
        {
            "pcaps/": b"",
            "pcaps/AmazonEcho_44650d56ccd3.pcap": b"not a real pcap",
            "pcaps/NestProtectSmokeAlarm_18b43025bee4.pcap": b"not a real pcap",
            "pcaps/TribySpeaker_18B79E022044.pcap": b"not a real pcap",
            "pcaps/TPLinkCamera_f4f26D9351f1.pcap": b"not a real pcap",
            "pcaps/WithingsBabyMonitor_0024e41118a8.pcapng": b"not a real pcap",
        },
    )
    return path


def test_normalize_mac_accepts_common_formats() -> None:
    assert devices.normalize_mac("44:65:0d:56:cc:d3") == "44:65:0d:56:cc:d3"
    assert devices.normalize_mac("44-65-0D-56-CC-D3") == "44:65:0d:56:cc:d3"
    assert devices.normalize_mac("44650d56ccd3") == "44:65:0d:56:cc:d3"
    assert devices.normalize_mac("18B79E022044") == "18:b7:9e:02:20:44"
    assert devices.normalize_mac("f4f26D9351f1") == "f4:f2:6d:93:51:f1"


def test_normalize_mac_rejects_bad_length() -> None:
    with pytest.raises(ValueError, match="12 hex digits"):
        devices.normalize_mac("44:65:0d:56:cc")


def test_parse_pcap_member_handles_pcap_and_pcapng() -> None:
    member = devices.parse_pcap_member("pcaps/TribySpeaker_18B79E022044.pcap")
    assert member is not None
    assert member.device_name == "TribySpeaker"
    assert member.mac_address == "18:b7:9e:02:20:44"

    member = devices.parse_pcap_member("pcaps/WithingsBabyMonitor_0024e41118a8.pcapng")
    assert member is not None
    assert member.device_name == "WithingsBabyMonitor"
    assert member.mac_address == "00:24:e4:11:18:a8"

    assert devices.parse_pcap_member("pcaps/") is None


def test_list_pcap_members(pcaps_zip: Path) -> None:
    members = devices.list_pcap_members(pcaps_zip)
    assert len(members) == 5
    macs = {member.mac_address for member in members}
    assert "44:65:0d:56:cc:d3" in macs
    assert "18:b4:30:25:be:e4" in macs
    assert "00:24:e4:11:18:a8" in macs


def test_parse_count() -> None:
    assert devices.parse_count("4,667k") == 4_667_000
    assert devices.parse_count("906k") == 906_000
    assert devices.parse_count("5k") == 5_000
    assert devices.parse_count("<1k") == 0
    assert devices.parse_count("246k") == 246_000


def test_read_device_summary_normalises_columns_and_counts(summary_csv: Path) -> None:
    table = devices.read_device_summary(summary_csv)
    assert list(table.columns) == [
        "device_name",
        "mac_address",
        "first_seen",
        "last_seen",
        "n_packets",
        "n_flows",
    ]
    assert table.loc[0, "device_name"] == "AmazonEcho"
    assert table.loc[0, "mac_address"] == "44:65:0d:56:cc:d3"
    assert table.loc[0, "n_packets"] == 4_667_000

    hello = table[table["device_name"] == "HelloBarbie"].iloc[0]
    assert hello["n_flows"] == 0  # HelloBarbie's "<1k"


def test_build_device_table_joins_zip_and_summary(pcaps_zip: Path, summary_csv: Path) -> None:
    table = devices.build_device_table(pcaps_zip, summary_csv)

    assert list(table.columns) == ["device", "mac", "summary_name", "first_seen", "last_seen"]

    # The summary name and the ZIP filename can differ; the canonical name wins.
    nest = table[table["mac"] == "18:b4:30:25:be:e4"].iloc[0]
    assert nest["device"] == "NestProtect"
    assert nest["summary_name"] == "NestProtect"

    # Devices present only in the ZIP get a filled-in device name.
    triby = table[table["mac"] == "18:b7:9e:02:20:44"].iloc[0]
    assert triby["device"] == "TribySpeaker"
    assert triby["summary_name"] == ""


def test_build_device_table_writes_devices_csv(
    pcaps_zip: Path, summary_csv: Path, tmp_path: Path
) -> None:
    output = tmp_path / "devices.csv"
    table = devices.build_device_table(pcaps_zip, summary_csv, output_csv=output)

    assert output.exists()

    written = pd.read_csv(output)
    assert list(written.columns) == ["device", "mac", "summary_name", "first_seen", "last_seen"]
    assert len(written) == len(table)
    assert written[written["mac"] == "18:b7:9e:02:20:44"].iloc[0]["device"] == "TribySpeaker"
