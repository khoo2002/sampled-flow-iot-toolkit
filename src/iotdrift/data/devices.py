"""Parse ``pcaps.zip`` member names and build the device label table.

The ZIP uses names such as ``pcaps/AmazonEcho_44650d56ccd3.pcap`` while the
Dryad ``device_pcap_summary.csv`` uses colon-separated MAC addresses.  This
module normalises both representations to ``aa:bb:cc:dd:ee:ff`` and joins them
on the MAC address.
"""

from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

_HEX_DIGITS = set("0123456789abcdefABCDEF")
_SUMMARY_COLUMNS = [
    "device_name",
    "mac_address",
    "first_seen",
    "last_seen",
    "n_packets",
    "n_flows",
]


@dataclass(frozen=True)
class PcapMember:
    """One packet trace inside ``pcaps.zip``."""

    member_name: str
    device_name: str
    mac_address: str


def normalize_mac(mac: str) -> str:
    """Return ``mac`` as 12 lowercase hex digits in ``aa:bb:...`` form.

    Accepts colon/hyphen/dot separated MACs and the bare 12-digit hex suffixes
    used in the ZIP member names (for example ``18B79E022044``).
    """
    digits = "".join(char for char in str(mac) if char in _HEX_DIGITS)
    if len(digits) != 12:
        raise ValueError(f"expected 12 hex digits in MAC {mac!r}, got {len(digits)}")
    return ":".join(digits[i : i + 2] for i in range(0, 12, 2)).lower()


def parse_pcap_member(member_name: str) -> PcapMember | None:
    """Parse a ``pcaps.zip`` member name into a :class:`PcapMember`.

    Returns ``None`` for directories and for names that are not pcap/pcapng
    files (there is only one of those, the ``pcaps/`` directory itself).
    """
    name = member_name.rstrip("/")
    filename = name.rsplit("/", 1)[-1]
    if not (filename.lower().endswith(".pcap") or filename.lower().endswith(".pcapng")):
        return None

    stem = filename.rsplit(".", 1)[0]
    device_name, separator, mac_hex = stem.rpartition("_")
    if not separator:
        raise ValueError(f"cannot parse device name and MAC from {member_name!r}")

    return PcapMember(
        member_name=member_name,
        device_name=device_name,
        mac_address=normalize_mac(mac_hex),
    )


def list_pcap_members(zip_path: str | Path) -> list[PcapMember]:
    """Return the pcap/pcapng members of ``pcaps.zip`` in archive order."""
    members: list[PcapMember] = []
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            parsed = parse_pcap_member(info.filename)
            if parsed is not None:
                members.append(parsed)
    return members


def parse_count(value: object) -> int:
    """Parse a human count such as ``"4,667k"``, ``"906k"`` or ``"<1k"``."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return 0
    text = str(value).strip().lower().replace(",", "")
    if text.startswith("<"):
        return 0  # "<1k" means "less than one thousand"; store a conservative 0.
    if text.endswith("k"):
        return int(float(text[:-1]) * 1_000)
    if text.endswith("m"):
        return int(float(text[:-1]) * 1_000_000)
    return int(float(text))


def read_device_summary(summary_csv: str | Path) -> pd.DataFrame:
    """Read ``device_pcap_summary.csv`` into a normalised DataFrame."""
    frame = pd.read_csv(summary_csv, encoding="utf-8-sig")
    frame.columns = [str(column).strip().lower().replace(" ", "_") for column in frame.columns]

    frame["mac_address"] = frame["device_mac_address"].map(normalize_mac)
    frame["n_packets"] = frame["number_of_packets"].map(parse_count)
    frame["n_flows"] = frame["number_of_flows"].map(parse_count)
    frame["first_seen"] = pd.to_datetime(frame["first_seen"], format="%d/%m/%Y")
    frame["last_seen"] = pd.to_datetime(frame["last_seen"], format="%d/%m/%Y")

    return frame[_SUMMARY_COLUMNS].sort_values("device_name").reset_index(drop=True)


def build_device_table(
    zip_path: str | Path,
    summary_csv: str | Path,
    output_csv: str | Path | None = None,
) -> pd.DataFrame:
    """Join the Dryad summary CSV with the ZIP members on MAC address.

    The returned frame has one row per device with columns ``device``, ``mac``,
    ``summary_name``, ``first_seen`` and ``last_seen``.  ``device`` is the
    canonical summary name when available and otherwise falls back to the
    pcap filename stem.  When ``output_csv`` is given, the table is also
    written to that path.
    """
    summary = read_device_summary(summary_csv)

    member_frame = pd.DataFrame(
        [
            {
                "mac_address": member.mac_address,
                "pcap_device_name": member.device_name,
                "pcap_member": member.member_name,
            }
            for member in list_pcap_members(zip_path)
        ]
    )

    table = summary.merge(member_frame, on="mac_address", how="outer")
    table["device"] = table["device_name"].fillna(table["pcap_device_name"])
    table["summary_name"] = table["device_name"].fillna("")
    table = table.rename(columns={"mac_address": "mac"})
    table = table.sort_values("device").reset_index(drop=True)

    column_order = ["device", "mac", "summary_name", "first_seen", "last_seen"]
    table = table[column_order]
    if output_csv is not None:
        output_path = Path(output_csv)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(output_path, index=False)
    return table
