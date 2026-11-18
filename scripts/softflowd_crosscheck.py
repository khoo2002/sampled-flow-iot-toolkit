#!/usr/bin/env python3
"""Cross-check softflowd's sampled flow count against our NFStream pipeline.

This is a best-effort check for one day at one rate.  It never breaks the
pipeline: on any failure it prints ``cross-check skipped: <reason>``, writes a
skipped JSON result and exits 0.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import socket
import subprocess
import time
from pathlib import Path

import pandas as pd

from iotdrift.config import load_config

SOFTFLOWD_TIMEOUT = 600
TOOL_TIMEOUT = 60


def _find_free_udp_port() -> int:
    """Return a currently free UDP port on loopback."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _nfcapd_output_flag() -> str | None:
    """Return the nfcapd output-directory flag for the installed version."""
    try:
        result = subprocess.run(
            ["nfcapd", "-h"],
            capture_output=True,
            text=True,
            timeout=TOOL_TIMEOUT,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    help_text = result.stdout + result.stderr
    if "-l basdir" in help_text or "\n-l " in help_text:
        return "-l"
    if "-w" in help_text:
        return "-w"
    return None


def _stop_process(process: subprocess.Popen) -> None:
    """Terminate a background process and wait for it to exit."""
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=15)


def _run_softflowd(pcap: Path, port: int, rate: int) -> tuple[bool, str]:
    """Run softflowd in the foreground over ``pcap`` and return success/message."""
    command = [
        "softflowd",
        "-d",
        "-r",
        str(pcap),
        "-n",
        f"127.0.0.1:{port}",
        "-v",
        "9",
        "-s",
        str(rate),
        "-t",
        "maxlife=1800",
        "-t",
        "general=120",
    ]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=SOFTFLOWD_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        return False, "softflowd timed out"
    return result.returncode == 0, result.stderr + result.stdout


def _count_flows(nf_dir: Path) -> int | None:
    """Count exported flow records with ``nfdump``.

    Returns ``None`` when nfdump cannot be run or cannot read the directory.
    """
    try:
        result = subprocess.run(
            ["nfdump", "-R", str(nf_dir), "-q", "-o", "csv"],
            capture_output=True,
            text=True,
            timeout=TOOL_TIMEOUT,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    return len([line for line in result.stdout.splitlines() if line.strip()])


def _softflowd_flow_count(
    pcap: Path,
    rate: int,
    output_flag: str,
    work_dir: Path,
) -> tuple[int | None, str | None]:
    """Start nfcapd, run softflowd, then count the exported flows."""
    nf_dir = work_dir / f"nf-r{rate}"
    nf_dir.mkdir(parents=True, exist_ok=True)
    port = _find_free_udp_port()

    nfcapd = subprocess.Popen(
        # -B: large receive buffer, so the burst of NetFlow datagrams softflowd sends
        # over localhost UDP is less likely to be dropped (capped by net.core.rmem_max).
        ["nfcapd", output_flag, str(nf_dir), "-p", str(port), "-B", str(64 * 1024 * 1024)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        time.sleep(1)
        ok, message = _run_softflowd(pcap, port, rate)
        if not ok:
            return None, f"softflowd failed at rate {rate}: {message.strip()[:200]}"
        time.sleep(1)
    finally:
        _stop_process(nfcapd)

    count = _count_flows(nf_dir)
    shutil.rmtree(nf_dir, ignore_errors=True)
    if count is None:
        return None, "nfdump could not read the exported flows"
    return count, None


def _skip(result_path: Path, reason: str) -> int:
    """Print and record a skipped cross-check, then exit cleanly."""
    print(f"cross-check skipped: {reason}")
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(
        json.dumps(
            {
                "status": "skipped",
                "skipped_reason": reason,
                "generated": dt.date.today().isoformat(),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0


def main() -> int:
    """CLI entry point for the softflowd cross-check."""
    parser = argparse.ArgumentParser(description="Cross-check softflowd sampling.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/data.yaml",
        help="Path to config file (default: configs/data.yaml)",
    )
    args = parser.parse_args()
    config = load_config(args.config)

    flows_cfg = config.flows
    crosscheck = dict(flows_cfg.get("crosscheck") or {})
    result_path = Path(config.paths.results_dir) / "softflowd_crosscheck.json"

    if not bool(crosscheck.get("enabled", True)):
        return _skip(result_path, "crosscheck disabled in config")

    day = str(flows_cfg.get("sanity_day", "2016-11-18"))
    rate = int(crosscheck.get("rate", 100))
    pcap_path = Path(config.extraction["merged_days_dir"]) / f"{day}.pcapng"
    if not pcap_path.exists():
        return _skip(result_path, f"missing day pcap {pcap_path}")

    missing_tools = [
        tool for tool in ("softflowd", "nfcapd", "nfdump") if shutil.which(tool) is None
    ]
    if missing_tools:
        return _skip(result_path, "missing tools: " + ", ".join(missing_tools))

    output_flag = _nfcapd_output_flag()
    if output_flag is None:
        return _skip(result_path, "could not detect nfcapd output-directory flag")

    work_dir = Path(flows_cfg["tmp_dir"]) / "crosscheck"
    work_dir.mkdir(parents=True, exist_ok=True)

    softflowd_counts: dict[int, int] = {}
    for sample_rate in sorted({1, rate}):
        count, error = _softflowd_flow_count(pcap_path, sample_rate, output_flag, work_dir)
        if error is not None:
            shutil.rmtree(work_dir, ignore_errors=True)
            return _skip(result_path, error)
        softflowd_counts[sample_rate] = count

    shutil.rmtree(work_dir, ignore_errors=True)

    nfstream_counts: dict[int, int] = {}
    export_log = Path(flows_cfg["out_dir"]) / "export_log.csv"
    if export_log.exists():
        log = pd.read_csv(export_log)
        for sample_rate in (rate, 1):
            rows = log[(log["day"] == day) & (log["rate"] == sample_rate)]
            if not rows.empty:
                nfstream_counts[sample_rate] = int(rows["flows_total"].iloc[0])

    result = {
        "status": "ok",
        "sanity_day": day,
        "rate": rate,
        "softflowd_flows_rate": softflowd_counts.get(rate),
        "softflowd_flows_rate_1": softflowd_counts.get(1),
        "nfstream_flows_rate": nfstream_counts.get(rate),
        "nfstream_flows_rate_1": nfstream_counts.get(1),
        "generated": dt.date.today().isoformat(),
    }
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        f"cross-check ok: rate {rate} softflowd={softflowd_counts.get(rate)} "
        f"nfstream={nfstream_counts.get(rate)}; "
        f"rate 1 softflowd={softflowd_counts.get(1)} nfstream={nfstream_counts.get(1)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
