#!/usr/bin/env python3
"""Export NFStream flows for every day and sampling rate in the window.

For each ``(day, rate)`` job this script samples the merged daily pcapng with
systematic 1-in-N, aggregates the sampled packets with NFStream, labels the
flows from ``devices.csv`` and writes one parquet file per job.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from iotdrift.config import Config, load_config
from iotdrift.data.flows import export_flows, tidy_flows
from iotdrift.data.labels import load_device_macs
from iotdrift.data.sampling import sample_pcap
from iotdrift.provenance import write_run_metadata

LOG_COLUMNS = [
    "day",
    "rate",
    "packets_in",
    "packets_kept",
    "flows_total",
    "flows_labelled",
    "flows_dropped",
    "both_ends_device",
    "seconds",
]


def _parse_days(value: str) -> list[str]:
    """Split a comma-separated list of ``YYYY-MM-DD`` days."""
    return [item.strip() for item in value.split(",") if item.strip()]


def _parse_rates(value: str) -> list[int]:
    """Split a comma-separated list of sampling rates."""
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def _load_log(path: Path) -> pd.DataFrame:
    """Load the export log, or an empty frame with the right columns.

    Older Round 1 logs predate the ``seconds`` column; missing columns are
    added as empty so the log can still be rewritten.
    """
    if not path.exists():
        return pd.DataFrame(columns=LOG_COLUMNS)
    log = pd.read_csv(path)
    for column in LOG_COLUMNS:
        if column not in log.columns:
            log[column] = pd.NA
    return log[LOG_COLUMNS]


def _upsert_log(log: pd.DataFrame, summary: dict) -> pd.DataFrame:
    """Replace the row for ``(day, rate)`` and return the updated log."""
    log = log[~((log["day"] == summary["day"]) & (log["rate"] == summary["rate"]))]
    log = pd.concat([log, pd.DataFrame([summary])], ignore_index=True)
    return log[LOG_COLUMNS]


def _reuse_rate1_summary(day: str, rate: int, fixed_log_path: Path) -> dict:
    """Build the export-log row for a rate-1 job copied from the fixed export.

    Rate-1 flows are identical in fixed and scaled mode (both give 120 s idle /
    1800 s active), so the fixed parquet is copied and logged with ``seconds=0``
    with no NFStream run.  Counts come from the fixed export log when it has a
    matching row, otherwise they are left empty.
    """
    summary = {column: pd.NA for column in LOG_COLUMNS}
    summary["day"] = day
    summary["rate"] = rate
    summary["seconds"] = 0
    log = _load_log(fixed_log_path)
    match = log[(log["day"] == day) & (log["rate"] == rate)]
    if not match.empty:
        row = match.iloc[0]
        for column in LOG_COLUMNS:
            if column not in ("day", "rate", "seconds"):
                summary[column] = row[column]
    return summary


def _build_jobs(
    days: list[str],
    rates: list[int],
    days_dir: Path,
    out_dir: Path,
) -> list[tuple[str, int, Path, Path]]:
    """Return ``(day, rate, input_pcap, output_parquet)`` jobs."""
    jobs = []
    for day in days:
        for rate in rates:
            jobs.append(
                (
                    day,
                    rate,
                    days_dir / f"{day}.pcapng",
                    out_dir / f"rate{rate}" / f"{day}.parquet",
                )
            )
    return jobs


def _atomic_write_parquet(frame: pd.DataFrame, out_path: Path) -> None:
    """Write ``frame`` to ``out_path`` via a temp file plus ``os.replace``.

    A killed run can therefore never leave a half-written parquet at the final
    path, which the skip-if-exists logic would otherwise trust as complete.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{out_path.name}.", suffix=".tmp", dir=str(out_path.parent)
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        frame.to_parquet(tmp_path, engine="pyarrow", compression="snappy", index=False)
        os.replace(tmp_path, out_path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _summary_line(summary: dict) -> str:
    """Format the one-line per-job progress message."""
    return (
        f"{summary['day']} rate={summary['rate']}: "
        f"packets_in={summary['packets_in']} packets_kept={summary['packets_kept']} "
        f"flows_total={summary['flows_total']} flows_labelled={summary['flows_labelled']} "
        f"flows_dropped={summary['flows_dropped']} "
        f"both_ends_device={summary['both_ends_device']} seconds={summary['seconds']}"
    )


def _maybe_copy_fixed_rate1(
    day: str,
    rate: int,
    out_path: Path,
    config: Config,
    force: bool,
    fixed_dir: Path | None = None,
) -> dict | None:
    """Copy the fixed-mode rate-1 parquet for scaled mode, or return ``None``.

    ``fixed_dir`` is the fixed-timeout flow directory of the same run (the
    long-horizon one for ``--long``); ``None`` means the 7-day ``flows.out_dir``.
    Rate-1 flows are identical in fixed and scaled mode (both give 120 s idle /
    1800 s active; NFStream's nDPI may still label ~0.2% of flows differently
    from run to run), so the fixed parquet is copied and logged with ``seconds=0``
    instead of running NFStream again.  This is instant, so the parent process
    does it directly even when jobs run in parallel.
    """
    if rate != 1 or force:
        return None
    if fixed_dir is None:
        fixed_dir = Path(config.flows["out_dir"])
    fixed_path = fixed_dir / f"rate{rate}" / f"{day}.parquet"
    if not fixed_path.exists():
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(fixed_path, out_path)
    fixed_log = fixed_dir / "export_log.csv"
    return _reuse_rate1_summary(day, rate, fixed_log)


def _run_job(
    config: Config,
    day: str,
    rate: int,
    pcap_path: str,
    out_path: str,
    tmp_dir: str,
    offset: int,
    mode: str,
    sampling_mode: str,
    bernoulli_seed: int,
    mac_to_device: dict[str, str],
) -> dict:
    """Run one ``(day, rate)`` export job and return its export-log summary.

    Top-level with picklable arguments so a ``ProcessPoolExecutor`` worker can
    run it.  The parquet is written atomically (temp name + ``os.replace``) so
    an interrupted run never leaves a half-written output behind.  Only the
    parent process writes the export log.
    """
    job_start = time.monotonic()
    tmp_path: Path | None = None
    try:
        fd, tmp_name = tempfile.mkstemp(suffix=".pcap", dir=tmp_dir)
        os.close(fd)
        tmp_path = Path(tmp_name)

        packets_in, packets_kept = sample_pcap(
            pcap_path,
            tmp_path,
            rate,
            offset,
            mode=sampling_mode,
            seed=bernoulli_seed,
            day=day,
        )
        raw = export_flows(tmp_path, config, rate=rate, timeout_mode=mode)

        src_mac = raw["src_mac"].fillna("").str.lower()
        dst_mac = raw["dst_mac"].fillna("").str.lower()
        src_is_device = src_mac.isin(mac_to_device)
        dst_is_device = dst_mac.isin(mac_to_device)

        flows_total = len(raw)
        flows_labelled = int((src_is_device | dst_is_device).sum())
        flows_dropped = flows_total - flows_labelled
        both_ends_device = int((src_is_device & dst_is_device).sum())

        tidy = tidy_flows(raw, mac_to_device, day, rate)
        _atomic_write_parquet(tidy, Path(out_path))
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)

    return {
        "day": day,
        "rate": rate,
        "packets_in": packets_in,
        "packets_kept": packets_kept,
        "flows_total": flows_total,
        "flows_labelled": flows_labelled,
        "flows_dropped": flows_dropped,
        "both_ends_device": both_ends_device,
        "seconds": round(time.monotonic() - job_start, 3),
    }


def main() -> int:
    """CLI entry point for flow export."""
    parser = argparse.ArgumentParser(description="Export sampled NFStream flows.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/data.yaml",
        help="Path to config file (default: configs/data.yaml)",
    )
    parser.add_argument(
        "--days",
        type=str,
        default=None,
        help="Comma-separated YYYY-MM-DD days (default: the whole window)",
    )
    parser.add_argument(
        "--rates",
        type=str,
        default=None,
        help="Comma-separated sampling rates (default: config sampling_rates)",
    )
    parser.add_argument(
        "--days-dir",
        type=str,
        default=None,
        help="Directory holding the merged day pcaps (default: the 7-day config value)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Directory for the output parquet files (default: the 7-day config value)",
    )
    parser.add_argument(
        "--long",
        action="store_true",
        help="Use the long-horizon days, days dir and output dir from the config",
    )
    parser.add_argument(
        "--timeout-mode",
        choices=["fixed", "scaled"],
        default=None,
        help="Ablation: fixed timeouts, or scaled with the sampling rate (default: config)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-export even if the output parquet already exists",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Number of (day, rate) jobs to run in parallel (default: 1, serial)",
    )
    args = parser.parse_args()
    if args.jobs < 1:
        print("--jobs must be >= 1", file=sys.stderr)
        return 1
    config = load_config(args.config)

    if args.long:
        long_horizon = config.long_horizon
        if long_horizon is None:
            print(f"{args.config} has no long_horizon section", file=sys.stderr)
            return 1
        days = [day.isoformat() for day in long_horizon.all_days()]
        days_dir = long_horizon.merged_days_dir
        out_dir = long_horizon.flows_out_dir
    else:
        days = (
            _parse_days(args.days) if args.days else [d.isoformat() for d in config.window.dates()]
        )
        days_dir = Path(config.extraction["merged_days_dir"])
        out_dir = Path(config.flows["out_dir"])

    # Explicit overrides win over both the 7-day and the long-horizon defaults.
    if args.days_dir:
        days_dir = Path(args.days_dir)
    if args.out_dir:
        out_dir = Path(args.out_dir)

    mode = str(args.timeout_mode or config.flows.get("timeout_mode", "fixed"))
    if mode not in ("fixed", "scaled"):
        print(f"unknown timeout mode {mode!r}", file=sys.stderr)
        return 1
    # Scaled flows never mix with the fixed ones: they go to out_dir + suffix.
    # fixed_dir remembers the fixed directory so rate 1 can be copied from it.
    fixed_dir = out_dir
    if mode == "scaled":
        out_dir = Path(str(out_dir) + str(config.flows.get("scaled_out_suffix", "_scaled")))

    rates = _parse_rates(args.rates) if args.rates else [int(r) for r in config.sampling_rates]

    jobs = _build_jobs(days, rates, days_dir, out_dir)
    missing = [str(pcap) for _, _, pcap, _ in jobs if not pcap.exists()]
    if missing:
        for path in missing:
            print(f"missing input pcap {path}", file=sys.stderr)
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(config.flows["tmp_dir"])
    tmp_dir.mkdir(parents=True, exist_ok=True)
    offset = int(config.flows["sampling_offset"])

    # Packet-sampling mode: "systematic" (default) or "bernoulli" (F3).  With
    # bernoulli the seed feeds one uniform per packet, keyed by seed + day.
    sampling_mode = str(config.flows.get("sampling_mode", "systematic"))
    if sampling_mode not in ("systematic", "bernoulli"):
        print(f"unknown sampling mode {sampling_mode!r}", file=sys.stderr)
        return 1
    bernoulli_seed = int(config.flows.get("bernoulli_seed", 0))

    todo = [job for job in jobs if args.force or not job[3].exists()]
    if not todo:
        print("all flow outputs exist, skipping (use --force to re-export)")
        return 0

    if not Path(config.paths.devices_csv).exists():
        print(f"missing {config.paths.devices_csv}", file=sys.stderr)
        return 1
    mac_to_device = load_device_macs(config.paths.devices_csv)

    export_log_path = out_dir / "export_log.csv"
    log = _load_log(export_log_path)

    def _record(summary: dict) -> None:
        """Upsert one summary into the log and rewrite it (parent only)."""
        nonlocal log
        log = _upsert_log(log, summary)
        log.to_csv(export_log_path, index=False)

    failures = 0
    if args.jobs <= 1:
        for day, rate, pcap_path, out_path in tqdm(todo, desc="exporting flows", unit="job"):
            # Scaled mode at rate 1 is identical to fixed mode, so reuse the
            # fixed parquet instead of running NFStream again (seconds=0).
            if mode == "scaled":
                summary = _maybe_copy_fixed_rate1(
                    day, rate, out_path, config, args.force, fixed_dir
                )
                if summary is not None:
                    tqdm.write(f"{day} rate={rate}: copied fixed 1:1 parquet (seconds=0)")
                    _record(summary)
                    continue

            summary = _run_job(
                config,
                day,
                rate,
                str(pcap_path),
                str(out_path),
                str(tmp_dir),
                offset,
                mode,
                sampling_mode,
                bernoulli_seed,
                mac_to_device,
            )
            tqdm.write(_summary_line(summary))
            _record(summary)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            # The instant scaled-mode rate-1 copies stay in the parent process;
            # only real NFStream jobs are submitted to the worker pool.
            to_submit = []
            for job in todo:
                day, rate, _, out_path = job
                summary = (
                    _maybe_copy_fixed_rate1(day, rate, out_path, config, args.force, fixed_dir)
                    if mode == "scaled"
                    else None
                )
                if summary is not None:
                    tqdm.write(f"{day} rate={rate}: copied fixed 1:1 parquet (seconds=0)")
                    _record(summary)
                    continue
                to_submit.append(job)

            futures = {
                executor.submit(
                    _run_job,
                    config,
                    day,
                    rate,
                    str(pcap_path),
                    str(out_path),
                    str(tmp_dir),
                    offset,
                    mode,
                    sampling_mode,
                    bernoulli_seed,
                    mac_to_device,
                ): (day, rate)
                for day, rate, pcap_path, out_path in to_submit
            }

            for future in tqdm(
                as_completed(futures), total=len(futures), desc="exporting flows", unit="job"
            ):
                day, rate = futures[future]
                try:
                    summary = future.result()
                except Exception as exc:  # keep the other jobs going
                    failures += 1
                    print(f"job failed {day} rate={rate}: {exc!r}", file=sys.stderr)
                    continue
                tqdm.write(_summary_line(summary))
                _record(summary)

    print(f"Wrote {export_log_path}")
    # Provenance sidecar next to the export log, recording how the packets were
    # sampled (Task F0): the mode and the Bernoulli seed, plus the timeout mode.
    meta_path = write_run_metadata(
        export_log_path,
        config_paths=[args.config],
        seeds=[bernoulli_seed],
        extra={
            "sampling_mode": sampling_mode,
            "bernoulli_seed": bernoulli_seed,
            "sampling_offset": offset,
            "timeout_mode": mode,
            "out_dir": str(out_dir),
            "n_meters": int(config.flows.get("n_meters", 0)),
        },
    )
    print(f"Wrote {meta_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
