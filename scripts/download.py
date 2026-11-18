#!/usr/bin/env python3
"""Download and verify raw datasets with command-line argument support."""

import argparse
import sys

from iotdrift.config import load_config
from iotdrift.data.download import (
    download_ipfix,
    seed_cache_from_sidecars,
    verify_dryad,
    write_manifest,
)


def main() -> None:
    """CLI entry point for download verification and IPFIX download."""
    parser = argparse.ArgumentParser(description="Download and verify raw datasets.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/data.yaml",
        help="Path to config file (default: configs/data.yaml)",
    )
    parser.add_argument(
        "--skip-ipfix",
        action="store_true",
        help="Skip IPFIX downloads (only verify Dryad)",
    )
    parser.add_argument(
        "--force-hash",
        action="store_true",
        help="Ignore the SHA-256 cache and recompute all digests",
    )

    args = parser.parse_args()

    config = load_config(args.config)
    dryad_dir = config.paths.unsw_iotraffic_dir
    ipfix_dir = config.paths.unsw_ipfix_dir
    cache_path = config.paths.raw_dir / ".sha256_cache.json"

    # Migrate the old per-file sidecars into the shared cache before hashing.
    seed_cache_from_sidecars(dryad_dir, cache_path)

    print("Verifying Dryad archives ...")
    try:
        for path in verify_dryad(
            dryad_dir,
            config.dryad,
            force_hash=args.force_hash,
            cache_path=cache_path,
        ):
            print(f"  OK  {path.name}")
    except Exception as exc:
        print(f"  ERROR: {exc}", file=sys.stderr)
        return 1

    if not args.skip_ipfix:
        print("Downloading IPFIX archives ...")
        try:
            dates_path = config.paths.raw_dir / ".download_dates.json"
            for path in download_ipfix(ipfix_dir, config.ipfix, dates_path=dates_path):
                print(f"  OK  {path.name}")
        except Exception as exc:
            print(f"  ERROR: {exc}", file=sys.stderr)
            return 1
    else:
        print("Skipping IPFIX download (--skip-ipfix)")

    manifest = write_manifest(config, force_hash=args.force_hash, cache_path=cache_path)
    print(f"Wrote {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
