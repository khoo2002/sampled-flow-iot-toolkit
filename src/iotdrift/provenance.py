"""Write a ``*.meta.json`` sidecar that records how a result was produced.

Every final result is written next to a JSON file holding the UTC timestamp, the
git commit (and whether the tree was dirty), the command line, the Python and
platform versions, the pinned package versions, the seeds, the full parsed
content of every config file the run read, and an ``extra`` block with the
run-specific settings (n_jobs per model, n_meters, window_rule, timeout_mode,
the final flag, ...).  The git calls never fail a run: outside a repository the
commit and dirty flag fall back to ``"unknown"``.
"""

from __future__ import annotations

import importlib.metadata
import json
import platform
import subprocess
import sys
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

# Package versions recorded with every result.  Distribution names, not import
# names (scikit-learn, not sklearn).
PACKAGES = [
    "numpy",
    "pandas",
    "scikit-learn",
    "lightgbm",
    "scipy",
    "nfstream",
    "dpkt",
    "pyarrow",
]


def _git_output(args: list[str]) -> str:
    """Return the stripped git output, or ``"unknown"`` if git is unusable.

    Outside a repository (or without git installed) subprocess raises; the
    metadata must still be written, so every failure maps to ``"unknown"``.
    """
    try:
        result = subprocess.run(
            ["git", *args],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return result.stdout.strip()


def git_commit() -> str:
    """Return the current HEAD commit hash, or ``"unknown"``."""
    return _git_output(["rev-parse", "HEAD"]) or "unknown"


def git_dirty() -> bool | str:
    """Return True when the working tree has changes, ``"unknown"`` otherwise."""
    status = _git_output(["status", "--porcelain"])
    if status == "unknown":
        return "unknown"
    return bool(status)


def package_versions() -> dict[str, str]:
    """Return ``{distribution: version}``, or ``"missing"`` when not installed."""
    versions: dict[str, str] = {}
    for name in PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "missing"
    return versions


def _read_config(path: str | Path) -> dict[str, Any]:
    """Parse one YAML config, or record why it could not be read."""
    path = Path(path)
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        return {"error": repr(exc)}


def write_run_metadata(
    out_path: str | Path,
    *,
    config_paths: Iterable[str | Path],
    seeds: Iterable[int],
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write the provenance JSON beside a summary CSV (``<stem>.meta.json``).

    ``out_path`` is the summary CSV path; the JSON is written beside it as
    ``<stem>.meta.json``.  Returns the JSON path.
    """
    out_path = Path(out_path)
    meta_path = out_path.with_name(f"{out_path.stem}.meta.json")
    meta_path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_commit": git_commit(),
        "git_dirty": git_dirty(),
        "command_line": list(sys.argv),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "packages": package_versions(),
        "seeds": [int(seed) for seed in seeds],
        "configs": {str(Path(path)): _read_config(path) for path in config_paths},
        "extra": extra or {},
    }
    meta_path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    return meta_path
