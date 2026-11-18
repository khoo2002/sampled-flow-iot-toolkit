"""Download and verify the raw datasets.

The Dryad archives are downloaded manually (Dryad blocks scripted downloads),
so this module only *verifies* their size and SHA-256 digest and records them
in ``data/raw/MANIFEST.md``.  The IPFIX archives are downloaded here with
resumable HTTP requests.

SHA-256 digests are cached in one shared JSON file (``data/raw/.sha256_cache.json``)
rather than in sidecar files next to the archives.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import urllib.request
from pathlib import Path
from typing import Any

from iotdrift.config import Config

CHUNK_SIZE = 1024 * 1024  # 1 MiB
SHA256_CACHE_NAME = ".sha256_cache.json"
# The UNSW IPFIX server answers 404 to Python's default "Python-urllib" agent,
# so every request sends an explicit User-Agent.
USER_AGENT = "iotdrift-downloader/0.1 (research)"


def _default_sha256_cache_path(path: Path) -> Path:
    """Return the shared cache path for a file stored under a ``raw`` directory."""
    for parent in (path.parent, path.parent.parent):
        if parent.name == "raw":
            return parent / SHA256_CACHE_NAME
    return path.parent / SHA256_CACHE_NAME


def _load_sha256_cache(cache_path: Path) -> dict[str, dict[str, Any]]:
    """Read the shared SHA-256 cache, tolerating a missing or broken file."""
    if not cache_path.exists():
        return {}
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return raw if isinstance(raw, dict) else {}


def _write_sha256_cache(cache_path: Path, cache: dict[str, dict[str, Any]]) -> None:
    """Write the shared SHA-256 cache."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, indent=2) + "\n", encoding="utf-8")


def seed_cache_from_sidecars(dryad_dir: str | Path, cache_path: str | Path) -> None:
    """Seed the shared cache from legacy ``<file>.sha256`` sidecars.

    This keeps a reviewer from re-hashing the 13.9 GB ``pcaps.zip`` after the
    sidecars are deleted.  Existing cache entries are never overwritten.  A
    sidecar that was successfully read is removed once the cache holds its key.
    """
    dryad_dir = Path(dryad_dir)
    cache_path = Path(cache_path)
    sidecars = sorted(dryad_dir.glob("*.sha256"))
    if not sidecars:
        return

    cache = _load_sha256_cache(cache_path)
    changed = False
    deletable: list[Path] = []
    for sidecar in sidecars:
        try:
            data = json.loads(sidecar.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if not all(key in data for key in ("size", "mtime_ns", "sha256")):
            continue
        key = sidecar.name[: -len(".sha256")]
        if key not in cache:
            cache[key] = {
                "size": data["size"],
                "mtime_ns": data["mtime_ns"],
                "sha256": data["sha256"],
            }
            changed = True
        deletable.append(sidecar)
    if changed:
        _write_sha256_cache(cache_path, cache)
    for sidecar in deletable:
        sidecar.unlink(missing_ok=True)


def sha256_file(
    path: str | Path,
    chunk_size: int = CHUNK_SIZE,
    force: bool = False,
    cache_path: str | Path | None = None,
) -> str:
    """Return the lowercase SHA-256 digest of ``path``.

    Digests are cached in a single shared JSON file keyed by file name.  A
    cached digest is only reused when both the file size and nanosecond mtime
    still match; pass ``force=True`` to recompute the hash regardless.
    """
    path = Path(path)
    stat = path.stat()
    cache_file = Path(cache_path) if cache_path is not None else _default_sha256_cache_path(path)
    cache = _load_sha256_cache(cache_file)
    cached = cache.get(path.name)

    if (
        not force
        and cached is not None
        and cached.get("size") == stat.st_size
        and cached.get("mtime_ns") == stat.st_mtime_ns
    ):
        return str(cached["sha256"])

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)

    result = digest.hexdigest()
    cache[path.name] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": result}
    _write_sha256_cache(cache_file, cache)
    return result


def verify_file(
    path: str | Path,
    expected_size: int | None = None,
    expected_sha256: str | None = None,
    force_hash: bool = False,
    cache_path: str | Path | None = None,
) -> bool:
    """Return ``True`` when ``path`` matches the expected size and digest."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"expected file does not exist: {path}")

    if expected_size is not None and path.stat().st_size != expected_size:
        raise ValueError(
            f"size mismatch for {path.name}: expected {expected_size}, got {path.stat().st_size}"
        )

    if expected_sha256 is not None:
        actual = sha256_file(path, force=force_hash, cache_path=cache_path)
        if actual != expected_sha256.lower():
            raise ValueError(
                f"SHA-256 mismatch for {path.name}: expected {expected_sha256.lower()}, "
                f"got {actual}"
            )
    return True


def verify_dryad(
    dryad_dir: str | Path,
    dryad_cfg: dict[str, Any],
    force_hash: bool = False,
    cache_path: str | Path | None = None,
) -> list[Path]:
    """Verify every Dryad file listed in the configuration."""
    dryad_dir = Path(dryad_dir)
    verified: list[Path] = []
    for name, meta in (dryad_cfg.get("files") or {}).items():
        path = dryad_dir / name
        verify_file(
            path,
            expected_size=meta.get("size"),
            expected_sha256=meta.get("sha256"),
            force_hash=force_hash,
            cache_path=cache_path,
        )
        verified.append(path)
    return verified


def download_resumable(
    url: str,
    dest: str | Path,
    expected_size: int | None = None,
    chunk_size: int = CHUNK_SIZE,
) -> Path:
    """Download ``url`` into ``<dest>.part`` and rename it when complete.

    A partial download is resumed with an HTTP ``Range`` request.  The ``.part``
    file is only promoted to ``dest`` once its size matches ``expected_size``
    (when a size is known).  If ``dest`` already has the expected size no
    network request is made.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")

    if dest.exists() and expected_size is not None and dest.stat().st_size == expected_size:
        return dest

    if part.exists() and expected_size is not None and part.stat().st_size == expected_size:
        part.replace(dest)
        return dest

    existing = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": USER_AGENT}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"

    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request) as response:
        status = response.getcode()
        if status == 206:
            mode = "ab"
        elif status == 200:
            mode = "wb"
        else:
            raise RuntimeError(f"unexpected HTTP status {status} for {url}")

        with part.open(mode) as handle:
            while chunk := response.read(chunk_size):
                handle.write(chunk)

    final_size = part.stat().st_size
    if expected_size is not None and final_size != expected_size:
        raise ValueError(
            f"size mismatch after downloading {dest.name}: "
            f"expected {expected_size}, got {final_size}"
        )
    part.replace(dest)
    return dest


def load_download_dates(dates_path: str | Path) -> dict[str, str]:
    """Load IPFIX download dates, returning ``{}`` when missing or broken."""
    path = Path(dates_path)
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return raw if isinstance(raw, dict) else {}


def _save_download_dates(dates_path: Path, dates: dict[str, str]) -> None:
    dates_path.parent.mkdir(parents=True, exist_ok=True)
    dates_path.write_text(json.dumps(dates, indent=2) + "\n", encoding="utf-8")


def download_ipfix(
    ipfix_dir: str | Path,
    ipfix_cfg: dict[str, Any],
    dates_path: str | Path | None = None,
) -> list[Path]:
    """Download the IPFIX archives and device list into ``ipfix_dir``.

    Download dates are recorded in ``dates_path`` (``data/raw/.download_dates.json``
    by default) the first time a file is seen by this script.
    """
    ipfix_dir = Path(ipfix_dir)
    dates_file = (
        Path(dates_path) if dates_path is not None else ipfix_dir.parent / ".download_dates.json"
    )
    dates = load_download_dates(dates_file)
    today = dt.date.today().isoformat()  # local date, for the record
    downloaded: list[Path] = []

    for meta in ipfix_cfg.get("files") or []:
        dest = ipfix_dir / meta["name"]
        download_resumable(meta["url"], dest, expected_size=meta["size"])
        dates.setdefault(meta["name"], today)
        downloaded.append(dest)

    devices = ipfix_cfg.get("devices") or {}
    if devices:
        dest = ipfix_dir / devices["name"]
        if not (dest.exists() and dest.stat().st_size > 0):
            download_resumable(devices["url"], dest, expected_size=None)
        if dest.stat().st_size == 0:
            raise ValueError(f"downloaded {dest.name} is empty")
        dates.setdefault(devices["name"], today)
        downloaded.append(dest)

    _save_download_dates(dates_file, dates)
    return downloaded


def _read_window_section(manifest_path: Path) -> str | None:
    """Return the current window section text, or ``None`` if absent."""
    if not manifest_path.exists():
        return None
    text = manifest_path.read_text(encoding="utf-8")
    match = re.search(r"<!-- window:start -->(.*?)<!-- window:end -->", text, re.S)
    return match.group(1).strip() if match else None


def update_manifest_section(manifest_path: str | Path, text: str) -> Path:
    """Replace the ``<!-- window:start --> ... <!-- window:end -->`` block.

    All other manifest content is preserved unchanged.  If the block does not
    exist yet it is appended as a new ``## Window extraction`` section.
    """
    manifest_path = Path(manifest_path)
    text = text.strip()
    start_marker = "<!-- window:start -->"
    end_marker = "<!-- window:end -->"
    block = f"{start_marker}\n{text}\n{end_marker}"

    if manifest_path.exists():
        old = manifest_path.read_text(encoding="utf-8")
        pattern = re.compile(r"<!-- window:start -->.*?<!-- window:end -->", re.S)
        if pattern.search(old):
            new = pattern.sub(lambda _match: block, old, count=1)
        else:
            new = old.rstrip() + "\n\n## Window extraction\n\n" + block + "\n"
    else:
        new = "# MANIFEST\n\n## Window extraction\n\n" + block + "\n"

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(new, encoding="utf-8")
    return manifest_path


def write_manifest(
    config: Config,
    force_hash: bool = False,
    cache_path: str | Path | None = None,
) -> Path:
    """Write ``data/raw/MANIFEST.md`` describing sources, sizes and digests.

    The window extraction block is preserved if a manifest already exists; a
    fresh manifest gets the placeholder ``_not extracted yet_``.
    """
    manifest_path = Path(config.paths.manifest)
    dryad_dir = Path(config.paths.unsw_iotraffic_dir)
    ipfix_dir = Path(config.paths.unsw_ipfix_dir)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    cache_file = (
        Path(cache_path) if cache_path is not None else config.paths.raw_dir / SHA256_CACHE_NAME
    )
    existing_window = _read_window_section(manifest_path)
    window_section = existing_window if existing_window is not None else "_not extracted yet_"

    now = dt.datetime.now(dt.UTC).isoformat()
    dryad = config.dryad
    ipfix = config.ipfix
    dryad_license_url = dryad.get("license_url", "")
    dryad_downloaded = dryad.get("downloaded", "")
    dryad_files = dryad.get("files") or {}

    lines = [
        "# MANIFEST",
        "",
        "Raw data files used by the IoT-drift project.",
        "",
        f"- Generated: {now}",
        "",
        "## Dryad (UNSW-IoTraffic)",
        "",
        f"- Dataset DOI: `{dryad.get('dataset_doi', '')}`",
        f"- Download page: {dryad.get('download_page', '')}",
        f"- Licence: [{dryad.get('license', '')}]({dryad_license_url})",
        f"- Citation: {dryad.get('citation', '')}",
        f"- Downloaded: {dryad_downloaded}",
        "",
        "| file | size (bytes) | sha256 | verified | source URL | licence | download date |",
        "|---|---:|---|---|---|---|---|",
    ]

    for name, meta in dryad_files.items():
        path = dryad_dir / name
        if not path.exists():
            continue
        digest = sha256_file(path, force=force_hash, cache_path=cache_file)
        lines.append(
            f"| `{name}` | {path.stat().st_size} | `{digest}` | sha256 | "
            f"{meta.get('url', '')} | [{dryad.get('license', '')}]({dryad_license_url}) | "
            f"{dryad_downloaded} |"
        )

    lines += [
        "",
        "## UNSW IPFIX records",
        "",
        f"- Base URL: {ipfix.get('base_url', '')}",
        f"- Records page: {ipfix.get('page', '')}",
        f"- Licence: [{ipfix.get('license', 'MIT-0')}](https://spdx.org/licenses/MIT-0.html)",
        "",
        "| file | size (bytes) | sha256 | verified | source URL | licence | download date |",
        "|---|---:|---|---|---|---|---|",
    ]

    dates = load_download_dates(config.paths.raw_dir / ".download_dates.json")
    for meta in ipfix.get("files") or []:
        path = ipfix_dir / meta["name"]
        if not path.exists():
            continue
        digest = sha256_file(path, force=force_hash, cache_path=cache_file)
        lines.append(
            f"| `{meta['name']}` | {path.stat().st_size} | `{digest}` | "
            f"size-checked (no published checksum) | {meta['url']} | "
            f"[{ipfix.get('license', 'MIT-0')}](https://spdx.org/licenses/MIT-0.html) | "
            f"{dates.get(meta['name'], 'unknown')} |"
        )

    devices = ipfix.get("devices") or {}
    if devices:
        path = ipfix_dir / devices["name"]
        if path.exists():
            digest = sha256_file(path, force=force_hash, cache_path=cache_file)
            lines.append(
                f"| `{devices['name']}` | {path.stat().st_size} | `{digest}` | non-empty | "
                f"{devices['url']} | "
                f"[{ipfix.get('license', 'MIT-0')}](https://spdx.org/licenses/MIT-0.html) | "
                f"{dates.get(devices['name'], 'unknown')} |"
            )

    lines += [
        "",
        "## Window extraction",
        "",
        "<!-- window:start -->",
        window_section,
        "<!-- window:end -->",
    ]

    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest_path
