"""Tests for download verification, resumable downloads and the manifest."""

from __future__ import annotations

import hashlib
import http.server
import json
import threading
from pathlib import Path

import pytest

from iotdrift.config import load_config
from iotdrift.data import download


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _serve_bytes(data: bytes) -> tuple[http.server.ThreadingHTTPServer, str]:
    """Serve ``data`` from a background HTTP server that supports Range."""

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - http.server uses this name
            length = len(data)
            range_header = self.headers.get("Range")
            if range_header:
                start = int(range_header.removeprefix("bytes=").split("-", 1)[0])
                body = data[start:]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{length - 1}/{length}")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(200)
                self.send_header("Content-Length", str(length))
                self.end_headers()
                self.wfile.write(data)

        def log_message(self, *args: object) -> None:  # keep test output quiet
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/file.bin"


def _write_config(tmp_path: Path, pcaps: bytes, flows: bytes) -> Path:
    """Write a small synthetic data.yaml and matching Dryad files."""
    unsw = tmp_path / "data" / "raw" / "unsw_iotraffic"
    unsw.mkdir(parents=True)
    (unsw / "pcaps.zip").write_bytes(pcaps)
    (unsw / "flows.zip").write_bytes(flows)

    yaml = f"""
window:
  start: "2016-11-18"
  days: 7
sampling_rates: [1, 10, 100]
paths:
  raw_dir: "data/raw"
  unsw_iotraffic_dir: "data/raw/unsw_iotraffic"
dryad:
  dataset_doi: "10.5061/dryad.w0vt4b94b"
  download_page: "https://datadryad.org/dataset/doi:10.5061/dryad.w0vt4b94b"
  license: "CC0-1.0"
  license_url: "https://spdx.org/licenses/CC0-1.0.html"
  downloaded: "2026-10-02 (manual browser download)"
  citation: "Test citation"
  files:
    pcaps.zip:
      url: "https://example.invalid/pcaps.zip"
      size: {len(pcaps)}
      sha256: "{_sha256(pcaps)}"
    flows.zip:
      url: "https://example.invalid/flows.zip"
      size: {len(flows)}
      sha256: "{_sha256(flows)}"
ipfix:
  base_url: "https://example.invalid"
  page: "https://example.invalid/records.html"
  license: "MIT-0"
  files: []
  devices: {{}}
extraction:
  merge_days: true
"""
    config_path = tmp_path / "data.yaml"
    config_path.write_text(yaml, encoding="utf-8")
    return config_path


def test_sha256_file_matches_hashlib_and_writes_cache(tmp_path: Path) -> None:
    path = tmp_path / "pcaps.zip"
    data = b"hello from the synthetic archive\n" * 1000
    path.write_bytes(data)

    cache_path = tmp_path / ".sha256_cache.json"
    expected = _sha256(data)
    assert download.sha256_file(path, cache_path=cache_path) == expected

    assert cache_path.exists()
    cached = json.loads(cache_path.read_text(encoding="utf-8"))
    assert cached["pcaps.zip"]["sha256"] == expected
    assert cached["pcaps.zip"]["size"] == len(data)
    assert not Path(f"{path}.sha256").exists()

    # A second call can reuse the cache when size and mtime are unchanged.
    assert download.sha256_file(path, cache_path=cache_path) == expected


def test_sha256_file_force_recomputes(tmp_path: Path) -> None:
    path = tmp_path / "pcaps.zip"
    path.write_bytes(b"old content")
    cache_path = tmp_path / ".sha256_cache.json"

    first = download.sha256_file(path, cache_path=cache_path)
    path.write_bytes(b"brand new content")
    assert download.sha256_file(path, cache_path=cache_path) != first


def test_seed_cache_from_sidecars_moves_legacy_digests(tmp_path: Path) -> None:
    dryad_dir = tmp_path / "unsw_iotraffic"
    dryad_dir.mkdir()
    sidecar = dryad_dir / "pcaps.zip.sha256"
    sidecar.write_text(
        json.dumps({"size": 123, "mtime_ns": 456, "sha256": "a" * 64}),
        encoding="utf-8",
    )
    cache_path = tmp_path / ".sha256_cache.json"

    download.seed_cache_from_sidecars(dryad_dir, cache_path)

    cache = json.loads(cache_path.read_text(encoding="utf-8"))
    assert cache["pcaps.zip"] == {"size": 123, "mtime_ns": 456, "sha256": "a" * 64}
    assert not sidecar.exists()


def test_sha256_file_force_ignores_matching_cache_entry(tmp_path: Path) -> None:
    path = tmp_path / "pcaps.zip"
    data = b"real content"
    path.write_bytes(data)
    cache_path = tmp_path / ".sha256_cache.json"
    correct = download.sha256_file(path, cache_path=cache_path)

    # Poison the cache with a digest that has the same size and mtime, so a
    # non-forced call would happily reuse it.  --force must recompute instead.
    stat = path.stat()
    poisoned = {path.name: {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": "0" * 64}}
    cache_path.write_text(json.dumps(poisoned) + "\n", encoding="utf-8")

    assert download.sha256_file(path, cache_path=cache_path) == "0" * 64
    assert download.sha256_file(path, cache_path=cache_path, force=True) == correct


def test_sha256_file_ignores_stale_cache_when_size_changes(tmp_path: Path) -> None:
    path = tmp_path / "pcaps.zip"
    path.write_bytes(b"old")
    cache_path = tmp_path / ".sha256_cache.json"
    first = download.sha256_file(path, cache_path=cache_path)

    path.write_bytes(b"brand new content")
    assert download.sha256_file(path, cache_path=cache_path) != first


def test_verify_file_checks_size_and_sha256(tmp_path: Path) -> None:
    path = tmp_path / "flows.zip"
    data = b"flow data"
    path.write_bytes(data)

    assert download.verify_file(path, expected_size=len(data), expected_sha256=_sha256(data))

    with pytest.raises(ValueError, match="size mismatch"):
        download.verify_file(path, expected_size=len(data) + 1)

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        download.verify_file(path, expected_size=len(data), expected_sha256="0" * 64)

    with pytest.raises(FileNotFoundError):
        download.verify_file(tmp_path / "missing.zip")


def test_verify_dryad_returns_verified_paths(tmp_path: Path) -> None:
    unsw = tmp_path / "unsw"
    unsw.mkdir()
    pcaps = b"pcaps"
    flows = b"flows"
    (unsw / "pcaps.zip").write_bytes(pcaps)
    (unsw / "flows.zip").write_bytes(flows)

    dryad_cfg = {
        "files": {
            "pcaps.zip": {"size": len(pcaps), "sha256": _sha256(pcaps)},
            "flows.zip": {"size": len(flows), "sha256": _sha256(flows)},
        }
    }
    verified = download.verify_dryad(unsw, dryad_cfg)
    assert [path.name for path in verified] == ["pcaps.zip", "flows.zip"]


def test_download_resumable_full_file(tmp_path: Path) -> None:
    data = bytes(range(256)) * 1000
    server, url = _serve_bytes(data)
    try:
        dest = download.download_resumable(url, tmp_path / "out.bin", expected_size=len(data))
        assert dest.read_bytes() == data
        assert not Path(f"{dest}.part").exists()
    finally:
        server.shutdown()
        server.server_close()


def test_download_resumable_resumes_partial_file(tmp_path: Path) -> None:
    data = bytes(range(256)) * 1000
    server, url = _serve_bytes(data)
    dest = tmp_path / "out.bin"
    part = tmp_path / "out.bin.part"
    part.write_bytes(data[:100])
    try:
        download.download_resumable(url, dest, expected_size=len(data))
        assert dest.read_bytes() == data
        assert not part.exists()
    finally:
        server.shutdown()
        server.server_close()


def test_download_resumable_skips_when_size_matches(tmp_path: Path) -> None:
    data = b"already downloaded"
    dest = tmp_path / "out.bin"
    dest.write_bytes(data)

    # The URL is unreachable, but the function must return before touching it.
    result = download.download_resumable(
        "http://127.0.0.1:1/unreachable",
        dest,
        expected_size=len(data),
    )
    assert result == dest
    assert dest.read_bytes() == data
    assert not Path(f"{dest}.part").exists()


def test_download_resumable_promotes_complete_part(tmp_path: Path) -> None:
    data = b"complete partial download"
    dest = tmp_path / "out.bin"
    part = tmp_path / "out.bin.part"
    part.write_bytes(data)

    result = download.download_resumable(
        "http://127.0.0.1:1/unreachable",
        dest,
        expected_size=len(data),
    )
    assert result == dest
    assert dest.read_bytes() == data
    assert not part.exists()


def test_load_config_resolves_paths_and_window(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path, b"pcaps", b"flows")
    config = load_config(config_path)

    assert config.root == tmp_path
    assert config.window.start.isoformat() == "2016-11-18"
    assert config.window.days == 7
    assert config.window.end.isoformat() == "2016-11-25"
    assert config.paths.unsw_iotraffic_dir == tmp_path / "data" / "raw" / "unsw_iotraffic"
    assert config.paths.manifest == tmp_path / "data" / "raw" / "MANIFEST.md"
    assert config.paths.window_dir == tmp_path / "data" / "raw" / "unsw_iotraffic" / "window"
    assert config.paths.coverage_csv == tmp_path / "results" / "day_coverage.csv"
    assert config.paths.devices_csv == tmp_path / "data" / "raw" / "unsw_iotraffic" / "devices.csv"
    assert config.sampling_rates == [1, 10, 100]
    assert config.extraction["merge_days"] is True


def test_write_manifest_lists_dryad_digests_and_placeholder(tmp_path: Path) -> None:
    pcaps = b"pcaps archive"
    flows = b"flows archive"
    config_path = _write_config(tmp_path, pcaps, flows)
    config = load_config(config_path)

    manifest = download.write_manifest(config)

    text = manifest.read_text(encoding="utf-8")
    assert "UNSW-IoTraffic" in text
    assert (
        "| file | size (bytes) | sha256 | verified | source URL | licence | download date |" in text
    )
    assert "pcaps.zip" in text
    assert _sha256(pcaps) in text
    assert _sha256(flows) in text
    assert "<!-- window:start -->" in text
    assert "_not extracted yet_" in text
    assert "<!-- window:end -->" in text


def test_write_manifest_preserves_existing_window_section(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path, b"pcaps", b"flows")
    config = load_config(config_path)

    first = download.write_manifest(config)
    download.update_manifest_section(first, "- Window: 2016-11-18 to 2016-11-25")
    text = first.read_text(encoding="utf-8")
    assert "Window: 2016-11-18" in text
    assert "_not extracted yet_" not in text

    second = download.write_manifest(config)
    regenerated = second.read_text(encoding="utf-8")
    assert "Window: 2016-11-18" in regenerated
    assert "_not extracted yet_" not in regenerated


def test_update_manifest_section_preserves_other_content(tmp_path: Path) -> None:
    path = tmp_path / "MANIFEST.md"
    path.write_text(
        "# MANIFEST\n\nSome data table.\n\n<!-- window:start -->\nold text\n<!-- window:end -->\n",
        encoding="utf-8",
    )

    download.update_manifest_section(path, "new text")

    text = path.read_text(encoding="utf-8")
    assert "Some data table." in text
    assert "old text" not in text
    assert "<!-- window:start -->\nnew text\n<!-- window:end -->" in text
