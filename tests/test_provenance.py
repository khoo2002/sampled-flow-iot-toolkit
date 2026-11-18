"""Tests for the provenance sidecar (Task J-b)."""

from __future__ import annotations

import json

from iotdrift import provenance

EXPECTED_KEYS = {
    "timestamp_utc",
    "git_commit",
    "git_dirty",
    "command_line",
    "python_version",
    "platform",
    "packages",
    "seeds",
    "configs",
    "extra",
}


def test_write_run_metadata_has_all_keys_and_parsed_configs(tmp_path) -> None:
    """The sidecar holds every documented key and the full parsed config."""
    config = tmp_path / "configs" / "thing.yaml"
    config.parent.mkdir()
    config.write_text("a: 1\nb: [2, 3]\n", encoding="utf-8")
    summary = tmp_path / "results" / "summary.csv"
    summary.parent.mkdir()

    meta_path = provenance.write_run_metadata(
        summary, config_paths=[config], seeds=[0, 1], extra={"final": True}
    )

    assert meta_path.name == "summary.meta.json"
    payload = json.loads(meta_path.read_text(encoding="utf-8"))
    assert EXPECTED_KEYS.issubset(payload)
    assert payload["seeds"] == [0, 1]
    assert payload["extra"] == {"final": True}
    assert set(provenance.PACKAGES).issubset(payload["packages"])
    assert all(isinstance(value, str) for value in payload["packages"].values())
    assert payload["configs"][str(config)] == {"a": 1, "b": [2, 3]}


def test_git_helpers_and_metadata_survive_without_git(tmp_path, monkeypatch) -> None:
    """Outside a repo the git helpers return "unknown" and writing still works."""

    def _boom(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(provenance.subprocess, "run", _boom)

    assert provenance.git_commit() == "unknown"
    assert provenance.git_dirty() == "unknown"

    meta_path = provenance.write_run_metadata(tmp_path / "summary.csv", config_paths=[], seeds=[])
    payload = json.loads(meta_path.read_text(encoding="utf-8"))
    assert payload["git_commit"] == "unknown"
    assert payload["git_dirty"] == "unknown"
    assert payload["configs"] == {}


def test_missing_config_is_recorded_not_fatal(tmp_path) -> None:
    """A config path that does not exist is recorded with an error, not raised."""
    meta_path = provenance.write_run_metadata(
        tmp_path / "summary.csv",
        config_paths=[tmp_path / "nope.yaml"],
        seeds=[],
    )
    payload = json.loads(meta_path.read_text(encoding="utf-8"))
    recorded = next(iter(payload["configs"].values()))
    assert "error" in recorded
