"""Tests for the paper numbers registry (synthetic tables + the acceptance check).

The unit tests build small CSVs and check the rounding, the percent handling, the
``summary_row`` extractor and the missing / ambiguous-row errors.  The last test
is the acceptance check the owner asked for: every key in
``results/final/paper_numbers.json`` is recomputed from ``paper/numbers.yaml`` and
the CSVs and compared (raw to 1e-12, rounded exactly).  It skips while the final
run has not written the JSON yet.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    """Import a scripts/*.py module without turning scripts/ into a package."""
    spec = importlib.util.spec_from_file_location(
        f"{name}_under_test", _PROJECT_ROOT / "scripts" / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


paper = _load_script("paper_numbers")


def _roots(tmp_path: Path) -> paper.diff.Roots:
    """Roots pointing at an empty temporary results / flows root."""
    return paper.diff.Roots(
        results=tmp_path,
        flows=tmp_path / "flows",
        train_days=["2016-11-18"],
        packet_column="packets",
    )


def _entry(**overrides):
    """A csv entry with sensible defaults, overridden per test."""
    entry = {
        "key": "k",
        "claim": "C1",
        "section": 1,
        "description": "d",
        "type": "csv",
        "path": "summary.csv",
        "filter": {"model": "rf"},
        "column": "value",
        "agg": "single",
        "unit": "f1",
        "rule": "export",
        "round": 3,
    }
    entry.update(overrides)
    return entry


def _write_csv(tmp_path: Path, name: str, frame: pd.DataFrame) -> None:
    frame.to_csv(tmp_path / name, index=False)


def test_round_value_rounds_and_scales_percent() -> None:
    """``round`` sets the decimals; ``percent`` multiplies by 100 first."""
    assert paper.round_value(0.718936, {"round": 3}) == 0.719
    assert paper.round_value(20.8633, {"round": 1}) == 20.9
    assert paper.round_value(11.0, {"round": 0}) == 11.0
    assert paper.round_value(0.8635, {"round": 1, "percent": True}) == 86.4
    assert paper.round_value(0.8635, {"round": 3, "percent": True}) == 86.35


def test_csv_entry_value_and_raw(tmp_path: Path) -> None:
    """A csv entry returns the rounded value and the full-precision raw value."""
    _write_csv(tmp_path, "summary.csv", pd.DataFrame({"model": ["rf"], "value": [0.71893648]}))
    registry, missing = paper.build_registry([_entry()], _roots(tmp_path))
    assert missing == []
    row = registry["k"]
    assert row["raw"] == pytest.approx(0.71893648)
    assert row["value"] == 0.719
    assert row["extractor"] == "csv"
    assert row["agg"] == "single"
    assert row["source"] == "summary.csv"
    assert row["percent"] is False


def test_percent_entry_stores_scaled_value(tmp_path: Path) -> None:
    """A percent entry stores value*100 but keeps the raw share."""
    _write_csv(tmp_path, "summary.csv", pd.DataFrame({"model": ["rf"], "value": [0.8635]}))
    entry = _entry(percent=True, round=1, unit="share")
    registry, _ = paper.build_registry([entry], _roots(tmp_path))
    assert registry["k"]["raw"] == pytest.approx(0.8635)
    assert registry["k"]["value"] == 86.4
    assert registry["k"]["percent"] is True


def test_single_packet_share_extractor(tmp_path: Path) -> None:
    """The flows_single_packet_share extractor reads the train-day parquet files."""
    rate_dir = tmp_path / "flows" / "rate100"
    rate_dir.mkdir(parents=True)
    pd.DataFrame({"packets": [1, 1, 3]}).to_parquet(rate_dir / "2016-11-18.parquet", index=False)
    entry = _entry(type="flows_single_packet_share", rate=100, unit="share")
    entry.pop("path")
    registry, _ = paper.build_registry([entry], _roots(tmp_path))
    assert registry["k"]["raw"] == pytest.approx(2 / 3)
    assert registry["k"]["source"] == "flows/rate100/<train_days>.parquet"


def test_summary_row_extractor_parses_formatted_columns(tmp_path: Path) -> None:
    """summary_row reads the formatted bernoulli / delta columns (signs stripped)."""
    _write_csv(
        tmp_path,
        "bernoulli_summary.csv",
        pd.DataFrame(
            {
                "key": ["window/random_forest/100/10/window_macro_f1_mean"],
                "systematic": ["0.719"],
                "bernoulli": ["0.724"],
                "delta": ["+0.005"],
                "unit": ["f1"],
            }
        ),
    )
    base = {
        "type": "summary_row",
        "path": "bernoulli_summary.csv",
        "filter": {"key": "window/random_forest/100/10/window_macro_f1_mean"},
        "agg": "single",
        "unit": "f1",
    }
    registry, _ = paper.build_registry(
        [
            _entry(**base, key="value", column="bernoulli"),
            _entry(**base, key="delta", column="delta"),
        ],
        _roots(tmp_path),
    )
    assert registry["value"]["raw"] == pytest.approx(0.724)
    assert registry["delta"]["raw"] == pytest.approx(0.005)


def test_summary_row_pending_is_missing(tmp_path: Path) -> None:
    """A 'pending' summary cell counts as missing, not as a value."""
    _write_csv(
        tmp_path,
        "bernoulli_summary.csv",
        pd.DataFrame({"key": ["k1"], "bernoulli": ["pending"], "delta": [""]}),
    )
    entry = _entry(
        type="summary_row",
        path="bernoulli_summary.csv",
        filter={"key": "k1"},
        column="bernoulli",
    )
    with pytest.raises(paper.RegistryError) as excinfo:
        paper.build_registry([entry], _roots(tmp_path))
    assert "k" in str(excinfo.value)


def test_missing_file_errors_but_allow_missing_reports(tmp_path: Path) -> None:
    """A missing source file is an error; --allow-missing lists the key instead."""
    with pytest.raises(paper.RegistryError):
        paper.build_registry([_entry()], _roots(tmp_path))
    registry, missing = paper.build_registry([_entry()], _roots(tmp_path), allow_missing=True)
    assert registry == {}
    assert missing == ["k"]


def test_zero_matching_rows_is_missing(tmp_path: Path) -> None:
    """A filter matching no row is treated as missing (error without the flag)."""
    _write_csv(tmp_path, "summary.csv", pd.DataFrame({"model": ["rf"], "value": [0.5]}))
    entry = _entry(filter={"model": "nope"})
    with pytest.raises(paper.RegistryError):
        paper.build_registry([entry], _roots(tmp_path))
    _, missing = paper.build_registry([entry], _roots(tmp_path), allow_missing=True)
    assert missing == ["k"]


def test_ambiguous_rows_always_error(tmp_path: Path) -> None:
    """A filter matching two rows is a spec bug: it errors even with --allow-missing."""
    _write_csv(tmp_path, "summary.csv", pd.DataFrame({"model": ["rf", "rf"], "value": [0.5, 0.6]}))
    for allow in (False, True):
        with pytest.raises(paper.RegistryError):
            paper.build_registry([_entry()], _roots(tmp_path), allow_missing=allow)


def test_main_writes_json_with_meta(tmp_path: Path) -> None:
    """main() writes the JSON (values + top-level _meta) and exits 0."""
    (tmp_path / "configs").mkdir()
    (tmp_path / "paper").mkdir()
    (tmp_path / "results").mkdir()
    spec = {
        "train_days": ["2016-11-18"],
        "packet_count_column": "packets",
        "entries": [_entry()],
    }
    (tmp_path / "paper" / "numbers.yaml").write_text(yaml.safe_dump(spec), encoding="utf-8")
    config = {
        "spec": "paper/numbers.yaml",
        "results_root": "results",
        "flows_root": "results",
        "out_json": "results/paper_numbers.json",
    }
    cfg_path = tmp_path / "configs" / "paper_numbers.yaml"
    cfg_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    _write_csv(tmp_path / "results", "summary.csv", pd.DataFrame({"model": ["rf"], "value": [0.7]}))

    exit_code = paper.main(["--config", str(cfg_path)])
    assert exit_code == 0
    data = json.loads((tmp_path / "results" / "paper_numbers.json").read_text(encoding="utf-8"))
    assert set(data["_meta"]) == {"git_commit", "timestamp", "results_root"}
    assert data["k"]["value"] == 0.7


def test_main_missing_key_exits_1(tmp_path: Path, capsys) -> None:
    """main() prints every failing key and returns 1 when a source is missing."""
    (tmp_path / "configs").mkdir()
    (tmp_path / "paper").mkdir()
    spec = {"entries": [_entry(key="missing.key")]}
    (tmp_path / "paper" / "numbers.yaml").write_text(yaml.safe_dump(spec), encoding="utf-8")
    config = {
        "spec": "paper/numbers.yaml",
        "results_root": "results",
        "flows_root": "results",
        "out_json": "results/paper_numbers.json",
    }
    cfg_path = tmp_path / "configs" / "paper_numbers.yaml"
    cfg_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    assert paper.main(["--config", str(cfg_path)]) == 1
    assert "missing.key" in capsys.readouterr().err


# --- The acceptance check the owner asked for -------------------------------


def test_every_key_recomputable_from_the_csvs() -> None:
    """Recompute every key in results/final/paper_numbers.json from the spec + CSVs."""
    json_path = _PROJECT_ROOT / "results" / "final" / "paper_numbers.json"
    if not json_path.is_file():
        pytest.skip("results/final/paper_numbers.json does not exist yet (final run pending)")

    config_path = _PROJECT_ROOT / "configs" / "paper_numbers.yaml"
    root = paper.diff.project_root(config_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    spec = paper.load_spec(paper.diff.resolve(root, config["spec"]))
    roots = paper.make_roots(
        spec,
        paper.diff.resolve(root, config["results_root"]),
        paper.diff.resolve(root, config["flows_root"]),
    )
    recomputed, missing = paper.build_registry(spec["entries"], roots)
    assert missing == [], f"keys missing from the sources: {missing}"

    data = json.loads(json_path.read_text(encoding="utf-8"))
    data.pop("_meta")
    # Every key of paper/numbers.yaml is in the JSON and vice versa.
    assert set(data) == {entry["key"] for entry in spec["entries"]}
    for key, row in data.items():
        assert row["raw"] == pytest.approx(recomputed[key]["raw"], rel=1e-12), key
        assert row["value"] == recomputed[key]["value"], key


# --- D-IoT keys ---------------------------------------------------------------


def _diot_entries() -> list[dict]:
    spec = yaml.safe_load((_PROJECT_ROOT / "paper" / "numbers.yaml").read_text(encoding="utf-8"))
    return [e for e in spec["entries"] if e["key"].startswith("diot.")]


def test_diot_registry_has_the_headline_keys() -> None:
    keys = {e["key"] for e in _diot_entries()}
    assert len(keys) == len(_diot_entries()) == 120  # no duplicates; 106 keys before the dedup rerun + 16 dedup.* keys - 1 (t09.r10.hmm no longer reaches 0.9) - 1 (old pooled Poisson forecast, replaced by predb.*)
    for k in (
        "diot.t09.r1.sprt", "diot.t09.r10.sprt", "diot.t09.r100.sprt",
        "diot.c3.mae_packet", "diot.c3.mae_flow",
        "diot.c5.aut_equal.random_forest.r100",
        "diot.saidi.main.r100.delta_f1", "diot.saidi.ports.r100.delta_f1",
    ):
        assert k in keys, k


def test_diot_keys_resolve_to_their_csv_cells() -> None:
    """Every diot.* entry resolves, and a few are compared with the CSV read directly."""
    json_path = _PROJECT_ROOT / "results" / "final" / "paper_numbers.json"
    results = _PROJECT_ROOT / "results" / "final" / "diot"
    if not json_path.is_file() or not results.is_dir():
        pytest.skip("paper_numbers.json or results/final/diot missing")
    data = json.loads(json_path.read_text(encoding="utf-8"))
    for e in _diot_entries():
        assert e["key"] in data, f"{e['key']} not in paper_numbers.json (re-run scripts/paper_numbers.py)"
    t09 = pd.read_csv(results / "sprt_low" / "t09.csv").set_index(["rate", "method"]).t09_minutes
    assert data["diot.t09.r100.sprt"]["raw"] == pytest.approx(t09[(100, "sprt")], rel=1e-12)
    assert data["diot.t09.r10.sprt"]["raw"] == pytest.approx(t09[(10, "sprt")], rel=1e-12)
    cf = pd.read_csv(results / "theory" / "coverage_fit.csv")
    cf = cf[cf.device != "ALL"]
    assert data["diot.c3.mae_packet"]["raw"] == pytest.approx(
        (cf.pred_A - cf.measured_packet).abs().mean(), rel=1e-12
    )
    # Reading the cell directly: SPRT must beat the fixed window at the lowest threshold.
    assert data["diot.t09.r1.sprt"]["raw"] < data["diot.t09.r1.fixed"]["raw"]


# --- registry families (order-independent build, scripts/build_registry.py) ---------------------------------


def test_registry_has_every_key_family_and_matches_the_generators() -> None:
    """Fails if a key family disappears (e.g. a generator truncating the file) or numbers.yaml drifts from the generators."""
    import importlib
    import sys

    sys.path.insert(0, str(_PROJECT_ROOT / "scripts"))
    spec = yaml.safe_load((_PROJECT_ROOT / "paper" / "numbers.yaml").read_text(encoding="utf-8"))
    keys = [e["key"] for e in spec["entries"]]
    assert len(keys) == len(set(keys))
    for prefix, minimum in (("c1.", 1), ("c2.", 1), ("c3.", 1), ("c4.", 1), ("c5.", 1), ("c6.", 1), ("round5.", 1),
                            ("bernoulli.", 1), ("diot.", 102), ("unsw.table1.", 5), ("trackA.", 270), ("primary.", 30), ("expl.", 100), ("saidi.", 60), ("longf1.", 100)):
        assert sum(k.startswith(prefix) for k in keys) >= minimum, f"key family {prefix!r} missing or truncated"
    for k in ("primary.unsw.p_holm", "primary.diot.p_holm"):
        assert k in keys
    # every generated key in the yaml comes from a generator and vice versa
    build = importlib.import_module("build_registry")
    generated = {e["key"] for name in build.GENERATORS for e in importlib.import_module(name).E}
    in_yaml = {k for k in keys if k.startswith(build.GENERATED)}
    assert generated == in_yaml, sorted(generated ^ in_yaml)[:5]
