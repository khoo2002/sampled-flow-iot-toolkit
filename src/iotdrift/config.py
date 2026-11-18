"""Load configs/data.yaml and resolve every path relative to the project root."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "data.yaml"


@dataclass(frozen=True)
class Window:
    """An inclusive-start, exclusive-end packet window."""

    start: dt.date
    days: int

    @property
    def end(self) -> dt.date:
        return self.start + dt.timedelta(days=self.days)

    @property
    def start_ts(self) -> float:
        return _date_to_ts(self.start)

    @property
    def end_ts(self) -> float:
        return _date_to_ts(self.end)

    def dates(self) -> list[dt.date]:
        """Return the calendar days covered by the window, in order."""
        return [self.start + dt.timedelta(days=i) for i in range(self.days)]


@dataclass(frozen=True)
class LongHorizon:
    """The named long-horizon periods and their resolved output paths (Task G)."""

    periods: dict[str, list[dt.date]]
    per_device_dir: Path
    merged_days_dir: Path
    flows_out_dir: Path
    summary_json: Path

    def all_days(self) -> list[dt.date]:
        """Every day covered by any period, sorted and deduplicated."""
        return sorted({day for days in self.periods.values() for day in days})

    def period_of(self, day: dt.date) -> str | None:
        """Name of the period that contains ``day``, or ``None``."""
        for name, days in self.periods.items():
            if day in days:
                return name
        return None


@dataclass(frozen=True)
class Paths:
    """Resolved filesystem locations used by the data pipeline."""

    root: Path
    config_dir: Path
    raw_dir: Path
    unsw_iotraffic_dir: Path
    unsw_ipfix_dir: Path
    manifest: Path
    window_dir: Path
    coverage_csv: Path
    devices_csv: Path
    interim_dir: Path
    processed_dir: Path
    results_dir: Path


@dataclass(frozen=True)
class Config:
    """A fully resolved view of configs/data.yaml."""

    root: Path
    window: Window
    sampling_rates: list[int]
    dryad: dict[str, Any]
    ipfix: dict[str, Any]
    extraction: dict[str, Any]
    flows: dict[str, Any]
    paths: Paths
    # The long-horizon section is optional so the minimal test configs work.
    long_horizon: LongHorizon | None = None

    @property
    def pcaps_zip(self) -> Path:
        return self.paths.unsw_iotraffic_dir / "pcaps.zip"

    @property
    def flows_zip(self) -> Path:
        return self.paths.unsw_iotraffic_dir / "flows.zip"


def _date_to_ts(day: dt.date) -> float:
    """Return seconds since Unix epoch for midnight UTC of day."""
    return dt.datetime(day.year, day.month, day.day, tzinfo=dt.UTC).timestamp()


def _resolve(root: Path, value: Any, default: str) -> Path:
    """Resolve a YAML path value (absolute or relative to root)."""
    if value is None:
        value = default
    path = Path(value)
    return path if path.is_absolute() else (root / path).resolve()


def _project_root(config_path: Path) -> Path:
    """Infer the project root from the config file location.

    Configs live under ``<root>/configs`` or a generated mirror such as
    ``<root>/configs/final``, so the root is the parent of the ``configs``
    directory on the path.
    """
    config_path = config_path.resolve()
    for parent in config_path.parents:
        if parent.name == "configs":
            return parent.parent
    return config_path.parent


def _resolve_paths(root: Path, raw: dict[str, Any]) -> Paths:
    """Build a Paths object, applying YAML overrides or defaults."""
    path_cfg = raw.get("paths") or {}
    config_dir = _resolve(root, path_cfg.get("config_dir"), "configs")
    raw_dir = _resolve(root, path_cfg.get("raw_dir"), "data/raw")
    interim_dir = _resolve(root, path_cfg.get("interim_dir"), "data/interim")
    processed_dir = _resolve(root, path_cfg.get("processed_dir"), "data/processed")
    results_dir = _resolve(root, path_cfg.get("results_dir"), "results")
    unsw_dir = _resolve(root, path_cfg.get("unsw_iotraffic_dir"), "data/raw/unsw_iotraffic")
    ipfix_dir = _resolve(root, path_cfg.get("unsw_ipfix_dir"), "data/raw/unsw_ipfix")
    manifest = _resolve(root, path_cfg.get("manifest"), "data/raw/MANIFEST.md")
    window_dir = _resolve(root, path_cfg.get("window_dir"), "data/raw/unsw_iotraffic/window")
    coverage_csv = _resolve(root, path_cfg.get("coverage_csv"), "results/day_coverage.csv")
    devices_csv = _resolve(root, path_cfg.get("devices_csv"), "data/raw/unsw_iotraffic/devices.csv")

    return Paths(
        root=root,
        config_dir=config_dir,
        raw_dir=raw_dir,
        unsw_iotraffic_dir=unsw_dir,
        unsw_ipfix_dir=ipfix_dir,
        manifest=manifest,
        window_dir=window_dir,
        coverage_csv=coverage_csv,
        devices_csv=devices_csv,
        interim_dir=interim_dir,
        processed_dir=processed_dir,
        results_dir=results_dir,
    )


def _resolve_extraction(root: Path, raw: dict[str, Any]) -> dict[str, Any]:
    """Resolve the extraction output directories."""
    cfg = dict(raw.get("extraction") or {})
    cfg["per_device_dir"] = _resolve(
        root,
        cfg.get("per_device_dir"),
        "data/raw/unsw_iotraffic/window/per_device",
    )
    cfg["merged_days_dir"] = _resolve(
        root,
        cfg.get("merged_days_dir"),
        "data/raw/unsw_iotraffic/window/days",
    )
    cfg.setdefault("merge_days", True)
    return cfg


def _resolve_flows(root: Path, raw: dict[str, Any]) -> dict[str, Any]:
    """Resolve the flow-export settings for Task C."""
    cfg = dict(raw.get("flows") or {})
    cfg["out_dir"] = _resolve(root, cfg.get("out_dir"), "data/interim/flows")
    # tmp_dir is a fast WSL-native path; keep it absolute, never root-relative.
    cfg["tmp_dir"] = Path(cfg.get("tmp_dir", "/tmp/iotdrift"))
    cfg.setdefault("sampling_offset", 0)
    cfg.setdefault("idle_timeout_s", 120)
    cfg.setdefault("active_timeout_s", 1800)
    # Task H ablations: fixed keeps the base timeouts, scaled caps the product
    # with the sampling rate; scaled flows go to <out_dir> + suffix.
    cfg.setdefault("timeout_mode", "fixed")
    cfg.setdefault("idle_timeout_cap_s", 3600)
    cfg.setdefault("active_timeout_cap_s", 7200)
    cfg.setdefault("scaled_out_suffix", "_scaled")
    cfg.setdefault("n_dissections", 20)
    # 0 = NFStream picks the number of meters (the historical behaviour);
    # 1 pins a single meter (Task J-b determinism switch).
    cfg.setdefault("n_meters", 0)
    # Packet-sampling mode: "systematic" (i % N == offset, the default) or
    # "bernoulli" (one uniform per packet from np.random.default_rng([seed,
    # YYYYMMDD]), keep iff u < 1/N).  bernoulli_seed feeds that generator.
    cfg.setdefault("sampling_mode", "systematic")
    cfg.setdefault("bernoulli_seed", 0)
    cfg.setdefault("sanity_day", "2016-11-18")
    cfg.setdefault("crosscheck", {"rate": 100, "enabled": True})
    return cfg


def _resolve_long_horizon(root: Path, raw: dict[str, Any]) -> LongHorizon | None:
    """Resolve the long-horizon periods and output paths, if configured."""
    cfg = raw.get("long_horizon")
    if not cfg:
        return None
    periods: dict[str, list[dt.date]] = {}
    for name, spec in (cfg.get("periods") or {}).items():
        start = dt.date.fromisoformat(str(spec["start"]))
        periods[name] = [start + dt.timedelta(days=i) for i in range(int(spec["days"]))]
    return LongHorizon(
        periods=periods,
        per_device_dir=_resolve(
            root, cfg.get("per_device_dir"), "data/raw/unsw_iotraffic/long/per_device"
        ),
        merged_days_dir=_resolve(
            root, cfg.get("merged_days_dir"), "data/raw/unsw_iotraffic/long/days"
        ),
        flows_out_dir=_resolve(root, cfg.get("flows_out_dir"), "data/interim/flows_long"),
        summary_json=_resolve(
            root, cfg.get("summary_json"), "data/raw/unsw_iotraffic/long/summary.json"
        ),
    )


def load_config(config_path: str | Path | None = None) -> Config:
    """Load and resolve the data configuration.

    config_path defaults to <project root>/configs/data.yaml. A custom path is
    useful for tests.
    """
    config_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}

    window_cfg = raw.get("window") or {}
    start = dt.date.fromisoformat(window_cfg.get("start", "2016-11-18"))
    days = int(window_cfg.get("days", 7))
    window = Window(start=start, days=days)

    root = _project_root(config_path)
    paths = _resolve_paths(root, raw)

    sampling_rates = raw.get("sampling_rates", [1, 10, 100, 1000])

    return Config(
        root=root,
        window=window,
        sampling_rates=sampling_rates,
        dryad=dict(raw.get("dryad") or {}),
        ipfix=dict(raw.get("ipfix") or {}),
        extraction=_resolve_extraction(root, raw),
        flows=_resolve_flows(root, raw),
        paths=paths,
        long_horizon=_resolve_long_horizon(root, raw),
    )
