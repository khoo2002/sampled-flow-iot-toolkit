#!/usr/bin/env python3
"""Run the Task H ablations and write results/ablation_report.md.

For the main setting and each variant this builds the ``run_windows.py``
command line from the flags in ``configs/ablations.yaml`` and runs it with
``subprocess`` only when its tagged ``window_summary`` CSV is missing.  It then
reads those CSVs and writes the combined summary, the delta tables, the figure
and the report.  ``--dry-run`` only prints the commands.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from iotdrift.eval.ablation_report import (
    command_for,
    long_command_for,
    runs_needed,
    write_ablation_figure,
    write_ablation_markdown,
    write_combined_summary,
    write_long_ablation_figure,
    write_long_ablation_markdown,
)
from iotdrift.eval.report import rule_tag, tagged_path


def _project_root(config_path: Path) -> Path:
    """Infer the project root from the config file location.

    The config lives under ``<root>/configs`` or a generated mirror such as
    ``<root>/configs/final``, so the root is the parent of the ``configs``
    directory on the path.
    """
    config_path = config_path.resolve()
    for parent in config_path.parents:
        if parent.name == "configs":
            return parent.parent
    return config_path.parent


def _resolve(root: Path, value: str | Path) -> Path:
    """Resolve a YAML path value (absolute or relative to root)."""
    path = Path(value)
    return path if path.is_absolute() else (root / path).resolve()


def _settings(cfg: dict[str, Any]) -> list[tuple[str, str | None, dict[str, Any]]]:
    """Return ``(name, tag, flags)`` for the main setting and every variant.

    A variant inherits the main flags and overrides the keys it lists.  The tag
    replaces ``_`` with ``-``, so a run that already exists under the
    hyphenated name is reused.
    """
    main_flags = dict(cfg["main"])
    settings: list[tuple[str, str | None, dict[str, Any]]] = [("main", None, main_flags)]
    for key, override in cfg["variants"].items():
        tag = str(key).replace("_", "-")
        settings.append((tag, tag, {**main_flags, **dict(override)}))
    return settings


def main() -> int:
    """CLI entry point for the ablation runner (``windows`` or ``long`` target)."""
    parser = argparse.ArgumentParser(description="Run the Task H / Task I ablations.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/ablations.yaml",
        help="Path to ablation config (default: configs/ablations.yaml)",
    )
    parser.add_argument(
        "--target",
        choices=["windows", "long"],
        default="windows",
        help="windows = Task F window evaluation (default); long = Task I horizon run",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run every setting even if its summary CSV already exists",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only print the commands that would run, do not run anything",
    )
    args = parser.parse_args()

    cfg_path = Path(args.config).resolve()
    root = _project_root(cfg_path)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    settings = _settings(cfg)
    names = [name for name, _, _ in settings]

    if args.target == "long":
        return _run_long(root, cfg, settings, names, args)
    return _run_windows(root, cfg, settings, names, args)


def _print_plan(names: list[str], todo: list[str], commands: dict[str, list[str]]) -> None:
    """Print the per-setting run/skip state and command line."""
    for name in names:
        state = "run" if name in todo else "skip (output exists)"
        print(f"[{name}] {state}")
        print("  " + " ".join(commands[name]))


def _run_windows(
    root: Path,
    cfg: dict[str, Any],
    settings: list[tuple[str, str | None, dict[str, Any]]],
    names: list[str],
    args: argparse.Namespace,
) -> int:
    """Run the Task H window ablations and write their report."""
    base_config = _resolve(root, cfg["base_config"])
    window_cfg = yaml.safe_load(base_config.read_text(encoding="utf-8")) or {}
    base_rule = str(window_cfg.get("window_rule", "start"))
    base_summary = _resolve(root, window_cfg["output"]["summary_csv"])
    report_md = _resolve(root, cfg["output"]["report_md"])
    summary_csv = _resolve(root, cfg["output"]["summary_csv"])
    figure = _resolve(root, cfg["output"]["figure"])

    # Each setting's outputs carry its window rule as a tag, so the main
    # (export) run does not collide with the Round 2 (start) files.
    summary_paths = {
        name: tagged_path(base_summary, rule_tag(str(flags.get("window_rule", base_rule)), tag))
        for name, tag, flags in settings
    }
    commands = {name: command_for(flags, base_config, tag) for name, tag, flags in settings}
    todo = runs_needed(names, summary_paths, args.force)

    if args.dry_run:
        _print_plan(names, todo, commands)
        return 0

    for name in todo:
        print(f"running [{name}]: {' '.join(commands[name])}")
        subprocess.run(commands[name], check=True)

    missing = [name for name in names if not summary_paths[name].exists()]
    if missing:
        print(f"missing summary CSV for: {', '.join(missing)}", file=sys.stderr)
        return 1

    summaries = {name: pd.read_csv(summary_paths[name]) for name in names}
    bin_minutes = int(window_cfg["default_bin_minutes"])
    figure_rel = Path(os.path.relpath(figure, report_md.parent)).as_posix()

    write_combined_summary(summaries, summary_csv)
    write_ablation_figure(summaries, "window_macro_f1_mean", bin_minutes, figure)
    write_ablation_markdown(summaries, report_md, bin_minutes, figure_rel)
    print(f"Wrote {summary_csv}")
    print(f"Wrote {figure}")
    print(f"Wrote {report_md}")
    return 0


def _run_long(
    root: Path,
    cfg: dict[str, Any],
    settings: list[tuple[str, str | None, dict[str, Any]]],
    names: list[str],
    args: argparse.Namespace,
) -> int:
    """Run the Task I long-horizon ablations and write their report."""
    long_cfg = cfg["long"]
    base_config = _resolve(root, long_cfg["base_config"])
    base_yaml = yaml.safe_load(base_config.read_text(encoding="utf-8"))
    long_exp = base_yaml["experiment"]
    exp_output = base_yaml["experiment_output"]
    base_rule = str(long_exp.get("window_rule", "start"))
    base_summary = _resolve(root, exp_output["summary_csv"])
    base_aut = _resolve(root, exp_output["aut_csv"])
    report_md = _resolve(root, long_cfg["output"]["report_md"])
    summary_csv = _resolve(root, long_cfg["output"]["summary_csv"])
    figure = _resolve(root, long_cfg["output"]["figure"])

    summary_paths = {
        name: tagged_path(base_summary, rule_tag(str(flags.get("window_rule", base_rule)), tag))
        for name, tag, flags in settings
    }
    aut_paths = {
        name: tagged_path(base_aut, rule_tag(str(flags.get("window_rule", base_rule)), tag))
        for name, tag, flags in settings
    }
    commands = {name: long_command_for(flags, base_config, tag) for name, tag, flags in settings}
    todo = runs_needed(names, summary_paths, args.force)

    if args.dry_run:
        _print_plan(names, todo, commands)
        return 0

    for name in todo:
        print(f"running [{name}]: {' '.join(commands[name])}")
        subprocess.run(commands[name], check=True)

    missing = [name for name in names if not summary_paths[name].exists()]
    if missing:
        print(f"missing summary CSV for: {', '.join(missing)}", file=sys.stderr)
        return 1

    summaries = {name: pd.read_csv(summary_paths[name]) for name in names}
    aut_summaries = {name: pd.read_csv(aut_paths[name]) for name in names}
    figure_rel = Path(os.path.relpath(figure, report_md.parent)).as_posix()

    write_combined_summary(summaries, summary_csv)
    write_long_ablation_figure(summaries, "window_macro_f1_mean", figure)
    write_long_ablation_markdown(summaries, aut_summaries, report_md, figure_rel)
    print(f"Wrote {summary_csv}")
    print(f"Wrote {figure}")
    print(f"Wrote {report_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
