#!/usr/bin/env python3
"""One entry point for the number registry (order-independent, never truncates hand-kept entries).

paper/numbers.yaml = hand-kept base entries (everything before the first generated key)
                   + entries exposed as ``E`` by each generator module in GENERATORS.
The file is rebuilt from scratch on every run, so running it twice (or after any single generator was edited)
gives the same file.  Afterwards the values are resolved (scripts/paper_numbers.py) and the LaTeX macros
rewritten (scripts/make_tex_numbers.py).  Run:  python scripts/build_registry.py   (or `make registry`).
"""
import importlib
import re
import subprocess
import sys
from pathlib import Path

import yaml

SPEC = Path("paper/numbers.yaml")
GENERATORS = ["make_diot_registry", "make_trackA_registry", "make_primary_registry", "make_saidi_registry", "make_longf1_registry", "make_exploratory_registry", "make_fix_registry"]
GENERATED = ("diot.", "unsw.table1.", "trackA.", "primary.", "expl.", "saidi.", "longf1.", "oos.", "predb.", "orderA.", "aut.", "impl.", "link.", "lit.")


def split_base(text: str) -> str:
    """Hand-kept part of numbers.yaml: everything before the first generated entry."""
    m = re.search(r"^- key: (?:" + "|".join(re.escape(p) for p in GENERATED) + ")", text, flags=re.M)
    base = text if m is None else text[: m.start()]
    tail = yaml.safe_load(text)["entries"] if m is None else yaml.safe_load(text[m.start():])
    stray = [e["key"] for e in tail if not e["key"].startswith(GENERATED)] if m is not None else []
    if stray:
        raise SystemExit(f"hand-kept keys after the first generated key would be lost: {stray[:5]}")
    return base


def collect() -> list[dict]:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    entries: list[dict] = []
    for name in GENERATORS:
        mod = importlib.import_module(name)
        entries += mod.E
    keys = [e["key"] for e in entries]
    dup = {k for k in keys if keys.count(k) > 1}
    if dup:
        raise SystemExit(f"duplicate generated keys: {sorted(dup)[:5]}")
    return entries


def main() -> int:
    base = split_base(SPEC.read_text(encoding="utf-8"))
    entries = collect()
    SPEC.write_text(base + yaml.safe_dump(entries, sort_keys=False, width=100), encoding="utf-8")
    print(len(entries), "generated entries")
    here = Path(__file__).resolve().parent
    for script, extra in (("paper_numbers.py", ["--config", "configs/paper_numbers.yaml"]), ("make_tex_numbers.py", [])):
        subprocess.run([sys.executable, str(here / script), *extra], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
