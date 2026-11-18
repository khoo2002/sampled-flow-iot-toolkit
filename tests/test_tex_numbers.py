r"""Every \N{key} in paper/sections/*.tex must be a registry key (no hand-typed or missing numbers)."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_every_tex_number_key_exists_in_the_generated_macros() -> None:
    numbers = ROOT / "paper" / "generated" / "numbers.tex"
    if not numbers.is_file():
        pytest.skip("paper/generated/numbers.tex not generated yet (scripts/make_tex_numbers.py)")
    defined = set(re.findall(r"\\detokenize\{([^}]*)\}", numbers.read_text(encoding="utf-8")))
    used: dict[str, str] = {}
    for tex in sorted((ROOT / "paper" / "sections").glob("*.tex")) + sorted((ROOT / "paper" / "drafts").glob("*.tex")):
        text = re.sub(r"(?<!\\)%.*", "", tex.read_text(encoding="utf-8"))  # drop LaTeX comments
        for key in re.findall(r"\\N\{([^}]*)\}", text):
            used.setdefault(key, tex.name)
    missing = {k: f for k, f in used.items() if k not in defined}
    assert not missing, f"keys used in the text but not in the registry: {missing}"
    assert used, "no numbers found in the sections"
