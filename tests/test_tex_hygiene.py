r"""Fix-brief item 2: generated and hand-written .tex must not contain lost backslashes or control characters.

A lost backslash turns \footnotesize into "ootnotesize", \tabcolsep into a tab + "abcolsep", \ref into a CR + "ef" and
\tau into a tab + "au".  The test fails on any of those fragments and on control characters or tabs.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FRAGMENTS = ("ootnotesize", "abcolsep", "eftab", "tODO", "extbf{", "egin{", "ddlinespace", "ottomrule", "oprule", "au=")
CONTROL = re.compile(r"[\x00-\x09\x0b\x0c\x0e-\x1f]|\r(?!\n)")


def _tex_files() -> list[Path]:
    paper = ROOT / "paper"
    files = [paper / "main.tex"]
    for sub in ("sections", "tables", "drafts", "generated"):
        files += sorted((paper / sub).glob("*.tex"))
    return [f for f in files if f.is_file()]


def _strip_comments(text: str) -> str:
    return re.sub(r"(?<!\\)%.*", "", text)


def test_tex_has_no_lost_backslashes_or_control_characters() -> None:
    problems = []
    for tex in _tex_files():
        text = tex.read_text(encoding="utf-8")
        body = _strip_comments(text)
        for fragment in FRAGMENTS:
            for m in re.finditer(re.escape(fragment), body):
                before = body[m.start() - 1] if m.start() else " "
                if before == "\\" or before.isalnum() or before == "_":
                    continue  # a real command, or the tail of a longer word
                problems.append(f"{tex.name}: {fragment!r}")
        if CONTROL.search(text):
            problems.append(f"{tex.name}: control character")
    assert not problems, problems
