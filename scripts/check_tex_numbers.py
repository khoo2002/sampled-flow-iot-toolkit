#!/usr/bin/env python3
r"""List decimal numbers typed by hand in the paper's .tex sources (outside \N{...} keys, citations, labels, commands, comments).

Every number with a decimal point must come from the registry.
Usage: python scripts/check_tex_numbers.py   (exit 1 when something is found)
"""
import re
import sys
from pathlib import Path

FILES = [Path("paper/main.tex"), Path("paper/drafts/abstract.tex"), Path("paper/drafts/sec1_intro.tex"),
         Path("paper/drafts/sec2_related.tex"), Path("paper/drafts/sec8_discussion.tex"), Path("paper/drafts/sec9_conclusion.tex"),
         Path("paper/drafts/appendix_robustness.tex")] + sorted(Path("paper/sections").glob("*.tex"))
CMD_ARG = re.compile(r"\\(?:N|cite[a-z]*|ref|autoref|eqref|label|includegraphics|input|rate|bibliography[a-z]*|usepackage|documentclass|journal|texttt|url)\*?(?:\[[^\]]*\])?\{[^}]*\}")
NUM = re.compile(r"(?<![\w.])\d+\.\d+(?![\w])")
bad = 0
for f in FILES:
    if not f.is_file():
        continue
    for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
        line = re.sub(r"(?<!\\)%.*$", "", line)
        line = CMD_ARG.sub(" ", line)
        line = re.sub(r"\\(?:begin|end)\{[^}]*\}(\{[^}]*\})?", " ", line)
        line = re.sub(r"\\[a-zA-Z]+\s*\{?\s*[\d.]+\s*(?:pt|em|cm|mm|\\linewidth|\\textwidth)", " ", line)
        line = re.sub(r"[\d.]*\\(?:linewidth|textwidth)", " ", line)
        for m in NUM.finditer(line):
            print(f"{f}:{i}: {m.group(0)}   ... {line.strip()[:110]}")
            bad += 1
print(f"{bad} hand-typed decimal numbers")
sys.exit(1 if bad else 0)
