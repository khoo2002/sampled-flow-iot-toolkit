#!/usr/bin/env python3
r"""List numbers with a decimal point that are typed by hand in the paper's .tex files (outside \N{...}).

Usage: python scripts/check_hand_numbers.py   (exit 1 when any is found outside ALLOWED)
Comments, \cite/\ref/\label/\input/\includegraphics arguments and the generated number macros are ignored.
ALLOWED lists decimals that are definitional constants of the method (a threshold, a fraction, a sampling-rate example).
"""
import glob
import re
import sys

ALLOWED = {"0.9", "0.01"}  # target macro-F1 / coverage level and the Saidi signature fraction f
FILES = ["paper/main.tex", *sorted(glob.glob("paper/sections/*.tex")), *sorted(glob.glob("paper/drafts/*.tex")), "paper/tables/positioning_table.tex"]


def main() -> int:
    found = []
    for f in FILES:
        text = open(f, encoding="utf-8").read()
        text = re.sub(r"(?<!\\)%.*", "", text)
        text = re.sub(r"\\N\{[^}]*\}", "", text)
        text = re.sub(r"\\(cite|ref|label|input|includegraphics)(\[[^\]]*\])?\{[^}]*\}", "", text)
        for m in re.finditer(r"(?<![\w.])\d+\.\d+(?!\d*(cm|pt|em|Q))", text):
            if m.group(0) in ALLOWED:
                continue
            found.append((f, m.group(0), text[max(0, m.start() - 50) : m.end() + 25].replace("\n", " ")))
    for f, num, ctx in found:
        print(f"{f}: {num}: ...{ctx}...")
    print(len(found), "hand-typed decimals")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
