#!/usr/bin/env python3
r"""Phase 4 check: every figure/table/appendix label defined in paper/ is referenced, every reference has a label."""
import re
import sys
from pathlib import Path

files = [Path("paper/main.tex")] + sorted(Path("paper").glob("sections/*.tex")) + sorted(Path("paper/drafts").glob("*.tex")) + sorted(Path("paper/tables").glob("*.tex"))
files = [f for f in files if f.name not in ("main_draft.tex",)]
text = {f: re.sub(r"(?<!\\)%.*$", "", f.read_text(encoding="utf-8"), flags=re.M) for f in files}
labels = {m for t in text.values() for m in re.findall(r"\\label\{([^}]*)\}", t)}
refs = {m for t in text.values() for grp in re.findall(r"\\(?:ref|autoref|pageref|eqref|cref|Cref)\{([^}]*)\}", t) for m in grp.split(",")}
unref = sorted(l for l in labels if l not in refs and l.split(":")[0] in ("fig", "tab", "app"))
undef = sorted(r for r in refs if r not in labels)
print("labels defined but never referenced (fig/tab/app):", unref)
print("references without label:", undef)
sys.exit(1 if undef else 0)
