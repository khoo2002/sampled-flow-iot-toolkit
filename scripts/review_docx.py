r"""Word review copies of the paper and the feedback that comes back.

The LaTeX source stays the master copy.  For a review round we send a .docx built
from it and read the returned .docx back into a Markdown report:

  python scripts/review_docx.py export  vNN      # paper/review/vNN/sent.docx (+ sent.meta.json)
  python scripts/review_docx.py collect vNN FILE # copy FILE to paper/review/vNN/returned.docx,
                                                 # write paper/review/vNN/feedback.md

``collect`` reports the reviewer's comments (with the text they are attached to and any
replies), tracked insertions and deletions, and every paragraph that differs between the
sent and the returned copy, so edits made without Track Changes are found as well.
Build the PDF (latexmk) before ``export``: section, figure and table numbers are read
from paper/main.aux.  Needs ``pypandoc_binary`` and ``pymupdf``.
"""
from __future__ import annotations

import datetime as dt
import difflib
import hashlib
import json
import re
import shutil
import subprocess
import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "paper"
REVIEW = PAPER / "review"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
W14 = "{http://schemas.microsoft.com/office/word/2010/wordml}"
W15 = "{http://schemas.microsoft.com/office/word/2012/wordml}"


# --------------------------------------------------------------------------- #
# LaTeX -> docx
# --------------------------------------------------------------------------- #
def braced(text: str, start: int) -> tuple[str, int]:
    """Content of the brace group opening at ``text[start]`` and the index after it."""
    assert text[start] == "{", text[start:start + 20]
    depth = 0
    for i in range(start, len(text)):
        c = text[i]
        if c == "\\":
            continue
        if c == "{" and text[i - 1] != "\\":
            depth += 1
        elif c == "}" and text[i - 1] != "\\":
            depth -= 1
            if depth == 0:
                return text[start + 1:i], i + 1
    raise ValueError("unbalanced braces")


def strip_comments(text: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", line) for line in text.splitlines())


def flatten(path: Path) -> str:
    text = strip_comments(path.read_text(encoding="utf-8"))

    def repl(m: re.Match) -> str:
        name = m.group(1)
        if name.startswith("generated/"):
            return ""
        f = PAPER / (name if name.endswith(".tex") else name + ".tex")
        return flatten(f)

    return re.sub(r"\\input\{([^}]+)\}", repl, text)


def load_numbers() -> dict[str, str]:
    text = (PAPER / "generated" / "numbers.tex").read_text(encoding="utf-8")
    numbers = {}
    for m in re.finditer(r"\\detokenize\{([^}]+)\}\\endcsname(?=\{)", text):
        numbers[m.group(1)] = braced(text, m.end())[0]  # values may hold braces, e.g. \ensuremath{-0.009}
    return numbers


def load_labels() -> dict[str, str]:
    aux = PAPER / "main.aux"
    if not aux.is_file():
        raise SystemExit("paper/main.aux is missing: build the PDF first (latexmk -pdf main.tex)")
    labels = {}
    for key, val in re.findall(r"\\newlabel\{([^}]+)\}\{\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", aux.read_text(encoding="utf-8")):
        val = re.sub(r"\\nobreakspace\s*\{\}|~", " ", val)
        labels[key] = re.sub(r"\\[a-zA-Z]+\s*", "", val).replace("{", "").replace("}", "").strip()
    return labels


def figure_png(name: str, out_dir: Path) -> str:
    for base in (PAPER, PAPER / "figures", PAPER / "figures_diot"):
        for cand in (base / name, base / f"{name}.pdf", base / f"{name}.png"):
            if cand.is_file():
                break
        else:
            continue
        break
    else:
        raise SystemExit(f"figure not found: {name}")
    if cand.suffix.lower() == ".png":
        return cand.as_posix()
    import fitz  # pymupdf

    png = out_dir / (cand.parent.name + "_" + cand.stem + ".png")
    with fitz.open(cand) as doc:
        doc[0].get_pixmap(matrix=fitz.Matrix(2.5, 2.5)).save(png)
    return png.as_posix()


def frontmatter(body: str) -> tuple[str, str]:
    m = re.search(r"\\begin\{frontmatter\}(.*?)\\end\{frontmatter\}", body, flags=re.S)
    fm = m.group(1)
    title = braced(fm, fm.index("\\title") + len("\\title"))[0]
    authors = []
    for a in re.finditer(r"\\author(?:\[([^\]]*)\])?\{", fm):
        name, _ = braced(fm, a.end() - 1)
        star = "*" if "\\corref" in name else ""
        name = re.sub(r"\\corref\{[^}]*\}", "", name).strip()
        authors.append((name, (a.group(1) or "").split(","), star))
    keys = [k for k in dict.fromkeys(k for _, ks, _ in authors for k in ks) if k]
    letter = {k: chr(ord("a") + i) for i, k in enumerate(keys)}
    lines = [", ".join(f"{n}\\textsuperscript{{{','.join(letter[k] for k in ks if k)}{star}}}" for n, ks, star in authors)]
    for ad in re.finditer(r"\\address\[([^\]]*)\]\{", fm):
        lines.append(f"\\textsuperscript{{{letter.get(ad.group(1), '?')}}}{braced(fm, ad.end() - 1)[0]}")
    for e in re.finditer(r"\\ead\{([^}]*)\}", fm):
        lines.append(f"Email: {e.group(1)}")
    lines.append("*Corresponding author.")
    abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", fm, flags=re.S).group(1)
    kw = re.search(r"\\begin\{keyword\}(.*?)\\end\{keyword\}", fm, flags=re.S)
    block = "\n\n".join(lines) + "\n\n\\section*{Abstract}\n" + abstract
    if kw:
        block += "\n\n\\textbf{Keywords:} " + kw.group(1).replace("\\sep", ";").strip()
    return title, body[:m.start()] + block + body[m.end():]


def number_headings(body: str) -> str:
    """Bake the paper's own section numbers into the headings (letters after \\appendix)."""
    out, pos, sec, sub, appendix = [], 0, 0, 0, False
    pat = re.compile(r"\\appendix\b|\\(section|subsection)(\*?)\{")
    for m in pat.finditer(body):
        if m.start() < pos:
            continue
        out.append(body[pos:m.start()])
        if m.group(0).startswith("\\appendix"):
            appendix, sec, sub = True, 0, 0
            pos = m.end()
            continue
        title, end = braced(body, m.end() - 1)
        if m.group(2):  # starred: unnumbered
            out.append(f"\\{m.group(1)}*{{{title}}}")
        elif m.group(1) == "section":
            sec, sub = sec + 1, 0
            num = f"Appendix {chr(ord('A') + sec - 1)}." if appendix else f"{sec}."
            out.append(f"\\section*{{{num} {title}}}")
        else:
            sub += 1
            num = f"{chr(ord('A') + sec - 1)}.{sub}." if appendix else f"{sec}.{sub}."
            out.append(f"\\subsection*{{{num} {title}}}")
        pos = end
    out.append(body[pos:])
    return "".join(out)


def number_floats(body: str, labels: dict[str, str]) -> str:
    def repl(m: re.Match) -> str:
        env, inner = m.group(1), m.group(2)
        lab = re.search(r"\\label\{([^}]+)\}", inner)
        num = labels.get(lab.group(1), "?") if lab else "?"
        word = "Figure" if env.startswith("figure") else "Table"
        return f"\\begin{{{env}}}" + inner.replace("\\caption{", f"\\caption{{{word} {num}: ", 1) + f"\\end{{{env}}}"

    return re.sub(r"\\begin\{(figure\*?|table\*?)\}(.*?)\\end\{\1\}", repl, body, flags=re.S)


def build_latex(version: str, out_dir: Path, commit: str) -> tuple[str, str]:
    text = flatten(PAPER / "main.tex")
    body = text[text.index("\\begin{document}") + len("\\begin{document}"):text.index("\\end{document}")]
    numbers, labels = load_numbers(), load_labels()
    body = re.sub(r"\\N\{([^}]+)\}", lambda m: numbers.get(m.group(1), f"[??{m.group(1)}]"), body)
    body = re.sub(r"\\rate\{([^}]+)\}", r"1:\1", body)
    body = re.sub(r"\\eqref\{([^}]+)\}", lambda m: f"({labels.get(m.group(1), '??')})", body)
    body = re.sub(r"\\ref\{([^}]+)\}", lambda m: labels.get(m.group(1), "??"), body)
    body = re.sub(r"\\includegraphics(\[[^\]]*\])?\{([^}]+)\}",
                  lambda m: f"\\includegraphics[width=6in]{{{figure_png(m.group(2), out_dir)}}}", body)
    body = re.sub(r"\\(clearpage|newpage|raggedright|centering|bibliographystyle\{[^}]*\}|bibliography\{[^}]*\})", "", body)
    body = number_floats(body, labels)
    title, body = frontmatter(body)
    body = number_headings(body)
    stamp = (f"\\textit{{Review copy {version}, generated from the LaTeX source (commit {commit}) on "
             f"{dt.date.today().isoformat()}. Please use Word comments and Track Changes.}}\n\n")
    doc = ("\\documentclass{article}\n\\usepackage{amsmath}\n\\title{" + title + "}\n\\begin{document}\n\\maketitle\n"
           + stamp + body + "\n\\section*{References}\n\\end{document}\n")
    return title, doc


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True).stdout.strip()


def cmd_export(version: str) -> int:
    import pypandoc

    vdir = REVIEW / version
    sent = vdir / "sent.docx"
    if sent.exists():
        raise SystemExit(f"{sent} exists already; use a new version name")
    build = REVIEW / "_build" / version
    shutil.rmtree(build, ignore_errors=True)
    build.mkdir(parents=True, exist_ok=True)
    vdir.mkdir(parents=True, exist_ok=True)
    commit = git("rev-parse", "--short", "HEAD") + ("+dirty" if git("status", "--porcelain", "--", "paper") else "")
    _, doc = build_latex(version, build, commit)
    tex = build / "review.tex"
    tex.write_text(doc, encoding="utf-8")
    pypandoc.convert_file(str(tex), "docx", outputfile=str(sent), extra_args=[
        "--citeproc", f"--bibliography={PAPER / 'refs.bib'}", f"--resource-path={build}", "-M", "link-citations=true"])
    missing = sorted(set(re.findall(r"\[\?\?([^\]]+)\]", doc)))
    meta = {"version": version, "date": dt.datetime.now().isoformat(timespec="seconds"), "commit": commit,
            "sha256": hashlib.sha256(sent.read_bytes()).hexdigest(), "unresolved_numbers": missing}
    (vdir / "sent.meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {sent.relative_to(ROOT)} (commit {commit})")
    if missing or "??" in doc:
        print(f"WARNING: unresolved numbers {missing[:5]} or references (??) in the copy")
    return 0


# --------------------------------------------------------------------------- #
# returned docx -> feedback.md
# --------------------------------------------------------------------------- #
def para_text(p: ET.Element, view: str) -> str:
    """Paragraph text: ``original`` drops insertions and keeps deletions, ``final`` the reverse."""
    parts = []
    for el in p.iter():
        if el.tag == W + "t":
            parts.append(el.text or "")
        elif el.tag == W + "delText":
            parts.append(el.text or "")
        elif el.tag == W + "tab":
            parts.append("\t")
    # second pass decides by ancestry, so do it on the tree
    if view == "plain":
        return "".join(parts)
    out = []

    def walk(node: ET.Element, in_ins: bool, in_del: bool) -> None:
        for ch in node:
            ins, dele = in_ins or ch.tag == W + "ins", in_del or ch.tag == W + "del"
            if ch.tag in (W + "t", W + "delText"):
                keep = (not dele) if view == "final" else (not ins)
                if keep:
                    out.append(ch.text or "")
            walk(ch, ins, dele)

    walk(p, False, False)
    return "".join(out)


def read_docx(path: Path) -> dict:
    z = zipfile.ZipFile(path)
    doc = ET.fromstring(z.read("word/document.xml"))
    paras = list(doc.iter(W + "p"))
    names = set(z.namelist())
    comments, parent = {}, {}
    if "word/comments.xml" in names:
        for c in ET.fromstring(z.read("word/comments.xml")).iter(W + "comment"):
            ps = list(c.iter(W + "p"))
            comments[c.get(W + "id")] = {"author": c.get(W + "author"), "date": c.get(W + "date"),
                                         "text": "\n".join(para_text(p, "plain") for p in ps),
                                         "para_id": ps[-1].get(W14 + "paraId") if ps else None}
    if "word/commentsExtended.xml" in names:
        for ex in ET.fromstring(z.read("word/commentsExtended.xml")).iter(W15 + "commentEx"):
            if ex.get(W15 + "paraIdParent"):
                parent[ex.get(W15 + "paraId")] = ex.get(W15 + "paraIdParent")
    anchors, context, active = {k: "" for k in comments}, {}, set()
    changes = []
    for p in paras:
        full = para_text(p, "final")
        for el in p.iter():
            if el.tag == W + "commentRangeStart":
                active.add(el.get(W + "id"))
                context.setdefault(el.get(W + "id"), full)
            elif el.tag == W + "commentRangeEnd":
                active.discard(el.get(W + "id"))
            elif el.tag == W + "commentReference":
                context.setdefault(el.get(W + "id"), full)
            elif el.tag == W + "t":
                for k in active:
                    anchors[k] = anchors.get(k, "") + (el.text or "")
            elif el.tag in (W + "ins", W + "del"):
                txt = "".join((t.text or "") for t in el.iter() if t.tag in (W + "t", W + "delText"))
                if txt.strip():
                    changes.append({"kind": "inserted" if el.tag == W + "ins" else "deleted", "text": txt,
                                    "author": el.get(W + "author"), "date": el.get(W + "date"), "context": full})
    by_pid = {v["para_id"]: k for k, v in comments.items() if v["para_id"]}
    for k, v in comments.items():
        v["anchor"], v["context"] = anchors.get(k, ""), context.get(k, "")
        v["reply_to"] = by_pid.get(parent.get(v["para_id"]))
    return {"comments": comments, "changes": changes,
            "original": [t for t in (para_text(p, "original").strip() for p in paras) if t],
            "final": [t for t in (para_text(p, "final").strip() for p in paras) if t]}


def word_diff(a: str, b: str) -> str:
    aw, bw = a.split(), b.split()
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=aw, b=bw, autojunk=False).get_opcodes():
        if op == "equal":
            seg = aw[i1:i2]
            out.append(" ".join(seg if len(seg) <= 12 else seg[:5] + ["…"] + seg[-5:]))
        else:
            if i2 > i1:
                out.append("~~" + " ".join(aw[i1:i2]) + "~~")
            if j2 > j1:
                out.append("**" + " ".join(bw[j1:j2]) + "**")
    return " ".join(out)


def untracked_edits(sent: list[str], returned: list[str]) -> list[str]:
    rows = []
    sm = difflib.SequenceMatcher(a=sent, b=returned, autojunk=False)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            continue
        a, b = sent[i1:i2], returned[j1:j2]
        if op == "replace" and len(a) == len(b):
            rows += [f"- {word_diff(x, y)}" for x, y in zip(a, b)]
        else:
            rows += [f"- removed: ~~{x[:300]}~~" for x in a] + [f"- added: **{y[:300]}**" for y in b]
    return rows


def cmd_collect(version: str, returned_path: str) -> int:
    vdir = REVIEW / version
    vdir.mkdir(parents=True, exist_ok=True)
    ret = vdir / "returned.docx"
    if Path(returned_path).resolve() != ret.resolve():
        shutil.copy2(returned_path, ret)
    back = read_docx(ret)
    sent_path = vdir / "sent.docx"
    lines = [f"# Review {version}: feedback", "",
             f"Returned file: `{Path(returned_path).name}` (copied to `returned.docx`), read {dt.date.today().isoformat()}.", ""]
    if not sent_path.is_file():
        lines += ["No `sent.docx` for this round, so edits made without Track Changes cannot be listed.", ""]
    lines += ["## Comments", ""]
    if not back["comments"]:
        lines.append("None.")
    for k, c in back["comments"].items():
        head = f"**#{k}** {c['author']}, {(c['date'] or '')[:10]}" + (f" (reply to #{c['reply_to']})" if c["reply_to"] else "")
        lines += [f"### {head}", "", f"> {c['text'].strip()}".replace("\n", "\n> "), ""]
        if c["anchor"].strip():
            lines += [f"On: \"{c['anchor'].strip()[:300]}\"", ""]
        if c["context"].strip() and c["context"].strip() != c["anchor"].strip():
            lines += [f"Paragraph: {c['context'].strip()[:400]}", ""]
        lines += ["Status: open", ""]
    lines += ["## Tracked changes", ""]
    lines += [f"- {c['kind']} by {c['author']} ({(c['date'] or '')[:10]}): \"{c['text']}\" in: {c['context'][:200]}"
              for c in back["changes"]] or ["None."]
    lines.append("")
    if sent_path.is_file():
        sent = read_docx(sent_path)
        lines += ["## Edits without Track Changes", "",
                  "Paragraphs that differ between `sent.docx` and the returned copy before its tracked changes "
                  "(~~old~~ **new**).", ""]
        lines += untracked_edits(sent["final"], back["original"]) or ["None."]
        lines.append("")
    (vdir / "feedback.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {(vdir / 'feedback.md').relative_to(ROOT)}: {len(back['comments'])} comments, "
          f"{len(back['changes'])} tracked changes")
    return 0


def main(argv: list[str]) -> int:
    if len(argv) >= 2 and argv[0] == "export":
        return cmd_export(argv[1])
    if len(argv) >= 3 and argv[0] == "collect":
        return cmd_collect(argv[1], argv[2])
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
