#!/bin/bash
# Build paper/main.pdf (WSL): numbers -> latexmk; prints undefined references/citations and overfull boxes.
cd .
source ~/.venvs/iotdrift/bin/activate
python scripts/make_tex_numbers.py | tail -1
cd paper
latexmk -pdf -interaction=nonstopmode -f main.tex > /tmp/latexmk.log 2>&1
grep -E "^!|Undefined|undefined|Overfull|Citation.*undefined|Missing" main.log | sort | uniq -c | head -${1:-40}
grep -E "Output written" main.log
