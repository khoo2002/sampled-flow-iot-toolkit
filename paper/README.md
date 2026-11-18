# Paper scaffold (elsarticle)

- `main.tex` + `sections/sec3_setting.tex`, `sec4_sampling_hurts.tex`, `sec5_coverage_theory.tex`; `refs.bib`.
- **Numbers:** `python scripts/make_tex_numbers.py` turns `results/final/paper_numbers.json` into
  `generated/numbers.tex`; in the text write `\N{registry.key}` (list: `generated/numbers_index.md`). An unknown key does
  not compile. `tests/test_tex_numbers.py` checks every `\N{...}` against the registry without LaTeX.
- **Markers:** `% CLAIM` = claim sentence to check and own; `% TODO(author)` = needs the author's judgement.
- Setup constants (timeouts, rates, split days) and quotes from the literature are typed in the text on purpose
  and carry a `% TODO(author)` where they must be re-checked; every experimental result is a `\N{key}`.
- Figures: `figures/` (UNSW) and `figures_diot/` (D-IoT replication). Not compiled yet: no LaTeX in this environment.
- Related-work wording follows `tables/positioning_answers.md`.
