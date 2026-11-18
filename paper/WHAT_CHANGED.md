# What changed after the D-IoT duplicate-packet fix (2026-10-13)

**Data.** The D-IoT captures record each packet on up to four interfaces. The converter now keeps the first copy of packets with identical IP content within 5 ms (`item13_check.md`, `dedup_validation.txt`). All D-IoT stages were rerun on the deduplicated data (RERUN_DONE 2026-10-12 09:49); UNSW is untouched. The pre-dedup results are kept in `results/final/diot_pre_dedup/`.

**Numbers.** Full table with a verdict per claim: `results/final/diot/old_vs_new.md`. Summary at 1:100, RF, T = 10 min:

| claim | verdict |
|---|---|
| C1 empty windows dominate | holds, stronger (gap 0.229 to 0.345, coverage 0.730 to 0.596) |
| C2 train at the deployed rate | holds (0.613 vs 0.163); single-packet share at 1:1 is 63 %, not 0 % |
| C3 coverage model | A holds, T* error larger (46.4 vs 40.9 min, was 27.2 vs 26.4); B fails as before |
| C4 SPRT sooner than fixed | holds (T_0.9 30.0 vs 149.0 min); primary test HL 0.208, 8/2/2, Holm p = 0.037 |
| C5 over months | weaker: SPRT minus fixed is positive at four of five horizons, significant at two, and negative at the latest |

**Lost claim.** "First flow + wait beats SPRT at long horizons on D-IoT" no longer holds (delta -0.009 and -0.001, p > 0.9 at +8 and +9 months) and is not made anywhere in the paper.

**Corrections found on the way.** `results/final/primary_hl.csv` was stale (it still held the D-IoT pre-dedup counts and, for UNSW, the nonzero-differences HL 0.137). It is regenerated with the all-pairs Hodges-Lehmann definition: UNSW 0.105 [0.008, 0.312], 11/1/4, D-IoT 0.208 [0.011, 0.394], 8/2/2. The UNSW SPRT T_0.9 at 1:100 uses one key everywhere (20.2 min).

**Text.** Red "provisional" note removed. Section 3.2 states the dedup rule; the "both directions" explanation is gone. Abstract: "Holm-corrected p <= 0.037 on each". Section 4: single-packet share reworded (it does not rise from 1:1 to 1:10 on D-IoT). Section 5: T* predictability on D-IoT stated as looser. Section 6: D-IoT 1:1 vs 1:10 SPRT inversion explained; first-flow-vs-SPRT sentence limited to UNSW; Saidi `f` sentence corrected. Section 7: lead over the fixed window, first-flow comparison and the loss after the gap restated from the new numbers. Intro: "statistically indistinguishable" replaced by "within a few hundredths of macro-F1". Tests: 363 pass (D-IoT key count and two caption stubs updated).

**Build.** `paper/main.pdf`: 53 pages, no undefined references or citations, one 2.6 pt overfull box from the page output routine. `scripts/check_tex_numbers.py` finds only parameters (0.9, 0.01) typed by hand; `scripts/check_tex_refs.py` finds no dangling reference.

**Still for the author.** Author and affiliation, repository URL (`% TODO(author)` in `main.tex`, `sec1_intro.tex`), two bib entries to verify (`refs.bib` lines 2-3), the `% CLAIM` sentences, wording.
