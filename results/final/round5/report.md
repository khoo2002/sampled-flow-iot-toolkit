# Round 5 report (2026-10-07)

Plan: `PLAN_ROUND5.md` (owner "start now"; the 3 decisions took the proposed defaults). All new outputs are under
`results/final/round5/`, `data/interim/final/round5/` and `paper/` (new files plus the appended `round5.*`
keys); no earlier result file was changed. Every step reproduces its Round 4 reference before writing anything.
Timeline: `progress.md`. CPU proof: `activity_log.txt` (every 5 min), watchdog checks: `watchdog_log.txt`.

## What ran and how it was checked

| Step | Script | Check before writing | Result |
|---|---|---|---|
| R5-1a adaptive baselines, 7-day | `run_round5_episodes.py` | Task L summary/sprt/first_flow/t09/matched/wilcoxon + Saidi rows, 1e-9 | pass |
| R5-1b adaptive baselines, long horizon | `run_round5_long.py` | `accumulators_long/{summary,sprt,first_flow,wilcoxon}.csv` (750 rows), 1e-9 | pass (max 1.4e-14) |
| R5-3 AUC + bootstrap + T thresholds | `run_round5_auc.py` | 540 per-seed F1 + 24 T_0.9 (7-day), 360 F1 (long) | pass (0 differ) |
| R5-3 GRU re-train (decision 2) | `run_round5_gru.py` | episode alignment (1e-12) + Task O summary/adaptive | identical to Task O (max diff 0) |
| R5-2 C1 on the 7-day setup | `run_sweep_7day.py` + `sweep_report.py` | 36 values of `window_summary_export.csv` | pass |
| R5-4 Saidi diagnosis | `saidi_diagnosis.py` | trace == `episode_decisions`, F1 == `saidi/adaptive.csv` | pass |
| R5-5 paper package | `paper_round5.py`, `paper/numbers.yaml` | 128 old registry keys unchanged; 344 tests pass | done |

## Main results

**C1 on one setup (7-day, 16 devices, RF, T = 10 min, 5 seeds; `sweep7/summary.csv`, Fig 1b/2b).** Gap to 1:1:
1:10 0.121 [0.091, 0.162], 1:100 0.252 [0.220, 0.302], 1:1000 0.728 [0.705, 0.754]. At 1:100 the empty-window
loss is 0.218 [0.185, 0.272] = 87 % of the gap, misclassification 0.033; coverage 0.677, covered F1 0.938.
The story is the same as on +0 (gap 0.195, empty 0.178), with larger numbers (see finding 3 below).

**Adaptive non-SPRT baselines (7-day, 1:100; `adaptive_7day.csv`, `matched_time_7day.csv`, Fig 5b).**
SPRT at the method's own mean time is better for every new point: first-k (k = 2/3/5) 0.938 / 0.945 / 0.955
at 34 / 47 / 68 min, -0.026 to -0.038 F1 vs SPRT; first flow + tau (1-20 min) 0.900-0.948 at 21-39 min,
-0.025 to -0.041. Per-device Wilcoxon (16 devices): no new point improves more than 3 devices.
**Long horizon, latest week, 1:100** (`matched_time_long.csv`): first-k is below SPRT (-0.004 to -0.013);
first flow + 5/10 min is slightly above (+0.014 / +0.021 F1) but not per device (2 of 8 improved, p >= 0.6).

**AUC of anytime macro-F1 (`auc_7day.csv`, `table_auc`).** At 1:100: best SPRT 0.678, Bayes 0.678, HMM 0.678,
GRU (budget) 0.676, fixed 0.672, first-k 5 0.669, first+tau 20 0.669, first flow 0.633, Saidi 0.571
(95 % CIs about +-0.008). Long horizon latest week 1:100: fixed 0.573, SPRT 0.572, first+tau 20 0.572,
first-k 5 0.571, first flow 0.541.

**T_0.9 / T_0.8 (`t_thresholds_7day.csv`, `table_t_thresholds`).** 1:100 T_0.9: SPRT <= 20.9, GRU adaptive
<= 20.3, first+tau <= 20.6, first-k <= 33.6, Saidi <= 43.9, Bayes 78.7, fixed 93.3 min ("<=" = upper bound).

**Saidi-style 1:1 < 1:100 (`saidi_diagnosis.md`).** Two causes: NestDropCam is never declared at 1:1
(170 episodes, about 1/16 of macro-F1), see finding 3; and 57 false declarations at 1:1 (5 at 1:10, 0 at 1:100),
all triggered by public NTP pool addresses (`ep:<ip>:123`, 2-packet flows) that sampling removes.

## Findings that need an owner decision (nothing was changed)

1. **AUC under the anytime rule ranks the score, not the stopping rule.** An adaptive method that has not stopped
   takes its arg-max at t, so its anytime curve is that of its underlying score: SPRT with a high threshold has
   the Bayes curve, all Saidi fractions have one curve, GRU adaptive approaches GRU (budget). AUC differences are
   therefore small (<= 0.01 except first flow, short waits, SPRT 0.5 and Saidi). Matched-time is the right
   comparison for stopping rules; AUC should be presented as "anytime quality of the score".
2. **SPRT T_0.9 at 1:100 = 20.9 min (paper key `c4.t09.r100.sprt`) is an upper bound**: the fastest SPRT
   threshold in the grid (0.5) already reaches 0.9. Options: quote "<= 20.9 min", or a sensitivity run with
   thresholds 0.1-0.3 (new outputs only).
3. **Split artefact: NestDropCam loses its test traffic at 1:1 and 1:10 (all methods).** `boundary_policy: drop`
   (session gap 120 s) removes test flows whose session began in training. The camera streams continuously, so at
   1:1 / 1:10 its whole stream is one session: the test split keeps 8 of 104 flows at 1:1 (DHCP only) and 0 of 96
   at 1:10, but 258 of 259 at 1:100. Every 7-day result at 1:1 and 1:10 is affected (accumulators, Saidi, the
   1:10 windows of C1). Options: keep and disclose; or a sensitivity run with `boundary_policy: keep` or without
   NestDropCam (new outputs only, about 1 h compute).

## Paper package

Figures (`paper/figures`): `fig1b_f1_coverage_vs_T_7day`, `fig2b_decomposition_7day`, `fig5b_adaptive_baselines`,
`fig6b_long_horizon` (the Round 4 figures are unchanged; caption stubs added to `captions.md`). Tables
(`paper/tables`): `table_auc`, `table_t_thresholds`. Registry: 137 `round5.*` keys in `paper/numbers.yaml`
(AUC + CI, AUC differences, first-k / first+tau F1 and time, matched-time Wilcoxon, T_0.8 / T_0.9, 7-day C1,
Saidi diagnosis counts, long-horizon AUC); `results/final/paper_numbers.json` regenerated (265 keys, the 128 old
ones identical). Make targets: `round5-episodes`, `round5-long`, `round5-auc`, `round5-gru`, `round5-sweep7`,
`round5-saidi-diag`, `paper-round5`.

Not done: nothing is committed (waiting for the owner's review); F4 still waits for the CIC link.

# Follow-up (owner review of Round 5, 2026-10-07)

Round 5 was committed as reviewed (`dc3afa3`). The owner's five items:

## 1. AUC = anytime quality of the score

The AUC table caption (`table_auc`), the Fig 5b caption stub and the 53 AUC registry descriptions now say that the
AUC measures the anytime quality of each method's score, not its stopping rule; stopping rules are compared at
matched mean decision time (Fig 5b, `matched_time_7day.csv`, `wilcoxon_7day.csv`). No number changed.

## 2. SPRT T_0.9 is now interpolated at every rate

Task L was re-run unchanged except for 5 lower SPRT thresholds (0.02, 0.05, 0.1, 0.2, 0.3;
`configs/round5_sprt_low.yaml`, outputs `sprt_low/`). Every original output is identical (summary 540 rows,
SPRT 96 rows at the old thresholds, first_flow, all non-SPRT T_0.9: max diff 0).

| rate | SPRT T_0.9 before | after | how |
|---|---|---|---|
| 1:1 | 12.37 | 12.37 | interpolated (unchanged) |
| 1:10 | 19.41 | 19.41 | interpolated (unchanged) |
| 1:100 | <= 20.86 (bound) | **20.22** | interpolated between thresholds 0.3 (F1 0.896, 20.1 min) and 0.5 (0.925, 20.9 min) |
| 1:1000 | not reached | not reached | |

The lowest thresholds converge to the first-flow decision (1:100: F1 0.888 at 19.6 min), so the curve cannot
start earlier: 19.6 min is the export time of the first sampled flow. T_0.8 at 1:100 (19.59) is still reached at
that first point, i.e. it is this floor, not a grid artefact. `table_t09` (Round 5 version, built by
`paper_round5.py` from `sprt_low/t09.csv`) and the `round5.t9/t8.*.sprt` keys use the new values; the Round 4
key `c4.t09.r100.sprt` (20.9) is left as it was, and the new key `round5.t09.sprt_low.r100.sprt` holds 20.2.

## 3. Session guard off (sensitivity; the guard stays the main setting)

`boundary_policy: keep` instead of `drop` (`configs/round5_guardoff/`, outputs `guardoff/`); everything else as
the final runs. With the guard off the 1:1 test split keeps more flows, so the universes grow (T = 10 windows
3550 -> 3669, Task L episodes 3738 -> 3833).

| headline (7-day) | guard on (main) | guard off | change |
|---|---|---|---|
| window F1, T = 10, 1:1 | 0.971 | 0.975 | +0.004 |
| window F1, T = 10, 1:10 | 0.850 | 0.903 | +0.053 |
| C1 gap to 1:1, T = 10, 1:10 | 0.121 | 0.072 | -0.049 |
| C1 gap to 1:1, T = 10, 1:100 | 0.252 | 0.237 | -0.015 |
| C1 empty-window loss, T = 10, 1:100 | 0.218 | 0.206 | -0.012 |
| C1 gap, T = 60, 1:10 | 0.081 | 0.023 | -0.058 |
| T_0.9 fixed window, 1:1 / 1:10 (min) | 73.1 / 162.4 | 27.3 / 35.3 | -46 / -127 |
| T_0.9 SPRT, 1:1 / 1:10 (min) | 12.4 / 19.4 | 6.9 / 8.0 | -5.5 / -11.4 |
| SPRT threshold 5, 1:1: F1 / mean time | 0.962 / 18.1 | 0.978 / 8.4 | +0.016 / -9.7 min |
| SPRT threshold 5, 1:10: F1 / mean time | 0.907 / 20.8 | 0.969 / 11.1 | +0.062 / -9.7 min |
| fixed window F1 at 30 min, 1:1 / 1:10 | 0.849 / 0.832 | 0.907 / 0.895 | +0.058 / +0.063 |
| Saidi-style f = 0.01, 1:1: F1 / mean time | 0.888 / 31.6 | 0.995 / 8.9 | +0.107 / -22.7 min |
| Saidi-style f = 0.01, 1:10: F1 / mean time | 0.935 / 23.9 | 0.998 / 13.6 | +0.063 / -10.3 min |

What moves little: 1:100 and 1:1000 (window F1 at T = 10, 1:100 0.719 -> 0.738; Saidi 1:100 0.960 both;
gaps at 1:1000 within 0.01). **What moves:** the 1:1 and 1:10 time-to-decision numbers (T_0.9 of the
accumulators by 2-5x, SPRT by about 2x) and the 1:10 window results. The ordering of methods is unchanged
(SPRT fastest to 0.9 at every rate, fixed and Bayes far behind, empty windows the main part of every gap).

How to read it: with the guard off, test flows that belong to a connection that started in the training days
are kept, i.e. the same connection is in train and test (the model also uses `src_port`, which such a connection
keeps; the Saidi rule matches the same destination endpoint). Part of the guard-off gain is therefore leakage,
which is why the guard stays the main setting; the paper should say that at 1:1 and 1:10 the guard removes the
continuing traffic of long-lived connections (NestDropCam's camera stream entirely), which makes the 1:1 / 1:10
times conservative.

## 4. Saidi-style arm without shared services

New arm `services` = main arm + remove endpoints on port 123 (NTP) and 53 (DNS) + remove destination IPs seen
(any port) for >= 2 devices in training (`src/iotdrift/eval/saidi_services.py`, `scripts/run_saidi_services.py`,
outputs `saidi_services/`; the main arm reproduces `saidi/adaptive.csv`, max diff 3e-14).

| f = 0.01 | 1:1 | 1:10 | 1:100 | 1:1000 |
|---|---|---|---|---|
| main: F1 / false declarations | 0.888 / 57 | 0.935 / 5 | 0.960 / 0 | 0.718 / 0 |
| services: F1 / false declarations | **0.905 / 0** | 0.936 / 0 | 0.945 / 0 | 0.636 / 0 |
| matched-time F1 vs SPRT, main | -0.105 | +0.019 | -0.021 | -0.062 |
| matched-time F1 vs SPRT, services | **-0.088** | +0.017 | -0.037 | -0.145 |

The new rules remove every false declaration, but the shared-IP rule also shrinks the signatures from 714 to 235
items (LiFXBulb 173 -> 8, SamsungSmartThings 56 -> 3, AmazonEcho 209 -> 36), so under sampling fewer signature
items are seen and declarations come later or not at all. Better than the main arm at matched time at 1 of 4 rates
-> **not stronger; the main arm stays the Saidi baseline in Fig 5**. (A port-only variant, without the shared-IP
rule, would likely keep the 1:1 gain without the loss at 1:100 / 1:1000; not run, because it was not asked.)

## 4b. Saidi-style port-only arm (owner request 2026-10-08) -> new Fig 5 baseline

Arm `ports` = main arm + remove endpoints on port 123 / 53 only (no shared-IP rule): signatures 714 -> 427 items.

| f = 0.01 | 1:1 | 1:10 | 1:100 | 1:1000 |
|---|---|---|---|---|
| main: F1 / mean time / false decl. | 0.888 / 31.6 / 57 | 0.935 / 23.9 / 5 | 0.960 / 43.9 / 0 | 0.718 / 130.6 / 0 |
| ports: F1 / mean time / false decl. | **0.905 / 32.5 / 0** | 0.936 / 23.0 / 0 | **0.960 / 35.8 / 0** | 0.718 / 122.7 / 0 |
| matched-time F1 vs SPRT, ports | -0.088 | +0.022 | -0.018 | -0.061 |

Better than the main arm at matched time at **4 of 4 rates** -> by the owner's rule (item 4) the port-only arm is
the Saidi-style baseline of **Fig 5b** (`paper_round5.py` draws it; caption updated; keys
`round5.saidi_services.r*.ports.*`). Not yet switched: the Round 4 keys `c4.saidi.*` and the Saidi column of
`table_t09` still use the main arm (owner decision, see `PAPER_STATE.md`). SPRT still decides faster at matched
time at 1:1, 1:100 and 1:1000; only at 1:10 is the Saidi-style rule slightly ahead (+0.022), as with the main arm.
