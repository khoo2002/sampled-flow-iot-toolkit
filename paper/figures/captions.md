# Figure caption stubs

Each stub names the setup the figure comes from (Round 5, owner request C2). Final wording is written in the
paper; the setup line must stay. Source CSVs per figure: `paper/figures/sources.json`.

Setups:
- **7-day window**: UNSW-IoTraffic 2016-11-18..24, 16 devices, train 11-18..21, validation 11-22, test 11-23..24,
  NFStream flows (idle 120 s, active 1800 s), export window rule, RF (n_jobs = 1).
- **Long-horizon**: train month 2016-11 (14 devices), test weeks +0 (Nov), +1 (Dec 24-30), +2 (Jan 22-28),
  +4 (Mar 22-28), latest (Apr 7-13); per-horizon device sets (~8) unless "core" (4 devices); export rule.
- **Packet level**: per-device packet events of the 7-day window, 1-in-N kept systematically (or Bernoulli).

## Fig 1 - fig1_f1_coverage_vs_T
Setup: long-horizon +0 week, 14 devices, RF, 3 seeds, export rule, T = 1, 2, 5, 10, 30, 60 min, 95 % paired
bootstrap CIs (B = 1000). Window macro-F1 (top) and coverage (bottom) vs window length per sampling rate.

## Fig 2 - fig2_decomposition
Setup: long-horizon +0 week, 14 devices, RF, export rule. Gap to 1:1 split into empty-window loss and
misclassification loss (order B) for T = 1, 10, 60 min; error bars = 95 % bootstrap CI of the gap.
(Round 5 adds the same decomposition on the 7-day window.)

## Fig 3 - fig3_train_rate
Setup: 7-day window, 16 devices, RF, T = 10 min, export rule, 5 seeds (0-4). Window macro-F1 (left)
and covered-window macro-F1 (right) when trained at the test rate vs trained on 1:1. Both panels share the y-axis. The covered-window curve is not
monotone in the rate (selection: only windows that kept a sampled flow are scored).

## Fig 4 - fig4_coverage_theory
Setup: packet level, 7-day window, per device x rate x T. (a) predicted coverage (A) vs measured packet coverage;
(b) predicted vs measured T* (90 % coverage), predictor A and predictor B (active-window and calendar-rate variants).

## Fig 5 - fig5_sprt_vs_time
Setup: 7-day window, Task L episodes (one every 10 min over the test days, cap 240 min), RF, 3 seeds, export
timing. Macro-F1 vs mean decision time per rate: SPRT, fixed window, Bayes accumulator, first flow,
Saidi-style rule, GRU.
Primary test (SPRT vs fixed window at 1:100): Hodges-Lehmann shift, exact CI and k improved/tied/worse are in the primary.unsw.* keys.

## Fig 6 - fig6_long_horizon
Setup: long-horizon, per-horizon device sets, RF, 3 seeds, Task L-b episodes. (a, b) macro-F1 per test horizon at
1:100 and 1:10 for fixed window at SPRT's mean time, first flow and SPRT (mean minutes printed); (c) RF window
macro-F1 at T = 10 min per horizon x rate.

## Fig S1 - figS1_bernoulli
Setup: 7-day window, 16 devices, RF, 5 seeds, T = 10 min, export rule; systematic vs Bernoulli 1-in-N sampling (seed 0).
Window macro-F1 (top) and coverage (bottom) per rate.

## Round 5 figures (`scripts/paper_round5.py`; sources `paper/figures/sources_round5.json`)

## Fig 1b - fig1b_f1_coverage_vs_T_7day
Setup: 7-day window, 16 devices, RF (n_jobs = 1), 5 seeds (0-4), export rule, same-rate training,
T = 1, 2, 5, 10, 30, 60 min, 95 % paired bootstrap CIs (B = 1000). Fig 1 on the 7-day setup
(`round5/sweep7/summary.csv`). NestDropCam has no 1:10 test flows (split boundary rule, see Round 5 report).

## Fig 2b - fig2b_decomposition_7day
Setup: 7-day window, 16 devices, RF, 5 seeds, export rule. Fig 2 (gap to 1:1 = empty-window loss +
misclassification loss, order B) on the 7-day setup, T = 1, 10, 60 min; error bars = 95 % bootstrap CI of the gap.

## Fig 5b - fig5b_adaptive_baselines
Setup: 7-day window, Task L episodes (one every 10 min over the test days, cap 240 min), RF, 3 seeds, export
timing. Fig 5 plus the Round 5 adaptive baselines: first-k majority vote (k = 2, 3, 5) and first flow + fixed
wait (tau = 1, 2, 5, 10, 20 min); macro-F1 vs mean decision time per rate. This figure compares the
STOPPING RULES, at matched mean decision time (`round5/matched_time_7day.csv`, `wilcoxon_7day.csv`). The Saidi-style
points are the port-only arm (NTP / DNS endpoints removed; `round5/saidi_services/`), which beats the Task M-b
main arm at matched time at all 4 rates. The AUC
table (`table_auc`) is the anytime quality of the scores, not of the rules.

## Fig 6b - fig6b_long_horizon
Setup: long-horizon, per-horizon device sets, RF, 3 seeds, Task L-b episodes. Fig 6 plus first-k (k = 3) and
first flow + 5 min per test horizon at 1:100 and 1:10 (`round5/adaptive_long.csv`).

## Fig 0 - fig0_pipeline
Setup: pipeline diagram (`scripts/paper_fig0_pipeline.py`), no data: 1-in-N packet sampling, flow meter (NFStream) with export at last packet + idle timeout, then (a) fixed windows (7-day window experiments) or (b) episodes ended by a stopping rule (long-horizon and episode experiments).

## Fig 0b - fig0b_timeline
Setup: 7-day window, one UNSW-IoTraffic device (AwairAirQuality) over 30 min at 1:100, systematic sampling, flow meter with 120 s idle timeout, export timing. Kept packets, exported flows, an empty 10-min window and the points where first flow and the SPRT decide (`scripts/paper_fig0b.py`).

## Fig 7 - fig7_decision_time_link
Setup: 7-day window, packet level coverage model forecast from the training days only, UNSW-IoTraffic, 1:100: forecast vs measured mean decision time per device for the first-flow rule, first-3 and the SPRT (threshold 3); dashed line y = x (`scripts/paper_fig4_oos.py`, `results/final/theory/decision_time_link.csv`).
