# D-IoT report: second-dataset check of C1-C5 (after duplicate-copy removal)

Dataset: Deakin IoT Traffic (figshare 28013234, CC BY 4.0), IoT-only days, 49 complete UTC days converted from Linux-SLL pcaps (`PLAN_DIOT.md`).
Same pipeline, final settings (RF n_jobs=1, n_meters=1, export rule, session guard on, 5 seeds). All outputs under `results/final/diot/`.
UNSW numbers come from the registry (`paper/generated/numbers.tex`). **This report replaces the pre-dedup version** (2026-10-09); before/after values are in
`results/final/diot/old_vs_new.md`, the pre-dedup results are kept in `results/final/diot_pre_dedup/`.

## Duplicate packets (found 2026-10-12, fixed before this rerun)
The D-IoT captures record each packet on up to four interfaces (93 % of IP packets had 2 or 4 byte-identical copies within a few ms), so every earlier D-IoT number
counted each packet 2-4 times. The converter now keeps the first copy of packets with identical IP content within 5 ms
(`src/iotdrift/data/diot.py`, validation `results/final/diot/item13_check.md`, `dedup_validation.txt`). On 2023-07-27 / 07-31 it keeps
298 613 / 301 097 of 752 778 / 757 536 IP packets; single-packet flows go from 0.0 % to 63 % and zero inter-arrival times from 30 % to under 0.1 %.
The earlier explanation of the 0 % single-packet share ("D-IoT records both directions") was wrong.

## Setup differences from UNSW
- 12 labelled devices (19 models, those above the 20-flow training minimum) in the 7-day window; 11 in the long horizon (core = 8 devices present everywhere).
- 7-day window: train 2023-07-26..29, val 07-30, test 07-31 + 08-01 (6 complete UTC days per week, no 7th file exists).
- Long horizon: train 2023-07-19..08-14; +0 2023-08-15..20; +1 2023-09-01..05, +8 2024-03-27..04-01, +9 2024-04-16..21, latest 2024-05-22..27 (6.5-month capture gap).
- Sender-MAC-only captures: destination MAC reconstructed (IP to MAC map, else gateway/broadcast). Flow labelling is unaffected (initiator = sender).

## Claim-by-claim (RF, 1:100, T = 10 min, 7-day window unless stated)

| claim | D-IoT (after dedup) | holds? |
|---|---|---|
| C1 gap at 1:100 | window F1 0.613; gap **0.345** [0.298, 0.406], empty-window loss **0.287** (83% of the gap), coverage 0.596, covered F1 0.904 | **Yes**: the loss at 1:100 is mostly empty windows |
| C1 at 1:1000 | gap 0.771, empty 0.656, misclassification 0.115 | yes; the misclassification share grows |
| C2 train-rate mismatch | 1:10: 0.915 same-rate vs 0.366 trained on 1:1; 1:100: 0.613 vs 0.163; 1:1000: 0.188 vs 0.030. Single-packet flows (train days): 1:1 63.2 %, 1:10 57.4 %, 1:100 90.3 % | **Yes** (`train_rate_report.md`) |
| C3 coverage model | packet-level MAE (model A) **0.035**, flow-level **0.080**; out-of-sample A 0.036, A from sampled counts 0.223. T* (90 % coverage) at 1:100: measured 40.9 min, A predicts 46.4 min. Pooled 1:100, T = 10: measured 0.626, predicted 0.621. Poisson-only (B) at 1:100, T = 1: predicts 0.946, measured 0.259 | **Yes for A at packet level**, with a larger T* error than before dedup; **B does not hold** |
| C4 SPRT speed | T_0.9: 1:1 SPRT **21.3** vs fixed 85.6; 1:10 **11.3** vs 63.6; 1:100 **30.0** vs fixed 149.0 / Bayes 137.6; 1:1000 not reached by any rule | **Yes**: SPRT reaches 0.9 4-6x sooner |
| C4 primary test | SPRT vs fixed window at matched time 30.3 min, 1:100: HL (all pairs incl. ties) **0.208** [0.011, 0.394], 8 improved / 2 tied / 2 worse of 12, Holm p = 0.037 (raw 0.037); threshold at the matched time sprt@2 | **Yes** (UNSW: HL 0.105, 11/1/4, Holm p = 0.034) |
| C4 vs fixed at the other rates | raw p = 0.557 (1:1), 0.109 (1:10), 0.275 (1:1000); exploratory, not corrected | clear only at 1:100 |
| C5 long horizon | see the table below | **Weaker**: at 1:100 SPRT minus fixed is positive at four of five horizons but significant only at +0 and +9 mo, and negative at the latest horizon |

Coverage model and decision time (1:100, `theory/decision_time_link_summary.csv`): the predicted time to the first exported flow tracks the measured first-flow time
with median ratio 0.83 (MAE 20.5 min, Spearman 0.78, 83% of devices within a factor 2);
for SPRT the ratio is 1.16 (MAE 20.6 min, Spearman 0.79, 83% within a factor 2).

## C5 detail: SPRT on the long horizon (RF, threshold 5, 240-min cap, per-horizon devices, 3 seeds)

Source: `accumulators_long/` (`sprt.csv`, `first_flow.csv`, `wilcoxon.csv`). "vs fixed" compares SPRT with the fixed window at SPRT's own mean decision time; k improved / n counts devices
(ties excluded from k), one-sided Wilcoxon p, not corrected for multiple tests. +1 mo is about 20 days after training (before the capture gap); +8, +9 and latest are 228-284 days after it.

| rate | horizon | SPRT F1 | SPRT mean t (min) | first-flow F1 | SPRT vs fixed (matched t): k improved / n, p | SPRT vs first flow: k / n, p |
|---|---|---|---|---|---|---|
| 1:1 | +0 | 0.993 | 44.3 | 0.968 | 10/10, p=0.002 | 6/10, p=0.031 |
| 1:1 | +1 mo | 0.996 | 13.1 | 0.978 | 6/10, p=0.031 | 7/10, p=0.016 |
| 1:1 | +8 mo | 0.984 | 17.8 | 0.950 | 7/10, p=0.027 | 6/10, p=0.047 |
| 1:1 | +9 mo | 0.984 | 44.8 | 0.917 | 9/9, p=0.004 | 7/9, p=0.016 |
| 1:1 | latest | 0.993 | 28.4 | 0.964 | 6/10, p=0.322 | 8/10, p=0.008 |
| 1:10 | +0 | 0.971 | 44.5 | 0.943 | 10/10, p=0.002 | 7/10, p=0.016 |
| 1:10 | +1 mo | 0.843 | 12.6 | 0.832 | 5/10, p=0.301 | 9/10, p=0.078 |
| 1:10 | +8 mo | 0.807 | 14.4 | 0.786 | 5/10, p=0.625 | 8/10, p=0.322 |
| 1:10 | +9 mo | 0.678 | 38.2 | 0.690 | 8/9, p=0.012 | 6/9, p=0.383 |
| 1:10 | latest | 0.730 | 12.9 | 0.709 | 5/10, p=0.846 | 6/10, p=0.383 |
| 1:100 | +0 | 0.927 | 69.7 | 0.896 | 10/10, p=0.002 | 8/10, p=0.008 |
| 1:100 | +1 mo | 0.804 | 48.4 | 0.788 | 6/10, p=0.184 | 6/10, p=0.156 |
| 1:100 | +8 mo | 0.562 | 50.7 | 0.568 | 6/10, p=0.098 | 6/10, p=0.676 |
| 1:100 | +9 mo | 0.583 | 85.2 | 0.569 | 7/9, p=0.027 | 4/9, p=0.469 |
| 1:100 | latest | 0.556 | 60.1 | 0.533 | 4/10, p=0.820 | 6/10, p=0.078 |

At 1:100, SPRT minus fixed at matched time (`results/final/long_matched_f1.csv`) is +0 +0.183, +1 mo +0.090, +8 mo +0.053, +9 mo +0.074, latest -0.010, and ECE of the raw RF probabilities is
+0 0.024, +1 mo 0.052, +8 mo 0.188, +9 mo 0.193, latest 0.157.

## T_0.9 of the SPRT at 1:1 versus 1:10
D-IoT SPRT T_0.9 is 21.3 min at 1:1 and 11.3 min at 1:10 (1:100: 30.0). At the lowest SPRT threshold the rule decides on the first usable flow, so T_0.9 follows the
**first-flow mean time** (21.3 and 11.3 min).

| rate | export delay (idle timeout, fixed) | median flow duration | mean flow duration | median first-flow wait | mean first-flow wait |
|---|---|---|---|---|---|
| 1:1 | 120 s | 0 s | 68 s | 1.7 min | 21.3 min |
| 1:10 | 120 s | 0 s | 58 s | 1.7 min | 11.3 min |
| 1:100 | 120 s | 0 s | 7 s | 7.2 min | 28.7 min |
| 1:1000 | 120 s | 0 s | 0 s | 75.5 min | 111.3 min |

Waits are from `sprt_low/first_flow.csv`; durations from the 7-day test-day flows (07-31, 08-01) in `data/interim/diot/flows`. Median first-flow wait per device at 1:1 / 1:10 / 1:100 (`sprt_low/per_device.csv`, minutes):

| device | 1:1 | 1:10 | 1:100 | 1:1000 |
|---|---|---|---|---|
| EchoDot4 | 0.5 | 0.4 | 2.2 | 12.8 |
| EchoShow8 | 0.2 | 0.3 | 2.0 | 12.3 |
| HPEnvyPrinter | 0.1 | 0.9 | 8.0 | 174.3 |
| NetatmoIndoorCamera | 1.4 | 1.9 | 5.8 | 73.0 |
| NetatmoWeatherStation | 104.4 | 3.5 | 27.1 | 240.0 |
| PerfkMotionSensor | 104.1 | 104.1 | 240.0 | 240.0 |
| PixStarPhotoFrame | 6.0 | 3.2 | 27.1 | 240.0 |
| RingDoorbell | 0.6 | 10.6 | 40.6 | 120.6 |
| SamsungPanTiltCamera | 31.9 | 2.4 | 2.3 | 21.2 |
| SamsungSmartMonitorM80B | 88.9 | 88.9 | 119.0 | 237.0 |
| TapoPanTiltCamera | 1.1 | 1.9 | 21.1 | 240.0 |
| TopersunSmartPlug | 4.1 | 0.9 | 2.1 | 22.0 |

Cause (as before the dedup): a few devices keep one long connection that the 30-min active timeout cuts. NetatmoWeatherStation: median flow duration 29.8 min over 106 flows at 1:1 against 0.0 min over 479 at 1:10;
SamsungPanTiltCamera 29.0 min over 377 flows at 1:1 against 0.1 min over 796 at 1:10.
At 1:1 the flow is exported only at its end (+2 min); sampling drops packets, the idle timeout splits the connection, and the first short flow is exported early.
So the 1:1 figure is an export-timeout effect of long-lived connections, not classifier evidence, and sampling accidentally shortens it. It is a limit of the export-rule timing, not a speed-up of the method.

## Saidi-style baseline: arms (f = 0.01, `delta_f1` = macro-F1 minus SPRT macro-F1 at the same mean decision time)

| rate | main F1 / time / delta | ports F1 / time / delta | services F1 / time / delta |
|---|---|---|---|
| 1:1 | 0.782 / 74.8 / -0.218 | 0.699 / 99.8 / -0.301 | 0.673 / 108.0 / -0.327 |
| 1:10 | 0.905 / 35.8 / -0.066 | 0.905 / 35.8 / -0.066 | 0.885 / 37.9 / -0.086 |
| 1:100 | 0.859 / 62.1 / -0.074 | 0.859 / 62.2 / -0.074 | 0.860 / 61.8 / -0.073 |
| 1:1000 | 0.626 / 176.1 / -0.051 | 0.626 / 176.1 / -0.051 | 0.624 / 176.2 / -0.053 |

The port-only arm is not stronger than the main arm on D-IoT (equal at 1:10 to 1:1000, worse at 1:1), and the services arm is weaker at 1:1 and 1:10. SPRT is better than every arm at matched time at every rate
(all deltas are negative). On UNSW the port-only arm beat the main arm at 4/4 rates (Fig 5b baseline); both arms are reported for both datasets.

## SPRT versus first-k / first flow + wait / Saidi at matched time (episodes; `round5_episodes/`)
- First flow + 5 min minus SPRT at matched mean time, 7-day: 1:1 +0.022 (p = 0.016, 7 of 12 devices above SPRT), 1:10 +0.003 (p = 0.891, 5 of 12 devices above SPRT), 1:100 -0.026 (p = 0.016, 0 of 12 devices above SPRT), 1:1000 -0.017 (p = 0.062, 0 of 12 devices above SPRT).
  Only 1:1 (+0.022) and 1:100 (the other sign: SPRT is ahead by 0.026) are nominally significant, and the 1:1 difference is small; this is **not** used as a claim in the paper
  (owner decision 2026-10-13: no "first flow + wait beats SPRT" claim for D-IoT).
- First-k (k = 2, 3, 5): minus SPRT at matched time is within 0.032 F1 in absolute value at every rate, mostly not significant (12 devices, many ties).
- Long horizon at 1:100, first flow + 5 min minus SPRT (`diot.c5.first_tau5.*`): see `matched_time_long.csv`; after dedup the earlier pre-dedup advantage of first flow at +8 and +9 months (delta +0.036 / +0.054, p = 0.027 / 0.031) is gone (delta -0.009 / -0.001, p = 0.92 / 0.94).
- No 1:1000 long-horizon run exists (Task L-b has no 1:1000). GRU accumulator: run at 1:100 only (`gru_accumulator/`).

## Caveats
- Small number of devices (12 / 11, core 8); several devices have under 100 windows at T = 10, so per-device values are noisy. Bootstrap CIs are device-stratified.
- Duplicated device models share one label (19 classes before the 20-flow filter).
- 6 complete UTC days per week instead of 7; the 7-day window is test 07-31 + 08-01 only (two days).
- Not run on D-IoT (UNSW-only appendix material): scaled-timeout and d2d ablations, softflowd cross-check, start/span window rules.
- The SPRT threshold in the primary test is the one whose mean time is nearest 30 min (`primary_hl.py`); on D-IoT it is sprt@2 (it was sprt@8 before the dedup, UNSW sprt@5).
