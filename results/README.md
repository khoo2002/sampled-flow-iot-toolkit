# Results catalogue

All experiments of the project, arranged by research question. Each entry gives the method in one or two lines,
the headline numbers, and where the full report, figures and raw data are. Files stay where the scripts write them
(moving them would break `make` reproduction); this page is the map.

**Data.** UNSW-IoTraffic (per-device pcaps), flows built with NFStream (idle 120 s, active 1800 s), systematic
1-in-N packet sampling at N = 1, 10, 100, 1000. Main 7-day window: train 2016-11-18..21, val 11-22, test 11-23..24
(chronological). Long horizon: train 2016-11, test weeks +1 / +2 / +4 months and latest (2017-04).
**Main metric.** Window macro-F1 over devices; a window where the device was active at 1:1 but no sampled flow
is seen counts as wrong ("missed = wrong").

**Reading order:** 1 → 2 → 3 → 4 → 5 → 6. Plans and decisions: `../PLAN.md`, `../PLAN_ROUND2.md`, `../PLAN_ROUND3.md`
(your decisions are recorded at the end of `PLAN_ROUND3.md`). Running log of Phase 1: `phase1_progress.md`.

中文说明：本页是全部实验的目录，按研究问题排列。每一节写了方法、主要数字，以及完整报告、图和原始数据的位置。
文件没有移动，因为脚本和 Makefile 会写到这些固定路径；本页只是导航。建议按 1 → 6 的顺序阅读。

---

## Overview

| # | Question | Task | Report | Status |
|---|---|---|---|---|
| 1.1 | Is the data and sampling pipeline correct? | C | `sampling_sanity.md`, `sampling_sanity_long.md` | done |
| 1.2 | Do the guard rails catch leakage? | E | `leak_demo.md` | done |
| 1.3 | Are runs reproducible? | J-b | `determinism.md` | done |
| 2.1 | How well do flow classifiers identify devices? | D | `baseline_report.md` | done |
| 2.2 | What does sampling cost per time window? | F | `window_report.md` | done |
| 2.3 | Which window rule (start / export / span)? | J-c | `rules_report.md` | done |
| 2.4 | How does F1 depend on window length; where is the loss? | K | `sweep/report.md` | done |
| 2.5 | Ablations: src_port, scaled timeouts, d2d flows | H | `ablation_report.md`, `ablation_report_long.md` | done |
| 3.1 | Does it hold months later (drift)? | G, I | `long_horizon_design.md`, `long_horizon_report.md` | done |
| 3.2 | Train on full traffic, test on sampled? | M-a | `train_rate_report.md` | done |
| 4.1 | Can coverage be predicted from theory? | P0-1 | `theory/coverage_fit.md` | done (packet level pass, flow level fail) |
| 5.1 | Does accumulating evidence over time help? (go/no-go) | P0-2 | `phase0_report.md`, `accumulate/report.md` | GO (SPRT) |
| 5.2 | Accumulators + adaptive stopping, 7 days | L-a | `accumulators/report.md` | done |
| 5.3 | Same, long horizon | L-b | `accumulators_long/report.md` | done |
| 5.4 | Rule-based baseline (Saidi-style) | M-b | `saidi/report.md` | done |
| 5.5 | Learned accumulator (compact GRU) | O | `gru_accumulator/report.md` | done |
| 6.1 | Second dataset (CIC IoT 2022) | N | (none yet) | blocked: needs your registration |

---

## 1. Data, sampling and validity checks

### 1.1 Sampling sanity (Task C) — `sampling_sanity.md`, `sampling_sanity_long.md`
- Method: systematic count-based 1-in-N sampling on the merged daily stream; NFStream flows per rate; timeouts not
  rescaled (main setting).
- Result: flow counts fall monotonically with N on every day (e.g. 11-18: 34,723 / 17,139 / 3,455 / 557 flows).
  Sampling removes short flows and splits long ones, so each rate is a different flow set.
- Data: `flows_*` parquet under `data/` (not in git), `day_coverage.csv` (device × day packets, whole capture).

### 1.2 Leak guard rails (Task E) — `leak_demo.md`
- Method: deliberately removed `flow_start_ms` from the feature blocklist and ran the guard-rail tests.
- Result: 3 tests fail with the leak, all pass after the revert. The check reads the columns the fitted model
  actually saw.

### 1.3 Determinism (Task J-b) — `determinism.md`
- Result: NFStream `n_meters=1` and RF `n_jobs=1` give hash-identical repeats. A fresh export differs from the old
  1:1 parquet in 20 / 37,022 rows (`application_name`), so the final paper numbers need one full re-export.

中文说明：这一部分确认数据管道没有问题：采样后的 flow 数随 N 单调减少；故意制造泄漏时测试会失败；
固定线程数后结果可以完全复现。

---

## 2. Device identification under sampling (7-day window)

### 2.1 Flow-level baselines (Task D) — `baseline_report.md` (+ `baseline_report_d2d-dropped.md`)
- Method: RF and LightGBM on NFStream flow features, 16 devices, chronological vs random split, 3 seeds.
- Result (chronological, RF flow macro-F1): 1:1 0.768, 1:10 0.793, 1:100 0.840, 1:1000 0.767. The random split is
  2.7–3.9 points higher (leakage). Rates are not comparable at flow level (different flow sets), which is why the
  window evaluation below exists.
- Data: `baseline_summary.csv`. Figures: `figures/macro_f1_vs_rate*.png`.

### 2.2 Window evaluation (Task F) — `window_report.md`
- Method: score fixed time windows (1 / 10 / 60 min) on the same 1:1 universe at every rate; missed = wrong.
- Result (RF, 10 min, window macro-F1 / coverage): 1:1 0.996 / 1.00, 1:10 0.871 / 0.94, 1:100 0.739 / 0.68,
  1:1000 0.252 / 0.17. Covered-only F1 stays high (1:100 0.944): **the loss is mostly windows with no sampled
  flow, not wrong predictions.**
- Variants (same layout): `window_report_{export,span,no-src-port,scaled-timeouts,d2d-dropped,train1_export,...}.md`.
- Data: `window_summary*.csv`. Figures: `figures/window_f1_vs_rate*.png`.

### 2.3 Window rules (Task J-c) — `rules_report.md`
- Method: assign a flow to a window by start time (`start`), export time (`export`, what a collector sees — **main
  rule from Round 3**), or every window it spans (`span`).
- Result (RF, 10 min): 1:100 start 0.739, export 0.719, span 0.771. Scaled timeouts hurt under start/export
  (1:100 −0.24 / −0.31) and help only under span.

### 2.4 Window-length sweep and loss decomposition (Task K) — `sweep/report.md`
- Method: per-window predictions over T × rate × horizon; paired bootstrap CIs (B = 1000); gap to 1:1 split into
  empty-window loss and misclassification loss (order B is the reported decomposition).
- Result (RF, +0, T = 10): gap 0.044 / 0.195 / 0.689 at 1:10 / 1:100 / 1:1000, of which empty-window loss
  0.031 / 0.178 / 0.649. Longer windows and lighter sampling give higher F1; F1 follows coverage.
- Figures: `figures/sweep_f1_vs_T.png`, `sweep_decomposition.png`, `sweep_heatmap.png`.

### 2.5 Ablations (Task H) — `ablation_report.md` (7-day), `ablation_report_long.md` (long horizon)
- Settings vs main (src_port on, fixed timeouts, d2d kept), RF window F1 at 1:100:
  no src_port −0.009, scaled timeouts −0.235, d2d dropped −0.061.
- Takeaway: src_port matters little at window level (it matters more at flow level, −0.04…−0.06); scaled timeouts
  clearly hurt (fewer flows → lower coverage).
- Figures: `figures/ablation_window_f1.png`, `figures/ablation_long.png`.

中文说明：在 10 分钟窗口下，采样越重 F1 越低，但“有流量的窗口”里的准确率依然很高。
损失分解表明，差距几乎全部来自“窗口里看不到采样后的流量”，而不是设备认错。
`export` 规则是主规则（最接近真实采集器）。放大超时会降低覆盖率，所以效果更差。

---

## 3. Robustness over time and across sampling rates

### 3.1 Long horizon / drift (Tasks G, I) — `long_horizon_design.md`, `long_horizon_report.md`
- Design: train 2016-11 (14 devices); test weeks Dec 24–30 (+1), Jan 22–28 (+2), Mar 22–28 (+4), Apr 7–13 (latest);
  scored on devices present each week (~8) and on 4 "core" devices present everywhere. Models: RF, LightGBM,
  DNS TF-IDF. AUT (area under time) summarises the decay.
- Result (RF window F1, per-horizon devices, +0 / +1 / +2 / +4 / latest):
  1:1 0.98 / 0.91 / 1.00 / 0.90 / 0.80; 1:100 0.79 / 0.75 / 0.78 / 0.63 / 0.67. DNS TF-IDF is weak and collapses
  under sampling.
- Variants: `long_horizon_report_{export,no-src-port,scaled-timeouts,d2d-dropped,train1_export}.md`.
- Figures: `figures/long_horizon_f1_vs_horizon*.png`, `long_horizon_f1_vs_rate*.png`, `availability_heatmap.png`.

### 3.2 Train on 1:1, test on sampled (Task M-a) — `train_rate_report.md`
- Result: collapses at every sampled rate (RF 10-min F1, same-rate → 1:1-trained: 1:10 0.850 → 0.291,
  1:100 0.719 → 0.086). Cause: sampled flows are mostly single-packet (86 % at 1:100 vs 35 % at 1:1).
  **Models must be trained at the deployment sampling rate.**

中文说明：几个月后性能会下降（1:100 时从 0.79 降到约 0.65），但不是崩溃。
用完整流量训练、在采样流量上测试会彻底失败，所以必须用相同采样率的数据训练。

---

## 4. Coverage theory (Task P0-1) — `theory/coverage_fit.md`, `phase0_report.md` §2
- Method: predictor A (from per-window packet counts, each packet kept with prob. 1/N) and B (Poisson, mean rate)
  vs measured coverage.
- Result: MAE(A, packet-level) 0.032 → **pass**; MAE(A, flow-level) 0.1006 (bar 0.10) → **fail** (your decision:
  theory claim is packet-level only). B fails on bursty traffic. Time to 90 % coverage at 1:100: predicted 24.1 min,
  measured 24.2 (packet).
- Figures: `figures/coverage_fit.png`, `figures/tstar.png`.

中文说明：简单的“每个包以 1/N 概率被采样”模型能准确预测包级覆盖率（通过），但流级覆盖率差 0.0006 没过线，
所以论文里理论只声称包级成立。

---

## 5. Evidence accumulation and adaptive stopping

### 5.1 Go/no-go (Task P0-2) — `phase0_report.md` §3, `accumulate/report.md`
- Result at 1:100: SPRT reaches 90 % F1 in 13 min vs 37–47 min for a fixed window (65–71 % less time) → **GO**.
  Bayes sum alone does not pass. Figures: `figures/accum_*.png`, `figures/reliability.png`.

### 5.2 Accumulators, 7 days (Task L-a) — `accumulators/report.md`
- Method: episodes every 10 min, export timing, cap 240 min; fixed / Bayes / EWMA / HMM / first-flow / capped SPRT;
  oracle bounds; temperature τ fitted on the last 2 days before test.
- Result: at equal budget Bayes / EWMA / HMM ≈ fixed (no significant difference): the loss is coverage, not
  confidence. First-flow is significantly worse. **SPRT dominates accuracy vs mean time** at every rate
  (1:1 T_0.9 12.4 min vs fixed 73.1; at matched time 1:100 11/16 devices improve, p = 0.017).
- Data: `summary.csv`, `matched_time.csv`, `t09_reconcile.csv`. Figures: `figures/acc2_*.png`.

### 5.3 Accumulators, long horizon (Task L-b) — `accumulators_long/report.md`
- Result at 1:100 (fixed at matched time / first-flow / SPRT F1): +0 0.81 / 0.91 / 0.98 … latest 0.75 / 0.82 / 0.88.
  SPRT vs fixed at matched time significant at +0, +1, +4; mostly not at 1:1 / 1:10.
- Figure: `figures/acc_long_horizon.png`.

### 5.4 Saidi-style rule baseline (Task M-b) — `saidi/report.md`
- Method: per-device signature of DNS names + destination IP:port from training; declare when a fraction f is seen.
- Result (f = 0.01, adaptive): 1:100 F1 0.960 at 43.9 min; SPRT is higher at matched mean time for every f.
- Figure: `figures/saidi_acc_vs_time.png`.

### 5.5 Compact GRU accumulator (Task O) — `gru_accumulator/report.md`
- Method: 1-layer GRU, 20,432 parameters, ~35 µs/step on 1 CPU thread; trained on calibration days with all rates
  mixed.
- Result: matches the best statistical accumulator (within −0.006…+0.010 F1), no significant gain; adaptive version
  ≈ SPRT at matched time. **Simple statistical accumulation is enough.**
- Figure: `figures/gru_acc.png`.

中文说明：在固定观测时间下，各种累积方法和固定窗口差不多，因为瓶颈是覆盖率而不是置信度。
真正有用的是“自适应停止”（SPRT）：证据够了就判定，不够就继续等。它在每个采样率下都用更短的平均时间达到更高的准确率，
比规则基线（Saidi）好，学习型的 GRU 也没有超过它。

---

## 6. Open items
- **Task N** (second dataset, CIC IoT 2022): needs your registration at cicresearch.ca and OK for a > 5 GB download.
- **Final re-export** with NFStream `n_meters=1` and RF `n_jobs=1` once the code is frozen (7-day ≈ 30 min, long
  horizon several hours), then re-run the final tables.

## Other files
- `smoke/`: small smoke-test outputs used while developing; not results.
- `*.meta.json` next to each summary CSV: the exact settings, seeds and code version of that run.
- `figures/`: all figures; the names start with the task prefix used above (`window_`, `long_horizon_`, `ablation_`,
  `sweep_`, `accum_` = P0-2, `acc2_` = L-a, `acc_long_` = L-b, `saidi_`, `gru_`, `coverage_fit`/`tstar` = P0-1).
