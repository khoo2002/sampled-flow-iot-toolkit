# Dev vs final diff of the paper headline numbers

Every headline number of PAPER1_PLAN.md section 2 is compared between the
development results (`results/`) and the final deterministic re-run
(`results/final/`), using the registry `configs/diff_vs_dev.yaml`.

Final run settings: NFStream n_meters=1, RF n_jobs=1, export window rule, fixed timeouts, d2d kept, src_port kept, seeds 0/1/2, cap 240 min.

Flags (`**FLAG**`): |delta| > 0.01 for f1/share, > 1.0 for minutes, any
change for count; for p-values when the 0.05 significance decision changes.
A missing final file is "pending" (the final run may still be running).

## C1 -- window evaluation; the loss is coverage, not error

| key | description | rule | unit | dev | final | delta | flag | quote |
|---|---|---|---|---|---|---|---|---|
| c1_sweep_gap | sweep gap to the 1:1 split (dev 0.195). NOTE the sweep plus0 is the long-horizon design (+0 week, 14 devices), not the 7-day window (16 devices). | export | f1 | 0.195 | 0.195 | -0.000 |  |  |
| c1_sweep_loss_empty | sweep empty-window loss (dev 0.178); plus0 = long-horizon (+0 week, 14 devices), not the 7-day window. | export | f1 | 0.178 | 0.178 | +0.000 |  |  |
| c1_sweep_loss_misclass | sweep misclassification loss; plus0 = long-horizon (+0 week, 14 devices), not the 7-day window. | export | f1 | 0.018 | 0.017 | -0.000 |  |  |
| c1_sweep_f1 | sweep window macro-F1 at 1:100, T = 10 (plus0 = long-horizon +0 week, 14 devices). | export | f1 | 0.769 | 0.770 | +0.000 |  |  |
| c1_sweep_coverage | sweep window coverage at 1:100, T = 10 (plus0 = long-horizon +0 week, 14 devices). | export | share | 0.698 | 0.698 | +0.000 |  |  |
| c1_sweep_covered_f1 | sweep covered-window macro-F1 at 1:100, T = 10 (plus0 = long-horizon +0 week, 14 devices). | export | f1 | 0.957 | 0.957 | +0.000 |  |  |
| c1_window_export_f1 | 7-day export rule, RF 1:100, 10-min window macro-F1 (dev 0.719). | export | f1 | 0.719 | 0.719 | +0.000 |  |  |
| c1_window_export_covered_f1 | 7-day export rule, RF 1:100, 10-min covered-window macro-F1 (dev 0.938; the old 0.94 was the start rule). | export | f1 | 0.938 | 0.938 | +0.000 |  |  |
| c1_window_export_coverage | 7-day export rule, RF 1:100, 10-min coverage (dev 0.677). | export | share | 0.677 | 0.677 | +0.000 |  |  |
| c1_window_r1_f1 | context: 7-day export rule, RF 1:1, 10-min window macro-F1 (all rates). | export | f1 | 0.971 | 0.971 | +0.000 |  |  |
| c1_window_r1_coverage | context: 7-day export rule, RF 1:1, 10-min coverage (all rates). | export | share | 1.000 | 1.000 | +0.000 |  |  |
| c1_window_r10_f1 | context: 7-day export rule, RF 1:10, 10-min window macro-F1 (all rates). | export | f1 | 0.850 | 0.850 | +0.000 |  |  |
| c1_window_r10_coverage | context: 7-day export rule, RF 1:10, 10-min coverage (all rates). | export | share | 0.939 | 0.939 | +0.000 |  |  |
| c1_window_r100_f1 | context: 7-day export rule, RF 1:100, 10-min window macro-F1 (all rates). | export | f1 | 0.719 | 0.719 | +0.000 |  |  |
| c1_window_r100_coverage | context: 7-day export rule, RF 1:100, 10-min coverage (all rates). | export | share | 0.677 | 0.677 | +0.000 |  |  |
| c1_window_r1000_f1 | context: 7-day export rule, RF 1:1000, 10-min window macro-F1 (all rates). | export | f1 | 0.243 | 0.243 | +0.000 |  |  |
| c1_window_r1000_coverage | context: 7-day export rule, RF 1:1000, 10-min coverage (all rates). | export | share | 0.175 | 0.175 | +0.000 |  |  |
| c1_start_window_f1 | dev START rule, RF 1:100, 10-min window macro-F1 (dev 0.739). Quote the export value (final_key). | start | f1 | 0.739 | 0.739 | +0.000 |  | c1_window_export_f1 |
| c1_start_covered_f1 | dev START rule, RF 1:100, 10-min covered-window macro-F1 (dev 0.944). Quote the export value (final_key). | start | f1 | 0.944 | 0.944 | +0.000 |  | c1_window_export_covered_f1 |

## C2 -- train/test sampling-rate mismatch

| key | description | rule | unit | dev | final | delta | flag | quote |
|---|---|---|---|---|---|---|---|---|
| c2_r10_window_f1_same | 1:10 window F1 trained at the same rate (dev 0.850). | export | f1 | 0.850 | 0.850 | +0.000 |  |  |
| c2_r10_window_f1_train1 | 1:10 window F1 trained on 1:1 (dev 0.291). | export | f1 | 0.290 | 0.283 | -0.008 |  |  |
| c2_r10_covered_f1_same | 1:10 covered-window F1 trained at the same rate. | export | f1 | 0.892 | 0.892 | +0.000 |  |  |
| c2_r10_covered_f1_train1 | 1:10 covered-window F1 trained on 1:1. | export | f1 | 0.300 | 0.292 | -0.008 |  |  |
| c2_r100_window_f1_same | 1:100 window F1 trained at the same rate (dev 0.719). | export | f1 | 0.719 | 0.719 | +0.000 |  |  |
| c2_r100_window_f1_train1 | 1:100 window F1 trained on 1:1 (dev 0.086). | export | f1 | 0.086 | 0.084 | -0.001 |  |  |
| c2_r100_covered_f1_same | 1:100 covered-window F1 trained at the same rate. | export | f1 | 0.938 | 0.938 | +0.000 |  |  |
| c2_r100_covered_f1_train1 | 1:100 covered-window F1 trained on 1:1. | export | f1 | 0.117 | 0.114 | -0.003 |  |  |
| c2_single_packet_rate1 | share of 7-day TRAIN flows with packets == 1, rate 1 (dev 35 percent). | n/a | share | 0.352 | 0.352 | +0.000 |  |  |
| c2_single_packet_rate10 | share of 7-day TRAIN flows with packets == 1, rate 10 (dev 67 percent). | n/a | share | 0.674 | 0.674 | +0.000 |  |  |
| c2_single_packet_rate100 | share of 7-day TRAIN flows with packets == 1, rate 100 (dev 86 percent). | n/a | share | 0.889 | 0.889 | +0.000 |  |  |

## C3 -- burst-aware coverage theory (packet level)

| key | description | rule | unit | dev | final | delta | flag | quote |
|---|---|---|---|---|---|---|---|---|
| c3_mae_a_packet | MAE predictor A vs packet-level coverage (dev 0.032). | packet | f1 | 0.032 | 0.032 | +0.000 |  |  |
| c3_mae_a_flow_export | MAE predictor A vs flow-level coverage under the export rule (dev 0.1215). | export | f1 | 0.121 | 0.121 | +0.000 |  |  |
| c3_mae_a_flow_start | MAE predictor A vs flow-level coverage under the start rule (dev 0.1006). Quote the export value (final_key). | start | f1 | 0.101 | 0.101 | +0.000 |  | c3_mae_a_flow_export |
| c3_tstar_pred_100_packet | T* at 90 percent packet coverage, 1:100, predictor A (dev 24.1 min). | packet | min | 24.1 | 24.1 | +0.0 |  |  |
| c3_tstar_measured_100_packet | T* at 90 percent packet coverage, 1:100, measured (dev 24.2 min). | packet | min | 24.1 | 24.1 | +0.0 |  |  |
| c3_poisson_pred_100_t1 | pooled Poisson predictor B at 1:100, T = 1 (dev 0.996). | packet | share | 0.996 | 0.996 | +0.000 |  |  |
| c3_poisson_measured_100_t1 | measured packet coverage at 1:100, T = 1 (dev 0.32). | packet | share | 0.324 | 0.324 | +0.000 |  |  |

## C4 -- adaptive stopping (SPRT) vs fixed windows and baselines

| key | description | rule | unit | dev | final | delta | flag | quote |
|---|---|---|---|---|---|---|---|---|
| c4_t09_r1_sprt | T_0.9 at 1:1, SPRT (dev 12.37 min). | export | min | 12.4 | 12.4 | +0.0 |  |  |
| c4_t09_r1_fixed | T_0.9 at 1:1, fixed window (dev 73.10 min). | export | min | 73.1 | 73.1 | +0.0 |  |  |
| c4_t09_r1_bayes | T_0.9 at 1:1, Bayes sum. | export | min | 73.1 | 73.1 | +0.0 |  |  |
| c4_t09_r1_hmm | T_0.9 at 1:1, HMM. | export | min | 73.2 | 73.2 | +0.0 |  |  |
| c4_t09_r10_sprt | T_0.9 at 1:10, SPRT. | export | min | 19.4 | 19.4 | +0.0 |  |  |
| c4_t09_r10_fixed | T_0.9 at 1:10, fixed window. | export | min | 162.4 | 162.4 | +0.0 |  |  |
| c4_t09_r10_bayes | T_0.9 at 1:10, Bayes sum. | export | min | 162.4 | 162.4 | +0.0 |  |  |
| c4_t09_r10_hmm | T_0.9 at 1:10, HMM. | export | min | 165.1 | 165.1 | +0.0 |  |  |
| c4_t09_r100_sprt | T_0.9 at 1:100, SPRT (dev 20.86 min). | export | min | 20.9 | 20.9 | +0.0 |  |  |
| c4_t09_r100_fixed | T_0.9 at 1:100, fixed window (dev 93.33 min). | export | min | 93.3 | 93.3 | +0.0 |  |  |
| c4_t09_r100_bayes | T_0.9 at 1:100, Bayes sum (dev 78.68 min). | export | min | 78.7 | 78.7 | +0.0 |  |  |
| c4_t09_r100_hmm | T_0.9 at 1:100, HMM (dev 78.68 min). | export | min | 78.7 | 78.6 | -0.1 |  |  |
| c4_wilcoxon_100_p | 1:100 SPRT vs fixed at matched time, p-value (dev 0.017). | export | p | 0.017 | 0.017 | +0.000 |  |  |
| c4_wilcoxon_100_k | 1:100 SPRT vs fixed at matched time, devices improved (dev 11). | export | count | 11 | 11 | +0 |  |  |
| c4_wilcoxon_100_n | 1:100 SPRT vs fixed at matched time, devices (dev 16). | export | count | 16 | 16 | +0 |  |  |
| c4_wilcoxon_100_median | 1:100 SPRT vs fixed at matched time, median recall difference (dev 0.045). | export | f1 | 0.045 | 0.045 | +0.000 |  |  |
| c4_wilcoxon_1000_p | 1:1000 SPRT vs fixed at matched time, p-value. | export | p | 0.016 | 0.016 | +0.000 |  |  |
| c4_wilcoxon_1000_k | 1:1000 SPRT vs fixed at matched time, devices improved. | export | count | 11 | 11 | +0 |  |  |
| c4_wilcoxon_1000_n | 1:1000 SPRT vs fixed at matched time, devices. | export | count | 16 | 16 | +0 |  |  |
| c4_wilcoxon_1000_median | 1:1000 SPRT vs fixed at matched time, median recall difference. | export | f1 | 0.062 | 0.062 | +0.000 |  |  |
| c4_reconcile_100_sprt | Phase 0 settings, START rule, 1:100 SPRT T_0.9 (dev 13.17 min; the old 13 vs 37-47 headline). Quote the export value (final_key). | start | min | 13.2 | 13.2 | +0.0 |  | c4_t09_r100_sprt |
| c4_reconcile_1_sprt | Phase 0 settings, START rule, 1:1 SPRT T_0.9 (dev 3.44 min). Quote the export value (final_key). | start | min | 3.4 | 3.4 | -0.0 |  | c4_t09_r1_sprt |
| c4_saidi_r1_f1 | Saidi adaptive macro-F1, 1:1, f = 0.01. | export | f1 | 0.888 | 0.888 | +0.000 |  |  |
| c4_saidi_r1_time | Saidi adaptive mean time (min), 1:1, f = 0.01. | export | min | 31.6 | 31.6 | +0.0 |  |  |
| c4_saidi_r10_f1 | Saidi adaptive macro-F1, 1:10, f = 0.01. | export | f1 | 0.935 | 0.935 | +0.000 |  |  |
| c4_saidi_r10_time | Saidi adaptive mean time (min), 1:10, f = 0.01. | export | min | 23.9 | 23.9 | +0.0 |  |  |
| c4_saidi_r100_f1 | Saidi adaptive macro-F1, 1:100, f = 0.01 (dev 0.960). | export | f1 | 0.960 | 0.960 | +0.000 |  |  |
| c4_saidi_r100_time | Saidi adaptive mean time (min), 1:100, f = 0.01 (dev 43.9). | export | min | 43.9 | 43.9 | +0.0 |  |  |
| c4_saidi_r1000_f1 | Saidi adaptive macro-F1, 1:1000, f = 0.01. | export | f1 | 0.718 | 0.718 | +0.000 |  |  |
| c4_saidi_r1000_time | Saidi adaptive mean time (min), 1:1000, f = 0.01. | export | min | 130.6 | 130.6 | +0.0 |  |  |
| c4_gru_minus_best_min | min over rate x budget of (GRU seed-mean F1 - best Task L accumulator F1) (dev -0.006). | export | f1 | -0.006 | -0.005 | +0.000 |  |  |
| c4_gru_minus_best_max | max over rate x budget of (GRU seed-mean F1 - best Task L accumulator F1) (dev +0.010). | export | f1 | 0.010 | 0.009 | -0.002 |  |  |

## C5 -- holds over months of drift

| key | description | rule | unit | dev | final | delta | flag | quote |
|---|---|---|---|---|---|---|---|---|
| c5_wilcoxon_100_plus0_p | long horizon +0, 1:100 per-horizon SPRT vs fixed at matched time, p-value. | export | p | 0.002 | 0.002 | +0.000 |  |  |
| c5_wilcoxon_100_plus0_k | long horizon +0, 1:100, devices improved. | export | count | 11 | 11 | +0 |  |  |
| c5_wilcoxon_100_plus0_n | long horizon +0, 1:100, devices. | export | count | 14 | 14 | +0 |  |  |
| c5_wilcoxon_100_test_p1_p | long horizon +1, 1:100 per-horizon SPRT vs fixed at matched time, p-value. | export | p | 0.008 | 0.008 | +0.000 |  |  |
| c5_wilcoxon_100_test_p1_k | long horizon +1, 1:100, devices improved. | export | count | 8 | 8 | +0 |  |  |
| c5_wilcoxon_100_test_p1_n | long horizon +1, 1:100, devices. | export | count | 8 | 8 | +0 |  |  |
| c5_wilcoxon_100_test_p2_p | long horizon +2, 1:100 per-horizon SPRT vs fixed at matched time, p-value. | export | p | 0.109 | 0.109 | +0.000 |  |  |
| c5_wilcoxon_100_test_p2_k | long horizon +2, 1:100, devices improved. | export | count | 5 | 5 | +0 |  |  |
| c5_wilcoxon_100_test_p2_n | long horizon +2, 1:100, devices. | export | count | 8 | 8 | +0 |  |  |
| c5_wilcoxon_100_test_p4_p | long horizon +4, 1:100 per-horizon SPRT vs fixed at matched time, p-value. | export | p | 0.047 | 0.031 | -0.016 |  |  |
| c5_wilcoxon_100_test_p4_k | long horizon +4, 1:100, devices improved. | export | count | 6 | 6 | +0 |  |  |
| c5_wilcoxon_100_test_p4_n | long horizon +4, 1:100, devices. | export | count | 8 | 8 | +0 |  |  |
| c5_wilcoxon_100_test_latest_p | long horizon latest, 1:100 per-horizon SPRT vs fixed at matched time, p-value. | export | p | 0.109 | 0.109 | +0.000 |  |  |
| c5_wilcoxon_100_test_latest_k | long horizon latest, 1:100, devices improved. | export | count | 5 | 5 | +0 |  |  |
| c5_wilcoxon_100_test_latest_n | long horizon latest, 1:100, devices. | export | count | 8 | 8 | +0 |  |  |
| c5_sprt_100_plus0_f1 | long horizon +0, 1:100, SPRT@5 macro-F1 (dev 0.977). | export | f1 | 0.977 | 0.976 | -0.000 |  |  |
| c5_sprt_100_plus0_time | long horizon +0, 1:100, SPRT@5 mean time (dev 25.8 min). | export | min | 25.8 | 25.7 | -0.0 |  |  |
| c5_sprt_100_test_p1_f1 | long horizon +1, 1:100, SPRT@5 macro-F1. | export | f1 | 0.969 | 0.969 | +0.000 |  |  |
| c5_sprt_100_test_p1_time | long horizon +1, 1:100, SPRT@5 mean time (min). | export | min | 49.0 | 49.1 | +0.1 |  |  |
| c5_sprt_100_test_p2_f1 | long horizon +2, 1:100, SPRT@5 macro-F1. | export | f1 | 0.936 | 0.935 | -0.001 |  |  |
| c5_sprt_100_test_p2_time | long horizon +2, 1:100, SPRT@5 mean time (min). | export | min | 31.7 | 31.9 | +0.2 |  |  |
| c5_sprt_100_test_p4_f1 | long horizon +4, 1:100, SPRT@5 macro-F1. | export | f1 | 0.853 | 0.854 | +0.000 |  |  |
| c5_sprt_100_test_p4_time | long horizon +4, 1:100, SPRT@5 mean time (min). | export | min | 44.9 | 44.8 | -0.2 |  |  |
| c5_sprt_100_test_latest_f1 | long horizon latest, 1:100, SPRT@5 macro-F1 (dev 0.881). | export | f1 | 0.880 | 0.880 | -0.000 |  |  |
| c5_sprt_100_test_latest_time | long horizon latest, 1:100, SPRT@5 mean time (dev 43.7 min). | export | min | 43.7 | 43.7 | -0.1 |  |  |
| c5_long_f1_r1_plus0 | long horizon +0, 1:1, per-horizon window F1 (10-min window). | export | f1 | 0.965 | 0.965 | +0.000 |  |  |
| c5_long_f1_r1_test_p1 | long horizon +1, 1:1, per-horizon window F1. | export | f1 | 0.871 | 0.874 | +0.003 |  |  |
| c5_long_f1_r1_test_p2 | long horizon +2, 1:1, per-horizon window F1. | export | f1 | 0.943 | 0.943 | +0.000 |  |  |
| c5_long_f1_r1_test_p4 | long horizon +4, 1:1, per-horizon window F1. | export | f1 | 0.900 | 0.905 | +0.005 |  |  |
| c5_long_f1_r1_test_latest | long horizon latest, 1:1, per-horizon window F1. | export | f1 | 0.798 | 0.802 | +0.005 |  |  |
| c5_long_f1_r100_plus0 | long horizon +0, 1:100, per-horizon window F1 (10-min window). | export | f1 | 0.769 | 0.770 | +0.000 |  |  |
| c5_long_f1_r100_test_p1 | long horizon +1, 1:100, per-horizon window F1. | export | f1 | 0.747 | 0.747 | +0.001 |  |  |
| c5_long_f1_r100_test_p2 | long horizon +2, 1:100, per-horizon window F1. | export | f1 | 0.766 | 0.766 | +0.000 |  |  |
| c5_long_f1_r100_test_p4 | long horizon +4, 1:100, per-horizon window F1. | export | f1 | 0.637 | 0.637 | +0.000 |  |  |
| c5_long_f1_r100_test_latest | long horizon latest, 1:100, per-horizon window F1. | export | f1 | 0.671 | 0.670 | -0.001 |  |  |

## C6 -- reproducible toolkit (determinism)

| key | description | rule | unit | dev | final | delta | flag | quote |
|---|---|---|---|---|---|---|---|---|
| c6_nfstream_rate1 | NFStream repeats hash-identical at n_meters=1, rate 1 (1 = identical). | n/a | count | 1 | 1 | +0 |  |  |
| c6_nfstream_rate100 | NFStream repeats hash-identical at n_meters=1, rate 100 (1 = identical). | n/a | count | 1 | 1 | +0 |  |  |
| c6_rf_njobs1 | Random Forest n_jobs=1 repeats hash-identical (number from determinism.md markdown, not a CSV). | n/a | count | 1 | 1 | +0 |  |  |

## context -- ablations and the rules table

| key | description | rule | unit | dev | final | delta | flag | quote |
|---|---|---|---|---|---|---|---|---|
| ctx_ablation_nosrc | 7-day ablation, RF 1:100, 10-min, no_src_port minus main (dev -0.009). Dev file has no window_rule column and is the Round 2 START rule, so the dev->final delta mixes the rule change and the re-run. | start | f1 | -0.009 | -0.011 | -0.003 |  |  |
| ctx_ablation_scaled | 7-day ablation, RF 1:100, 10-min, scaled_timeouts minus main (dev -0.235). Dev file has no window_rule column and is the Round 2 START rule; the delta mixes rule change and re-run. | start | f1 | -0.235 | -0.313 | -0.078 | **FLAG** |  |
| ctx_ablation_d2d | 7-day ablation, RF 1:100, 10-min, d2d_dropped minus main (dev -0.061). Dev file has no window_rule column and is the Round 2 START rule; the delta mixes rule change and re-run. | start | f1 | -0.061 | -0.051 | +0.010 |  |  |
| ctx_ablation_long_nosrc | long-horizon ablation, RF 1:100, plus0 per-horizon, no_src_port minus main. Dev file has no window_rule column and is the START rule; the delta mixes rule change and re-run. | start | f1 | -0.000 | 0.000 | +0.000 |  |  |
| ctx_ablation_long_scaled | long-horizon ablation, RF 1:100, plus0 per-horizon, scaled_timeouts minus main. Dev file has no window_rule column and is the START rule; the delta mixes rule change and re-run. | start | f1 | -0.222 | -0.336 | -0.114 | **FLAG** |  |
| ctx_ablation_long_d2d | long-horizon ablation, RF 1:100, plus0 per-horizon, d2d_dropped minus main. Dev file has no window_rule column and is the START rule; the delta mixes rule change and re-run. | start | f1 | -0.030 | -0.030 | +0.001 |  |  |
| ctx_rules_start | rules table, RF 1:100, 10-min, fixed timeouts, start rule window F1 (dev 0.739). | start | f1 | 0.739 | 0.739 | +0.000 |  |  |
| ctx_rules_export | rules table, RF 1:100, 10-min, fixed timeouts, export rule window F1 (dev 0.719). | export | f1 | 0.719 | 0.719 | +0.000 |  |  |
| ctx_rules_span | rules table, RF 1:100, 10-min, fixed timeouts, span rule window F1 (dev 0.771). | span | f1 | 0.771 | 0.771 | +0.000 |  |  |

## Dev headlines that were not export-rule numbers

These entries were measured under the development `start` window rule.  For the
paper, quote the FINAL export value of the `quote key` where one is given; the
start-rule context rows (rules table) have no export counterpart.

| key | dev (start) | final export value to quote | quote key |
|---|---|---|---|
| c1_start_window_f1 | 0.739 | 0.719 | c1_window_export_f1 |
| c1_start_covered_f1 | 0.944 | 0.938 | c1_window_export_covered_f1 |
| c3_mae_a_flow_start | 0.101 | 0.121 | c3_mae_a_flow_export |
| c4_reconcile_100_sprt | 13.2 | 20.9 | c4_t09_r100_sprt |
| c4_reconcile_1_sprt | 3.4 | 12.4 | c4_t09_r1_sprt |
| ctx_ablation_nosrc | -0.009 | — | (none) |
| ctx_ablation_scaled | -0.235 | — | (none) |
| ctx_ablation_d2d | -0.061 | — | (none) |
| ctx_ablation_long_nosrc | -0.000 | — | (none) |
| ctx_ablation_long_scaled | -0.222 | — | (none) |
| ctx_ablation_long_d2d | -0.030 | — | (none) |
| ctx_rules_start | 0.739 | — | (none) |
