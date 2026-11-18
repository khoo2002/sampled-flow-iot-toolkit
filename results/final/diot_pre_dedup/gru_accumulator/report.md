# Task O: compact learned accumulator (GRU)

## Setup

- One 1-layer GRU (hidden 64) for all rates; parameter count 18636 (< 100k).
- Rates 1:100, seeds [0, 1, 2].
- Step = 1 min, cap = 240 min, episodes every 10 min on the Task L export-rule universe (2694 episodes).
- Training: calibration episodes (2023-07-29, 2023-07-30) with the AUXILIARY RF of each rate; sampling augmentation over rates 1:1, 1:10, 1:100, 1:1000 (mixed in every batch).
- Validation: calibration episodes whose start is in the last 25% of the calibration grid; Adam lr 0.001, batch 64, max 30 epochs, patience 4.
- Test: Task L test episodes with the MAIN per-rate RF probabilities (smoothed, eps = 0.001); prediction at budget t is the arg-max of the head output after step t-1, ``none`` when the episode has had no flow in [s, s + t).
- Adaptive stopping thresholds p = [0.5, 0.7, 0.8, 0.9, 0.95, 0.99].

## Parameters and CPU inference time (1 thread, batch 1, single step)

| seed | median us | p95 us | repetitions | n_params |
|---:|---:|---:|---:|---:|
| 0 | 46.3 | 139.7 | 10000 | 18636 |
| 1 | 41.2 | 73.1 | 10000 | 18636 |
| 2 | 39.4 | 68.4 | 10000 | 18636 |

## Training (last rows per seed)

| seed | epoch | train_loss | val_loss |
|---:|---:|---:|---:|
| 0 | 12 | 0.0197 | 0.0203 |
| 0 | 13 | 0.0229 | 0.0502 |
| 0 | 14 | 0.0188 | 0.0250 |
| 0 | 15 | 0.0165 | 0.0310 |
| 0 | 16 | 0.0150 | 0.0355 |
| 1 | 6 | 0.0410 | 0.0291 |
| 1 | 7 | 0.0344 | 0.0561 |
| 1 | 8 | 0.0305 | 0.0500 |
| 1 | 9 | 0.0305 | 0.0538 |
| 1 | 10 | 0.0265 | 0.0509 |
| 2 | 8 | 0.0240 | 0.0471 |
| 2 | 9 | 0.0225 | 0.0560 |
| 2 | 10 | 0.0203 | 0.0556 |
| 2 | 11 | 0.0181 | 0.0580 |
| 2 | 12 | 0.0195 | 0.0559 |

## Summary: GRU vs Task L (seed-mean macro-F1, compare budgets)

### Rate 1:100 (best Task L accumulator = bayes)

| t | GRU F1 | fixed F1 | best F1 | GRU - best |
|---:|---:|---:|---:|---:|
| 5 | 0.5691 | 0.5800 | 0.5764 | -0.0073 |
| 10 | 0.6673 | 0.6689 | 0.6671 | 0.0003 |
| 30 | 0.8070 | 0.8057 | 0.7984 | 0.0086 |
| 60 | 0.8878 | 0.8811 | 0.8691 | 0.0188 |

## Summary CSV (all rows)

| rate | seed | method | t | macro_f1 | accuracy | coverage | n_episodes |
|---:|---:|---|---:|---:|---:|---:|---:|
| 1:100 | 0 | gru | 1 | 0.2850 | 0.2175 | 0.2368 | 2694 |
| 1:100 | 0 | gru | 2 | 0.4067 | 0.3519 | 0.3716 | 2694 |
| 1:100 | 0 | gru | 5 | 0.5728 | 0.5620 | 0.5780 | 2694 |
| 1:100 | 0 | gru | 10 | 0.6658 | 0.6633 | 0.6759 | 2694 |
| 1:100 | 0 | gru | 20 | 0.7612 | 0.7676 | 0.7780 | 2694 |
| 1:100 | 0 | gru | 30 | 0.8111 | 0.8248 | 0.8341 | 2694 |
| 1:100 | 0 | gru | 60 | 0.8898 | 0.9098 | 0.9150 | 2694 |
| 1:100 | 0 | gru | 120 | 0.9371 | 0.9566 | 0.9595 | 2694 |
| 1:100 | 0 | gru | 240 | 0.9739 | 0.9792 | 0.9822 | 2694 |
| 1:100 | 1 | gru | 1 | 0.2844 | 0.2171 | 0.2368 | 2694 |
| 1:100 | 1 | gru | 2 | 0.4046 | 0.3504 | 0.3716 | 2694 |
| 1:100 | 1 | gru | 5 | 0.5664 | 0.5594 | 0.5780 | 2694 |
| 1:100 | 1 | gru | 10 | 0.6689 | 0.6663 | 0.6759 | 2694 |
| 1:100 | 1 | gru | 20 | 0.7597 | 0.7699 | 0.7780 | 2694 |
| 1:100 | 1 | gru | 30 | 0.8044 | 0.8244 | 0.8341 | 2694 |
| 1:100 | 1 | gru | 60 | 0.8865 | 0.9094 | 0.9150 | 2694 |
| 1:100 | 1 | gru | 120 | 0.9373 | 0.9573 | 0.9595 | 2694 |
| 1:100 | 1 | gru | 240 | 0.9715 | 0.9766 | 0.9822 | 2694 |
| 1:100 | 2 | gru | 1 | 0.2856 | 0.2183 | 0.2368 | 2694 |
| 1:100 | 2 | gru | 2 | 0.4081 | 0.3530 | 0.3716 | 2694 |
| 1:100 | 2 | gru | 5 | 0.5681 | 0.5601 | 0.5780 | 2694 |
| 1:100 | 2 | gru | 10 | 0.6673 | 0.6648 | 0.6759 | 2694 |
| 1:100 | 2 | gru | 20 | 0.7589 | 0.7691 | 0.7780 | 2694 |
| 1:100 | 2 | gru | 30 | 0.8056 | 0.8248 | 0.8341 | 2694 |
| 1:100 | 2 | gru | 60 | 0.8872 | 0.9102 | 0.9150 | 2694 |
| 1:100 | 2 | gru | 120 | 0.9382 | 0.9573 | 0.9595 | 2694 |
| 1:100 | 2 | gru | 240 | 0.9757 | 0.9796 | 0.9822 | 2694 |

## Adaptive stopping (seed-mean per p)

### Rate 1:100

| seed | p | macro_f1 | accuracy | mean time | median time | undecided |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.5 | 0.9343 | 0.9399 | 20.482 | 4.000 | 0.018 |
| 0 | 0.7 | 0.9461 | 0.9499 | 20.763 | 4.000 | 0.018 |
| 0 | 0.8 | 0.9552 | 0.9592 | 21.053 | 4.000 | 0.018 |
| 0 | 0.9 | 0.9699 | 0.9725 | 22.072 | 5.000 | 0.019 |
| 0 | 0.95 | 0.9728 | 0.9781 | 25.244 | 6.000 | 0.023 |
| 0 | 0.99 | 0.9739 | 0.9792 | 35.821 | 12.000 | 0.058 |
| 1 | 0.5 | 0.9312 | 0.9443 | 20.782 | 4.000 | 0.019 |
| 1 | 0.7 | 0.9667 | 0.9707 | 21.982 | 5.000 | 0.019 |
| 1 | 0.8 | 0.9741 | 0.9766 | 23.129 | 6.000 | 0.021 |
| 1 | 0.9 | 0.9792 | 0.9800 | 26.115 | 8.000 | 0.026 |
| 1 | 0.95 | 0.9800 | 0.9807 | 33.448 | 10.000 | 0.066 |
| 1 | 0.99 | 0.9807 | 0.9814 | 47.461 | 17.000 | 0.076 |
| 2 | 0.5 | 0.9341 | 0.9414 | 20.582 | 4.000 | 0.018 |
| 2 | 0.7 | 0.9498 | 0.9547 | 20.889 | 4.000 | 0.018 |
| 2 | 0.8 | 0.9618 | 0.9640 | 21.499 | 5.000 | 0.018 |
| 2 | 0.9 | 0.9772 | 0.9781 | 23.249 | 6.000 | 0.019 |
| 2 | 0.95 | 0.9795 | 0.9803 | 25.290 | 8.000 | 0.022 |
| 2 | 0.99 | 0.9811 | 0.9818 | 40.282 | 14.000 | 0.075 |


## Matched mean time (GRU adaptive vs SPRT at the GRU mean time)

For every rate and p, the SPRT macro-F1 and accuracy are read at the GRU's seed-mean time (log-t interpolation on the SPRT threshold curve; `clamped` marks a time outside the SPRT curve, where the endpoint value is reported). `delta` = GRU minus SPRT.

| rate | p | GRU m (min) | GRU F1 | GRU acc | SPRT F1 @ m | SPRT acc @ m | delta F1 | delta acc | clamped |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1:100 | 0.5 | 20.615 | 0.9332 | 0.9418 | 0.9447 | 0.9555 | -0.0115 | -0.0136 | False |
| 1:100 | 0.7 | 21.211 | 0.9542 | 0.9584 | 0.9553 | 0.9648 | -0.0011 | -0.0064 | False |
| 1:100 | 0.8 | 21.893 | 0.9637 | 0.9666 | 0.9603 | 0.9685 | 0.0034 | -0.0019 | False |
| 1:100 | 0.9 | 23.812 | 0.9754 | 0.9769 | 0.9702 | 0.9760 | 0.0052 | 0.0009 | False |
| 1:100 | 0.95 | 27.994 | 0.9774 | 0.9797 | 0.9701 | 0.9766 | 0.0074 | 0.0031 | False |
| 1:100 | 0.99 | 41.188 | 0.9785 | 0.9808 | 0.9667 | 0.9768 | 0.0118 | 0.0041 | False |

## Wilcoxon signed-rank (per-device recall, paired over devices, seed-mean)

`k/n` counts the devices with a strictly positive difference `a - b`; `n_tied` the exact ties.  `fixed` rows compare GRU at a budget with Task L fixed and with the best Task L accumulator at the same budget.  `matched_time` compares GRU adaptive (at the p whose mean time is closest to 30 min) with SPRT at the GRU mean time (per-device SPRT recall interpolated on log t).

| section | rate | t | method_a | method_b | n_devices | k/n | n_tied | statistic | p_value | median_diff |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|
| fixed | 1:100 | 5 | gru | fixed | 12 | 3/12 | 3 | 6.000 | 0.0547 | -0.0012 |
| fixed | 1:100 | 5 | gru | bayes | 12 | 4/12 | 3 | 10.000 | 0.1641 | 0.0000 |
| fixed | 1:100 | 10 | gru | fixed | 12 | 2/12 | 6 | 3.000 | 0.1562 | 0.0000 |
| fixed | 1:100 | 10 | gru | bayes | 12 | 2/12 | 6 | 7.000 | 0.5625 | 0.0000 |
| fixed | 1:100 | 30 | gru | fixed | 12 | 4/12 | 5 | 12.000 | 0.8125 | 0.0000 |
| fixed | 1:100 | 30 | gru | bayes | 12 | 4/12 | 5 | 12.000 | 0.8125 | 0.0000 |
| fixed | 1:100 | 60 | gru | fixed | 12 | 2/12 | 7 | 6.500 | 0.8750 | 0.0000 |
| fixed | 1:100 | 60 | gru | bayes | 12 | 2/12 | 7 | 6.500 | 0.8750 | 0.0000 |
| matched_time | 1:100 | 27.9939 | gru@0.95 | sprt@matched | 12 | 4/12 | 5 | 13.000 | 0.9375 | 0.0000 |
