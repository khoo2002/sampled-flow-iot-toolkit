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
| 0 | 44.3 | 95.3 | 10000 | 18636 |
| 1 | 41.1 | 77.6 | 10000 | 18636 |
| 2 | 41.4 | 106.6 | 10000 | 18636 |

## Training (last rows per seed)

| seed | epoch | train_loss | val_loss |
|---:|---:|---:|---:|
| 0 | 10 | 0.0314 | 0.0474 |
| 0 | 11 | 0.0298 | 0.0475 |
| 0 | 12 | 0.0272 | 0.0614 |
| 0 | 13 | 0.0250 | 0.0539 |
| 0 | 14 | 0.0240 | 0.0531 |
| 1 | 10 | 0.0344 | 0.0669 |
| 1 | 11 | 0.0374 | 0.0732 |
| 1 | 12 | 0.0296 | 0.0750 |
| 1 | 13 | 0.0266 | 0.0739 |
| 1 | 14 | 0.0282 | 0.0821 |
| 2 | 20 | 0.0210 | 0.0463 |
| 2 | 21 | 0.0219 | 0.0573 |
| 2 | 22 | 0.0213 | 0.0544 |
| 2 | 23 | 0.0198 | 0.0605 |
| 2 | 24 | 0.0203 | 0.0823 |

## Summary: GRU vs Task L (seed-mean macro-F1, compare budgets)

### Rate 1:100 (best Task L accumulator = ewma)

| t | GRU F1 | fixed F1 | best F1 | GRU - best |
|---:|---:|---:|---:|---:|
| 5 | 0.4529 | 0.4573 | 0.4556 | -0.0027 |
| 10 | 0.5597 | 0.5642 | 0.5649 | -0.0052 |
| 30 | 0.7254 | 0.7324 | 0.7319 | -0.0066 |
| 60 | 0.8234 | 0.8259 | 0.8255 | -0.0021 |

## Summary CSV (all rows)

| rate | seed | method | t | macro_f1 | accuracy | coverage | n_episodes |
|---:|---:|---|---:|---:|---:|---:|---:|
| 1:100 | 0 | gru | 1 | 0.1815 | 0.1206 | 0.1295 | 2694 |
| 1:100 | 0 | gru | 2 | 0.2941 | 0.2216 | 0.2342 | 2694 |
| 1:100 | 0 | gru | 5 | 0.4556 | 0.4098 | 0.4298 | 2694 |
| 1:100 | 0 | gru | 10 | 0.5594 | 0.5397 | 0.5549 | 2694 |
| 1:100 | 0 | gru | 20 | 0.6666 | 0.6630 | 0.6752 | 2694 |
| 1:100 | 0 | gru | 30 | 0.7288 | 0.7335 | 0.7468 | 2694 |
| 1:100 | 0 | gru | 60 | 0.8280 | 0.8515 | 0.8641 | 2694 |
| 1:100 | 0 | gru | 120 | 0.9100 | 0.9399 | 0.9428 | 2694 |
| 1:100 | 0 | gru | 240 | 0.9590 | 0.9673 | 0.9677 | 2694 |
| 1:100 | 1 | gru | 1 | 0.1790 | 0.1188 | 0.1295 | 2694 |
| 1:100 | 1 | gru | 2 | 0.2928 | 0.2205 | 0.2342 | 2694 |
| 1:100 | 1 | gru | 5 | 0.4500 | 0.4072 | 0.4298 | 2694 |
| 1:100 | 1 | gru | 10 | 0.5583 | 0.5401 | 0.5549 | 2694 |
| 1:100 | 1 | gru | 20 | 0.6650 | 0.6637 | 0.6752 | 2694 |
| 1:100 | 1 | gru | 30 | 0.7211 | 0.7357 | 0.7468 | 2694 |
| 1:100 | 1 | gru | 60 | 0.7965 | 0.8500 | 0.8641 | 2694 |
| 1:100 | 1 | gru | 120 | 0.8618 | 0.9287 | 0.9428 | 2694 |
| 1:100 | 1 | gru | 240 | 0.8931 | 0.9458 | 0.9677 | 2694 |
| 1:100 | 2 | gru | 1 | 0.1807 | 0.1199 | 0.1295 | 2694 |
| 1:100 | 2 | gru | 2 | 0.2933 | 0.2209 | 0.2342 | 2694 |
| 1:100 | 2 | gru | 5 | 0.4531 | 0.4072 | 0.4298 | 2694 |
| 1:100 | 2 | gru | 10 | 0.5614 | 0.5405 | 0.5549 | 2694 |
| 1:100 | 2 | gru | 20 | 0.6689 | 0.6630 | 0.6752 | 2694 |
| 1:100 | 2 | gru | 30 | 0.7262 | 0.7350 | 0.7468 | 2694 |
| 1:100 | 2 | gru | 60 | 0.8458 | 0.8601 | 0.8641 | 2694 |
| 1:100 | 2 | gru | 120 | 0.9149 | 0.9417 | 0.9428 | 2694 |
| 1:100 | 2 | gru | 240 | 0.9548 | 0.9655 | 0.9677 | 2694 |

## Adaptive stopping (seed-mean per p)

### Rate 1:100

| seed | p | macro_f1 | accuracy | mean time | median time | undecided |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.5 | 0.8786 | 0.9161 | 29.620 | 8.000 | 0.032 |
| 0 | 0.7 | 0.8966 | 0.9310 | 30.298 | 8.000 | 0.033 |
| 0 | 0.8 | 0.9356 | 0.9510 | 31.511 | 9.000 | 0.038 |
| 0 | 0.9 | 0.9501 | 0.9599 | 33.551 | 10.000 | 0.042 |
| 0 | 0.95 | 0.9568 | 0.9651 | 37.076 | 12.000 | 0.050 |
| 0 | 0.99 | 0.9582 | 0.9666 | 47.076 | 21.000 | 0.069 |
| 1 | 0.5 | 0.8090 | 0.8968 | 29.604 | 8.000 | 0.033 |
| 1 | 0.7 | 0.8680 | 0.9224 | 32.262 | 8.000 | 0.047 |
| 1 | 0.8 | 0.8735 | 0.9291 | 32.926 | 8.000 | 0.052 |
| 1 | 0.9 | 0.8843 | 0.9369 | 34.365 | 10.000 | 0.053 |
| 1 | 0.95 | 0.8884 | 0.9406 | 36.742 | 12.000 | 0.062 |
| 1 | 0.99 | 0.8921 | 0.9447 | 49.655 | 20.000 | 0.068 |
| 2 | 0.5 | 0.8440 | 0.9057 | 29.559 | 8.000 | 0.032 |
| 2 | 0.7 | 0.8682 | 0.9220 | 30.391 | 8.000 | 0.034 |
| 2 | 0.8 | 0.9226 | 0.9402 | 30.765 | 8.000 | 0.035 |
| 2 | 0.9 | 0.9442 | 0.9540 | 31.293 | 9.000 | 0.036 |
| 2 | 0.95 | 0.9483 | 0.9569 | 32.287 | 10.000 | 0.037 |
| 2 | 0.99 | 0.9526 | 0.9633 | 37.872 | 13.000 | 0.055 |


## Matched mean time (GRU adaptive vs SPRT at the GRU mean time)

For every rate and p, the SPRT macro-F1 and accuracy are read at the GRU's seed-mean time (log-t interpolation on the SPRT threshold curve; `clamped` marks a time outside the SPRT curve, where the endpoint value is reported). `delta` = GRU minus SPRT.

| rate | p | GRU m (min) | GRU F1 | GRU acc | SPRT F1 @ m | SPRT acc @ m | delta F1 | delta acc | clamped |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1:100 | 0.5 | 29.594 | 0.8439 | 0.9062 | 0.8934 | 0.9277 | -0.0495 | -0.0214 | False |
| 1:100 | 0.7 | 30.984 | 0.8776 | 0.9251 | 0.9128 | 0.9434 | -0.0352 | -0.0182 | False |
| 1:100 | 0.8 | 31.734 | 0.9106 | 0.9401 | 0.9191 | 0.9470 | -0.0085 | -0.0069 | False |
| 1:100 | 0.9 | 33.070 | 0.9262 | 0.9503 | 0.9189 | 0.9476 | 0.0073 | 0.0026 | False |
| 1:100 | 0.95 | 35.368 | 0.9312 | 0.9542 | 0.9185 | 0.9487 | 0.0126 | 0.0055 | False |
| 1:100 | 0.99 | 44.868 | 0.9343 | 0.9582 | 0.9220 | 0.9528 | 0.0123 | 0.0054 | False |

## Wilcoxon signed-rank (per-device recall, paired over devices, seed-mean)

`k/n` counts the devices with a strictly positive difference `a - b`; `n_tied` the exact ties.  `fixed` rows compare GRU at a budget with Task L fixed and with the best Task L accumulator at the same budget.  `matched_time` compares GRU adaptive (at the p whose mean time is closest to 30 min) with SPRT at the GRU mean time (per-device SPRT recall interpolated on log t).

| section | rate | t | method_a | method_b | n_devices | k/n | n_tied | statistic | p_value | median_diff |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|
| fixed | 1:100 | 5 | gru | fixed | 12 | 6/12 | 3 | 21.000 | 0.8906 | 0.0000 |
| fixed | 1:100 | 5 | gru | ewma | 12 | 6/12 | 3 | 19.000 | 0.7344 | 0.0000 |
| fixed | 1:100 | 10 | gru | fixed | 12 | 6/12 | 1 | 30.000 | 0.8242 | 0.0000 |
| fixed | 1:100 | 10 | gru | ewma | 12 | 4/12 | 1 | 14.000 | 0.0967 | -0.0013 |
| fixed | 1:100 | 30 | gru | fixed | 12 | 2/12 | 4 | 11.000 | 0.3828 | -0.0006 |
| fixed | 1:100 | 30 | gru | ewma | 12 | 2/12 | 4 | 12.000 | 0.4609 | -0.0006 |
| fixed | 1:100 | 60 | gru | fixed | 12 | 3/12 | 5 | 13.000 | 0.9375 | 0.0000 |
| fixed | 1:100 | 60 | gru | ewma | 12 | 4/12 | 6 | 9.000 | 0.8438 | 0.0000 |
| matched_time | 1:100 | 29.5944 | gru@0.5 | sprt@matched | 12 | 2/12 | 3 | 8.000 | 0.0977 | -0.0006 |
