# Window-length sweep report (Task K-b)

## Method

- **Universe.** Every rate is scored on the fixed 1:1 reference universe of its (horizon, window length): one row per device x window. A window with no prediction is labelled `none` and counts as a miss for its device.
- **Group.** A group is `(model, horizon, T, device_set)`. The rows are restricted with `in_per_horizon` (the devices found in that horizon week) or `in_core` (the devices present in every week); the classes are the devices still present after the restriction. `none` is never a class.
- **F1.** Macro-F1 over the group's classes, `missed = wrong`.
- **Coverage.** Share of the group's windows with `pred != none`.
- **Covered F1.** Macro-F1 over the covered windows only, same classes (0 when none is covered).
- **F1 (filled).** Macro-F1 after replacing every `none` with the 1:1 prediction of the same window, so only the sampled-rate classifier's own errors remain.
- **F1 (masked).** Macro-F1 of the 1:1 predictions after labelling `none` every window the rate's prediction leaves empty: the coverage loss measured with the 1:1 classifier, with its errors left in place.
- **Decomposition.** The gap `gap = F1(1:1) - F1(rate)` splits into an empty-window loss and a misclassification loss. The two effects interact, so the split depends on the order in which they are removed and both orders are reported. Order A fills the empty windows with the 1:1 predictions first: `loss_misclass_A = F1(1:1) - F1_fill(rate)` and `loss_empty_A = F1_fill(rate) - F1(rate)`. Order B removes the coverage first, using the 1:1 classifier: `loss_empty_B = F1(1:1) - F1_mask(rate)` and `loss_misclass_B = F1_mask(rate) - F1(rate)`. Before the Deep Review `F1_fill` used the true device, which handed the empty windows a perfect answer; the 1:1 fill does not. Order B can dip slightly below 0 under macro-F1 (masking a wrong 1:1 prediction also removes a false positive), but on this data only by a few thousandths, and it reads as a coverage loss followed by an extra misclassification loss. Order B is the main one by meaning: `loss_empty` is the loss caused by **emptiness with the classifier held fixed** -- the 1:1 classifier's own predictions, with the windows the sampled rate leaves empty set to `none` -- and the rest (`loss_misclass`) is the extra misclassification of the sampled-rate classifier. The reported `loss_empty` and `loss_misclass` are **order B**; order A and the Shapley average `(A + B) / 2` (`_S` columns in summary.csv) are kept as sensitivity values. Every order satisfies `gap = loss_empty + loss_misclass` exactly. At 1:1 coverage is 1 and every loss is 0.
- **Bootstrap.** B = 1000 device-stratified resamples per group (seed 0), drawn once and reused for every rate and seed of the group (paired). Point estimates are means over seeds; the CI is the 2.5 / 97.5 percentile of the per-resample seed-averaged metric.

## (a) Main model, per_horizon, main horizon

`random_forest`, `7day`, per-horizon device set. One row per (T, rate).

| T (min) | rate | F1 [95% CI] | coverage [95% CI] | covered F1 | gap | loss_empty | loss_misclass |
|---|---|---|---|---|---|---|---|
| 1 | 1:1 | 0.901 [0.885, 0.918] | 1.000 [1.000, 1.000] | 0.9006 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| 1 | 1:10 | 0.583 [0.547, 0.615] | 0.662 [0.654, 0.671] | 0.8347 | 0.317 [0.284, 0.358] | 0.214 [0.189, 0.245] | 0.103 [0.080, 0.127] |
| 1 | 1:100 | 0.236 [0.212, 0.259] | 0.214 [0.207, 0.222] | 0.7248 | 0.664 [0.639, 0.696] | 0.580 [0.547, 0.621] | 0.085 [0.056, 0.108] |
| 1 | 1:1000 | 0.037 [0.024, 0.053] | 0.028 [0.025, 0.032] | 0.4952 | 0.864 [0.843, 0.887] | 0.812 [0.775, 0.857] | 0.051 [0.017, 0.080] |
| 2 | 1:1 | 0.904 [0.887, 0.925] | 1.000 [1.000, 1.000] | 0.9045 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| 2 | 1:10 | 0.663 [0.624, 0.701] | 0.768 [0.759, 0.777] | 0.8645 | 0.242 [0.199, 0.285] | 0.165 [0.144, 0.187] | 0.077 [0.046, 0.108] |
| 2 | 1:100 | 0.325 [0.295, 0.351] | 0.318 [0.308, 0.328] | 0.7514 | 0.580 [0.548, 0.618] | 0.491 [0.459, 0.528] | 0.089 [0.066, 0.107] |
| 2 | 1:1000 | 0.056 [0.042, 0.075] | 0.048 [0.043, 0.053] | 0.5147 | 0.849 [0.823, 0.875] | 0.781 [0.739, 0.831] | 0.068 [0.026, 0.101] |
| 5 | 1:1 | 0.936 [0.917, 0.961] | 1.000 [1.000, 1.000] | 0.9364 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| 5 | 1:10 | 0.827 [0.786, 0.864] | 0.829 [0.821, 0.838] | 0.9253 | 0.110 [0.072, 0.155] | 0.091 [0.077, 0.111] | 0.018 [-0.017, 0.058] |
| 5 | 1:100 | 0.471 [0.436, 0.507] | 0.461 [0.449, 0.474] | 0.8584 | 0.466 [0.425, 0.508] | 0.393 [0.359, 0.437] | 0.072 [0.039, 0.105] |
| 5 | 1:1000 | 0.115 [0.093, 0.136] | 0.095 [0.086, 0.103] | 0.6120 | 0.822 [0.791, 0.855] | 0.732 [0.687, 0.796] | 0.090 [0.039, 0.125] |
| 10 | 1:1 | 0.959 [0.939, 0.979] | 1.000 [1.000, 1.000] | 0.9587 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| 10 | 1:10 | 0.915 [0.876, 0.943] | 0.906 [0.896, 0.915] | 0.9567 | 0.044 [0.016, 0.087] | 0.042 [0.036, 0.047] | 0.002 [-0.025, 0.044] |
| 10 | 1:100 | 0.613 [0.556, 0.655] | 0.596 [0.580, 0.611] | 0.9038 | 0.345 [0.298, 0.406] | 0.287 [0.250, 0.343] | 0.058 [0.023, 0.100] |
| 10 | 1:1000 | 0.188 [0.164, 0.216] | 0.166 [0.152, 0.179] | 0.6397 | 0.771 [0.738, 0.801] | 0.656 [0.612, 0.729] | 0.115 [0.056, 0.155] |
| 30 | 1:1 | 0.999 [0.997, 1.000] | 1.000 [1.000, 1.000] | 0.9989 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| 30 | 1:10 | 0.963 [0.920, 0.989] | 0.974 [0.964, 0.984] | 0.9727 | 0.036 [0.010, 0.079] | 0.010 [0.006, 0.015] | 0.026 [-0.001, 0.067] |
| 30 | 1:100 | 0.798 [0.722, 0.843] | 0.802 [0.777, 0.824] | 0.9521 | 0.201 [0.156, 0.277] | 0.159 [0.122, 0.222] | 0.042 [0.008, 0.096] |
| 30 | 1:1000 | 0.345 [0.313, 0.377] | 0.354 [0.329, 0.380] | 0.6819 | 0.654 [0.622, 0.686] | 0.534 [0.488, 0.602] | 0.120 [0.063, 0.164] |
| 60 | 1:1 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.0000 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| 60 | 1:10 | 0.969 [0.918, 0.996] | 0.993 [0.986, 1.000] | 0.9712 | 0.031 [0.004, 0.082] | 0.003 [0.000, 0.005] | 0.029 [0.000, 0.079] |
| 60 | 1:100 | 0.891 [0.825, 0.934] | 0.919 [0.894, 0.942] | 0.9606 | 0.109 [0.066, 0.175] | 0.074 [0.042, 0.127] | 0.035 [0.002, 0.089] |
| 60 | 1:1000 | 0.462 [0.410, 0.510] | 0.493 [0.461, 0.528] | 0.7948 | 0.538 [0.490, 0.590] | 0.421 [0.369, 0.492] | 0.117 [0.061, 0.165] |

## (b) Heatmap numbers (per_horizon, T = 10 min)

### random forest

| horizon | 1:1 | 1:10 | 1:100 | 1:1000 |
|---|---|---|---|---|
| 7day | 0.959 [0.939, 0.979] | 0.915 [0.876, 0.943] | 0.613 [0.556, 0.655] | 0.188 [0.164, 0.216] |

## (c) Core device set (main model)

## (d) Per-device table

`random_forest`, `7day`, T = 10 min, rate 1:100, per-horizon device set. F1 is the one-vs-rest F1 of the device's class.

| device | n_windows | F1 [95% CI] | recall | coverage |
|---|---|---|---|---|
| EchoDot4 | 175 | 0.901 [0.869, 0.926] | 0.9360 | 0.9657 |
| EchoShow8 | 289 | 0.929 [0.906, 0.949] | 0.9003 | 0.9862 |
| HPEnvyPrinter | 289 | 0.708 [0.657, 0.752] | 0.5502 | 0.5675 |
| NetatmoIndoorCamera | 289 | 0.821 [0.781, 0.859] | 0.7010 | 0.7093 |
| NetatmoWeatherStation | 10 | 0.333 [0.000, 0.667] | 0.2000 | 0.2000 |
| PerfkMotionSensor | 7 | 0.444 [0.000, 0.727] | 0.2857 | 0.4286 |
| PixStarPhotoFrame | 241 | 0.355 [0.279, 0.420] | 0.2158 | 0.2158 |
| RingDoorbell | 289 | 0.243 [0.182, 0.305] | 0.1384 | 0.1419 |
| SamsungPanTiltCamera | 55 | 0.991 [0.972, 1.000] | 0.9818 | 0.9818 |
| SamsungSmartMonitorM80B | 4 | 0.276 [0.000, 0.545] | 0.5000 | 0.7500 |
| TapoPanTiltCamera | 279 | 0.390 [0.325, 0.454] | 0.2423 | 0.2724 |
| TopersunSmartPlug | 272 | 0.970 [0.954, 0.983] | 0.9449 | 0.9449 |

## (e) Figures

![f1_vs_T](sweep_f1_vs_T.png)

![decomposition](sweep_decomposition.png)

![heatmap](sweep_heatmap.png)

## Appendix: other decomposition orders

Order B is the main decomposition in (a) and (c) (the loss caused by emptiness with the 1:1 classifier held fixed, then the extra misclassification of the sampled-rate classifier). This appendix reports the other two orders for `random_forest` at `7day` (per-horizon device set): order A (`loss_empty_A`, `loss_misclass_A`, the empty windows filled with the 1:1 predictions first) and the Shapley average `(A + B) / 2` (`_S`).

| T (min) | rate | loss_empty_A | loss_misclass_A | loss_empty_S (Shapley) | loss_misclass_S (Shapley) |
|---|---|---|---|---|---|
| 1 | 1:1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 1 | 1:10 | 0.2120 | 0.1054 | 0.2132 | 0.1042 |
| 1 | 1:100 | 0.5856 | 0.0787 | 0.5826 | 0.0818 |
| 1 | 1:1000 | 0.8210 | 0.0429 | 0.8167 | 0.0472 |
| 2 | 1:1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 2 | 1:10 | 0.1669 | 0.0746 | 0.1658 | 0.0758 |
| 2 | 1:100 | 0.5041 | 0.0755 | 0.4976 | 0.0820 |
| 2 | 1:1000 | 0.7988 | 0.0501 | 0.7897 | 0.0591 |
| 5 | 1:1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 5 | 1:10 | 0.0923 | 0.0173 | 0.0917 | 0.0179 |
| 5 | 1:100 | 0.4097 | 0.0559 | 0.4014 | 0.0642 |
| 5 | 1:1000 | 0.7573 | 0.0645 | 0.7446 | 0.0772 |
| 10 | 1:1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 10 | 1:10 | 0.0416 | 0.0023 | 0.0416 | 0.0023 |
| 10 | 1:100 | 0.3013 | 0.0439 | 0.2943 | 0.0510 |
| 10 | 1:1000 | 0.6916 | 0.0795 | 0.6738 | 0.0972 |
| 30 | 1:1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 30 | 1:10 | 0.0101 | 0.0262 | 0.0101 | 0.0262 |
| 30 | 1:100 | 0.1710 | 0.0296 | 0.1650 | 0.0356 |
| 30 | 1:1000 | 0.5559 | 0.0980 | 0.5449 | 0.1090 |
| 60 | 1:1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 60 | 1:10 | 0.0026 | 0.0288 | 0.0026 | 0.0288 |
| 60 | 1:100 | 0.0847 | 0.0242 | 0.0794 | 0.0296 |
| 60 | 1:1000 | 0.4500 | 0.0882 | 0.4355 | 0.1027 |

