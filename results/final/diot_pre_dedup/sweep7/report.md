# Window-length sweep report (Task K-b)

## Method

- **Universe.** Every rate is scored on the fixed 1:1 reference universe of its (horizon, window length): one row per device x window. A window with no prediction is labelled `none` and counts as a miss for its device.
- **Group.** A group is `(model, horizon, T, device_set)`. The rows are restricted with `in_per_horizon` (the devices found in that horizon week) or `in_core` (the devices present in every week); the classes are the devices still present after the restriction. `none` is never a class.
- **F1.** Macro-F1 over the group's classes, `missed = wrong`.
- **Coverage.** Share of the group's windows with `pred != none`.
- **Covered F1.** Macro-F1 over the covered windows only, same classes (0 when none is covered).
- **F1 (filled).** Macro-F1 after replacing every `none` with the window's true device, so only misclassification errors remain.
- **F1 (masked).** Macro-F1 of the 1:1 predictions after labelling `none` every window the rate's prediction leaves empty: the coverage loss measured with the 1:1 classifier, with its errors left in place.
- **Decomposition.** The gap `gap = F1(1:1) - F1(rate)` splits into an empty-window loss and a misclassification loss. The two effects interact, so the split depends on the order in which they are removed and both orders are reported. Order A fills the empty windows with their true device first: `loss_misclass_A = F1(1:1) - F1_fill(rate)` and `loss_empty_A = F1_fill(rate) - F1(rate)`. Order B removes the coverage first, using the 1:1 classifier: `loss_empty_B = F1(1:1) - F1_mask(rate)` and `loss_misclass_B = F1_mask(rate) - F1(rate)`. `F1_fill` gives the empty windows their true device for free, so `loss_misclass_A` can go clearly negative. Order B can dip slightly below 0 under macro-F1 (masking a wrong 1:1 prediction also removes a false positive), but on this data only by a few thousandths, and it reads as a coverage loss followed by an extra misclassification loss. Order B is the main one by meaning: `loss_empty` is the loss caused by **emptiness with the classifier held fixed** -- the 1:1 classifier's own predictions, with the windows the sampled rate leaves empty set to `none` -- and the rest (`loss_misclass`) is the extra misclassification of the sampled-rate classifier. The reported `loss_empty` and `loss_misclass` are **order B**; order A and the Shapley average `(A + B) / 2` (`_S` columns in summary.csv) are kept as sensitivity values. Every order satisfies `gap = loss_empty + loss_misclass` exactly. At 1:1 coverage is 1 and every loss is 0.
- **Bootstrap.** B = 1000 device-stratified resamples per group (seed 0), drawn once and reused for every rate and seed of the group (paired). Point estimates are means over seeds; the CI is the 2.5 / 97.5 percentile of the per-resample seed-averaged metric.

## (a) Main model, per_horizon, main horizon

`random_forest`, `7day`, per-horizon device set. One row per (T, rate).

| T (min) | rate | F1 [95% CI] | coverage [95% CI] | covered F1 | gap | loss_empty | loss_misclass |
|---|---|---|---|---|---|---|---|
| 1 | 1:1 | 0.902 [0.887, 0.919] | 1.000 [1.000, 1.000] | 0.9025 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| 1 | 1:10 | 0.744 [0.713, 0.778] | 0.821 [0.814, 0.828] | 0.8906 | 0.158 [0.121, 0.195] | 0.116 [0.098, 0.135] | 0.042 [0.015, 0.071] |
| 1 | 1:100 | 0.393 [0.369, 0.414] | 0.359 [0.351, 0.368] | 0.7518 | 0.510 [0.485, 0.540] | 0.414 [0.391, 0.441] | 0.096 [0.081, 0.110] |
| 1 | 1:1000 | 0.094 [0.081, 0.105] | 0.063 [0.058, 0.068] | 0.6087 | 0.809 [0.790, 0.831] | 0.750 [0.712, 0.793] | 0.059 [0.022, 0.093] |
| 2 | 1:1 | 0.907 [0.889, 0.926] | 1.000 [1.000, 1.000] | 0.9069 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| 2 | 1:10 | 0.868 [0.839, 0.891] | 0.881 [0.874, 0.887] | 0.9644 | 0.038 [0.010, 0.077] | 0.064 [0.047, 0.085] | -0.026 [-0.048, 0.001] |
| 2 | 1:100 | 0.476 [0.451, 0.499] | 0.496 [0.485, 0.506] | 0.7689 | 0.431 [0.400, 0.464] | 0.343 [0.319, 0.374] | 0.087 [0.069, 0.105] |
| 2 | 1:1000 | 0.137 [0.124, 0.150] | 0.108 [0.101, 0.115] | 0.6216 | 0.769 [0.747, 0.793] | 0.697 [0.658, 0.749] | 0.073 [0.027, 0.109] |
| 5 | 1:1 | 0.940 [0.921, 0.962] | 1.000 [1.000, 1.000] | 0.9399 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| 5 | 1:10 | 0.925 [0.902, 0.942] | 0.888 [0.880, 0.896] | 0.9791 | 0.015 [-0.010, 0.046] | 0.049 [0.039, 0.064] | -0.034 [-0.057, -0.005] |
| 5 | 1:100 | 0.623 [0.591, 0.654] | 0.632 [0.621, 0.643] | 0.8367 | 0.317 [0.284, 0.357] | 0.276 [0.256, 0.302] | 0.041 [0.013, 0.070] |
| 5 | 1:1000 | 0.230 [0.215, 0.242] | 0.200 [0.189, 0.212] | 0.6598 | 0.710 [0.687, 0.738] | 0.622 [0.584, 0.676] | 0.088 [0.041, 0.130] |
| 10 | 1:1 | 0.963 [0.950, 0.978] | 1.000 [1.000, 1.000] | 0.9631 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| 10 | 1:10 | 0.960 [0.931, 0.977] | 0.949 [0.941, 0.956] | 0.9801 | 0.003 [-0.019, 0.039] | 0.019 [0.015, 0.022] | -0.016 [-0.037, 0.019] |
| 10 | 1:100 | 0.734 [0.694, 0.764] | 0.730 [0.716, 0.744] | 0.8723 | 0.229 [0.196, 0.273] | 0.206 [0.186, 0.236] | 0.023 [-0.004, 0.059] |
| 10 | 1:1000 | 0.330 [0.316, 0.343] | 0.330 [0.315, 0.345] | 0.6769 | 0.633 [0.614, 0.655] | 0.514 [0.472, 0.578] | 0.119 [0.058, 0.161] |
| 30 | 1:1 | 0.999 [0.996, 1.000] | 1.000 [1.000, 1.000] | 0.9986 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| 30 | 1:10 | 0.978 [0.945, 0.995] | 0.995 [0.990, 0.999] | 0.9797 | 0.021 [0.004, 0.052] | 0.002 [0.000, 0.004] | 0.019 [0.002, 0.049] |
| 30 | 1:100 | 0.885 [0.836, 0.921] | 0.884 [0.865, 0.903] | 0.9711 | 0.113 [0.077, 0.162] | 0.087 [0.059, 0.127] | 0.026 [0.005, 0.062] |
| 30 | 1:1000 | 0.487 [0.463, 0.506] | 0.551 [0.525, 0.573] | 0.7136 | 0.511 [0.493, 0.536] | 0.393 [0.350, 0.463] | 0.119 [0.056, 0.162] |
| 60 | 1:1 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.0000 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| 60 | 1:10 | 0.978 [0.945, 0.996] | 0.998 [0.993, 1.000] | 0.9787 | 0.022 [0.004, 0.055] | 0.001 [0.000, 0.003] | 0.021 [0.004, 0.055] |
| 60 | 1:100 | 0.953 [0.907, 0.981] | 0.961 [0.944, 0.977] | 0.9850 | 0.047 [0.019, 0.093] | 0.032 [0.015, 0.059] | 0.015 [0.000, 0.056] |
| 60 | 1:1000 | 0.612 [0.573, 0.645] | 0.671 [0.641, 0.706] | 0.8225 | 0.388 [0.355, 0.427] | 0.286 [0.232, 0.363] | 0.103 [0.032, 0.143] |

## (b) Heatmap numbers (per_horizon, T = 10 min)

### random forest

| horizon | 1:1 | 1:10 | 1:100 | 1:1000 |
|---|---|---|---|---|
| 7day | 0.963 [0.950, 0.978] | 0.960 [0.931, 0.977] | 0.734 [0.694, 0.764] | 0.330 [0.316, 0.343] |

## (c) Core device set (main model)

## (d) Per-device table

`random_forest`, `7day`, T = 10 min, rate 1:100, per-horizon device set. F1 is the one-vs-rest F1 of the device's class.

| device | n_windows | F1 [95% CI] | recall | coverage |
|---|---|---|---|---|
| EchoDot4 | 175 | 0.956 [0.936, 0.974] | 0.9886 | 1.0000 |
| EchoShow8 | 289 | 0.983 [0.973, 0.991] | 0.9875 | 1.0000 |
| HPEnvyPrinter | 289 | 0.882 [0.853, 0.909] | 0.7889 | 0.8062 |
| NetatmoIndoorCamera | 289 | 0.988 [0.977, 0.997] | 0.9792 | 0.9862 |
| NetatmoWeatherStation | 10 | 0.000 [0.000, 0.000] | 0.0000 | 0.0000 |
| PerfkMotionSensor | 7 | 0.769 [0.500, 1.000] | 0.7143 | 0.7143 |
| PixStarPhotoFrame | 241 | 0.591 [0.526, 0.650] | 0.4232 | 0.4274 |
| RingDoorbell | 289 | 0.309 [0.243, 0.370] | 0.1834 | 0.1938 |
| SamsungPanTiltCamera | 55 | 0.991 [0.973, 1.000] | 1.0000 | 1.0000 |
| SamsungSmartMonitorM80B | 4 | 0.750 [0.333, 1.000] | 0.7500 | 1.0000 |
| TapoPanTiltCamera | 279 | 0.589 [0.530, 0.642] | 0.4208 | 0.4624 |
| TopersunSmartPlug | 272 | 1.000 [1.000, 1.000] | 1.0000 | 1.0000 |

## (e) Figures

![f1_vs_T](sweep_f1_vs_T.png)

![decomposition](sweep_decomposition.png)

![heatmap](sweep_heatmap.png)

## Appendix: other decomposition orders

Order B is the main decomposition in (a) and (c) (the loss caused by emptiness with the 1:1 classifier held fixed, then the extra misclassification of the sampled-rate classifier). This appendix reports the other two orders for `random_forest` at `7day` (per-horizon device set): order A (`loss_empty_A`, `loss_misclass_A`, the empty windows filled with their true device first) and the Shapley average `(A + B) / 2` (`_S`).

| T (min) | rate | loss_empty_A | loss_misclass_A | loss_empty_S (Shapley) | loss_misclass_S (Shapley) |
|---|---|---|---|---|---|
| 1 | 1:1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 1 | 1:10 | 0.1796 | -0.0214 | 0.1478 | 0.0104 |
| 1 | 1:100 | 0.4994 | 0.0101 | 0.4567 | 0.0529 |
| 1 | 1:1000 | 0.8469 | -0.0382 | 0.7985 | 0.0103 |
| 2 | 1:1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 2 | 1:10 | 0.1005 | -0.0620 | 0.0823 | -0.0439 |
| 2 | 1:100 | 0.4163 | 0.0142 | 0.3798 | 0.0508 |
| 2 | 1:1000 | 0.7890 | -0.0196 | 0.7429 | 0.0266 |
| 5 | 1:1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 5 | 1:10 | 0.0542 | -0.0395 | 0.0517 | -0.0370 |
| 5 | 1:100 | 0.3117 | 0.0051 | 0.2936 | 0.0232 |
| 5 | 1:1000 | 0.6779 | 0.0323 | 0.6501 | 0.0601 |
| 10 | 1:1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 10 | 1:10 | 0.0197 | -0.0170 | 0.0192 | -0.0165 |
| 10 | 1:100 | 0.2294 | -0.0004 | 0.2178 | 0.0112 |
| 10 | 1:1000 | 0.5674 | 0.0655 | 0.5408 | 0.0921 |
| 30 | 1:1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 30 | 1:10 | 0.0017 | 0.0189 | 0.0017 | 0.0189 |
| 30 | 1:100 | 0.0892 | 0.0239 | 0.0883 | 0.0249 |
| 30 | 1:1000 | 0.4321 | 0.0794 | 0.4125 | 0.0990 |
| 60 | 1:1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 60 | 1:10 | 0.0009 | 0.0213 | 0.0009 | 0.0213 |
| 60 | 1:100 | 0.0317 | 0.0150 | 0.0317 | 0.0150 |
| 60 | 1:1000 | 0.3286 | 0.0596 | 0.3071 | 0.0811 |

