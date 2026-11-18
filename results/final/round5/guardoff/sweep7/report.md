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
| 1 | 1:1 | 0.823 [0.818, 0.828] | 1.000 [1.000, 1.000] | 0.8230 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| 1 | 1:10 | 0.625 [0.593, 0.642] | 0.632 [0.626, 0.638] | 0.8608 | 0.198 [0.181, 0.230] | 0.189 [0.173, 0.220] | 0.009 [-0.001, 0.018] |
| 1 | 1:100 | 0.324 [0.291, 0.344] | 0.240 [0.234, 0.245] | 0.8471 | 0.499 [0.478, 0.531] | 0.480 [0.455, 0.514] | 0.019 [0.006, 0.037] |
| 1 | 1:1000 | 0.049 [0.041, 0.056] | 0.032 [0.029, 0.034] | 0.6647 | 0.774 [0.765, 0.783] | 0.742 [0.715, 0.774] | 0.032 [0.005, 0.061] |
| 2 | 1:1 | 0.902 [0.898, 0.908] | 1.000 [1.000, 1.000] | 0.9023 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| 2 | 1:10 | 0.737 [0.706, 0.756] | 0.792 [0.785, 0.798] | 0.8987 | 0.165 [0.146, 0.197] | 0.141 [0.123, 0.171] | 0.024 [0.009, 0.039] |
| 2 | 1:100 | 0.433 [0.402, 0.456] | 0.357 [0.350, 0.364] | 0.8718 | 0.469 [0.446, 0.502] | 0.439 [0.414, 0.475] | 0.030 [0.015, 0.048] |
| 2 | 1:1000 | 0.086 [0.077, 0.094] | 0.053 [0.049, 0.057] | 0.6992 | 0.816 [0.807, 0.827] | 0.779 [0.750, 0.812] | 0.037 [0.010, 0.066] |
| 5 | 1:1 | 0.948 [0.942, 0.956] | 1.000 [1.000, 1.000] | 0.9478 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| 5 | 1:10 | 0.848 [0.819, 0.871] | 0.892 [0.886, 0.898] | 0.9349 | 0.099 [0.078, 0.130] | 0.083 [0.068, 0.111] | 0.017 [0.001, 0.035] |
| 5 | 1:100 | 0.610 [0.577, 0.637] | 0.533 [0.523, 0.542] | 0.9125 | 0.338 [0.310, 0.373] | 0.302 [0.275, 0.341] | 0.035 [0.015, 0.060] |
| 5 | 1:1000 | 0.159 [0.147, 0.169] | 0.107 [0.100, 0.114] | 0.7178 | 0.789 [0.778, 0.803] | 0.739 [0.711, 0.776] | 0.050 [0.021, 0.079] |
| 10 | 1:1 | 0.975 [0.963, 0.992] | 1.000 [1.000, 1.000] | 0.9745 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| 10 | 1:10 | 0.903 [0.864, 0.928] | 0.934 [0.928, 0.941] | 0.9544 | 0.072 [0.045, 0.116] | 0.044 [0.028, 0.075] | 0.027 [0.003, 0.060] |
| 10 | 1:100 | 0.738 [0.700, 0.768] | 0.678 [0.667, 0.691] | 0.9464 | 0.237 [0.207, 0.278] | 0.206 [0.178, 0.250] | 0.031 [0.011, 0.055] |
| 10 | 1:1000 | 0.248 [0.234, 0.261] | 0.191 [0.179, 0.203] | 0.7274 | 0.727 [0.710, 0.749] | 0.663 [0.631, 0.704] | 0.064 [0.034, 0.094] |
| 30 | 1:1 | 0.999 [0.998, 1.000] | 1.000 [1.000, 1.000] | 0.9994 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| 30 | 1:10 | 0.973 [0.925, 0.995] | 0.994 [0.990, 0.998] | 0.9842 | 0.026 [0.004, 0.074] | 0.011 [0.001, 0.040] | 0.015 [0.001, 0.065] |
| 30 | 1:100 | 0.881 [0.833, 0.911] | 0.879 [0.866, 0.894] | 0.9692 | 0.118 [0.089, 0.166] | 0.090 [0.067, 0.141] | 0.028 [0.008, 0.060] |
| 30 | 1:1000 | 0.422 [0.400, 0.445] | 0.428 [0.403, 0.450] | 0.7487 | 0.577 [0.555, 0.600] | 0.490 [0.456, 0.530] | 0.087 [0.052, 0.118] |
| 60 | 1:1 | 0.999 [0.996, 1.000] | 1.000 [1.000, 1.000] | 0.9987 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| 60 | 1:10 | 0.975 [0.926, 0.998] | 0.996 [0.990, 1.000] | 0.9856 | 0.023 [0.001, 0.073] | 0.010 [0.000, 0.039] | 0.013 [0.000, 0.064] |
| 60 | 1:100 | 0.916 [0.869, 0.948] | 0.929 [0.915, 0.945] | 0.9729 | 0.082 [0.051, 0.130] | 0.058 [0.034, 0.107] | 0.024 [0.004, 0.059] |
| 60 | 1:1000 | 0.548 [0.514, 0.574] | 0.603 [0.575, 0.630] | 0.7637 | 0.451 [0.425, 0.485] | 0.356 [0.321, 0.399] | 0.095 [0.055, 0.129] |

## (b) Heatmap numbers (per_horizon, T = 10 min)

### random forest

| horizon | 1:1 | 1:10 | 1:100 | 1:1000 |
|---|---|---|---|---|
| 7day | 0.975 [0.963, 0.992] | 0.903 [0.864, 0.928] | 0.738 [0.700, 0.768] | 0.248 [0.234, 0.261] |

## (c) Core device set (main model)

## (d) Per-device table

`random_forest`, `7day`, T = 10 min, rate 1:100, per-horizon device set. F1 is the one-vs-rest F1 of the device's class.

| device | n_windows | F1 [95% CI] | recall | coverage |
|---|---|---|---|---|
| AmazonEcho | 289 | 0.941 [0.924, 0.959] | 0.9896 | 0.9896 |
| AwairAirQuality | 110 | 0.939 [0.903, 0.968] | 0.9091 | 0.9091 |
| BelkinWemoMotionSensor | 289 | 0.974 [0.960, 0.986] | 0.9689 | 0.9931 |
| BelkinWemoSwitch | 289 | 0.920 [0.895, 0.942] | 0.8824 | 0.9135 |
| HPPrinter | 289 | 0.565 [0.509, 0.618] | 0.4083 | 0.4152 |
| LiFXBulb | 289 | 0.653 [0.600, 0.701] | 0.4844 | 0.4879 |
| NestDropCam | 104 | 0.793 [0.722, 0.851] | 0.6635 | 0.6635 |
| NestProtect | 4 | 0.857 [0.400, 1.000] | 0.7500 | 0.7500 |
| NetatmoWeatherStation | 268 | 0.578 [0.519, 0.636] | 0.4067 | 0.4067 |
| NetatmoWelcome | 289 | 0.800 [0.763, 0.839] | 0.6782 | 0.7439 |
| PhilipsHue | 289 | 0.949 [0.929, 0.966] | 0.9114 | 0.9412 |
| SamsungCamera | 289 | 0.922 [0.897, 0.945] | 0.8547 | 0.9135 |
| SamsungSmartThings | 289 | 0.886 [0.855, 0.914] | 0.7958 | 0.7958 |
| TPLinkSmartPlug | 289 | 0.167 [0.112, 0.222] | 0.0913 | 0.1107 |
| TribySpeaker | 289 | 0.481 [0.421, 0.543] | 0.3170 | 0.3287 |
| WithingsSmartScale | 4 | 0.381 [0.000, 0.750] | 0.3000 | 0.5000 |

## (e) Figures

![f1_vs_T](sweep_f1_vs_T.png)

![decomposition](sweep_decomposition.png)

![heatmap](sweep_heatmap.png)

## Appendix: other decomposition orders

Order B is the main decomposition in (a) and (c) (the loss caused by emptiness with the 1:1 classifier held fixed, then the extra misclassification of the sampled-rate classifier). This appendix reports the other two orders for `random_forest` at `7day` (per-horizon device set): order A (`loss_empty_A`, `loss_misclass_A`, the empty windows filled with their true device first) and the Shapley average `(A + B) / 2` (`_S`).

| T (min) | rate | loss_empty_A | loss_misclass_A | loss_empty_S (Shapley) | loss_misclass_S (Shapley) |
|---|---|---|---|---|---|
| 1 | 1:1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 1 | 1:10 | 0.2728 | -0.0752 | 0.2309 | -0.0332 |
| 1 | 1:100 | 0.6242 | -0.1252 | 0.5521 | -0.0531 |
| 1 | 1:1000 | 0.9254 | -0.1515 | 0.8336 | -0.0598 |
| 2 | 1:1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 2 | 1:10 | 0.1752 | -0.0104 | 0.1582 | 0.0066 |
| 2 | 1:100 | 0.5049 | -0.0355 | 0.4722 | -0.0028 |
| 2 | 1:1000 | 0.8797 | -0.0632 | 0.8294 | -0.0129 |
| 5 | 1:1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 5 | 1:10 | 0.0914 | 0.0081 | 0.0871 | 0.0124 |
| 5 | 1:100 | 0.3395 | -0.0018 | 0.3209 | 0.0168 |
| 5 | 1:1000 | 0.7929 | -0.0037 | 0.7660 | 0.0232 |
| 10 | 1:1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 10 | 1:10 | 0.0539 | 0.0179 | 0.0492 | 0.0226 |
| 10 | 1:100 | 0.2320 | 0.0047 | 0.2190 | 0.0177 |
| 10 | 1:1000 | 0.6915 | 0.0354 | 0.6772 | 0.0497 |
| 30 | 1:1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 30 | 1:10 | 0.0113 | 0.0151 | 0.0113 | 0.0151 |
| 30 | 1:100 | 0.0980 | 0.0200 | 0.0942 | 0.0239 |
| 30 | 1:1000 | 0.4922 | 0.0850 | 0.4911 | 0.0862 |
| 60 | 1:1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 60 | 1:10 | 0.0102 | 0.0131 | 0.0102 | 0.0131 |
| 60 | 1:100 | 0.0662 | 0.0161 | 0.0620 | 0.0203 |
| 60 | 1:1000 | 0.3572 | 0.0937 | 0.3566 | 0.0943 |

