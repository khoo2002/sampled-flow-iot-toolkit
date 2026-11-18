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
| 1 | 1:1 | 0.805 [0.793, 0.818] | 1.000 [1.000, 1.000] | 0.8047 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| 1 | 1:10 | 0.608 [0.579, 0.627] | 0.641 [0.635, 0.647] | 0.7981 | 0.196 [0.175, 0.229] | 0.188 [0.167, 0.218] | 0.009 [-0.001, 0.019] |
| 1 | 1:100 | 0.312 [0.282, 0.333] | 0.243 [0.237, 0.249] | 0.7923 | 0.493 [0.468, 0.527] | 0.473 [0.446, 0.510] | 0.019 [0.007, 0.037] |
| 1 | 1:1000 | 0.041 [0.029, 0.059] | 0.031 [0.029, 0.034] | 0.6187 | 0.763 [0.744, 0.782] | 0.729 [0.693, 0.773] | 0.035 [0.006, 0.063] |
| 2 | 1:1 | 0.896 [0.885, 0.906] | 1.000 [1.000, 1.000] | 0.8964 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| 2 | 1:10 | 0.702 [0.673, 0.721] | 0.800 [0.793, 0.806] | 0.8361 | 0.194 [0.173, 0.224] | 0.171 [0.150, 0.200] | 0.023 [0.009, 0.039] |
| 2 | 1:100 | 0.422 [0.387, 0.447] | 0.360 [0.353, 0.368] | 0.8365 | 0.475 [0.449, 0.509] | 0.441 [0.409, 0.479] | 0.034 [0.017, 0.052] |
| 2 | 1:1000 | 0.079 [0.058, 0.099] | 0.051 [0.047, 0.055] | 0.6745 | 0.817 [0.798, 0.839] | 0.771 [0.736, 0.815] | 0.046 [0.014, 0.075] |
| 5 | 1:1 | 0.943 [0.932, 0.953] | 1.000 [1.000, 1.000] | 0.9434 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| 5 | 1:10 | 0.794 [0.763, 0.817] | 0.894 [0.887, 0.900] | 0.8722 | 0.149 [0.126, 0.181] | 0.132 [0.114, 0.163] | 0.017 [-0.000, 0.034] |
| 5 | 1:100 | 0.600 [0.562, 0.634] | 0.534 [0.525, 0.545] | 0.8934 | 0.343 [0.310, 0.382] | 0.301 [0.267, 0.341] | 0.042 [0.020, 0.064] |
| 5 | 1:1000 | 0.150 [0.131, 0.168] | 0.100 [0.093, 0.107] | 0.6994 | 0.794 [0.776, 0.815] | 0.733 [0.701, 0.774] | 0.061 [0.028, 0.091] |
| 10 | 1:1 | 0.971 [0.955, 0.988] | 1.000 [1.000, 1.000] | 0.9707 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| 10 | 1:10 | 0.850 [0.813, 0.878] | 0.939 [0.932, 0.946] | 0.8918 | 0.121 [0.091, 0.162] | 0.094 [0.073, 0.124] | 0.028 [0.005, 0.058] |
| 10 | 1:100 | 0.719 [0.670, 0.753] | 0.677 [0.665, 0.689] | 0.9376 | 0.252 [0.220, 0.302] | 0.218 [0.185, 0.272] | 0.033 [0.013, 0.061] |
| 10 | 1:1000 | 0.243 [0.226, 0.260] | 0.175 [0.164, 0.187] | 0.7163 | 0.728 [0.705, 0.754] | 0.656 [0.627, 0.697] | 0.071 [0.035, 0.102] |
| 30 | 1:1 | 0.995 [0.983, 1.000] | 1.000 [1.000, 1.000] | 0.9949 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| 30 | 1:10 | 0.911 [0.861, 0.934] | 0.990 [0.986, 0.993] | 0.9216 | 0.083 [0.059, 0.135] | 0.068 [0.049, 0.096] | 0.015 [0.001, 0.065] |
| 30 | 1:100 | 0.878 [0.831, 0.911] | 0.869 [0.855, 0.884] | 0.9657 | 0.117 [0.081, 0.165] | 0.090 [0.066, 0.138] | 0.027 [0.001, 0.062] |
| 30 | 1:1000 | 0.415 [0.389, 0.438] | 0.387 [0.363, 0.410] | 0.7416 | 0.580 [0.556, 0.608] | 0.490 [0.458, 0.530] | 0.090 [0.051, 0.121] |
| 60 | 1:1 | 0.994 [0.981, 1.000] | 1.000 [1.000, 1.000] | 0.9939 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| 60 | 1:10 | 0.913 [0.862, 0.936] | 0.983 [0.977, 0.988] | 0.9231 | 0.081 [0.056, 0.132] | 0.068 [0.052, 0.099] | 0.013 [0.000, 0.064] |
| 60 | 1:100 | 0.916 [0.869, 0.948] | 0.925 [0.908, 0.940] | 0.9729 | 0.078 [0.045, 0.124] | 0.058 [0.033, 0.103] | 0.020 [-0.005, 0.052] |
| 60 | 1:1000 | 0.545 [0.514, 0.571] | 0.579 [0.550, 0.608] | 0.7606 | 0.448 [0.421, 0.481] | 0.355 [0.323, 0.400] | 0.093 [0.051, 0.129] |

## (b) Heatmap numbers (per_horizon, T = 10 min)

### random forest

| horizon | 1:1 | 1:10 | 1:100 | 1:1000 |
|---|---|---|---|---|
| 7day | 0.971 [0.955, 0.988] | 0.850 [0.813, 0.878] | 0.719 [0.670, 0.753] | 0.243 [0.226, 0.260] |

## (c) Core device set (main model)

## (d) Per-device table

`random_forest`, `7day`, T = 10 min, rate 1:100, per-horizon device set. F1 is the one-vs-rest F1 of the device's class.

| device | n_windows | F1 [95% CI] | recall | coverage |
|---|---|---|---|---|
| AmazonEcho | 289 | 0.941 [0.921, 0.957] | 0.9896 | 0.9896 |
| AwairAirQuality | 89 | 0.930 [0.889, 0.966] | 0.8989 | 0.8989 |
| BelkinWemoMotionSensor | 289 | 0.974 [0.960, 0.986] | 0.9689 | 0.9931 |
| BelkinWemoSwitch | 289 | 0.920 [0.896, 0.941] | 0.8824 | 0.9135 |
| HPPrinter | 289 | 0.565 [0.504, 0.621] | 0.4083 | 0.4152 |
| LiFXBulb | 289 | 0.653 [0.604, 0.701] | 0.4844 | 0.4879 |
| NestDropCam | 8 | 0.500 [0.153, 0.800] | 0.3750 | 0.3750 |
| NestProtect | 4 | 0.857 [0.400, 1.000] | 0.7500 | 0.7500 |
| NetatmoWeatherStation | 266 | 0.578 [0.514, 0.636] | 0.4060 | 0.4060 |
| NetatmoWelcome | 289 | 0.800 [0.759, 0.839] | 0.6782 | 0.7439 |
| PhilipsHue | 289 | 0.949 [0.929, 0.966] | 0.9114 | 0.9412 |
| SamsungCamera | 289 | 0.922 [0.897, 0.943] | 0.8547 | 0.9135 |
| SamsungSmartThings | 289 | 0.886 [0.855, 0.916] | 0.7958 | 0.7958 |
| TPLinkSmartPlug | 289 | 0.167 [0.114, 0.224] | 0.0913 | 0.1107 |
| TribySpeaker | 289 | 0.481 [0.417, 0.543] | 0.3170 | 0.3287 |
| WithingsSmartScale | 4 | 0.381 [0.000, 0.750] | 0.3000 | 0.5000 |

## (e) Figures

![f1_vs_T](sweep_f1_vs_T.png)

![decomposition](sweep_decomposition.png)

![heatmap](sweep_heatmap.png)

## Appendix: other decomposition orders

Order B is the main decomposition in (a) and (c) (the loss caused by emptiness with the 1:1 classifier held fixed, then the extra misclassification of the sampled-rate classifier). This appendix reports the other two orders for `random_forest` at `7day` (per-horizon device set): order A (`loss_empty_A`, `loss_misclass_A`, the empty windows filled with the 1:1 predictions first) and the Shapley average `(A + B) / 2` (`_S`).

| T (min) | rate | loss_empty_A | loss_misclass_A | loss_empty_S (Shapley) | loss_misclass_S (Shapley) |
|---|---|---|---|---|---|
| 1 | 1:1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 1 | 1:10 | 0.1955 | 0.0009 | 0.1917 | 0.0048 |
| 1 | 1:100 | 0.4756 | 0.0170 | 0.4744 | 0.0182 |
| 1 | 1:1000 | 0.7434 | 0.0199 | 0.7360 | 0.0273 |
| 2 | 1:1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 2 | 1:10 | 0.1810 | 0.0131 | 0.1760 | 0.0182 |
| 2 | 1:100 | 0.4470 | 0.0275 | 0.4440 | 0.0306 |
| 2 | 1:1000 | 0.7882 | 0.0291 | 0.7797 | 0.0376 |
| 5 | 1:1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 5 | 1:10 | 0.1354 | 0.0137 | 0.1339 | 0.0152 |
| 5 | 1:100 | 0.3096 | 0.0336 | 0.3052 | 0.0379 |
| 5 | 1:1000 | 0.7557 | 0.0379 | 0.7442 | 0.0494 |
| 10 | 1:1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 10 | 1:10 | 0.0971 | 0.0241 | 0.0953 | 0.0258 |
| 10 | 1:100 | 0.2264 | 0.0253 | 0.2224 | 0.0294 |
| 10 | 1:1000 | 0.6746 | 0.0529 | 0.6655 | 0.0620 |
| 30 | 1:1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 30 | 1:10 | 0.0683 | 0.0152 | 0.0683 | 0.0152 |
| 30 | 1:100 | 0.0970 | 0.0197 | 0.0935 | 0.0232 |
| 30 | 1:1000 | 0.4922 | 0.0878 | 0.4913 | 0.0887 |
| 60 | 1:1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 60 | 1:10 | 0.0679 | 0.0131 | 0.0679 | 0.0131 |
| 60 | 1:100 | 0.0649 | 0.0126 | 0.0614 | 0.0161 |
| 60 | 1:1000 | 0.3552 | 0.0932 | 0.3553 | 0.0932 |

