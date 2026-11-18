# Long-horizon report (Task I)

## Design

- Training month: 2023-07-19 .. 2023-08-14 (20 days).
- +0 horizon: 2023-08-15 .. 2023-08-20 (6 day(s)), the last week of the training month; scored through the same chronological split as Round 2 (`boundary_policy=drop`, session gap 120 s).
- Test horizons, days after the end of training:
  - +1 (`test_p1`): 2023-09-01 .. 2023-09-05, 20 days after training.
  - +8 (`test_p8`): 2024-03-27 .. 2024-04-01, 228 days after training.
  - +9 (`test_p9`): 2024-04-16 .. 2024-04-21, 248 days after training.
  - latest (`test_latest`): 2024-05-22 .. 2024-05-27, 284 days after training.

- Label set (11 devices, trained on the training month only): EchoShow8, HPEnvyPrinter, NetatmoIndoorCamera, NetatmoWeatherStation, PerfkMotionSensor, PixStarPhotoFrame, RingDoorbell, SamsungPanTiltCamera, SamsungSmartMonitorM80B, TapoPanTiltCamera, TopersunSmartPlug

- Device sets scored at each horizon:
  - +0: 11 devices.
  - +1: 10 devices.
  - +8: 10 devices.
  - +9: 9 devices.
  - latest: 10 devices.
  - core (8 devices): EchoShow8, HPEnvyPrinter, NetatmoIndoorCamera, NetatmoWeatherStation, PixStarPhotoFrame, SamsungPanTiltCamera, TapoPanTiltCamera, TopersunSmartPlug

## Method

- **Windows.** The reference universe of a horizon is built from that horizon's 1:1 flows (10-minute bins) under the `export` rule (`start` = flow-start bin, `export` = the bin the flow is exported in, `span` = every bin from start to end); for +0 it is the 1:1 chronological test split after the boundary drop, exactly like the Task F window evaluation.
- **Missed = wrong.** A universe window with no prediction is labelled `none` and counts as a miss for its device; the window macro-F1 averages over the scored devices. Coverage and the covered-only macro-F1 (skip the missed windows) are reported next to it.
- **Device-set restriction.** Each horizon is scored on two sets: `per_horizon` (the devices the design found in that week, intersected with the label set) and `core` (the devices present in every week). Predictions of any label-set class are allowed, so predicting an unscored device is a mistake, not a window that drops out.
- **DNS TF-IDF.** The fifth model reads `requested_server_name` at window level only (a document per (device, bin) = its DNS lookups); the column stays blocked for RF/LightGBM. Windows without a DNS name have no prediction, so its coverage is the fraction of windows it could score and its covered-only F1 is the 'skip windows with no DNS' number.
- **AUT.** `aut_equal` is the TESSERACT area for equally spaced test periods, `aut_time` divides the trapezoidal area by the span of `horizon_days`; both are computed on the 4 test horizons, never on +0 (training-period performance).
- **Random split at +0.** For RF and LightGBM the train+plus0 flows are also split at random (23 of 30 days) to show the leakage gap at flow level; its test windows are fragments of arbitrary periods, so no window metrics are computed for it.
![Window F1 vs horizon](figures/long_horizon_f1_vs_horizon_train1_export.png)

![Window F1 vs rate](figures/long_horizon_f1_vs_rate_train1_export.png)

## Window macro-F1 (per_horizon device set)

### random forest

| rate | +0 | +1 | +8 | +9 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.9956 ± 0.0002 | 0.9930 ± 0.0001 | 0.9759 ± 0.0006 | 0.9762 ± 0.0147 | 0.9914 ± 0.0002 |
| 1:10 | 0.3486 ± 0.0084 | 0.3206 ± 0.0104 | 0.3169 ± 0.0030 | 0.3715 ± 0.0043 | 0.3184 ± 0.0042 |
| 1:100 | 0.1309 ± 0.0160 | 0.1215 ± 0.0166 | 0.1185 ± 0.0006 | 0.1398 ± 0.0007 | 0.1311 ± 0.0008 |
| 1:1000 | 0.0266 ± 0.0009 | 0.0280 ± 0.0027 | 0.0272 ± 0.0006 | 0.0343 ± 0.0003 | 0.0283 ± 0.0001 |

### LightGBM

| rate | +0 | +1 | +8 | +9 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.9983 ± 0.0000 | 0.9959 ± 0.0001 | 0.9404 ± 0.0042 | 0.9936 ± 0.0000 | 0.9694 ± 0.0008 |
| 1:10 | 0.4799 ± 0.0094 | 0.4631 ± 0.0066 | 0.3973 ± 0.0068 | 0.4446 ± 0.0041 | 0.3983 ± 0.0092 |
| 1:100 | 0.2501 ± 0.0202 | 0.2239 ± 0.0127 | 0.2019 ± 0.0037 | 0.2319 ± 0.0131 | 0.2183 ± 0.0008 |
| 1:1000 | 0.0562 ± 0.0024 | 0.0589 ± 0.0056 | 0.0557 ± 0.0044 | 0.0748 ± 0.0115 | 0.0537 ± 0.0055 |

### DNS TF-IDF

| rate | +0 | +1 | +8 | +9 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.2558 ± 0.0000 | 0.1969 ± 0.0000 | 0.3381 ± 0.0000 | 0.2838 ± 0.0000 | 0.2556 ± 0.0000 |
| 1:10 | 0.1167 ± 0.0000 | 0.0941 ± 0.0000 | 0.2098 ± 0.0000 | 0.1557 ± 0.0000 | 0.1381 ± 0.0000 |
| 1:100 | 0.0200 ± 0.0000 | 0.0124 ± 0.0000 | 0.0475 ± 0.0000 | 0.0409 ± 0.0000 | 0.0294 ± 0.0000 |
| 1:1000 | 0.0042 ± 0.0000 | 0.0027 ± 0.0000 | 0.0046 ± 0.0000 | 0.0045 ± 0.0000 | 0.0036 ± 0.0000 |

## Window macro-F1 (core device set)

### random forest

| rate | +0 | +1 | +8 | +9 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.9945 ± 0.0002 | 0.9933 ± 0.0001 | 0.9711 ± 0.0007 | 0.9902 ± 0.0006 | 0.9915 ± 0.0002 |
| 1:10 | 0.3961 ± 0.0105 | 0.3587 ± 0.0122 | 0.3886 ± 0.0035 | 0.3940 ± 0.0053 | 0.3753 ± 0.0053 |
| 1:100 | 0.1575 ± 0.0199 | 0.1473 ± 0.0207 | 0.1450 ± 0.0010 | 0.1478 ± 0.0008 | 0.1564 ± 0.0009 |
| 1:1000 | 0.0332 ± 0.0012 | 0.0347 ± 0.0033 | 0.0328 ± 0.0008 | 0.0350 ± 0.0000 | 0.0322 ± 0.0001 |

### LightGBM

| rate | +0 | +1 | +8 | +9 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.9980 ± 0.0000 | 0.9949 ± 0.0001 | 0.9747 ± 0.0013 | 0.9938 ± 0.0000 | 0.9955 ± 0.0001 |
| 1:10 | 0.5329 ± 0.0105 | 0.5134 ± 0.0079 | 0.4880 ± 0.0084 | 0.4744 ± 0.0044 | 0.4731 ± 0.0111 |
| 1:100 | 0.3028 ± 0.0251 | 0.2711 ± 0.0157 | 0.2486 ± 0.0046 | 0.2506 ± 0.0144 | 0.2648 ± 0.0007 |
| 1:1000 | 0.0703 ± 0.0030 | 0.0730 ± 0.0070 | 0.0661 ± 0.0055 | 0.0804 ± 0.0124 | 0.0636 ± 0.0068 |

### DNS TF-IDF

| rate | +0 | +1 | +8 | +9 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.3117 ± 0.0000 | 0.2366 ± 0.0000 | 0.2877 ± 0.0000 | 0.2907 ± 0.0000 | 0.3053 ± 0.0000 |
| 1:10 | 0.1439 ± 0.0000 | 0.1089 ± 0.0000 | 0.1616 ± 0.0000 | 0.1601 ± 0.0000 | 0.1670 ± 0.0000 |
| 1:100 | 0.0250 ± 0.0000 | 0.0155 ± 0.0000 | 0.0427 ± 0.0000 | 0.0382 ± 0.0000 | 0.0368 ± 0.0000 |
| 1:1000 | 0.0053 ± 0.0000 | 0.0034 ± 0.0000 | 0.0057 ± 0.0000 | 0.0050 ± 0.0000 | 0.0045 ± 0.0000 |

## AUT

`aut_equal` and `aut_time` are on window macro-F1 (missed = wrong); `aut_equal_covered` repeats the equal-spacing AUT on covered-only F1.

| model | rate | device set | n | AUT (equal) | AUT (time) | AUT (covered) |
|---|---|---|---|---|---|---|
| DNS TF-IDF | 1:1 | core | 4 | 0.2831 | 0.2691 | 0.8492 |
| DNS TF-IDF | 1:1 | per_horizon | 4 | 0.2827 | 0.2711 | 0.8115 |
| DNS TF-IDF | 1:10 | core | 4 | 0.1532 | 0.1410 | 0.6959 |
| DNS TF-IDF | 1:10 | per_horizon | 4 | 0.1605 | 0.1536 | 0.6721 |
| DNS TF-IDF | 1:100 | core | 4 | 0.0357 | 0.0311 | 0.4419 |
| DNS TF-IDF | 1:100 | per_horizon | 4 | 0.0364 | 0.0317 | 0.4105 |
| DNS TF-IDF | 1:1000 | core | 4 | 0.0049 | 0.0047 | 0.2448 |
| DNS TF-IDF | 1:1000 | per_horizon | 4 | 0.0041 | 0.0038 | 0.2022 |
| LightGBM | 1:1 | core | 4 | 0.9879 | 0.9861 | 0.9879 |
| LightGBM | 1:1 | per_horizon | 4 | 0.9722 | 0.9699 | 0.9722 |
| LightGBM | 1:10 | core | 4 | 0.4852 | 0.4956 | 0.4914 |
| LightGBM | 1:10 | per_horizon | 4 | 0.4242 | 0.4283 | 0.4362 |
| LightGBM | 1:100 | core | 4 | 0.2557 | 0.2588 | 0.3821 |
| LightGBM | 1:100 | per_horizon | 4 | 0.2183 | 0.2149 | 0.3295 |
| LightGBM | 1:1000 | core | 4 | 0.0716 | 0.0702 | 0.3694 |
| LightGBM | 1:1000 | per_horizon | 4 | 0.0623 | 0.0589 | 0.3123 |
| random forest | 1:1 | core | 4 | 0.9846 | 0.9833 | 0.9846 |
| random forest | 1:1 | per_horizon | 4 | 0.9814 | 0.9837 | 0.9814 |
| random forest | 1:10 | core | 4 | 0.3832 | 0.3765 | 0.3882 |
| random forest | 1:10 | per_horizon | 4 | 0.3360 | 0.3243 | 0.3451 |
| random forest | 1:100 | core | 4 | 0.1482 | 0.1470 | 0.2029 |
| random forest | 1:100 | per_horizon | 4 | 0.1282 | 0.1228 | 0.1771 |
| random forest | 1:1000 | core | 4 | 0.0338 | 0.0338 | 0.1655 |
| random forest | 1:1000 | per_horizon | 4 | 0.0299 | 0.0284 | 0.1405 |

## +0 leakage gap (flow level, RF/LightGBM)

Random split over the same train+plus0 flows (23 of 30 days) against the chronological +0 flow-level macro-F1. A positive gap is the random split looking too good; window metrics are not computed for the random split.

| model | rate | chronological +0 | random +0 | gap |
|---|---|---|---|---|
| random forest | 1:1 | 0.9486 | — | — |
| random forest | 1:10 | 0.3395 | — | — |
| random forest | 1:100 | 0.2157 | — | — |
| random forest | 1:1000 | 0.2127 | — | — |
| LightGBM | 1:1 | 0.9378 | — | — |
| LightGBM | 1:10 | 0.5185 | — | — |
| LightGBM | 1:100 | 0.4189 | — | — |
| LightGBM | 1:1000 | 0.3903 | — | — |

## Per-device recall at 1:1 (RF)

Flow-level recall of the random forest at the reference rate, averaged over seeds, for the scored devices of each horizon.

### per_horizon

| device | +0 | +1 | +8 | +9 | latest |
|---|---|---|---|---|---|
| EchoShow8 | 0.9887 | 0.9935 | 0.9396 | 0.9338 | 0.9352 |
| HPEnvyPrinter | 0.9919 | 0.9908 | 0.9895 | 0.9900 | 0.9817 |
| NetatmoIndoorCamera | 0.9289 | 0.9343 | 0.9291 | 0.9262 | 0.9266 |
| NetatmoWeatherStation | 1.0000 | 0.9962 | 0.6197 | 0.9933 | 0.9888 |
| PerfkMotionSensor | 1.0000 | 0.9924 | 0.9794 | — | 0.9817 |
| PixStarPhotoFrame | 0.9764 | 0.9217 | 0.9104 | 0.9208 | 0.8699 |
| RingDoorbell | 0.9741 | 0.9771 | — | — | — |
| SamsungPanTiltCamera | 0.9717 | 0.9216 | 0.9256 | 0.9385 | 0.9237 |
| TapoPanTiltCamera | 0.8958 | 0.8860 | 0.8562 | 0.8744 | 0.8576 |
| TopersunSmartPlug | 0.9775 | 0.9651 | 0.9636 | 0.9727 | 0.9674 |
| SamsungSmartMonitorM80B | — | — | 0.9809 | 0.8361 | 0.9922 |

### core

| device | +0 | +1 | +8 | +9 | latest |
|---|---|---|---|---|---|
| EchoShow8 | 0.9887 | 0.9935 | 0.9396 | 0.9338 | 0.9352 |
| HPEnvyPrinter | 0.9919 | 0.9908 | 0.9895 | 0.9900 | 0.9817 |
| NetatmoIndoorCamera | 0.9289 | 0.9343 | 0.9291 | 0.9262 | 0.9266 |
| NetatmoWeatherStation | 1.0000 | 0.9962 | 0.6197 | 0.9933 | 0.9888 |
| PixStarPhotoFrame | 0.9764 | 0.9217 | 0.9104 | 0.9208 | 0.8699 |
| SamsungPanTiltCamera | 0.9717 | 0.9216 | 0.9256 | 0.9385 | 0.9237 |
| TapoPanTiltCamera | 0.8958 | 0.8860 | 0.8562 | 0.8744 | 0.8576 |
| TopersunSmartPlug | 0.9775 | 0.9651 | 0.9636 | 0.9727 | 0.9674 |

## DNS coverage

Fraction of the per-horizon universe windows the DNS TF-IDF model could score (a window needs at least one DNS lookup with a server name).

| rate | device set | +0 | +1 | +8 | +9 | latest |
|---|---|---|---|---|---|---|
| 1:1 | per_horizon | 0.2982 | 0.2495 | 0.3438 | 0.3204 | 0.3447 |
| 1:1 | core | 0.3385 | 0.2847 | 0.3414 | 0.3337 | 0.3597 |
| 1:10 | per_horizon | 0.1122 | 0.0876 | 0.1695 | 0.1607 | 0.1610 |
| 1:10 | core | 0.1280 | 0.1003 | 0.1686 | 0.1674 | 0.1687 |
| 1:100 | per_horizon | 0.0134 | 0.0090 | 0.0324 | 0.0280 | 0.0249 |
| 1:100 | core | 0.0154 | 0.0104 | 0.0324 | 0.0277 | 0.0262 |
| 1:1000 | per_horizon | 0.0025 | 0.0020 | 0.0036 | 0.0031 | 0.0031 |
| 1:1000 | core | 0.0028 | 0.0023 | 0.0036 | 0.0034 | 0.0033 |

## Caveats

- Each horizon week has at most 10 devices (8 in core), so every number carries that sample size; n_devices is printed under the figure ticks and in the JSON.
- The per-horizon device sets differ between weeks, so the `per_horizon` curve mixes device drift with a change of scored devices. The `core` curve keeps the same 8 devices throughout and is the cleanest drift signal; the label set (11 devices) is always the training set.
- Seeds: 3 for RF/LightGBM. LightGBM without bagging is deterministic, so its seed spread is 0; the DNS TF-IDF model is deterministic and is fitted once per rate (n_seeds=1).
- Rates are not compared on the same flows: sampling changes which flows exist, so a higher F1 at a sparser rate means a different task, not a better one.
- Coverage does not depend on the RF/LightGBM seed; the DNS model has its own, usually much lower, coverage.
