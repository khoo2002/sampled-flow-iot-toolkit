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
| 1:1 | 0.9952 ± 0.0003 | 0.9931 ± 0.0001 | 0.9760 ± 0.0002 | 0.9852 ± 0.0002 | 0.9914 ± 0.0003 |
| 1:10 | 0.5136 ± 0.0062 | 0.5018 ± 0.0121 | 0.4880 ± 0.0076 | 0.5347 ± 0.0117 | 0.4950 ± 0.0074 |
| 1:100 | 0.2095 ± 0.0056 | 0.1981 ± 0.0263 | 0.1715 ± 0.0267 | 0.2110 ± 0.0277 | 0.1888 ± 0.0325 |
| 1:1000 | 0.0472 ± 0.0007 | 0.0515 ± 0.0047 | 0.0560 ± 0.0064 | 0.0651 ± 0.0022 | 0.0552 ± 0.0049 |

### LightGBM

| rate | +0 | +1 | +8 | +9 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.9984 ± 0.0002 | 0.9962 ± 0.0000 | 0.9325 ± 0.0033 | 0.9935 ± 0.0003 | 0.9689 ± 0.0001 |
| 1:10 | 0.6708 ± 0.0112 | 0.6544 ± 0.0126 | 0.5595 ± 0.0169 | 0.6272 ± 0.0266 | 0.5806 ± 0.0217 |
| 1:100 | 0.3181 ± 0.0113 | 0.3030 ± 0.0161 | 0.2729 ± 0.0167 | 0.3097 ± 0.0182 | 0.2858 ± 0.0166 |
| 1:1000 | 0.0829 ± 0.0062 | 0.0805 ± 0.0050 | 0.0877 ± 0.0092 | 0.0986 ± 0.0094 | 0.0837 ± 0.0063 |

### DNS TF-IDF

| rate | +0 | +1 | +8 | +9 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.2558 ± 0.0000 | 0.1969 ± 0.0000 | 0.3381 ± 0.0000 | 0.2838 ± 0.0000 | 0.2550 ± 0.0000 |
| 1:10 | 0.1633 ± 0.0000 | 0.1268 ± 0.0000 | 0.2681 ± 0.0000 | 0.2033 ± 0.0000 | 0.1871 ± 0.0000 |
| 1:100 | 0.0349 ± 0.0000 | 0.0292 ± 0.0000 | 0.0830 ± 0.0000 | 0.0658 ± 0.0000 | 0.0565 ± 0.0000 |
| 1:1000 | 0.0038 ± 0.0000 | 0.0039 ± 0.0000 | 0.0197 ± 0.0000 | 0.0111 ± 0.0000 | 0.0046 ± 0.0000 |

## Window macro-F1 (core device set)

### random forest

| rate | +0 | +1 | +8 | +9 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.9940 ± 0.0004 | 0.9934 ± 0.0001 | 0.9713 ± 0.0003 | 0.9902 ± 0.0006 | 0.9916 ± 0.0004 |
| 1:10 | 0.5718 ± 0.0069 | 0.5537 ± 0.0142 | 0.5807 ± 0.0082 | 0.5711 ± 0.0141 | 0.5794 ± 0.0105 |
| 1:100 | 0.2532 ± 0.0067 | 0.2364 ± 0.0329 | 0.2083 ± 0.0336 | 0.2220 ± 0.0307 | 0.2244 ± 0.0402 |
| 1:1000 | 0.0567 ± 0.0008 | 0.0622 ± 0.0059 | 0.0667 ± 0.0078 | 0.0672 ± 0.0027 | 0.0662 ± 0.0060 |

### LightGBM

| rate | +0 | +1 | +8 | +9 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.9981 ± 0.0001 | 0.9953 ± 0.0000 | 0.9725 ± 0.0010 | 0.9938 ± 0.0000 | 0.9952 ± 0.0002 |
| 1:10 | 0.7225 ± 0.0122 | 0.7013 ± 0.0150 | 0.6700 ± 0.0223 | 0.6603 ± 0.0265 | 0.6716 ± 0.0229 |
| 1:100 | 0.3744 ± 0.0134 | 0.3532 ± 0.0198 | 0.3321 ± 0.0205 | 0.3330 ± 0.0189 | 0.3432 ± 0.0192 |
| 1:1000 | 0.0997 ± 0.0080 | 0.0967 ± 0.0060 | 0.1059 ± 0.0112 | 0.1070 ± 0.0106 | 0.1018 ± 0.0078 |

### DNS TF-IDF

| rate | +0 | +1 | +8 | +9 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.3117 ± 0.0000 | 0.2366 ± 0.0000 | 0.2877 ± 0.0000 | 0.2907 ± 0.0000 | 0.3045 ± 0.0000 |
| 1:10 | 0.2028 ± 0.0000 | 0.1581 ± 0.0000 | 0.2057 ± 0.0000 | 0.2100 ± 0.0000 | 0.2232 ± 0.0000 |
| 1:100 | 0.0436 ± 0.0000 | 0.0362 ± 0.0000 | 0.0621 ± 0.0000 | 0.0663 ± 0.0000 | 0.0689 ± 0.0000 |
| 1:1000 | 0.0048 ± 0.0000 | 0.0049 ± 0.0000 | 0.0054 ± 0.0000 | 0.0085 ± 0.0000 | 0.0057 ± 0.0000 |

## AUT

`aut_equal` and `aut_time` are on window macro-F1 (missed = wrong); `aut_equal_covered` repeats the equal-spacing AUT on covered-only F1.

| model | rate | device set | n | AUT (equal) | AUT (time) | AUT (covered) |
|---|---|---|---|---|---|---|
| DNS TF-IDF | 1:1 | core | 4 | 0.2830 | 0.2690 | 0.8492 |
| DNS TF-IDF | 1:1 | per_horizon | 4 | 0.2826 | 0.2711 | 0.8115 |
| DNS TF-IDF | 1:10 | core | 4 | 0.2021 | 0.1886 | 0.6939 |
| DNS TF-IDF | 1:10 | per_horizon | 4 | 0.2094 | 0.2000 | 0.6744 |
| DNS TF-IDF | 1:100 | core | 4 | 0.0603 | 0.0528 | 0.6899 |
| DNS TF-IDF | 1:100 | per_horizon | 4 | 0.0639 | 0.0582 | 0.6547 |
| DNS TF-IDF | 1:1000 | core | 4 | 0.0064 | 0.0055 | 0.3449 |
| DNS TF-IDF | 1:1000 | per_horizon | 4 | 0.0117 | 0.0115 | 0.3463 |
| LightGBM | 1:1 | core | 4 | 0.9872 | 0.9853 | 0.9872 |
| LightGBM | 1:1 | per_horizon | 4 | 0.9695 | 0.9665 | 0.9695 |
| LightGBM | 1:10 | core | 4 | 0.6722 | 0.6814 | 0.6742 |
| LightGBM | 1:10 | per_horizon | 4 | 0.6014 | 0.6055 | 0.6067 |
| LightGBM | 1:100 | core | 4 | 0.3377 | 0.3413 | 0.4243 |
| LightGBM | 1:100 | per_horizon | 4 | 0.2924 | 0.2895 | 0.3745 |
| LightGBM | 1:1000 | core | 4 | 0.1040 | 0.1021 | 0.3371 |
| LightGBM | 1:1000 | per_horizon | 4 | 0.0895 | 0.0858 | 0.2889 |
| random forest | 1:1 | core | 4 | 0.9847 | 0.9834 | 0.9847 |
| random forest | 1:1 | per_horizon | 4 | 0.9845 | 0.9847 | 0.9845 |
| random forest | 1:10 | core | 4 | 0.5728 | 0.5690 | 0.5753 |
| random forest | 1:10 | per_horizon | 4 | 0.5070 | 0.4989 | 0.5121 |
| random forest | 1:100 | core | 4 | 0.2203 | 0.2219 | 0.2756 |
| random forest | 1:100 | per_horizon | 4 | 0.1920 | 0.1874 | 0.2440 |
| random forest | 1:1000 | core | 4 | 0.0660 | 0.0649 | 0.2070 |
| random forest | 1:1000 | per_horizon | 4 | 0.0581 | 0.0551 | 0.1776 |

## +0 leakage gap (flow level, RF/LightGBM)

Random split over the same train+plus0 flows (23 of 30 days) against the chronological +0 flow-level macro-F1. A positive gap is the random split looking too good; window metrics are not computed for the random split.

| model | rate | chronological +0 | random +0 | gap |
|---|---|---|---|---|
| random forest | 1:1 | 0.9487 | — | — |
| random forest | 1:10 | 0.4436 | — | — |
| random forest | 1:100 | 0.3067 | — | — |
| random forest | 1:1000 | 0.2085 | — | — |
| LightGBM | 1:1 | 0.9392 | — | — |
| LightGBM | 1:10 | 0.5641 | — | — |
| LightGBM | 1:100 | 0.4094 | — | — |
| LightGBM | 1:1000 | 0.3106 | — | — |

## Per-device recall at 1:1 (RF)

Flow-level recall of the random forest at the reference rate, averaged over seeds, for the scored devices of each horizon.

### per_horizon

| device | +0 | +1 | +8 | +9 | latest |
|---|---|---|---|---|---|
| EchoShow8 | 0.9883 | 0.9933 | 0.9451 | 0.9397 | 0.9412 |
| HPEnvyPrinter | 0.9919 | 0.9908 | 0.9895 | 0.9901 | 0.9820 |
| NetatmoIndoorCamera | 0.9287 | 0.9346 | 0.9268 | 0.9202 | 0.9228 |
| NetatmoWeatherStation | 1.0000 | 0.9962 | 0.6184 | 0.9933 | 0.9878 |
| PerfkMotionSensor | 1.0000 | 0.9924 | 0.9816 | — | 0.9817 |
| PixStarPhotoFrame | 0.9764 | 0.9213 | 0.9096 | 0.9208 | 0.8705 |
| RingDoorbell | 0.9741 | 0.9771 | — | — | — |
| SamsungPanTiltCamera | 0.9751 | 0.9216 | 0.9256 | 0.9385 | 0.9234 |
| TapoPanTiltCamera | 0.8951 | 0.8856 | 0.8560 | 0.8744 | 0.8576 |
| TopersunSmartPlug | 0.9775 | 0.9651 | 0.9587 | 0.9603 | 0.9676 |
| SamsungSmartMonitorM80B | — | — | 0.9742 | 0.8631 | 0.9886 |

### core

| device | +0 | +1 | +8 | +9 | latest |
|---|---|---|---|---|---|
| EchoShow8 | 0.9883 | 0.9933 | 0.9451 | 0.9397 | 0.9412 |
| HPEnvyPrinter | 0.9919 | 0.9908 | 0.9895 | 0.9901 | 0.9820 |
| NetatmoIndoorCamera | 0.9287 | 0.9346 | 0.9268 | 0.9202 | 0.9228 |
| NetatmoWeatherStation | 1.0000 | 0.9962 | 0.6184 | 0.9933 | 0.9878 |
| PixStarPhotoFrame | 0.9764 | 0.9213 | 0.9096 | 0.9208 | 0.8705 |
| SamsungPanTiltCamera | 0.9751 | 0.9216 | 0.9256 | 0.9385 | 0.9234 |
| TapoPanTiltCamera | 0.8951 | 0.8856 | 0.8560 | 0.8744 | 0.8576 |
| TopersunSmartPlug | 0.9775 | 0.9651 | 0.9587 | 0.9603 | 0.9676 |

## DNS coverage

Fraction of the per-horizon universe windows the DNS TF-IDF model could score (a window needs at least one DNS lookup with a server name).

| rate | device set | +0 | +1 | +8 | +9 | latest |
|---|---|---|---|---|---|---|
| 1:1 | per_horizon | 0.2982 | 0.2495 | 0.3438 | 0.3204 | 0.3436 |
| 1:1 | core | 0.3385 | 0.2847 | 0.3414 | 0.3337 | 0.3585 |
| 1:10 | per_horizon | 0.1747 | 0.1367 | 0.2324 | 0.2194 | 0.2341 |
| 1:10 | core | 0.2003 | 0.1577 | 0.2303 | 0.2291 | 0.2441 |
| 1:100 | per_horizon | 0.0265 | 0.0218 | 0.0500 | 0.0510 | 0.0528 |
| 1:100 | core | 0.0305 | 0.0251 | 0.0499 | 0.0523 | 0.0553 |
| 1:1000 | per_horizon | 0.0028 | 0.0027 | 0.0041 | 0.0059 | 0.0032 |
| 1:1000 | core | 0.0033 | 0.0032 | 0.0040 | 0.0052 | 0.0034 |

## Caveats

- Each horizon week has at most 10 devices (8 in core), so every number carries that sample size; n_devices is printed under the figure ticks and in the JSON.
- The per-horizon device sets differ between weeks, so the `per_horizon` curve mixes device drift with a change of scored devices. The `core` curve keeps the same 8 devices throughout and is the cleanest drift signal; the label set (11 devices) is always the training set.
- Seeds: 3 for RF/LightGBM. LightGBM without bagging is deterministic, so its seed spread is 0; the DNS TF-IDF model is deterministic and is fitted once per rate (n_seeds=1).
- Rates are not compared on the same flows: sampling changes which flows exist, so a higher F1 at a sparser rate means a different task, not a better one.
- Coverage does not depend on the RF/LightGBM seed; the DNS model has its own, usually much lower, coverage.
