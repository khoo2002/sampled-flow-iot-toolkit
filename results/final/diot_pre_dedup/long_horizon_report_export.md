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
![Window F1 vs horizon](figures/long_horizon_f1_vs_horizon_export.png)

![Window F1 vs rate](figures/long_horizon_f1_vs_rate_export.png)

## Window macro-F1 (per_horizon device set)

### random forest

| rate | +0 | +1 | +8 | +9 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.9952 ± 0.0003 | 0.9931 ± 0.0001 | 0.9760 ± 0.0002 | 0.9852 ± 0.0002 | 0.9914 ± 0.0003 |
| 1:10 | 0.9725 ± 0.0000 | 0.9425 ± 0.0011 | 0.9368 ± 0.0008 | 0.8577 ± 0.0010 | 0.8495 ± 0.0009 |
| 1:100 | 0.7308 ± 0.0003 | 0.6803 ± 0.0002 | 0.6369 ± 0.0046 | 0.5975 ± 0.0023 | 0.5844 ± 0.0026 |
| 1:1000 | 0.3486 ± 0.0002 | 0.3458 ± 0.0000 | 0.3732 ± 0.0003 | 0.3594 ± 0.0006 | 0.3362 ± 0.0001 |

### LightGBM

| rate | +0 | +1 | +8 | +9 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.9984 ± 0.0002 | 0.9962 ± 0.0000 | 0.9325 ± 0.0033 | 0.9935 ± 0.0003 | 0.9689 ± 0.0001 |
| 1:10 | 0.9719 ± 0.0004 | 0.7999 ± 0.0172 | 0.7321 ± 0.0044 | 0.7075 ± 0.0058 | 0.7081 ± 0.0072 |
| 1:100 | 0.7168 ± 0.0000 | 0.6384 ± 0.0000 | 0.6600 ± 0.0000 | 0.5996 ± 0.0000 | 0.6140 ± 0.0000 |
| 1:1000 | 0.3490 ± 0.0000 | 0.3404 ± 0.0000 | 0.3660 ± 0.0000 | 0.3589 ± 0.0000 | 0.3434 ± 0.0000 |

### DNS TF-IDF

| rate | +0 | +1 | +8 | +9 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.2558 ± 0.0000 | 0.1969 ± 0.0000 | 0.3381 ± 0.0000 | 0.2838 ± 0.0000 | 0.2550 ± 0.0000 |
| 1:10 | 0.1630 ± 0.0000 | 0.1268 ± 0.0000 | 0.2734 ± 0.0000 | 0.2033 ± 0.0000 | 0.1867 ± 0.0000 |
| 1:100 | 0.0353 ± 0.0000 | 0.0297 ± 0.0000 | 0.0878 ± 0.0000 | 0.0660 ± 0.0000 | 0.0565 ± 0.0000 |
| 1:1000 | 0.0038 ± 0.0000 | 0.0039 ± 0.0000 | 0.0202 ± 0.0000 | 0.0093 ± 0.0000 | 0.0043 ± 0.0000 |

## Window macro-F1 (core device set)

### random forest

| rate | +0 | +1 | +8 | +9 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.9940 ± 0.0004 | 0.9934 ± 0.0001 | 0.9713 ± 0.0003 | 0.9902 ± 0.0006 | 0.9916 ± 0.0004 |
| 1:10 | 0.9933 ± 0.0000 | 0.9541 ± 0.0013 | 0.9328 ± 0.0010 | 0.9356 ± 0.0003 | 0.9406 ± 0.0002 |
| 1:100 | 0.8173 ± 0.0004 | 0.7419 ± 0.0001 | 0.6674 ± 0.0026 | 0.6577 ± 0.0025 | 0.6872 ± 0.0014 |
| 1:1000 | 0.4212 ± 0.0002 | 0.4111 ± 0.0001 | 0.4233 ± 0.0002 | 0.4060 ± 0.0001 | 0.4123 ± 0.0002 |

### LightGBM

| rate | +0 | +1 | +8 | +9 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.9981 ± 0.0001 | 0.9953 ± 0.0000 | 0.9725 ± 0.0010 | 0.9938 ± 0.0000 | 0.9952 ± 0.0002 |
| 1:10 | 0.9926 ± 0.0005 | 0.7757 ± 0.0214 | 0.7759 ± 0.0044 | 0.7689 ± 0.0050 | 0.7615 ± 0.0095 |
| 1:100 | 0.8128 ± 0.0000 | 0.6891 ± 0.0000 | 0.6728 ± 0.0000 | 0.6598 ± 0.0000 | 0.6825 ± 0.0000 |
| 1:1000 | 0.4216 ± 0.0000 | 0.4042 ± 0.0000 | 0.4142 ± 0.0000 | 0.4063 ± 0.0000 | 0.4137 ± 0.0000 |

### DNS TF-IDF

| rate | +0 | +1 | +8 | +9 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.3117 ± 0.0000 | 0.2366 ± 0.0000 | 0.2877 ± 0.0000 | 0.2907 ± 0.0000 | 0.3045 ± 0.0000 |
| 1:10 | 0.2023 ± 0.0000 | 0.1581 ± 0.0000 | 0.2060 ± 0.0000 | 0.2100 ± 0.0000 | 0.2227 ± 0.0000 |
| 1:100 | 0.0441 ± 0.0000 | 0.0367 ± 0.0000 | 0.0629 ± 0.0000 | 0.0664 ± 0.0000 | 0.0689 ± 0.0000 |
| 1:1000 | 0.0048 ± 0.0000 | 0.0049 ± 0.0000 | 0.0060 ± 0.0000 | 0.0079 ± 0.0000 | 0.0054 ± 0.0000 |

## AUT

`aut_equal` and `aut_time` are on window macro-F1 (missed = wrong); `aut_equal_covered` repeats the equal-spacing AUT on covered-only F1.

| model | rate | device set | n | AUT (equal) | AUT (time) | AUT (covered) |
|---|---|---|---|---|---|---|
| DNS TF-IDF | 1:1 | core | 4 | 0.2830 | 0.2690 | 0.8492 |
| DNS TF-IDF | 1:1 | per_horizon | 4 | 0.2826 | 0.2711 | 0.8115 |
| DNS TF-IDF | 1:10 | core | 4 | 0.2021 | 0.1887 | 0.6938 |
| DNS TF-IDF | 1:10 | per_horizon | 4 | 0.2111 | 0.2023 | 0.6769 |
| DNS TF-IDF | 1:100 | core | 4 | 0.0607 | 0.0534 | 0.6614 |
| DNS TF-IDF | 1:100 | per_horizon | 4 | 0.0656 | 0.0605 | 0.6356 |
| DNS TF-IDF | 1:1000 | core | 4 | 0.0063 | 0.0057 | 0.2955 |
| DNS TF-IDF | 1:1000 | per_horizon | 4 | 0.0112 | 0.0115 | 0.2942 |
| LightGBM | 1:1 | core | 4 | 0.9872 | 0.9853 | 0.9872 |
| LightGBM | 1:1 | per_horizon | 4 | 0.9695 | 0.9665 | 0.9695 |
| LightGBM | 1:10 | core | 4 | 0.7711 | 0.7741 | 0.7738 |
| LightGBM | 1:10 | per_horizon | 4 | 0.7312 | 0.7546 | 0.7376 |
| LightGBM | 1:100 | core | 4 | 0.6728 | 0.6785 | 0.7659 |
| LightGBM | 1:100 | per_horizon | 4 | 0.6286 | 0.6420 | 0.7369 |
| LightGBM | 1:1000 | core | 4 | 0.4098 | 0.4094 | 0.7559 |
| LightGBM | 1:1000 | per_horizon | 4 | 0.3556 | 0.3536 | 0.6821 |
| random forest | 1:1 | core | 4 | 0.9847 | 0.9834 | 0.9847 |
| random forest | 1:1 | per_horizon | 4 | 0.9845 | 0.9847 | 0.9845 |
| random forest | 1:10 | core | 4 | 0.9386 | 0.9420 | 0.9426 |
| random forest | 1:10 | per_horizon | 4 | 0.8968 | 0.9247 | 0.9045 |
| random forest | 1:100 | core | 4 | 0.6799 | 0.6971 | 0.7865 |
| random forest | 1:100 | per_horizon | 4 | 0.6222 | 0.6462 | 0.7365 |
| random forest | 1:1000 | core | 4 | 0.4137 | 0.4159 | 0.7723 |
| random forest | 1:1000 | per_horizon | 4 | 0.3579 | 0.3584 | 0.6891 |

## +0 leakage gap (flow level, RF/LightGBM)

Random split over the same train+plus0 flows (23 of 30 days) against the chronological +0 flow-level macro-F1. A positive gap is the random split looking too good; window metrics are not computed for the random split.

| model | rate | chronological +0 | random +0 | gap |
|---|---|---|---|---|
| random forest | 1:1 | 0.9487 | 0.9524 | 0.0037 |
| random forest | 1:10 | 0.9493 | 0.9397 | -0.0096 |
| random forest | 1:100 | 0.8707 | 0.8916 | 0.0209 |
| random forest | 1:1000 | 0.8411 | 0.8373 | -0.0038 |
| LightGBM | 1:1 | 0.9392 | 0.9556 | 0.0164 |
| LightGBM | 1:10 | 0.9202 | 0.9407 | 0.0205 |
| LightGBM | 1:100 | 0.8337 | 0.8646 | 0.0309 |
| LightGBM | 1:1000 | 0.8428 | 0.8566 | 0.0138 |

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
