# Long-horizon report (Task I)

## Design

- Training month: 2016-11-01 .. 2016-11-23 (23 days).
- +0 horizon: 2016-11-24 .. 2016-11-30 (7 day(s)), the last week of the training month; scored through the same chronological split as Round 2 (`boundary_policy=drop`, session gap 120 s).
- Test horizons, days after the end of training:
  - +1 (`test_p1`): 2016-12-24 .. 2016-12-30, 34 days after training.
  - +2 (`test_p2`): 2017-01-22 .. 2017-01-28, 63 days after training.
  - +4 (`test_p4`): 2017-03-22 .. 2017-03-28, 122 days after training.
  - latest (`test_latest`): 2017-04-07 .. 2017-04-13, 138 days after training.

- Label set (14 devices, trained on the training month only): AmazonEcho, AwairAirQuality, BelkinWemoMotionSensor, BelkinWemoSwitch, HPPrinter, LiFXBulb, NestDropCam, NestProtect, NetatmoWeatherStation, NetatmoWelcome, SamsungCamera, SamsungSmartThings, TribySpeaker, WithingsSmartScale

- Device sets scored at each horizon:
  - +0: 14 devices.
  - +1: 8 devices.
  - +2: 8 devices.
  - +4: 8 devices.
  - latest: 8 devices.
  - core (4 devices): NestDropCam, NestProtect, NetatmoWeatherStation, WithingsSmartScale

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

| rate | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.9647 ± 0.0004 | 0.8741 ± 0.0050 | 0.9431 ± 0.0005 | 0.9053 ± 0.0041 | 0.8022 ± 0.0084 |
| 1:10 | 0.3331 ± 0.0170 | 0.2833 ± 0.0100 | 0.3163 ± 0.0303 | 0.4322 ± 0.0069 | 0.3796 ± 0.0039 |
| 1:100 | 0.1980 ± 0.0132 | 0.2117 ± 0.0325 | 0.1290 ± 0.0155 | 0.2494 ± 0.0088 | 0.2421 ± 0.0007 |
| 1:1000 | 0.0621 ± 0.0120 | 0.0676 ± 0.0284 | 0.0245 ± 0.0022 | 0.0937 ± 0.0085 | 0.0953 ± 0.0142 |

### LightGBM

| rate | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.9612 ± 0.0004 | 0.9187 ± 0.0021 | 0.9447 ± 0.0001 | 0.9201 ± 0.0007 | 0.8533 ± 0.0101 |
| 1:10 | 0.4480 ± 0.0258 | 0.4044 ± 0.0220 | 0.4285 ± 0.0337 | 0.4785 ± 0.0042 | 0.4056 ± 0.0105 |
| 1:100 | 0.2963 ± 0.0153 | 0.2863 ± 0.0071 | 0.2382 ± 0.0300 | 0.3074 ± 0.0066 | 0.2924 ± 0.0139 |
| 1:1000 | 0.0968 ± 0.0040 | 0.0553 ± 0.0008 | 0.0780 ± 0.0021 | 0.1430 ± 0.0077 | 0.1339 ± 0.0067 |

### DNS TF-IDF

| rate | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.5361 ± 0.0000 | 0.5217 ± 0.0000 | 0.5688 ± 0.0000 | 0.4223 ± 0.0000 | 0.4562 ± 0.0000 |
| 1:10 | 0.2941 ± 0.0000 | 0.1947 ± 0.0000 | 0.2603 ± 0.0000 | 0.1817 ± 0.0000 | 0.2101 ± 0.0000 |
| 1:100 | 0.0657 ± 0.0000 | 0.0178 ± 0.0000 | 0.0548 ± 0.0000 | 0.0335 ± 0.0000 | 0.0084 ± 0.0000 |
| 1:1000 | 0.0092 ± 0.0000 | 0.0017 ± 0.0000 | 0.0033 ± 0.0000 | 0.0005 ± 0.0000 | 0.0005 ± 0.0000 |

## Window macro-F1 (core device set)

### random forest

| rate | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.9287 ± 0.0003 | 0.8763 ± 0.0044 | 0.8870 ± 0.0008 | 0.9290 ± 0.0055 | 0.9007 ± 0.0085 |
| 1:10 | 0.1418 ± 0.0085 | 0.1233 ± 0.0044 | 0.1082 ± 0.0031 | 0.1021 ± 0.0064 | 0.0972 ± 0.0037 |
| 1:100 | 0.0463 ± 0.0331 | 0.0322 ± 0.0464 | 0.0369 ± 0.0155 | 0.0135 ± 0.0038 | 0.0314 ± 0.0062 |
| 1:1000 | 0.0370 ± 0.0361 | 0.0322 ± 0.0558 | 0.0000 ± 0.0000 | 0.0178 ± 0.0198 | 0.0178 ± 0.0308 |

### LightGBM

| rate | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.9289 ± 0.0000 | 0.9167 ± 0.0000 | 0.8909 ± 0.0000 | 0.9846 ± 0.0010 | 0.9870 ± 0.0006 |
| 1:10 | 0.2917 ± 0.0153 | 0.2398 ± 0.0050 | 0.2044 ± 0.0300 | 0.1797 ± 0.0088 | 0.1727 ± 0.0092 |
| 1:100 | 0.1320 ± 0.0157 | 0.1314 ± 0.0045 | 0.0956 ± 0.0292 | 0.0602 ± 0.0114 | 0.0650 ± 0.0066 |
| 1:1000 | 0.0353 ± 0.0008 | 0.0000 ± 0.0000 | 0.0498 ± 0.0014 | 0.0721 ± 0.0008 | 0.0371 ± 0.0015 |

### DNS TF-IDF

| rate | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.6415 ± 0.0000 | 0.7103 ± 0.0000 | 0.7009 ± 0.0000 | 0.7561 ± 0.0000 | 0.7379 ± 0.0000 |
| 1:10 | 0.3796 ± 0.0000 | 0.4281 ± 0.0000 | 0.4586 ± 0.0000 | 0.3343 ± 0.0000 | 0.3589 ± 0.0000 |
| 1:100 | 0.0187 ± 0.0000 | 0.0181 ± 0.0000 | 0.1102 ± 0.0000 | 0.0648 ± 0.0000 | 0.0078 ± 0.0000 |
| 1:1000 | 0.0038 ± 0.0000 | 0.0018 ± 0.0000 | 0.0024 ± 0.0000 | 0.0010 ± 0.0000 | 0.0000 ± 0.0000 |

## AUT

`aut_equal` and `aut_time` are on window macro-F1 (missed = wrong); `aut_equal_covered` repeats the equal-spacing AUT on covered-only F1.

| model | rate | device set | n | AUT (equal) | AUT (time) | AUT (covered) |
|---|---|---|---|---|---|---|
| DNS TF-IDF | 1:1 | core | 4 | 0.7271 | 0.7250 | 0.8333 |
| DNS TF-IDF | 1:1 | per_horizon | 4 | 0.4934 | 0.5007 | 0.6777 |
| DNS TF-IDF | 1:10 | core | 4 | 0.3955 | 0.4019 | 0.8056 |
| DNS TF-IDF | 1:10 | per_horizon | 4 | 0.2148 | 0.2190 | 0.5888 |
| DNS TF-IDF | 1:100 | core | 4 | 0.0626 | 0.0731 | 0.5000 |
| DNS TF-IDF | 1:100 | per_horizon | 4 | 0.0338 | 0.0384 | 0.4493 |
| DNS TF-IDF | 1:1000 | core | 4 | 0.0014 | 0.0016 | 0.2083 |
| DNS TF-IDF | 1:1000 | per_horizon | 4 | 0.0016 | 0.0018 | 0.1719 |
| LightGBM | 1:1 | core | 4 | 0.9424 | 0.9357 | 0.9424 |
| LightGBM | 1:1 | per_horizon | 4 | 0.9169 | 0.9252 | 0.9169 |
| LightGBM | 1:10 | core | 4 | 0.1968 | 0.1980 | 0.2002 |
| LightGBM | 1:10 | per_horizon | 4 | 0.4374 | 0.4414 | 0.4429 |
| LightGBM | 1:100 | core | 4 | 0.0847 | 0.0855 | 0.1127 |
| LightGBM | 1:100 | per_horizon | 4 | 0.2783 | 0.2740 | 0.3467 |
| LightGBM | 1:1000 | core | 4 | 0.0468 | 0.0499 | 0.0909 |
| LightGBM | 1:1000 | per_horizon | 4 | 0.1052 | 0.1026 | 0.2897 |
| random forest | 1:1 | core | 4 | 0.9015 | 0.9017 | 0.9015 |
| random forest | 1:1 | per_horizon | 4 | 0.8955 | 0.9090 | 0.8955 |
| random forest | 1:10 | core | 4 | 0.1068 | 0.1073 | 0.1083 |
| random forest | 1:10 | per_horizon | 4 | 0.3600 | 0.3584 | 0.3635 |
| random forest | 1:100 | core | 4 | 0.0274 | 0.0274 | 0.0320 |
| random forest | 1:100 | per_horizon | 4 | 0.2018 | 0.1927 | 0.2540 |
| random forest | 1:1000 | core | 4 | 0.0143 | 0.0123 | 0.0248 |
| random forest | 1:1000 | per_horizon | 4 | 0.0666 | 0.0609 | 0.2045 |

## +0 leakage gap (flow level, RF/LightGBM)

Random split over the same train+plus0 flows (23 of 30 days) against the chronological +0 flow-level macro-F1. A positive gap is the random split looking too good; window metrics are not computed for the random split.

| model | rate | chronological +0 | random +0 | gap |
|---|---|---|---|---|
| random forest | 1:1 | 0.7671 | — | — |
| random forest | 1:10 | 0.1891 | — | — |
| random forest | 1:100 | 0.1401 | — | — |
| random forest | 1:1000 | 0.1281 | — | — |
| LightGBM | 1:1 | 0.7589 | — | — |
| LightGBM | 1:10 | 0.2989 | — | — |
| LightGBM | 1:100 | 0.2715 | — | — |
| LightGBM | 1:1000 | 0.2608 | — | — |

## Per-device recall at 1:1 (RF)

Flow-level recall of the random forest at the reference rate, averaged over seeds, for the scored devices of each horizon.

### per_horizon

| device | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| AmazonEcho | 0.9920 | — | — | — | — |
| AwairAirQuality | 0.7370 | — | — | — | — |
| BelkinWemoMotionSensor | 0.7649 | — | 0.6735 | — | — |
| BelkinWemoSwitch | 0.2817 | 0.1142 | 0.3509 | — | — |
| HPPrinter | 0.7432 | 0.7539 | — | 0.7868 | 0.7874 |
| LiFXBulb | 0.9624 | — | — | 0.9345 | 0.9794 |
| NestDropCam | 0.8750 | 0.6945 | 0.8830 | 0.5995 | 0.5269 |
| NestProtect | 0.8500 | 0.8415 | 0.8519 | 0.8105 | 0.8095 |
| NetatmoWeatherStation | 0.9049 | 0.8946 | 0.8978 | 0.7959 | 0.7966 |
| NetatmoWelcome | 0.6002 | 0.2389 | 0.3936 | 0.6041 | — |
| SamsungCamera | 0.7956 | — | — | 0.3992 | 0.3865 |
| SamsungSmartThings | 0.9924 | 0.9939 | — | — | 0.2680 |
| TribySpeaker | 0.9721 | — | 0.9823 | — | — |
| WithingsSmartScale | 0.9355 | 0.9492 | 0.9708 | 0.7358 | 0.7586 |

### core

| device | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| NestDropCam | 0.8750 | 0.6945 | 0.8830 | 0.5995 | 0.5269 |
| NestProtect | 0.8500 | 0.8415 | 0.8519 | 0.8105 | 0.8095 |
| NetatmoWeatherStation | 0.9049 | 0.8946 | 0.8978 | 0.7959 | 0.7966 |
| WithingsSmartScale | 0.9355 | 0.9492 | 0.9708 | 0.7358 | 0.7586 |

## DNS coverage

Fraction of the per-horizon universe windows the DNS TF-IDF model could score (a window needs at least one DNS lookup with a server name).

| rate | device set | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|---|
| 1:1 | per_horizon | 0.5994 | 0.4356 | 0.5012 | 0.4279 | 0.5669 |
| 1:1 | core | 0.6580 | 0.6180 | 0.6156 | 0.7476 | 0.7445 |
| 1:10 | per_horizon | 0.3185 | 0.1513 | 0.2109 | 0.1730 | 0.2024 |
| 1:10 | core | 0.3347 | 0.3135 | 0.3003 | 0.1507 | 0.1441 |
| 1:100 | per_horizon | 0.0604 | 0.0154 | 0.0251 | 0.0210 | 0.0226 |
| 1:100 | core | 0.0294 | 0.0264 | 0.0283 | 0.0146 | 0.0117 |
| 1:1000 | per_horizon | 0.0071 | 0.0014 | 0.0026 | 0.0019 | 0.0028 |
| 1:1000 | core | 0.0057 | 0.0025 | 0.0033 | 0.0015 | 0.0000 |

## Caveats

- Each horizon week has at most 8 devices (4 in core), so every number carries that sample size; n_devices is printed under the figure ticks and in the JSON.
- The per-horizon device sets differ between weeks, so the `per_horizon` curve mixes device drift with a change of scored devices. The `core` curve keeps the same 4 devices throughout and is the cleanest drift signal; the label set (14 devices) is always the training set.
- Seeds: 3 for RF/LightGBM. LightGBM without bagging is deterministic, so its seed spread is 0; the DNS TF-IDF model is deterministic and is fitted once per rate (n_seeds=1).
- Rates are not compared on the same flows: sampling changes which flows exist, so a higher F1 at a sparser rate means a different task, not a better one.
- Coverage does not depend on the RF/LightGBM seed; the DNS model has its own, usually much lower, coverage.
