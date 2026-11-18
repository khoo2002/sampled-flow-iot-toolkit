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
![Window F1 vs horizon](figures/long_horizon_f1_vs_horizon_scaled-timeouts_export.png)

![Window F1 vs rate](figures/long_horizon_f1_vs_rate_scaled-timeouts_export.png)

## Window macro-F1 (per_horizon device set)

### random forest

| rate | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.9647 ± 0.0004 | 0.8741 ± 0.0050 | 0.9431 ± 0.0005 | 0.9053 ± 0.0041 | 0.8022 ± 0.0084 |
| 1:10 | 0.6215 ± 0.0006 | 0.4398 ± 0.0004 | 0.5445 ± 0.0009 | 0.4850 ± 0.0005 | 0.4643 ± 0.0020 |
| 1:100 | 0.4336 ± 0.0002 | 0.2344 ± 0.0001 | 0.3794 ± 0.0006 | 0.2798 ± 0.0002 | 0.2227 ± 0.0008 |
| 1:1000 | 0.1774 ± 0.0002 | 0.0771 ± 0.0001 | 0.1321 ± 0.0003 | 0.1257 ± 0.0004 | 0.1023 ± 0.0006 |

### LightGBM

| rate | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.9612 ± 0.0004 | 0.9187 ± 0.0021 | 0.9447 ± 0.0001 | 0.9201 ± 0.0007 | 0.8533 ± 0.0101 |
| 1:10 | 0.6255 ± 0.0003 | 0.4326 ± 0.0043 | 0.5201 ± 0.0012 | 0.4898 ± 0.0011 | 0.4646 ± 0.0015 |
| 1:100 | 0.4293 ± 0.0000 | 0.2228 ± 0.0000 | 0.3680 ± 0.0000 | 0.2850 ± 0.0000 | 0.2464 ± 0.0000 |
| 1:1000 | 0.1782 ± 0.0000 | 0.0729 ± 0.0000 | 0.1292 ± 0.0000 | 0.1259 ± 0.0000 | 0.1077 ± 0.0000 |

### DNS TF-IDF

| rate | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.5361 ± 0.0000 | 0.5217 ± 0.0000 | 0.5688 ± 0.0000 | 0.4223 ± 0.0000 | 0.4562 ± 0.0000 |
| 1:10 | 0.1977 ± 0.0000 | 0.1097 ± 0.0000 | 0.1471 ± 0.0000 | 0.0484 ± 0.0000 | 0.0640 ± 0.0000 |
| 1:100 | 0.0713 ± 0.0000 | 0.0117 ± 0.0000 | 0.0239 ± 0.0000 | 0.0253 ± 0.0000 | 0.0225 ± 0.0000 |
| 1:1000 | 0.0085 ± 0.0000 | 0.0020 ± 0.0000 | 0.0033 ± 0.0000 | 0.0005 ± 0.0000 | 0.0005 ± 0.0000 |

## Window macro-F1 (core device set)

### random forest

| rate | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.9287 ± 0.0003 | 0.8763 ± 0.0044 | 0.8870 ± 0.0008 | 0.9290 ± 0.0055 | 0.9007 ± 0.0085 |
| 1:10 | 0.3006 ± 0.0000 | 0.3033 ± 0.0005 | 0.2870 ± 0.0011 | 0.3238 ± 0.0000 | 0.3207 ± 0.0037 |
| 1:100 | 0.1933 ± 0.0000 | 0.1790 ± 0.0002 | 0.1682 ± 0.0006 | 0.1592 ± 0.0000 | 0.1613 ± 0.0022 |
| 1:1000 | 0.0647 ± 0.0006 | 0.0543 ± 0.0000 | 0.0523 ± 0.0006 | 0.0385 ± 0.0000 | 0.0463 ± 0.0000 |

### LightGBM

| rate | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.9289 ± 0.0000 | 0.9167 ± 0.0000 | 0.8909 ± 0.0000 | 0.9846 ± 0.0010 | 0.9870 ± 0.0006 |
| 1:10 | 0.3005 ± 0.0000 | 0.2735 ± 0.0072 | 0.2901 ± 0.0000 | 0.3229 ± 0.0015 | 0.3223 ± 0.0030 |
| 1:100 | 0.1933 ± 0.0000 | 0.1594 ± 0.0000 | 0.1634 ± 0.0000 | 0.1649 ± 0.0000 | 0.1722 ± 0.0000 |
| 1:1000 | 0.0644 ± 0.0000 | 0.0463 ± 0.0000 | 0.0497 ± 0.0000 | 0.0370 ± 0.0000 | 0.0477 ± 0.0000 |

### DNS TF-IDF

| rate | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.6415 ± 0.0000 | 0.7103 ± 0.0000 | 0.7009 ± 0.0000 | 0.7561 ± 0.0000 | 0.7379 ± 0.0000 |
| 1:10 | 0.0841 ± 0.0000 | 0.0771 ± 0.0000 | 0.0801 ± 0.0000 | 0.0678 ± 0.0000 | 0.0664 ± 0.0000 |
| 1:100 | 0.0147 ± 0.0000 | 0.0137 ± 0.0000 | 0.0129 ± 0.0000 | 0.0088 ± 0.0000 | 0.0068 ± 0.0000 |
| 1:1000 | 0.0027 ± 0.0000 | 0.0018 ± 0.0000 | 0.0024 ± 0.0000 | 0.0010 ± 0.0000 | 0.0000 ± 0.0000 |

## AUT

`aut_equal` and `aut_time` are on window macro-F1 (missed = wrong); `aut_equal_covered` repeats the equal-spacing AUT on covered-only F1.

| model | rate | device set | n | AUT (equal) | AUT (time) | AUT (covered) |
|---|---|---|---|---|---|---|
| DNS TF-IDF | 1:1 | core | 4 | 0.7271 | 0.7250 | 0.8333 |
| DNS TF-IDF | 1:1 | per_horizon | 4 | 0.4934 | 0.5007 | 0.6777 |
| DNS TF-IDF | 1:10 | core | 4 | 0.0732 | 0.0742 | 0.2500 |
| DNS TF-IDF | 1:10 | per_horizon | 4 | 0.0941 | 0.0999 | 0.4109 |
| DNS TF-IDF | 1:100 | core | 4 | 0.0106 | 0.0110 | 0.2500 |
| DNS TF-IDF | 1:100 | per_horizon | 4 | 0.0221 | 0.0226 | 0.4348 |
| DNS TF-IDF | 1:1000 | core | 4 | 0.0014 | 0.0016 | 0.2083 |
| DNS TF-IDF | 1:1000 | per_horizon | 4 | 0.0017 | 0.0019 | 0.1927 |
| LightGBM | 1:1 | core | 4 | 0.9424 | 0.9357 | 0.9424 |
| LightGBM | 1:1 | per_horizon | 4 | 0.9169 | 0.9252 | 0.9169 |
| LightGBM | 1:10 | core | 4 | 0.3036 | 0.3021 | 0.4847 |
| LightGBM | 1:10 | per_horizon | 4 | 0.4862 | 0.4927 | 0.6189 |
| LightGBM | 1:100 | core | 4 | 0.1647 | 0.1641 | 0.4906 |
| LightGBM | 1:100 | per_horizon | 4 | 0.2959 | 0.3085 | 0.6388 |
| LightGBM | 1:1000 | core | 4 | 0.0446 | 0.0445 | 0.4682 |
| LightGBM | 1:1000 | per_horizon | 4 | 0.1152 | 0.1185 | 0.6408 |
| random forest | 1:1 | core | 4 | 0.9015 | 0.9017 | 0.9015 |
| random forest | 1:1 | per_horizon | 4 | 0.8955 | 0.9090 | 0.8955 |
| random forest | 1:10 | core | 4 | 0.3076 | 0.3052 | 0.4886 |
| random forest | 1:10 | per_horizon | 4 | 0.4938 | 0.5023 | 0.6272 |
| random forest | 1:100 | core | 4 | 0.1659 | 0.1660 | 0.4892 |
| random forest | 1:100 | per_horizon | 4 | 0.2959 | 0.3112 | 0.6235 |
| random forest | 1:1000 | core | 4 | 0.0470 | 0.0471 | 0.4922 |
| random forest | 1:1000 | per_horizon | 4 | 0.1158 | 0.1198 | 0.6385 |

## +0 leakage gap (flow level, RF/LightGBM)

Random split over the same train+plus0 flows (23 of 30 days) against the chronological +0 flow-level macro-F1. A positive gap is the random split looking too good; window metrics are not computed for the random split.

| model | rate | chronological +0 | random +0 | gap |
|---|---|---|---|---|
| random forest | 1:1 | 0.7671 | 0.7740 | 0.0068 |
| random forest | 1:10 | 0.7976 | 0.8293 | 0.0317 |
| random forest | 1:100 | 0.8600 | 0.8731 | 0.0131 |
| random forest | 1:1000 | 0.8767 | 0.8289 | -0.0478 |
| LightGBM | 1:1 | 0.7589 | 0.7637 | 0.0048 |
| LightGBM | 1:10 | 0.7810 | 0.8118 | 0.0308 |
| LightGBM | 1:100 | 0.8421 | 0.8752 | 0.0331 |
| LightGBM | 1:1000 | 0.7850 | 0.8395 | 0.0546 |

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
| 1:10 | per_horizon | 0.2721 | 0.1053 | 0.1512 | 0.1627 | 0.1945 |
| 1:10 | core | 0.1527 | 0.1279 | 0.1323 | 0.1156 | 0.1129 |
| 1:100 | per_horizon | 0.0575 | 0.0136 | 0.0211 | 0.0206 | 0.0222 |
| 1:100 | core | 0.0229 | 0.0198 | 0.0183 | 0.0132 | 0.0101 |
| 1:1000 | per_horizon | 0.0066 | 0.0014 | 0.0026 | 0.0019 | 0.0028 |
| 1:1000 | core | 0.0041 | 0.0025 | 0.0033 | 0.0015 | 0.0000 |

## Caveats

- Each horizon week has at most 8 devices (4 in core), so every number carries that sample size; n_devices is printed under the figure ticks and in the JSON.
- The per-horizon device sets differ between weeks, so the `per_horizon` curve mixes device drift with a change of scored devices. The `core` curve keeps the same 4 devices throughout and is the cleanest drift signal; the label set (14 devices) is always the training set.
- Seeds: 3 for RF/LightGBM. LightGBM without bagging is deterministic, so its seed spread is 0; the DNS TF-IDF model is deterministic and is fitted once per rate (n_seeds=1).
- Rates are not compared on the same flows: sampling changes which flows exist, so a higher F1 at a sparser rate means a different task, not a better one.
- Coverage does not depend on the RF/LightGBM seed; the DNS model has its own, usually much lower, coverage.
