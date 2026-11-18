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
![Window F1 vs horizon](figures/long_horizon_f1_vs_horizon_d2d-dropped_export.png)

![Window F1 vs rate](figures/long_horizon_f1_vs_rate_d2d-dropped_export.png)

## Window macro-F1 (per_horizon device set)

### random forest

| rate | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.9597 ± 0.0001 | 0.9057 ± 0.0056 | 0.9265 ± 0.0007 | 0.9300 ± 0.0057 | 0.8226 ± 0.0066 |
| 1:10 | 0.9182 ± 0.0006 | 0.8774 ± 0.0108 | 0.8894 ± 0.0039 | 0.8659 ± 0.0160 | 0.7960 ± 0.0069 |
| 1:100 | 0.7400 ± 0.0023 | 0.7538 ± 0.0032 | 0.7061 ± 0.0043 | 0.6380 ± 0.0004 | 0.6695 ± 0.0008 |
| 1:1000 | 0.2457 ± 0.0004 | 0.1785 ± 0.0000 | 0.1947 ± 0.0119 | 0.2934 ± 0.0004 | 0.2653 ± 0.0001 |

### LightGBM

| rate | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.9563 ± 0.0042 | 0.9334 ± 0.0004 | 0.9036 ± 0.0076 | 0.9595 ± 0.0012 | 0.8597 ± 0.0323 |
| 1:10 | 0.9302 ± 0.0003 | 0.8993 ± 0.0011 | 0.8943 ± 0.0015 | 0.9031 ± 0.0045 | 0.8067 ± 0.0138 |
| 1:100 | 0.7420 ± 0.0000 | 0.7450 ± 0.0000 | 0.7049 ± 0.0000 | 0.6214 ± 0.0000 | 0.6528 ± 0.0000 |
| 1:1000 | 0.2410 ± 0.0000 | 0.1742 ± 0.0000 | 0.2023 ± 0.0000 | 0.2796 ± 0.0000 | 0.2880 ± 0.0000 |

### DNS TF-IDF

| rate | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.5361 ± 0.0000 | 0.5217 ± 0.0000 | 0.5688 ± 0.0000 | 0.4223 ± 0.0000 | 0.4562 ± 0.0000 |
| 1:10 | 0.3238 ± 0.0000 | 0.2857 ± 0.0000 | 0.3499 ± 0.0000 | 0.1817 ± 0.0000 | 0.2101 ± 0.0000 |
| 1:100 | 0.0748 ± 0.0000 | 0.0141 ± 0.0000 | 0.0532 ± 0.0000 | 0.0533 ± 0.0000 | 0.0230 ± 0.0000 |
| 1:1000 | 0.0091 ± 0.0000 | 0.0020 ± 0.0000 | 0.0033 ± 0.0000 | 0.0005 ± 0.0000 | 0.0005 ± 0.0000 |

## Window macro-F1 (core device set)

### random forest

| rate | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.9294 ± 0.0000 | 0.8718 ± 0.0096 | 0.8868 ± 0.0004 | 0.9219 ± 0.0080 | 0.9000 ± 0.0135 |
| 1:10 | 0.8723 ± 0.0000 | 0.8201 ± 0.0218 | 0.8210 ± 0.0074 | 0.7749 ± 0.0272 | 0.8015 ± 0.0142 |
| 1:100 | 0.7106 ± 0.0070 | 0.8310 ± 0.0064 | 0.7986 ± 0.0081 | 0.5563 ± 0.0003 | 0.6107 ± 0.0003 |
| 1:1000 | 0.2693 ± 0.0008 | 0.2037 ± 0.0000 | 0.2453 ± 0.0241 | 0.2888 ± 0.0008 | 0.2593 ± 0.0000 |

### LightGBM

| rate | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.9268 ± 0.0028 | 0.9171 ± 0.0000 | 0.8909 ± 0.0000 | 0.9849 ± 0.0011 | 0.9860 ± 0.0030 |
| 1:10 | 0.8819 ± 0.0000 | 0.8675 ± 0.0021 | 0.8392 ± 0.0018 | 0.8298 ± 0.0089 | 0.7526 ± 0.0332 |
| 1:100 | 0.7153 ± 0.0000 | 0.8128 ± 0.0000 | 0.7993 ± 0.0000 | 0.5360 ± 0.0000 | 0.5690 ± 0.0000 |
| 1:1000 | 0.2604 ± 0.0000 | 0.1945 ± 0.0000 | 0.2605 ± 0.0000 | 0.2608 ± 0.0000 | 0.2609 ± 0.0000 |

### DNS TF-IDF

| rate | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.6415 ± 0.0000 | 0.7103 ± 0.0000 | 0.7009 ± 0.0000 | 0.7561 ± 0.0000 | 0.7379 ± 0.0000 |
| 1:10 | 0.3796 ± 0.0000 | 0.4281 ± 0.0000 | 0.4586 ± 0.0000 | 0.3343 ± 0.0000 | 0.3589 ± 0.0000 |
| 1:100 | 0.0187 ± 0.0000 | 0.0181 ± 0.0000 | 0.0685 ± 0.0000 | 0.0648 ± 0.0000 | 0.0078 ± 0.0000 |
| 1:1000 | 0.0038 ± 0.0000 | 0.0018 ± 0.0000 | 0.0024 ± 0.0000 | 0.0010 ± 0.0000 | 0.0000 ± 0.0000 |

## AUT

`aut_equal` and `aut_time` are on window macro-F1 (missed = wrong); `aut_equal_covered` repeats the equal-spacing AUT on covered-only F1.

| model | rate | device set | n | AUT (equal) | AUT (time) | AUT (covered) |
|---|---|---|---|---|---|---|
| DNS TF-IDF | 1:1 | core | 4 | 0.7271 | 0.7250 | 0.8333 |
| DNS TF-IDF | 1:1 | per_horizon | 4 | 0.4934 | 0.5007 | 0.6777 |
| DNS TF-IDF | 1:10 | core | 4 | 0.3955 | 0.4019 | 0.8056 |
| DNS TF-IDF | 1:10 | per_horizon | 4 | 0.2598 | 0.2696 | 0.6888 |
| DNS TF-IDF | 1:100 | core | 4 | 0.0488 | 0.0555 | 0.4167 |
| DNS TF-IDF | 1:100 | per_horizon | 4 | 0.0417 | 0.0455 | 0.5161 |
| DNS TF-IDF | 1:1000 | core | 4 | 0.0014 | 0.0016 | 0.2083 |
| DNS TF-IDF | 1:1000 | per_horizon | 4 | 0.0017 | 0.0019 | 0.1927 |
| LightGBM | 1:1 | core | 4 | 0.9424 | 0.9357 | 0.9424 |
| LightGBM | 1:1 | per_horizon | 4 | 0.9199 | 0.9246 | 0.9199 |
| LightGBM | 1:10 | core | 4 | 0.8263 | 0.8331 | 0.8583 |
| LightGBM | 1:10 | per_horizon | 4 | 0.8835 | 0.8915 | 0.9049 |
| LightGBM | 1:100 | core | 4 | 0.6754 | 0.6885 | 0.8401 |
| LightGBM | 1:100 | per_horizon | 4 | 0.6751 | 0.6764 | 0.8541 |
| LightGBM | 1:1000 | core | 4 | 0.2497 | 0.2515 | 0.6459 |
| LightGBM | 1:1000 | per_horizon | 4 | 0.2377 | 0.2328 | 0.7132 |
| random forest | 1:1 | core | 4 | 0.8982 | 0.8984 | 0.8982 |
| random forest | 1:1 | per_horizon | 4 | 0.9069 | 0.9168 | 0.9069 |
| random forest | 1:10 | core | 4 | 0.8022 | 0.8028 | 0.8327 |
| random forest | 1:10 | per_horizon | 4 | 0.8640 | 0.8721 | 0.8844 |
| random forest | 1:100 | core | 4 | 0.6919 | 0.7013 | 0.8639 |
| random forest | 1:100 | per_horizon | 4 | 0.6853 | 0.6854 | 0.8733 |
| random forest | 1:1000 | core | 4 | 0.2552 | 0.2562 | 0.6788 |
| random forest | 1:1000 | per_horizon | 4 | 0.2366 | 0.2334 | 0.7213 |

## +0 leakage gap (flow level, RF/LightGBM)

Random split over the same train+plus0 flows (23 of 30 days) against the chronological +0 flow-level macro-F1. A positive gap is the random split looking too good; window metrics are not computed for the random split.

| model | rate | chronological +0 | random +0 | gap |
|---|---|---|---|---|
| random forest | 1:1 | 0.7354 | 0.7438 | 0.0084 |
| random forest | 1:10 | 0.7707 | 0.8058 | 0.0351 |
| random forest | 1:100 | 0.8729 | 0.8858 | 0.0129 |
| random forest | 1:1000 | 0.8536 | 0.8470 | -0.0066 |
| LightGBM | 1:1 | 0.7244 | 0.7325 | 0.0082 |
| LightGBM | 1:10 | 0.7536 | 0.7926 | 0.0390 |
| LightGBM | 1:100 | 0.8782 | 0.8860 | 0.0078 |
| LightGBM | 1:1000 | 0.8137 | 0.8506 | 0.0370 |

## Per-device recall at 1:1 (RF)

Flow-level recall of the random forest at the reference rate, averaged over seeds, for the scored devices of each horizon.

### per_horizon

| device | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| AmazonEcho | 0.9907 | — | — | — | — |
| AwairAirQuality | 0.7370 | — | — | — | — |
| BelkinWemoMotionSensor | 0.4912 | — | 0.5149 | — | — |
| BelkinWemoSwitch | 0.1287 | 0.1112 | 0.1192 | — | — |
| HPPrinter | 0.7403 | 0.7512 | — | 0.7839 | 0.7852 |
| LiFXBulb | 0.9626 | — | — | 0.9337 | 0.9792 |
| NestDropCam | 0.8800 | 0.6734 | 0.8883 | 0.5632 | 0.5220 |
| NestProtect | 0.8500 | 0.8415 | 0.8519 | 0.8105 | 0.8095 |
| NetatmoWeatherStation | 0.9049 | 0.8946 | 0.8978 | 0.7953 | 0.7964 |
| NetatmoWelcome | 0.5984 | 0.2356 | 0.3906 | 0.6026 | — |
| SamsungCamera | 0.7807 | — | — | 0.4006 | 0.3878 |
| SamsungSmartThings | 0.9924 | 0.9939 | — | — | 0.2690 |
| TribySpeaker | 0.9718 | — | 0.9835 | — | — |
| WithingsSmartScale | 0.9355 | 0.9492 | 0.9766 | 0.7547 | 0.7586 |

### core

| device | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| NestDropCam | 0.8800 | 0.6734 | 0.8883 | 0.5632 | 0.5220 |
| NestProtect | 0.8500 | 0.8415 | 0.8519 | 0.8105 | 0.8095 |
| NetatmoWeatherStation | 0.9049 | 0.8946 | 0.8978 | 0.7953 | 0.7964 |
| WithingsSmartScale | 0.9355 | 0.9492 | 0.9766 | 0.7547 | 0.7586 |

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
