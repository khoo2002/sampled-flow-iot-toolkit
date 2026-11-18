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
![Window F1 vs horizon](figures/long_horizon_f1_vs_horizon_no-src-port_export.png)

![Window F1 vs rate](figures/long_horizon_f1_vs_rate_no-src-port_export.png)

## Window macro-F1 (per_horizon device set)

### random forest

| rate | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.9611 ± 0.0002 | 0.8938 ± 0.0054 | 0.9424 ± 0.0004 | 0.9013 ± 0.0056 | 0.7580 ± 0.0126 |
| 1:10 | 0.9233 ± 0.0001 | 0.8661 ± 0.0071 | 0.9032 ± 0.0027 | 0.8622 ± 0.0111 | 0.7741 ± 0.0035 |
| 1:100 | 0.7699 ± 0.0009 | 0.7531 ± 0.0010 | 0.7627 ± 0.0007 | 0.6367 ± 0.0003 | 0.6507 ± 0.0009 |
| 1:1000 | 0.2708 ± 0.0005 | 0.1789 ± 0.0000 | 0.2243 ± 0.0002 | 0.2975 ± 0.0000 | 0.2671 ± 0.0002 |

### LightGBM

| rate | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.9539 ± 0.0006 | 0.8981 ± 0.0019 | 0.9446 ± 0.0000 | 0.9196 ± 0.0007 | 0.8203 ± 0.0059 |
| 1:10 | 0.9296 ± 0.0011 | 0.8925 ± 0.0004 | 0.9056 ± 0.0021 | 0.8995 ± 0.0002 | 0.8052 ± 0.0053 |
| 1:100 | 0.7707 ± 0.0000 | 0.7497 ± 0.0000 | 0.7658 ± 0.0000 | 0.6310 ± 0.0000 | 0.6317 ± 0.0000 |
| 1:1000 | 0.2713 ± 0.0000 | 0.1767 ± 0.0000 | 0.2248 ± 0.0000 | 0.2914 ± 0.0000 | 0.2663 ± 0.0000 |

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
| 1:1 | 0.9294 ± 0.0000 | 0.8732 ± 0.0104 | 0.8868 ± 0.0008 | 0.9224 ± 0.0095 | 0.8908 ± 0.0167 |
| 1:10 | 0.8723 ± 0.0000 | 0.8169 ± 0.0144 | 0.8203 ± 0.0055 | 0.7629 ± 0.0200 | 0.7889 ± 0.0068 |
| 1:100 | 0.7151 ± 0.0004 | 0.8372 ± 0.0000 | 0.8079 ± 0.0004 | 0.5556 ± 0.0008 | 0.6114 ± 0.0010 |
| 1:1000 | 0.2838 ± 0.0004 | 0.2037 ± 0.0000 | 0.2397 ± 0.0000 | 0.2940 ± 0.0000 | 0.2609 ± 0.0000 |

### LightGBM

| rate | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.9287 ± 0.0006 | 0.9168 ± 0.0002 | 0.8909 ± 0.0000 | 0.9847 ± 0.0016 | 0.9842 ± 0.0054 |
| 1:10 | 0.8812 ± 0.0010 | 0.8682 ± 0.0003 | 0.8269 ± 0.0030 | 0.8195 ± 0.0009 | 0.8202 ± 0.0090 |
| 1:100 | 0.7160 ± 0.0000 | 0.8230 ± 0.0000 | 0.8191 ± 0.0000 | 0.5501 ± 0.0000 | 0.6090 ± 0.0000 |
| 1:1000 | 0.2848 ± 0.0000 | 0.1999 ± 0.0000 | 0.2360 ± 0.0000 | 0.2802 ± 0.0000 | 0.2609 ± 0.0000 |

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
| LightGBM | 1:1 | core | 4 | 0.9420 | 0.9355 | 0.9420 |
| LightGBM | 1:1 | per_horizon | 4 | 0.9078 | 0.9195 | 0.9078 |
| LightGBM | 1:10 | core | 4 | 0.8302 | 0.8295 | 0.8624 |
| LightGBM | 1:10 | per_horizon | 4 | 0.8846 | 0.8938 | 0.9058 |
| LightGBM | 1:100 | core | 4 | 0.6951 | 0.7065 | 0.8650 |
| LightGBM | 1:100 | per_horizon | 4 | 0.6959 | 0.7047 | 0.8698 |
| LightGBM | 1:1000 | core | 4 | 0.2489 | 0.2488 | 0.6617 |
| LightGBM | 1:1000 | per_horizon | 4 | 0.2459 | 0.2453 | 0.7222 |
| random forest | 1:1 | core | 4 | 0.8971 | 0.8980 | 0.8971 |
| random forest | 1:1 | per_horizon | 4 | 0.8899 | 0.9066 | 0.8899 |
| random forest | 1:10 | core | 4 | 0.7954 | 0.7967 | 0.8254 |
| random forest | 1:10 | per_horizon | 4 | 0.8618 | 0.8733 | 0.8819 |
| random forest | 1:100 | core | 4 | 0.6959 | 0.7059 | 0.8681 |
| random forest | 1:100 | per_horizon | 4 | 0.7004 | 0.7073 | 0.8791 |
| random forest | 1:1000 | core | 4 | 0.2553 | 0.2559 | 0.6730 |
| random forest | 1:1000 | per_horizon | 4 | 0.2483 | 0.2477 | 0.7218 |

## +0 leakage gap (flow level, RF/LightGBM)

Random split over the same train+plus0 flows (23 of 30 days) against the chronological +0 flow-level macro-F1. A positive gap is the random split looking too good; window metrics are not computed for the random split.

| model | rate | chronological +0 | random +0 | gap |
|---|---|---|---|---|
| random forest | 1:1 | 0.6907 | 0.7009 | 0.0102 |
| random forest | 1:10 | 0.7382 | 0.7677 | 0.0295 |
| random forest | 1:100 | 0.8646 | 0.8784 | 0.0138 |
| random forest | 1:1000 | 0.8466 | 0.8339 | -0.0127 |
| LightGBM | 1:1 | 0.6882 | 0.6981 | 0.0100 |
| LightGBM | 1:10 | 0.7311 | 0.7666 | 0.0355 |
| LightGBM | 1:100 | 0.8450 | 0.8842 | 0.0392 |
| LightGBM | 1:1000 | 0.8116 | 0.8319 | 0.0203 |

## Per-device recall at 1:1 (RF)

Flow-level recall of the random forest at the reference rate, averaged over seeds, for the scored devices of each horizon.

### per_horizon

| device | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| AmazonEcho | 0.9753 | — | — | — | — |
| AwairAirQuality | 0.5554 | — | — | — | — |
| BelkinWemoMotionSensor | 0.7585 | — | 0.6570 | — | — |
| BelkinWemoSwitch | 0.3137 | 0.1751 | 0.3826 | — | — |
| HPPrinter | 0.7431 | 0.7539 | — | 0.7867 | 0.7875 |
| LiFXBulb | 0.5171 | — | — | 0.5910 | 0.6860 |
| NestDropCam | 0.8829 | 0.6811 | 0.8794 | 0.5656 | 0.4848 |
| NestProtect | 0.8500 | 0.8415 | 0.8519 | 0.8105 | 0.8095 |
| NetatmoWeatherStation | 0.9049 | 0.8946 | 0.8978 | 0.7956 | 0.7963 |
| NetatmoWelcome | 0.5630 | 0.1908 | 0.3318 | 0.5611 | — |
| SamsungCamera | 0.7933 | — | — | 0.3988 | 0.3863 |
| SamsungSmartThings | 0.8496 | 0.8145 | — | — | 0.1289 |
| TribySpeaker | 0.9709 | — | 0.9818 | — | — |
| WithingsSmartScale | 0.9355 | 0.9492 | 0.9591 | 0.7421 | 0.7586 |

### core

| device | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| NestDropCam | 0.8829 | 0.6811 | 0.8794 | 0.5656 | 0.4848 |
| NestProtect | 0.8500 | 0.8415 | 0.8519 | 0.8105 | 0.8095 |
| NetatmoWeatherStation | 0.9049 | 0.8946 | 0.8978 | 0.7956 | 0.7963 |
| WithingsSmartScale | 0.9355 | 0.9492 | 0.9591 | 0.7421 | 0.7586 |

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
