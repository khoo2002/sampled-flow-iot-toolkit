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

- **Windows.** The reference universe of a horizon is built from that horizon's 1:1 flows (10-minute bins, `flow_start_ms // (bin_minutes * 60_000)`); for +0 it is the 1:1 chronological test split after the boundary drop, exactly like the Task F window evaluation.
- **Missed = wrong.** A universe window with no prediction is labelled `none` and counts as a miss for its device; the window macro-F1 averages over the scored devices. Coverage and the covered-only macro-F1 (skip the missed windows) are reported next to it.
- **Device-set restriction.** Each horizon is scored on two sets: `per_horizon` (the devices the design found in that week, intersected with the label set) and `core` (the devices present in every week). Predictions of any label-set class are allowed, so predicting an unscored device is a mistake, not a window that drops out.
- **DNS TF-IDF.** The fifth model reads `requested_server_name` at window level only (a document per (device, bin) = its DNS lookups); the column stays blocked for RF/LightGBM. Windows without a DNS name have no prediction, so its coverage is the fraction of windows it could score and its covered-only F1 is the 'skip windows with no DNS' number.
- **AUT.** `aut_equal` is the TESSERACT area for equally spaced test periods, `aut_time` divides the trapezoidal area by the span of `horizon_days`; both are computed on the 4 test horizons, never on +0 (training-period performance).
- **Random split at +0.** For RF and LightGBM the train+plus0 flows are also split at random (23 of 30 days) to show the leakage gap at flow level; its test windows are fragments of arbitrary periods, so no window metrics are computed for it.
![Window F1 vs horizon](figures/long_horizon_f1_vs_horizon_no-src-port.png)

![Window F1 vs rate](figures/long_horizon_f1_vs_rate_no-src-port.png)

## Window macro-F1 (per_horizon device set)

### random forest

| rate | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.9803 ± 0.0004 | 0.9314 ± 0.0026 | 0.9943 ± 0.0003 | 0.9004 ± 0.0018 | 0.7602 ± 0.0017 |
| 1:10 | 0.9365 ± 0.0001 | 0.8676 ± 0.0170 | 0.9142 ± 0.0059 | 0.8790 ± 0.0173 | 0.7853 ± 0.0126 |
| 1:100 | 0.7939 ± 0.0008 | 0.7603 ± 0.0009 | 0.7806 ± 0.0003 | 0.6339 ± 0.0003 | 0.6497 ± 0.0046 |
| 1:1000 | 0.2806 ± 0.0004 | 0.1743 ± 0.0000 | 0.2353 ± 0.0003 | 0.2979 ± 0.0002 | 0.2703 ± 0.0002 |

### LightGBM

| rate | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.9700 ± 0.0022 | 0.9361 ± 0.0017 | 0.9967 ± 0.0001 | 0.9206 ± 0.0006 | 0.8168 ± 0.0056 |
| 1:10 | 0.9435 ± 0.0010 | 0.8923 ± 0.0008 | 0.9129 ± 0.0002 | 0.9055 ± 0.0009 | 0.8027 ± 0.0076 |
| 1:100 | 0.7956 ± 0.0000 | 0.7572 ± 0.0000 | 0.7771 ± 0.0000 | 0.6286 ± 0.0000 | 0.6370 ± 0.0000 |
| 1:1000 | 0.2804 ± 0.0000 | 0.1725 ± 0.0000 | 0.2370 ± 0.0000 | 0.2924 ± 0.0000 | 0.2683 ± 0.0000 |

### DNS TF-IDF

| rate | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.5586 ± 0.0000 | 0.5236 ± 0.0000 | 0.5794 ± 0.0000 | 0.4214 ± 0.0000 | 0.4620 ± 0.0000 |
| 1:10 | 0.3395 ± 0.0000 | 0.2863 ± 0.0000 | 0.3593 ± 0.0000 | 0.1817 ± 0.0000 | 0.2130 ± 0.0000 |
| 1:100 | 0.0742 ± 0.0000 | 0.0136 ± 0.0000 | 0.0585 ± 0.0000 | 0.0533 ± 0.0000 | 0.0230 ± 0.0000 |
| 1:1000 | 0.0092 ± 0.0000 | 0.0019 ± 0.0000 | 0.0032 ± 0.0000 | 0.0005 ± 0.0000 | 0.0005 ± 0.0000 |

## Window macro-F1 (core device set)

### random forest

| rate | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.9953 ± 0.0000 | 0.9500 ± 0.0038 | 0.9907 ± 0.0006 | 0.9303 ± 0.0025 | 0.8960 ± 0.0029 |
| 1:10 | 0.9179 ± 0.0003 | 0.8242 ± 0.0344 | 0.8399 ± 0.0121 | 0.7928 ± 0.0283 | 0.8075 ± 0.0176 |
| 1:100 | 0.8007 ± 0.0004 | 0.8483 ± 0.0002 | 0.8388 ± 0.0005 | 0.5515 ± 0.0010 | 0.6172 ± 0.0000 |
| 1:1000 | 0.3190 ± 0.0000 | 0.1948 ± 0.0000 | 0.2587 ± 0.0000 | 0.2947 ± 0.0000 | 0.2692 ± 0.0000 |

### LightGBM

| rate | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.9858 ± 0.0084 | 0.9975 ± 0.0002 | 0.9953 ± 0.0000 | 0.9962 ± 0.0006 | 0.9952 ± 0.0057 |
| 1:10 | 0.9270 ± 0.0015 | 0.8715 ± 0.0006 | 0.8418 ± 0.0006 | 0.8301 ± 0.0020 | 0.8194 ± 0.0098 |
| 1:100 | 0.8026 ± 0.0000 | 0.8353 ± 0.0000 | 0.8503 ± 0.0000 | 0.5477 ± 0.0000 | 0.6145 ± 0.0000 |
| 1:1000 | 0.3197 ± 0.0000 | 0.1917 ± 0.0000 | 0.2567 ± 0.0000 | 0.2810 ± 0.0000 | 0.2692 ± 0.0000 |

### DNS TF-IDF

| rate | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.7195 ± 0.0000 | 0.7140 ± 0.0000 | 0.7231 ± 0.0000 | 0.7560 ± 0.0000 | 0.7488 ± 0.0000 |
| 1:10 | 0.4361 ± 0.0000 | 0.4291 ± 0.0000 | 0.4787 ± 0.0000 | 0.3343 ± 0.0000 | 0.3644 ± 0.0000 |
| 1:100 | 0.0177 ± 0.0000 | 0.0171 ± 0.0000 | 0.0796 ± 0.0000 | 0.0648 ± 0.0000 | 0.0078 ± 0.0000 |
| 1:1000 | 0.0035 ± 0.0000 | 0.0017 ± 0.0000 | 0.0022 ± 0.0000 | 0.0010 ± 0.0000 | 0.0000 ± 0.0000 |

## AUT

`aut_equal` and `aut_time` are on window macro-F1 (missed = wrong); `aut_equal_covered` repeats the equal-spacing AUT on covered-only F1.

| model | rate | device set | n | AUT (equal) | AUT (time) | AUT (covered) |
|---|---|---|---|---|---|---|
| DNS TF-IDF | 1:1 | core | 4 | 0.7368 | 0.7357 | 0.8333 |
| DNS TF-IDF | 1:1 | per_horizon | 4 | 0.4979 | 0.5056 | 0.6777 |
| DNS TF-IDF | 1:10 | core | 4 | 0.4032 | 0.4109 | 0.8056 |
| DNS TF-IDF | 1:10 | per_horizon | 4 | 0.2635 | 0.2738 | 0.6886 |
| DNS TF-IDF | 1:100 | core | 4 | 0.0523 | 0.0600 | 0.4167 |
| DNS TF-IDF | 1:100 | per_horizon | 4 | 0.0434 | 0.0477 | 0.5161 |
| DNS TF-IDF | 1:1000 | core | 4 | 0.0013 | 0.0015 | 0.2083 |
| DNS TF-IDF | 1:1000 | per_horizon | 4 | 0.0016 | 0.0018 | 0.1927 |
| LightGBM | 1:1 | core | 4 | 0.9959 | 0.9959 | 0.9959 |
| LightGBM | 1:1 | per_horizon | 4 | 0.9313 | 0.9470 | 0.9313 |
| LightGBM | 1:10 | core | 4 | 0.8391 | 0.8400 | 0.8572 |
| LightGBM | 1:10 | per_horizon | 4 | 0.8887 | 0.8989 | 0.9030 |
| LightGBM | 1:100 | core | 4 | 0.7076 | 0.7210 | 0.8654 |
| LightGBM | 1:100 | per_horizon | 4 | 0.7009 | 0.7100 | 0.8684 |
| LightGBM | 1:1000 | core | 4 | 0.2560 | 0.2574 | 0.6632 |
| LightGBM | 1:1000 | per_horizon | 4 | 0.2499 | 0.2504 | 0.7233 |
| random forest | 1:1 | core | 4 | 0.9480 | 0.9559 | 0.9480 |
| random forest | 1:1 | per_horizon | 4 | 0.9135 | 0.9337 | 0.9135 |
| random forest | 1:10 | core | 4 | 0.8162 | 0.8182 | 0.8326 |
| random forest | 1:10 | per_horizon | 4 | 0.8732 | 0.8851 | 0.8866 |
| random forest | 1:100 | core | 4 | 0.7077 | 0.7195 | 0.8676 |
| random forest | 1:100 | per_horizon | 4 | 0.7065 | 0.7148 | 0.8784 |
| random forest | 1:1000 | core | 4 | 0.2618 | 0.2636 | 0.6735 |
| random forest | 1:1000 | per_horizon | 4 | 0.2519 | 0.2521 | 0.7220 |

## +0 leakage gap (flow level, RF/LightGBM)

Random split over the same train+plus0 flows (23 of 30 days) against the chronological +0 flow-level macro-F1. A positive gap is the random split looking too good; window metrics are not computed for the random split.

| model | rate | chronological +0 | random +0 | gap |
|---|---|---|---|---|
| random forest | 1:1 | 0.6906 | 0.7013 | 0.0107 |
| random forest | 1:10 | 0.7382 | 0.7676 | 0.0294 |
| random forest | 1:100 | 0.8643 | 0.8774 | 0.0131 |
| random forest | 1:1000 | 0.8468 | 0.8339 | -0.0129 |
| LightGBM | 1:1 | 0.6873 | 0.6974 | 0.0102 |
| LightGBM | 1:10 | 0.7308 | 0.7675 | 0.0367 |
| LightGBM | 1:100 | 0.8450 | 0.8805 | 0.0355 |
| LightGBM | 1:1000 | 0.8116 | 0.8597 | 0.0481 |

## Per-device recall at 1:1 (RF)

Flow-level recall of the random forest at the reference rate, averaged over seeds, for the scored devices of each horizon.

### per_horizon

| device | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| AmazonEcho | 0.9760 | — | — | — | — |
| AwairAirQuality | 0.5554 | — | — | — | — |
| BelkinWemoMotionSensor | 0.7583 | — | 0.6568 | — | — |
| BelkinWemoSwitch | 0.3145 | 0.1757 | 0.3822 | — | — |
| HPPrinter | 0.7434 | 0.7544 | — | 0.7863 | 0.7875 |
| LiFXBulb | 0.5163 | — | — | 0.5898 | 0.6845 |
| NestDropCam | 0.8810 | 0.6571 | 0.8768 | 0.5466 | 0.4555 |
| NestProtect | 0.8500 | 0.8415 | 0.8519 | 0.8105 | 0.8095 |
| NetatmoWeatherStation | 0.9049 | 0.8946 | 0.8977 | 0.7955 | 0.7964 |
| NetatmoWelcome | 0.5635 | 0.1912 | 0.3321 | 0.5613 | — |
| SamsungCamera | 0.7953 | — | — | 0.3986 | 0.3861 |
| SamsungSmartThings | 0.8493 | 0.8148 | — | — | 0.1290 |
| TribySpeaker | 0.9705 | — | 0.9831 | — | — |
| WithingsSmartScale | 0.9355 | 0.9492 | 0.9532 | 0.7484 | 0.7586 |

### core

| device | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| NestDropCam | 0.8810 | 0.6571 | 0.8768 | 0.5466 | 0.4555 |
| NestProtect | 0.8500 | 0.8415 | 0.8519 | 0.8105 | 0.8095 |
| NetatmoWeatherStation | 0.9049 | 0.8946 | 0.8977 | 0.7955 | 0.7964 |
| WithingsSmartScale | 0.9355 | 0.9492 | 0.9532 | 0.7484 | 0.7586 |

## DNS coverage

Fraction of the per-horizon universe windows the DNS TF-IDF model could score (a window needs at least one DNS lookup with a server name).

| rate | device set | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|---|
| 1:1 | per_horizon | 0.5981 | 0.4328 | 0.4944 | 0.4276 | 0.5677 |
| 1:1 | core | 0.6441 | 0.5981 | 0.5857 | 0.7469 | 0.7451 |
| 1:10 | per_horizon | 0.3161 | 0.1507 | 0.2075 | 0.1732 | 0.2026 |
| 1:10 | core | 0.3252 | 0.3038 | 0.2846 | 0.1507 | 0.1442 |
| 1:100 | per_horizon | 0.0598 | 0.0152 | 0.0246 | 0.0210 | 0.0227 |
| 1:100 | core | 0.0283 | 0.0253 | 0.0267 | 0.0146 | 0.0117 |
| 1:1000 | per_horizon | 0.0071 | 0.0014 | 0.0026 | 0.0019 | 0.0028 |
| 1:1000 | core | 0.0055 | 0.0024 | 0.0031 | 0.0015 | 0.0000 |

## Caveats

- Each horizon week has at most 8 devices (4 in core), so every number carries that sample size; n_devices is printed under the figure ticks and in the JSON.
- The per-horizon device sets differ between weeks, so the `per_horizon` curve mixes device drift with a change of scored devices. The `core` curve keeps the same 4 devices throughout and is the cleanest drift signal; the label set (14 devices) is always the training set.
- Seeds: 3 for RF/LightGBM. LightGBM without bagging is deterministic, so its seed spread is 0; the DNS TF-IDF model is deterministic and is fitted once per rate (n_seeds=1).
- Rates are not compared on the same flows: sampling changes which flows exist, so a higher F1 at a sparser rate means a different task, not a better one.
- Coverage does not depend on the RF/LightGBM seed; the DNS model has its own, usually much lower, coverage.
