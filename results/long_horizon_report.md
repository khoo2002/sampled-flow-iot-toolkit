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
![Window F1 vs horizon](figures/long_horizon_f1_vs_horizon.png)

![Window F1 vs rate](figures/long_horizon_f1_vs_rate.png)

## Window macro-F1 (per_horizon device set)

### random forest

| rate | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.9837 ± 0.0003 | 0.9094 ± 0.0110 | 0.9952 ± 0.0011 | 0.9028 ± 0.0072 | 0.7984 ± 0.0070 |
| 1:10 | 0.9345 ± 0.0003 | 0.8729 ± 0.0118 | 0.9165 ± 0.0043 | 0.8832 ± 0.0164 | 0.8073 ± 0.0119 |
| 1:100 | 0.7940 ± 0.0002 | 0.7536 ± 0.0008 | 0.7828 ± 0.0002 | 0.6340 ± 0.0005 | 0.6655 ± 0.0003 |
| 1:1000 | 0.2864 ± 0.0004 | 0.1738 ± 0.0000 | 0.2498 ± 0.0168 | 0.2953 ± 0.0011 | 0.2712 ± 0.0002 |

### LightGBM

| rate | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.9776 ± 0.0016 | 0.9557 ± 0.0033 | 0.9970 ± 0.0002 | 0.9216 ± 0.0003 | 0.8742 ± 0.0224 |
| 1:10 | 0.9500 ± 0.0019 | 0.8948 ± 0.0011 | 0.9120 ± 0.0003 | 0.9081 ± 0.0002 | 0.7796 ± 0.0031 |
| 1:100 | 0.7986 ± 0.0000 | 0.7525 ± 0.0000 | 0.7818 ± 0.0000 | 0.6240 ± 0.0000 | 0.6501 ± 0.0000 |
| 1:1000 | 0.2643 ± 0.0000 | 0.1712 ± 0.0000 | 0.2478 ± 0.0000 | 0.2867 ± 0.0000 | 0.2692 ± 0.0000 |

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
| 1:1 | 0.9950 ± 0.0003 | 0.9515 ± 0.0181 | 0.9913 ± 0.0021 | 0.9338 ± 0.0112 | 0.9076 ± 0.0124 |
| 1:10 | 0.9176 ± 0.0000 | 0.8346 ± 0.0230 | 0.8450 ± 0.0083 | 0.7992 ± 0.0277 | 0.8110 ± 0.0233 |
| 1:100 | 0.7881 ± 0.0004 | 0.8323 ± 0.0016 | 0.8392 ± 0.0004 | 0.5527 ± 0.0005 | 0.6170 ± 0.0003 |
| 1:1000 | 0.3089 ± 0.0004 | 0.1948 ± 0.0000 | 0.2801 ± 0.0335 | 0.2932 ± 0.0026 | 0.2686 ± 0.0009 |

### LightGBM

| rate | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.9885 ± 0.0054 | 0.9978 ± 0.0000 | 0.9954 ± 0.0002 | 0.9970 ± 0.0007 | 0.9960 ± 0.0007 |
| 1:10 | 0.9278 ± 0.0000 | 0.8743 ± 0.0005 | 0.8553 ± 0.0005 | 0.8335 ± 0.0002 | 0.6913 ± 0.0024 |
| 1:100 | 0.8026 ± 0.0000 | 0.8296 ± 0.0000 | 0.8386 ± 0.0000 | 0.5502 ± 0.0000 | 0.5737 ± 0.0000 |
| 1:1000 | 0.2391 ± 0.0000 | 0.1889 ± 0.0000 | 0.2744 ± 0.0000 | 0.2704 ± 0.0000 | 0.2214 ± 0.0000 |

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
| LightGBM | 1:1 | core | 4 | 0.9964 | 0.9964 | 0.9964 |
| LightGBM | 1:1 | per_horizon | 4 | 0.9445 | 0.9546 | 0.9445 |
| LightGBM | 1:10 | core | 4 | 0.8239 | 0.8375 | 0.8422 |
| LightGBM | 1:10 | per_horizon | 4 | 0.8858 | 0.8980 | 0.9005 |
| LightGBM | 1:100 | core | 4 | 0.6968 | 0.7130 | 0.8545 |
| LightGBM | 1:100 | per_horizon | 4 | 0.7024 | 0.7107 | 0.8675 |
| LightGBM | 1:1000 | core | 4 | 0.2500 | 0.2570 | 0.6737 |
| LightGBM | 1:1000 | per_horizon | 4 | 0.2516 | 0.2528 | 0.7369 |
| random forest | 1:1 | core | 4 | 0.9515 | 0.9586 | 0.9515 |
| random forest | 1:1 | per_horizon | 4 | 0.9173 | 0.9348 | 0.9173 |
| random forest | 1:10 | core | 4 | 0.8223 | 0.8244 | 0.8391 |
| random forest | 1:10 | per_horizon | 4 | 0.8799 | 0.8900 | 0.8937 |
| random forest | 1:100 | core | 4 | 0.7055 | 0.7178 | 0.8653 |
| random forest | 1:100 | per_horizon | 4 | 0.7088 | 0.7161 | 0.8807 |
| random forest | 1:1000 | core | 4 | 0.2683 | 0.2720 | 0.6958 |
| random forest | 1:1000 | per_horizon | 4 | 0.2559 | 0.2573 | 0.7375 |

## +0 leakage gap (flow level, RF/LightGBM)

Random split over the same train+plus0 flows (23 of 30 days) against the chronological +0 flow-level macro-F1. A positive gap is the random split looking too good; window metrics are not computed for the random split.

| model | rate | chronological +0 | random +0 | gap |
|---|---|---|---|---|
| random forest | 1:1 | 0.7675 | 0.7746 | 0.0070 |
| random forest | 1:10 | 0.7957 | 0.8249 | 0.0292 |
| random forest | 1:100 | 0.8879 | 0.9087 | 0.0208 |
| random forest | 1:1000 | 0.8743 | 0.8596 | -0.0147 |
| LightGBM | 1:1 | 0.7572 | 0.7634 | 0.0063 |
| LightGBM | 1:10 | 0.7847 | 0.8147 | 0.0300 |
| LightGBM | 1:100 | 0.8745 | 0.9082 | 0.0337 |
| LightGBM | 1:1000 | 0.7775 | 0.8638 | 0.0863 |

## Per-device recall at 1:1 (RF)

Flow-level recall of the random forest at the reference rate, averaged over seeds, for the scored devices of each horizon.

### per_horizon

| device | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| AmazonEcho | 0.9915 | — | — | — | — |
| AwairAirQuality | 0.7370 | — | — | — | — |
| BelkinWemoMotionSensor | 0.7650 | — | 0.6739 | — | — |
| BelkinWemoSwitch | 0.2824 | 0.1150 | 0.3505 | — | — |
| HPPrinter | 0.7433 | 0.7544 | — | 0.7865 | 0.7875 |
| LiFXBulb | 0.9625 | — | — | 0.9345 | 0.9795 |
| NestDropCam | 0.8780 | 0.6724 | 0.8812 | 0.5608 | 0.5093 |
| NestProtect | 0.8500 | 0.8415 | 0.8519 | 0.8105 | 0.8095 |
| NetatmoWeatherStation | 0.9049 | 0.8946 | 0.8978 | 0.7957 | 0.7967 |
| NetatmoWelcome | 0.6010 | 0.2393 | 0.3941 | 0.6057 | — |
| SamsungCamera | 0.7998 | — | — | 0.3987 | 0.3863 |
| SamsungSmartThings | 0.9924 | 0.9939 | — | — | 0.2680 |
| TribySpeaker | 0.9718 | — | 0.9829 | — | — |
| WithingsSmartScale | 0.9355 | 0.9492 | 0.9649 | 0.7547 | 0.7586 |

### core

| device | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| NestDropCam | 0.8780 | 0.6724 | 0.8812 | 0.5608 | 0.5093 |
| NestProtect | 0.8500 | 0.8415 | 0.8519 | 0.8105 | 0.8095 |
| NetatmoWeatherStation | 0.9049 | 0.8946 | 0.8978 | 0.7957 | 0.7967 |
| WithingsSmartScale | 0.9355 | 0.9492 | 0.9649 | 0.7547 | 0.7586 |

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
