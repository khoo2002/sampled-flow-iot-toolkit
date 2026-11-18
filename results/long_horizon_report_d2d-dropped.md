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
![Window F1 vs horizon](figures/long_horizon_f1_vs_horizon_d2d-dropped.png)

![Window F1 vs rate](figures/long_horizon_f1_vs_rate_d2d-dropped.png)

## Window macro-F1 (per_horizon device set)

### random forest

| rate | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.9783 ± 0.0007 | 0.9472 ± 0.0021 | 0.9788 ± 0.0002 | 0.9345 ± 0.0031 | 0.8255 ± 0.0033 |
| 1:10 | 0.9334 ± 0.0002 | 0.8922 ± 0.0042 | 0.9056 ± 0.0014 | 0.8900 ± 0.0075 | 0.8108 ± 0.0028 |
| 1:100 | 0.7638 ± 0.0022 | 0.7580 ± 0.0040 | 0.7220 ± 0.0047 | 0.6344 ± 0.0005 | 0.6676 ± 0.0044 |
| 1:1000 | 0.2567 ± 0.0004 | 0.1738 ± 0.0000 | 0.1929 ± 0.0001 | 0.2939 ± 0.0002 | 0.2692 ± 0.0002 |

### LightGBM

| rate | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.9731 ± 0.0046 | 0.9731 ± 0.0002 | 0.9639 ± 0.0017 | 0.9650 ± 0.0010 | 0.8696 ± 0.0091 |
| 1:10 | 0.9441 ± 0.0014 | 0.9003 ± 0.0009 | 0.8916 ± 0.0006 | 0.9056 ± 0.0086 | 0.8031 ± 0.0228 |
| 1:100 | 0.7674 ± 0.0000 | 0.7532 ± 0.0000 | 0.7205 ± 0.0000 | 0.6178 ± 0.0000 | 0.6554 ± 0.0000 |
| 1:1000 | 0.2519 ± 0.0000 | 0.1698 ± 0.0000 | 0.2094 ± 0.0000 | 0.2832 ± 0.0000 | 0.2929 ± 0.0000 |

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
| 1:1 | 0.9950 ± 0.0003 | 0.9518 ± 0.0053 | 0.9921 ± 0.0002 | 0.9350 ± 0.0058 | 0.9121 ± 0.0062 |
| 1:10 | 0.9181 ± 0.0000 | 0.8510 ± 0.0084 | 0.8483 ± 0.0020 | 0.8167 ± 0.0126 | 0.8280 ± 0.0041 |
| 1:100 | 0.7926 ± 0.0074 | 0.8361 ± 0.0082 | 0.8284 ± 0.0086 | 0.5525 ± 0.0006 | 0.6158 ± 0.0000 |
| 1:1000 | 0.3084 ± 0.0007 | 0.1948 ± 0.0000 | 0.2414 ± 0.0000 | 0.2903 ± 0.0000 | 0.2675 ± 0.0000 |

### LightGBM

| rate | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.9917 ± 0.0054 | 0.9978 ± 0.0000 | 0.9953 ± 0.0000 | 0.9974 ± 0.0007 | 0.9972 ± 0.0011 |
| 1:10 | 0.9279 ± 0.0000 | 0.8694 ± 0.0018 | 0.8536 ± 0.0009 | 0.8348 ± 0.0169 | 0.7464 ± 0.0491 |
| 1:100 | 0.8026 ± 0.0000 | 0.8255 ± 0.0000 | 0.8302 ± 0.0000 | 0.5311 ± 0.0000 | 0.5718 ± 0.0000 |
| 1:1000 | 0.2992 ± 0.0000 | 0.1861 ± 0.0000 | 0.2739 ± 0.0000 | 0.2667 ± 0.0000 | 0.2708 ± 0.0000 |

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
| LightGBM | 1:1 | core | 4 | 0.9967 | 0.9966 | 0.9967 |
| LightGBM | 1:1 | per_horizon | 4 | 0.9501 | 0.9583 | 0.9501 |
| LightGBM | 1:10 | core | 4 | 0.8321 | 0.8408 | 0.8504 |
| LightGBM | 1:10 | per_horizon | 4 | 0.8830 | 0.8911 | 0.8977 |
| LightGBM | 1:100 | core | 4 | 0.6867 | 0.7018 | 0.8397 |
| LightGBM | 1:100 | per_horizon | 4 | 0.6809 | 0.6830 | 0.8541 |
| LightGBM | 1:1000 | core | 4 | 0.2563 | 0.2588 | 0.6475 |
| LightGBM | 1:1000 | per_horizon | 4 | 0.2413 | 0.2369 | 0.7140 |
| random forest | 1:1 | core | 4 | 0.9530 | 0.9597 | 0.9530 |
| random forest | 1:1 | per_horizon | 4 | 0.9332 | 0.9466 | 0.9332 |
| random forest | 1:10 | core | 4 | 0.8348 | 0.8357 | 0.8522 |
| random forest | 1:10 | per_horizon | 4 | 0.8823 | 0.8908 | 0.8964 |
| random forest | 1:100 | core | 4 | 0.7023 | 0.7137 | 0.8620 |
| random forest | 1:100 | per_horizon | 4 | 0.6897 | 0.6912 | 0.8713 |
| random forest | 1:1000 | core | 4 | 0.2543 | 0.2545 | 0.6621 |
| random forest | 1:1000 | per_horizon | 4 | 0.2361 | 0.2325 | 0.7112 |

## +0 leakage gap (flow level, RF/LightGBM)

Random split over the same train+plus0 flows (23 of 30 days) against the chronological +0 flow-level macro-F1. A positive gap is the random split looking too good; window metrics are not computed for the random split.

| model | rate | chronological +0 | random +0 | gap |
|---|---|---|---|---|
| random forest | 1:1 | 0.7354 | 0.7437 | 0.0083 |
| random forest | 1:10 | 0.7698 | 0.8052 | 0.0353 |
| random forest | 1:100 | 0.8713 | 0.8870 | 0.0157 |
| random forest | 1:1000 | 0.8538 | 0.8477 | -0.0060 |
| LightGBM | 1:1 | 0.7278 | 0.7331 | 0.0053 |
| LightGBM | 1:10 | 0.7534 | 0.7919 | 0.0385 |
| LightGBM | 1:100 | 0.8782 | 0.8876 | 0.0095 |
| LightGBM | 1:1000 | 0.8137 | 0.8512 | 0.0375 |

## Per-device recall at 1:1 (RF)

Flow-level recall of the random forest at the reference rate, averaged over seeds, for the scored devices of each horizon.

### per_horizon

| device | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| AmazonEcho | 0.9919 | — | — | — | — |
| AwairAirQuality | 0.7370 | — | — | — | — |
| BelkinWemoMotionSensor | 0.4914 | — | 0.5153 | — | — |
| BelkinWemoSwitch | 0.1291 | 0.1105 | 0.1197 | — | — |
| HPPrinter | 0.7405 | 0.7514 | — | 0.7841 | 0.7853 |
| LiFXBulb | 0.9623 | — | — | 0.9336 | 0.9792 |
| NestDropCam | 0.8770 | 0.6705 | 0.8918 | 0.5624 | 0.5347 |
| NestProtect | 0.8500 | 0.8415 | 0.8519 | 0.8105 | 0.8095 |
| NetatmoWeatherStation | 0.9049 | 0.8946 | 0.8978 | 0.7955 | 0.7967 |
| NetatmoWelcome | 0.5985 | 0.2358 | 0.3908 | 0.6026 | — |
| SamsungCamera | 0.7851 | — | — | 0.4000 | 0.3872 |
| SamsungSmartThings | 0.9924 | 0.9939 | — | — | 0.2690 |
| TribySpeaker | 0.9717 | — | 0.9818 | — | — |
| WithingsSmartScale | 0.9355 | 0.9492 | 0.9649 | 0.7547 | 0.7586 |

### core

| device | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| NestDropCam | 0.8770 | 0.6705 | 0.8918 | 0.5624 | 0.5347 |
| NestProtect | 0.8500 | 0.8415 | 0.8519 | 0.8105 | 0.8095 |
| NetatmoWeatherStation | 0.9049 | 0.8946 | 0.8978 | 0.7955 | 0.7967 |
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
