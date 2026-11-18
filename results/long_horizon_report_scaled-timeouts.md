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
![Window F1 vs horizon](figures/long_horizon_f1_vs_horizon_scaled-timeouts.png)

![Window F1 vs rate](figures/long_horizon_f1_vs_rate_scaled-timeouts.png)

## Window macro-F1 (per_horizon device set)

### random forest

| rate | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.9840 ± 0.0001 | 0.9089 ± 0.0044 | 0.9949 ± 0.0005 | 0.9020 ± 0.0041 | 0.7931 ± 0.0015 |
| 1:10 | 0.7528 ± 0.0002 | 0.6422 ± 0.0012 | 0.7690 ± 0.0003 | 0.6171 ± 0.0048 | 0.6279 ± 0.0010 |
| 1:100 | 0.5717 ± 0.0005 | 0.4624 ± 0.0010 | 0.6186 ± 0.0006 | 0.4074 ± 0.0007 | 0.3577 ± 0.0016 |
| 1:1000 | 0.2127 ± 0.0004 | 0.0813 ± 0.0001 | 0.2038 ± 0.0115 | 0.2055 ± 0.0000 | 0.1581 ± 0.0005 |

### LightGBM

| rate | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.9750 ± 0.0042 | 0.9589 ± 0.0019 | 0.9967 ± 0.0004 | 0.9215 ± 0.0004 | 0.8556 ± 0.0396 |
| 1:10 | 0.7630 ± 0.0002 | 0.6332 ± 0.0027 | 0.7404 ± 0.0021 | 0.6016 ± 0.0039 | 0.5583 ± 0.0026 |
| 1:100 | 0.5668 ± 0.0000 | 0.4500 ± 0.0000 | 0.6157 ± 0.0000 | 0.4314 ± 0.0000 | 0.4071 ± 0.0000 |
| 1:1000 | 0.1932 ± 0.0000 | 0.0769 ± 0.0000 | 0.2082 ± 0.0000 | 0.2050 ± 0.0000 | 0.1580 ± 0.0000 |

### DNS TF-IDF

| rate | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.5586 ± 0.0000 | 0.5236 ± 0.0000 | 0.5794 ± 0.0000 | 0.4214 ± 0.0000 | 0.4620 ± 0.0000 |
| 1:10 | 0.3419 ± 0.0000 | 0.2092 ± 0.0000 | 0.3177 ± 0.0000 | 0.2713 ± 0.0000 | 0.2639 ± 0.0000 |
| 1:100 | 0.0725 ± 0.0000 | 0.0118 ± 0.0000 | 0.0562 ± 0.0000 | 0.0531 ± 0.0000 | 0.0225 ± 0.0000 |
| 1:1000 | 0.0091 ± 0.0000 | 0.0019 ± 0.0000 | 0.0032 ± 0.0000 | 0.0005 ± 0.0000 | 0.0005 ± 0.0000 |

## Window macro-F1 (core device set)

### random forest

| rate | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.9951 ± 0.0003 | 0.9502 ± 0.0101 | 0.9907 ± 0.0010 | 0.9326 ± 0.0065 | 0.8980 ± 0.0026 |
| 1:10 | 0.7536 ± 0.0000 | 0.7288 ± 0.0007 | 0.7502 ± 0.0003 | 0.6050 ± 0.0103 | 0.6820 ± 0.0028 |
| 1:100 | 0.6703 ± 0.0000 | 0.6372 ± 0.0002 | 0.6567 ± 0.0004 | 0.4058 ± 0.0011 | 0.4472 ± 0.0007 |
| 1:1000 | 0.1790 ± 0.0005 | 0.0628 ± 0.0000 | 0.1963 ± 0.0235 | 0.1926 ± 0.0000 | 0.1570 ± 0.0008 |

### LightGBM

| rate | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.9787 ± 0.0157 | 0.9978 ± 0.0000 | 0.9952 ± 0.0004 | 0.9963 ± 0.0010 | 0.9965 ± 0.0002 |
| 1:10 | 0.7562 ± 0.0000 | 0.6868 ± 0.0068 | 0.7540 ± 0.0002 | 0.5623 ± 0.0095 | 0.5223 ± 0.0027 |
| 1:100 | 0.6703 ± 0.0000 | 0.6177 ± 0.0000 | 0.6653 ± 0.0000 | 0.4555 ± 0.0000 | 0.4931 ± 0.0000 |
| 1:1000 | 0.1162 ± 0.0000 | 0.0541 ± 0.0000 | 0.2073 ± 0.0000 | 0.1897 ± 0.0000 | 0.1588 ± 0.0000 |

### DNS TF-IDF

| rate | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.7195 ± 0.0000 | 0.7140 ± 0.0000 | 0.7231 ± 0.0000 | 0.7560 ± 0.0000 | 0.7488 ± 0.0000 |
| 1:10 | 0.3767 ± 0.0000 | 0.3630 ± 0.0000 | 0.4224 ± 0.0000 | 0.3207 ± 0.0000 | 0.3516 ± 0.0000 |
| 1:100 | 0.0153 ± 0.0000 | 0.0140 ± 0.0000 | 0.0776 ± 0.0000 | 0.0643 ± 0.0000 | 0.0068 ± 0.0000 |
| 1:1000 | 0.0030 ± 0.0000 | 0.0017 ± 0.0000 | 0.0022 ± 0.0000 | 0.0010 ± 0.0000 | 0.0000 ± 0.0000 |

## AUT

`aut_equal` and `aut_time` are on window macro-F1 (missed = wrong); `aut_equal_covered` repeats the equal-spacing AUT on covered-only F1.

| model | rate | device set | n | AUT (equal) | AUT (time) | AUT (covered) |
|---|---|---|---|---|---|---|
| DNS TF-IDF | 1:1 | core | 4 | 0.7368 | 0.7357 | 0.8333 |
| DNS TF-IDF | 1:1 | per_horizon | 4 | 0.4979 | 0.5056 | 0.6777 |
| DNS TF-IDF | 1:10 | core | 4 | 0.3668 | 0.3720 | 0.8056 |
| DNS TF-IDF | 1:10 | per_horizon | 4 | 0.2752 | 0.2817 | 0.7175 |
| DNS TF-IDF | 1:100 | core | 4 | 0.0508 | 0.0585 | 0.4167 |
| DNS TF-IDF | 1:100 | per_horizon | 4 | 0.0422 | 0.0463 | 0.5175 |
| DNS TF-IDF | 1:1000 | core | 4 | 0.0013 | 0.0015 | 0.2083 |
| DNS TF-IDF | 1:1000 | per_horizon | 4 | 0.0016 | 0.0018 | 0.1927 |
| LightGBM | 1:1 | core | 4 | 0.9962 | 0.9960 | 0.9962 |
| LightGBM | 1:1 | per_horizon | 4 | 0.9418 | 0.9534 | 0.9418 |
| LightGBM | 1:10 | core | 4 | 0.6403 | 0.6577 | 0.7969 |
| LightGBM | 1:10 | per_horizon | 4 | 0.6459 | 0.6614 | 0.7653 |
| LightGBM | 1:100 | core | 4 | 0.5587 | 0.5698 | 0.8993 |
| LightGBM | 1:100 | per_horizon | 4 | 0.4919 | 0.5101 | 0.8371 |
| LightGBM | 1:1000 | core | 4 | 0.1678 | 0.1759 | 0.7162 |
| LightGBM | 1:1000 | per_horizon | 4 | 0.1769 | 0.1849 | 0.7616 |
| random forest | 1:1 | core | 4 | 0.9491 | 0.9570 | 0.9491 |
| random forest | 1:1 | per_horizon | 4 | 0.9160 | 0.9339 | 0.9160 |
| random forest | 1:10 | core | 4 | 0.6869 | 0.6896 | 0.8439 |
| random forest | 1:10 | per_horizon | 4 | 0.6737 | 0.6857 | 0.7953 |
| random forest | 1:100 | core | 4 | 0.5349 | 0.5474 | 0.8679 |
| random forest | 1:100 | per_horizon | 4 | 0.4787 | 0.5006 | 0.8093 |
| random forest | 1:1000 | core | 4 | 0.1663 | 0.1733 | 0.7302 |
| random forest | 1:1000 | per_horizon | 4 | 0.1764 | 0.1839 | 0.7627 |

## +0 leakage gap (flow level, RF/LightGBM)

Random split over the same train+plus0 flows (23 of 30 days) against the chronological +0 flow-level macro-F1. A positive gap is the random split looking too good; window metrics are not computed for the random split.

| model | rate | chronological +0 | random +0 | gap |
|---|---|---|---|---|
| random forest | 1:1 | 0.7671 | 0.7748 | 0.0077 |
| random forest | 1:10 | 0.7962 | 0.8282 | 0.0321 |
| random forest | 1:100 | 0.8602 | 0.8751 | 0.0148 |
| random forest | 1:1000 | 0.8781 | 0.8075 | -0.0706 |
| LightGBM | 1:1 | 0.7573 | 0.7639 | 0.0065 |
| LightGBM | 1:10 | 0.7821 | 0.8090 | 0.0269 |
| LightGBM | 1:100 | 0.8421 | 0.8759 | 0.0338 |
| LightGBM | 1:1000 | 0.7850 | 0.8409 | 0.0559 |

## Per-device recall at 1:1 (RF)

Flow-level recall of the random forest at the reference rate, averaged over seeds, for the scored devices of each horizon.

### per_horizon

| device | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| AmazonEcho | 0.9918 | — | — | — | — |
| AwairAirQuality | 0.7367 | — | — | — | — |
| BelkinWemoMotionSensor | 0.7652 | — | 0.6742 | — | — |
| BelkinWemoSwitch | 0.2836 | 0.1154 | 0.3505 | — | — |
| HPPrinter | 0.7433 | 0.7537 | — | 0.7859 | 0.7869 |
| LiFXBulb | 0.9625 | — | — | 0.9342 | 0.9794 |
| NestDropCam | 0.8770 | 0.6619 | 0.8732 | 0.5624 | 0.4663 |
| NestProtect | 0.8500 | 0.8415 | 0.8519 | 0.8105 | 0.8095 |
| NetatmoWeatherStation | 0.9049 | 0.8946 | 0.8978 | 0.7956 | 0.7967 |
| NetatmoWelcome | 0.6005 | 0.2392 | 0.3939 | 0.6047 | — |
| SamsungCamera | 0.7910 | — | — | 0.3992 | 0.3870 |
| SamsungSmartThings | 0.9924 | 0.9936 | — | — | 0.2684 |
| TribySpeaker | 0.9718 | — | 0.9830 | — | — |
| WithingsSmartScale | 0.9355 | 0.9492 | 0.9649 | 0.7547 | 0.7586 |

### core

| device | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| NestDropCam | 0.8770 | 0.6619 | 0.8732 | 0.5624 | 0.4663 |
| NestProtect | 0.8500 | 0.8415 | 0.8519 | 0.8105 | 0.8095 |
| NetatmoWeatherStation | 0.9049 | 0.8946 | 0.8978 | 0.7956 | 0.7967 |
| WithingsSmartScale | 0.9355 | 0.9492 | 0.9649 | 0.7547 | 0.7586 |

## DNS coverage

Fraction of the per-horizon universe windows the DNS TF-IDF model could score (a window needs at least one DNS lookup with a server name).

| rate | device set | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|---|
| 1:1 | per_horizon | 0.5981 | 0.4328 | 0.4944 | 0.4276 | 0.5677 |
| 1:1 | core | 0.6441 | 0.5981 | 0.5857 | 0.7469 | 0.7451 |
| 1:10 | per_horizon | 0.2871 | 0.1098 | 0.1550 | 0.1652 | 0.1961 |
| 1:10 | core | 0.1689 | 0.1440 | 0.1509 | 0.1229 | 0.1185 |
| 1:100 | per_horizon | 0.0587 | 0.0138 | 0.0224 | 0.0208 | 0.0223 |
| 1:100 | core | 0.0244 | 0.0206 | 0.0236 | 0.0139 | 0.0101 |
| 1:1000 | per_horizon | 0.0070 | 0.0014 | 0.0026 | 0.0019 | 0.0028 |
| 1:1000 | core | 0.0047 | 0.0024 | 0.0031 | 0.0015 | 0.0000 |

## Caveats

- Each horizon week has at most 8 devices (4 in core), so every number carries that sample size; n_devices is printed under the figure ticks and in the JSON.
- The per-horizon device sets differ between weeks, so the `per_horizon` curve mixes device drift with a change of scored devices. The `core` curve keeps the same 4 devices throughout and is the cleanest drift signal; the label set (14 devices) is always the training set.
- Seeds: 3 for RF/LightGBM. LightGBM without bagging is deterministic, so its seed spread is 0; the DNS TF-IDF model is deterministic and is fitted once per rate (n_seeds=1).
- Rates are not compared on the same flows: sampling changes which flows exist, so a higher F1 at a sparser rate means a different task, not a better one.
- Coverage does not depend on the RF/LightGBM seed; the DNS model has its own, usually much lower, coverage.
