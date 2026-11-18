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
![Window F1 vs horizon](figures/long_horizon_f1_vs_horizon_export.png)

![Window F1 vs rate](figures/long_horizon_f1_vs_rate_export.png)

## Window macro-F1 (per_horizon device set)

### random forest

| rate | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.9646 ± 0.0006 | 0.8708 ± 0.0119 | 0.9429 ± 0.0010 | 0.9000 ± 0.0083 | 0.7976 ± 0.0068 |
| 1:10 | 0.9201 ± 0.0003 | 0.8713 ± 0.0115 | 0.9067 ± 0.0044 | 0.8772 ± 0.0160 | 0.7980 ± 0.0123 |
| 1:100 | 0.7695 ± 0.0003 | 0.7467 ± 0.0009 | 0.7656 ± 0.0003 | 0.6370 ± 0.0007 | 0.6715 ± 0.0001 |
| 1:1000 | 0.2760 ± 0.0003 | 0.1785 ± 0.0000 | 0.2400 ± 0.0140 | 0.2949 ± 0.0015 | 0.2675 ± 0.0003 |

### LightGBM

| rate | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.9593 ± 0.0010 | 0.9166 ± 0.0035 | 0.9448 ± 0.0001 | 0.9209 ± 0.0002 | 0.8766 ± 0.0225 |
| 1:10 | 0.9366 ± 0.0018 | 0.8935 ± 0.0012 | 0.9113 ± 0.0004 | 0.9021 ± 0.0001 | 0.7818 ± 0.0026 |
| 1:100 | 0.7741 ± 0.0000 | 0.7448 ± 0.0000 | 0.7614 ± 0.0000 | 0.6268 ± 0.0000 | 0.6477 ± 0.0000 |
| 1:1000 | 0.2621 ± 0.0000 | 0.1754 ± 0.0000 | 0.2396 ± 0.0000 | 0.2834 ± 0.0000 | 0.2651 ± 0.0000 |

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
| 1:1 | 0.9290 ± 0.0003 | 0.8715 ± 0.0172 | 0.8866 ± 0.0019 | 0.9216 ± 0.0117 | 0.8973 ± 0.0123 |
| 1:10 | 0.8723 ± 0.0000 | 0.8319 ± 0.0224 | 0.8275 ± 0.0086 | 0.7882 ± 0.0265 | 0.7972 ± 0.0242 |
| 1:100 | 0.7022 ± 0.0004 | 0.8213 ± 0.0015 | 0.8079 ± 0.0000 | 0.5556 ± 0.0008 | 0.6123 ± 0.0003 |
| 1:1000 | 0.2695 ± 0.0005 | 0.2037 ± 0.0000 | 0.2640 ± 0.0282 | 0.2925 ± 0.0027 | 0.2604 ± 0.0010 |

### LightGBM

| rate | +0 | +1 | +2 | +4 | latest |
|---|---|---|---|---|---|
| 1:1 | 0.9253 ± 0.0031 | 0.9168 ± 0.0002 | 0.8909 ± 0.0000 | 0.9854 ± 0.0006 | 0.9867 ± 0.0007 |
| 1:10 | 0.8818 ± 0.0000 | 0.8708 ± 0.0006 | 0.8377 ± 0.0006 | 0.8222 ± 0.0002 | 0.6900 ± 0.0015 |
| 1:100 | 0.7160 ± 0.0000 | 0.8175 ± 0.0000 | 0.7984 ± 0.0000 | 0.5546 ± 0.0000 | 0.5714 ± 0.0000 |
| 1:1000 | 0.2279 ± 0.0000 | 0.1971 ± 0.0000 | 0.2613 ± 0.0000 | 0.2662 ± 0.0000 | 0.2123 ± 0.0000 |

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
| LightGBM | 1:1 | core | 4 | 0.9427 | 0.9359 | 0.9427 |
| LightGBM | 1:1 | per_horizon | 4 | 0.9208 | 0.9270 | 0.9208 |
| LightGBM | 1:10 | core | 4 | 0.8134 | 0.8253 | 0.8448 |
| LightGBM | 1:10 | per_horizon | 4 | 0.8837 | 0.8955 | 0.9048 |
| LightGBM | 1:100 | core | 4 | 0.6825 | 0.6957 | 0.8515 |
| LightGBM | 1:100 | per_horizon | 4 | 0.6948 | 0.7018 | 0.8662 |
| LightGBM | 1:1000 | core | 4 | 0.2441 | 0.2503 | 0.6738 |
| LightGBM | 1:1000 | per_horizon | 4 | 0.2478 | 0.2484 | 0.7363 |
| random forest | 1:1 | core | 4 | 0.8975 | 0.8979 | 0.8975 |
| random forest | 1:1 | per_horizon | 4 | 0.8924 | 0.9062 | 0.8924 |
| random forest | 1:10 | core | 4 | 0.8101 | 0.8116 | 0.8408 |
| random forest | 1:10 | per_horizon | 4 | 0.8729 | 0.8828 | 0.8934 |
| random forest | 1:100 | core | 4 | 0.6934 | 0.7038 | 0.8654 |
| random forest | 1:100 | per_horizon | 4 | 0.7039 | 0.7093 | 0.8828 |
| random forest | 1:1000 | core | 4 | 0.2628 | 0.2656 | 0.6964 |
| random forest | 1:1000 | per_horizon | 4 | 0.2526 | 0.2533 | 0.7379 |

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
