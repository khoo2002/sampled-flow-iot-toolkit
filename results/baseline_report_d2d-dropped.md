# Baseline report

## Summary (test set)

| rate | split | model | macro-F1 | AUPRC | val macro-F1 |
|---:|---|---|---|---:|---:|
| 1:1 | chronological | random forest | 0.7252 ± 0.0011 | 0.7630 ± 0.0013 | 0.6886 |
| 1:1 | chronological | LightGBM | 0.7358 ± 0.0000 | 0.7793 ± 0.0000 | 0.7042 |
| 1:1 | random | random forest | 0.7782 ± 0.0021 | 0.8209 ± 0.0051 | 0.7768 |
| 1:1 | random | LightGBM | 0.7773 ± 0.0029 | 0.8327 ± 0.0067 | 0.7755 |
| 1:10 | chronological | random forest | 0.7543 ± 0.0003 | 0.7941 ± 0.0011 | 0.6950 |
| 1:10 | chronological | LightGBM | 0.7330 ± 0.0000 | 0.8051 ± 0.0000 | 0.6769 |
| 1:10 | random | random forest | 0.8150 ± 0.0192 | 0.8330 ± 0.0184 | 0.8163 |
| 1:10 | random | LightGBM | 0.8073 ± 0.0222 | 0.8619 ± 0.0193 | 0.8092 |
| 1:100 | chronological | random forest | 0.8159 ± 0.0009 | 0.8352 ± 0.0016 | 0.7467 |
| 1:100 | chronological | LightGBM | 0.7938 ± 0.0000 | 0.8433 ± 0.0000 | 0.7892 |
| 1:100 | random | random forest | 0.8657 ± 0.0185 | 0.8848 ± 0.0222 | 0.8534 |
| 1:100 | random | LightGBM | 0.8754 ± 0.0172 | 0.9019 ± 0.0254 | 0.8522 |
| 1:1000 | chronological | random forest | 0.7555 ± 0.0060 | 0.8330 ± 0.0009 | 0.7866 |
| 1:1000 | chronological | LightGBM | 0.7543 ± 0.0000 | 0.8142 ± 0.0000 | 0.7723 |
| 1:1000 | random | random forest | 0.7936 ± 0.0380 | 0.8357 ± 0.0263 | 0.8092 |
| 1:1000 | random | LightGBM | 0.8040 ± 0.0461 | 0.8430 ± 0.0356 | 0.8093 |

## Label set (16 devices)

AmazonEcho, AwairAirQuality, BelkinWemoMotionSensor, BelkinWemoSwitch, HPPrinter, LiFXBulb, NestDropCam, NestProtect, NetatmoWeatherStation, NetatmoWelcome, PhilipsHue, SamsungCamera, SamsungSmartThings, TPLinkSmartPlug, TribySpeaker, WithingsSmartScale

## Devices excluded

Devices below the reference-rate training minimum (20 flows):

AugustDoorBell (0), BelkinCamera (0), BlipCareBPMeter (0), CanaryCamera (0), HelloBarbie (0), PixStarPhotoFrame (0), RingDoorBell (0), TPLinkCamera (0), WithingsBabyMonitor (0), WithingsSleepSensor (0), iHome (0)

## Boundary-policy drop counts

Session gap: 120 s.

| rate | sessions spanning a boundary | val dropped (rows, % of val) | test dropped (rows, % of test) |
|---:|---:|---:|---:|
| 1:1 | 42 | 249 (0.6%) | 1061 (1.8%) |
| 1:10 | 13 | 53 (0.3%) | 105 (0.4%) |
| 1:100 | 2 | 2 (0.0%) | 1 (0.0%) |
| 1:1000 | 0 | 0 (0.0%) | 0 (0.0%) |

## Device-to-device flows

Flows with an IoT device at both ends were dropped: 110058 flows across the reported rates (1:1 57655, 1:10 45514, 1:100 6259, 1:1000 630).

Flows between two IoT devices are labelled with the initiating device (NFStream source = sender of the first observed packet; under sampling this is the first sampled packet).

## Per-class recall, chronological split at 1:1 (LightGBM)

| device | recall |
|---|---:|
| AmazonEcho | 0.9825 |
| AwairAirQuality | 0.8810 |
| BelkinWemoMotionSensor | 0.5200 |
| BelkinWemoSwitch | 0.0846 |
| HPPrinter | 0.7050 |
| LiFXBulb | 0.9663 |
| NestDropCam | 0.8750 |
| NestProtect | 0.9524 |
| NetatmoWeatherStation | 0.9044 |
| NetatmoWelcome | 0.5991 |
| PhilipsHue | 0.9419 |
| SamsungCamera | 0.5496 |
| SamsungSmartThings | 0.9917 |
| TPLinkSmartPlug | 0.9772 |
| TribySpeaker | 0.9614 |
| WithingsSmartScale | 1.0000 |

## What this shows

For the LightGBM baseline, the random/chronological test macro-F1 gap varies by rate (at 1:1 the random split is 4.1 macro-F1 points (x100) ahead of the chronological split; at 1:10 the random split is 7.4 macro-F1 points (x100) ahead of the chronological split; at 1:100 the random split is 8.2 macro-F1 points (x100) ahead of the chronological split; at 1:1000 the random split is 5.0 macro-F1 points (x100) ahead of the chronological split.). The random split mixes all seven days and has no conversation grouping, so it trains on the future and can see pieces of the same conversations in train and test. The chronological split removes both and is the honest estimate.

## Caveats (read before interpreting)

- Rates are not compared on the same flows. Sampling changes which flows exist (it removes short flows and splits long ones, see results/sampling_sanity.md), so each rate has its own train and test set. A higher macro-F1 at 1:100 than at 1:1 does NOT mean sampling helps; it means the task is different at each rate.
- Seeds mean different things per split type. For the chronological split the split is fixed, so the seed only changes model randomness: LightGBM without bagging is deterministic (std 0) and the random forest varies slightly. For the random split the seed also changes the split, so its std is larger. Do not compare the std columns across split types.
- At 1:1000 the chronological test set has only 990 flows, so results there are noisy.
- The label set is fixed from the chronological training days at the reference rate; devices with no traffic in the window cannot be evaluated.
- A sensitivity run without flows between two IoT devices is written with the tag d2d-dropped (baseline_report_d2d-dropped.md), if it was run.
