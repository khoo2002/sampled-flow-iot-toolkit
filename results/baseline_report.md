# Baseline report

## Summary (test set)

| rate | split | model | macro-F1 | AUPRC | val macro-F1 |
|---:|---|---|---|---:|---:|
| 1:1 | chronological | random forest | 0.7679 ± 0.0013 | 0.7986 ± 0.0009 | 0.7266 |
| 1:1 | chronological | LightGBM | 0.7657 ± 0.0000 | 0.8135 ± 0.0000 | 0.7438 |
| 1:1 | random | random forest | 0.8071 ± 0.0022 | 0.8431 ± 0.0040 | 0.8104 |
| 1:1 | random | LightGBM | 0.8043 ± 0.0029 | 0.8540 ± 0.0063 | 0.8073 |
| 1:10 | chronological | random forest | 0.7933 ± 0.0010 | 0.8316 ± 0.0034 | 0.7244 |
| 1:10 | chronological | LightGBM | 0.7708 ± 0.0000 | 0.8414 ± 0.0000 | 0.7161 |
| 1:10 | random | random forest | 0.8276 ± 0.0058 | 0.8551 ± 0.0069 | 0.8283 |
| 1:10 | random | LightGBM | 0.8227 ± 0.0035 | 0.8956 ± 0.0071 | 0.8211 |
| 1:100 | chronological | random forest | 0.8396 ± 0.0009 | 0.8662 ± 0.0005 | 0.7679 |
| 1:100 | chronological | LightGBM | 0.8211 ± 0.0000 | 0.8717 ± 0.0000 | 0.8005 |
| 1:100 | random | random forest | 0.8667 ± 0.0332 | 0.8937 ± 0.0269 | 0.8475 |
| 1:100 | random | LightGBM | 0.8762 ± 0.0326 | 0.9172 ± 0.0193 | 0.8435 |
| 1:1000 | chronological | random forest | 0.7674 ± 0.0039 | 0.8884 ± 0.0267 | 0.7903 |
| 1:1000 | chronological | LightGBM | 0.7702 ± 0.0000 | 0.8255 ± 0.0000 | 0.7805 |
| 1:1000 | random | random forest | 0.7672 ± 0.0558 | 0.8387 ± 0.0374 | 0.8317 |
| 1:1000 | random | LightGBM | 0.7926 ± 0.0533 | 0.8629 ± 0.0365 | 0.8420 |

## Label set (16 devices)

AmazonEcho, AwairAirQuality, BelkinWemoMotionSensor, BelkinWemoSwitch, HPPrinter, LiFXBulb, NestDropCam, NestProtect, NetatmoWeatherStation, NetatmoWelcome, PhilipsHue, SamsungCamera, SamsungSmartThings, TPLinkSmartPlug, TribySpeaker, WithingsSmartScale

## Devices excluded

Devices below the reference-rate training minimum (20 flows):

AugustDoorBell (0), BelkinCamera (0), BlipCareBPMeter (0), CanaryCamera (0), HelloBarbie (0), PixStarPhotoFrame (0), RingDoorBell (0), TPLinkCamera (0), WithingsBabyMonitor (0), WithingsSleepSensor (0), iHome (0)

## Boundary-policy drop counts

Session gap: 120 s.

| rate | sessions spanning a boundary | val dropped (rows, % of val) | test dropped (rows, % of test) |
|---:|---:|---:|---:|
| 1:1 | 42 | 249 (0.5%) | 1061 (1.4%) |
| 1:10 | 13 | 53 (0.2%) | 105 (0.3%) |
| 1:100 | 2 | 2 (0.0%) | 1 (0.0%) |
| 1:1000 | 0 | 0 (0.0%) | 0 (0.0%) |

## Device-to-device flows

Flows with an IoT device at both ends were kept: 110058 flows across the reported rates (1:1 57655, 1:10 45514, 1:100 6259, 1:1000 630).

Flows between two IoT devices are labelled with the initiating device (NFStream source = sender of the first observed packet; under sampling this is the first sampled packet).

## Per-class recall, chronological split at 1:1 (random forest)

| device | recall |
|---|---:|
| AmazonEcho | 0.9853 |
| AwairAirQuality | 0.8016 |
| BelkinWemoMotionSensor | 0.7770 |
| BelkinWemoSwitch | 0.3259 |
| HPPrinter | 0.7381 |
| LiFXBulb | 0.9585 |
| NestDropCam | 0.8750 |
| NestProtect | 0.9524 |
| NetatmoWeatherStation | 0.9044 |
| NetatmoWelcome | 0.6136 |
| PhilipsHue | 0.9579 |
| SamsungCamera | 0.6285 |
| SamsungSmartThings | 0.9917 |
| TPLinkSmartPlug | 0.9798 |
| TribySpeaker | 0.9623 |
| WithingsSmartScale | 1.0000 |

## What this shows

For the random forest baseline, the random/chronological test macro-F1 gap varies by rate (at 1:1 the random split is 3.9 macro-F1 points (x100) ahead of the chronological split; at 1:10 the random split is 3.4 macro-F1 points (x100) ahead of the chronological split; at 1:100 the random split is 2.7 macro-F1 points (x100) ahead of the chronological split; at 1:1000 the random split is 0.0 macro-F1 points (x100) behind the chronological split.). The random split mixes all seven days and has no conversation grouping, so it trains on the future and can see pieces of the same conversations in train and test. The chronological split removes both and is the honest estimate.

## Caveats (read before interpreting)

- Rates are not compared on the same flows. Sampling changes which flows exist (it removes short flows and splits long ones, see results/sampling_sanity.md), so each rate has its own train and test set. A higher macro-F1 at 1:100 than at 1:1 does NOT mean sampling helps; it means the task is different at each rate.
- Seeds mean different things per split type. For the chronological split the split is fixed, so the seed only changes model randomness: LightGBM without bagging is deterministic (std 0) and the random forest varies slightly. For the random split the seed also changes the split, so its std is larger. Do not compare the std columns across split types.
- At 1:1000 the chronological test set has only 1146 flows, so results there are noisy.
- The label set is fixed from the chronological training days at the reference rate; devices with no traffic in the window cannot be evaluated.
- A sensitivity run without flows between two IoT devices is written with the tag d2d-dropped (baseline_report_d2d-dropped.md), if it was run.
