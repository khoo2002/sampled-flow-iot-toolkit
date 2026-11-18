# Baseline report

## Summary (test set)

| rate | split | model | macro-F1 | AUPRC | val macro-F1 |
|---:|---|---|---|---:|---:|
| 1:1 | chronological | random forest | 0.8790 ± 0.0002 | 0.8660 ± 0.0007 | 0.8516 |
| 1:1 | chronological | LightGBM | 0.8832 ± 0.0000 | 0.8969 ± 0.0000 | 0.8980 |
| 1:1 | random | random forest | 0.9422 ± 0.0021 | 0.9578 ± 0.0024 | 0.9437 |
| 1:1 | random | LightGBM | 0.9494 ± 0.0027 | 0.9812 ± 0.0019 | 0.9507 |
| 1:10 | chronological | random forest | 0.8269 ± 0.0005 | 0.8217 ± 0.0022 | 0.8391 |
| 1:10 | chronological | LightGBM | 0.8144 ± 0.0000 | 0.8913 ± 0.0000 | 0.8373 |
| 1:10 | random | random forest | 0.8988 ± 0.0066 | 0.9192 ± 0.0095 | 0.8975 |
| 1:10 | random | LightGBM | 0.9046 ± 0.0054 | 0.9450 ± 0.0058 | 0.9039 |
| 1:100 | chronological | random forest | 0.8227 ± 0.0011 | 0.8413 ± 0.0013 | 0.7608 |
| 1:100 | chronological | LightGBM | 0.8125 ± 0.0000 | 0.8469 ± 0.0000 | 0.7737 |
| 1:100 | random | random forest | 0.8253 ± 0.0096 | 0.8515 ± 0.0126 | 0.8253 |
| 1:100 | random | LightGBM | 0.8487 ± 0.0167 | 0.8805 ± 0.0139 | 0.8505 |
| 1:1000 | chronological | random forest | 0.7145 ± 0.0029 | 0.7921 ± 0.0020 | 0.7626 |
| 1:1000 | chronological | LightGBM | 0.7163 ± 0.0000 | 0.7941 ± 0.0000 | 0.7893 |
| 1:1000 | random | random forest | 0.7431 ± 0.0219 | 0.7990 ± 0.0141 | 0.7503 |
| 1:1000 | random | LightGBM | 0.7637 ± 0.0227 | 0.7969 ± 0.0163 | 0.7767 |

## Label set (12 devices)

EchoDot4, EchoShow8, HPEnvyPrinter, NetatmoIndoorCamera, NetatmoWeatherStation, PerfkMotionSensor, PixStarPhotoFrame, RingDoorbell, SamsungPanTiltCamera, SamsungSmartMonitorM80B, TapoPanTiltCamera, TopersunSmartPlug

## Devices excluded

Devices below the reference-rate training minimum (20 flows):

AeotecSmartHub (0), EzvizCamera (0), GalaxyWatch5Pro (0), NestProtect (0), TuyaDoorbell (0), WithingsBodyPlus (0), WithingsConnectBP (0)

## Boundary-policy drop counts

Session gap: 120 s.

| rate | sessions spanning a boundary | val dropped (rows, % of val) | test dropped (rows, % of test) |
|---:|---:|---:|---:|
| 1:1 | 28 | 609 (2.7%) | 1149 (2.5%) |
| 1:10 | 11 | 6 (0.1%) | 6 (0.0%) |
| 1:100 | 0 | 0 (0.0%) | 0 (0.0%) |
| 1:1000 | 0 | 0 (0.0%) | 0 (0.0%) |

## Device-to-device flows

Flows with an IoT device at both ends were kept: 216108 flows across the reported rates (1:1 146640, 1:10 56505, 1:100 11666, 1:1000 1297).

Flows between two IoT devices are labelled with the initiating device (NFStream source = sender of the first observed packet; under sampling this is the first sampled packet).

## Per-class recall, chronological split at 1:1 (LightGBM)

| device | recall |
|---|---:|
| EchoDot4 | 0.9702 |
| EchoShow8 | 0.9656 |
| HPEnvyPrinter | 0.9922 |
| NetatmoIndoorCamera | 0.9228 |
| NetatmoWeatherStation | 1.0000 |
| PerfkMotionSensor | 0.9059 |
| PixStarPhotoFrame | 0.9575 |
| RingDoorbell | 0.9804 |
| SamsungPanTiltCamera | 0.7753 |
| SamsungSmartMonitorM80B | 0.9323 |
| TapoPanTiltCamera | 0.9424 |
| TopersunSmartPlug | 0.9640 |

## What this shows

For the LightGBM baseline, the random/chronological test macro-F1 gap varies by rate (at 1:1 the random split is 6.6 macro-F1 points (x100) ahead of the chronological split; at 1:10 the random split is 9.0 macro-F1 points (x100) ahead of the chronological split; at 1:100 the random split is 3.6 macro-F1 points (x100) ahead of the chronological split; at 1:1000 the random split is 4.7 macro-F1 points (x100) ahead of the chronological split.). The random split mixes all seven days and has no conversation grouping, so it trains on the future and can see pieces of the same conversations in train and test. The chronological split removes both and is the honest estimate.

## Caveats (read before interpreting)

- Rates are not compared on the same flows. Sampling changes which flows exist (it removes short flows and splits long ones, see results/sampling_sanity.md), so each rate has its own train and test set. A higher macro-F1 at 1:100 than at 1:1 does NOT mean sampling helps; it means the task is different at each rate.
- Seeds mean different things per split type. For the chronological split the split is fixed, so the seed only changes model randomness: LightGBM without bagging is deterministic (std 0) and the random forest varies slightly. For the random split the seed also changes the split, so its std is larger. Do not compare the std columns across split types.
- At 1:1000 the chronological test set has only 493 flows, so results there are noisy.
- The label set is fixed from the chronological training days at the reference rate; devices with no traffic in the window cannot be evaluated.
- A sensitivity run without flows between two IoT devices is written with the tag d2d-dropped (baseline_report_d2d-dropped.md), if it was run.
