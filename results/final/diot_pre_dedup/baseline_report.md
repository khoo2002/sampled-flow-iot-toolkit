# Baseline report

## Summary (test set)

| rate | split | model | macro-F1 | AUPRC | val macro-F1 |
|---:|---|---|---|---:|---:|
| 1:1 | chronological | random forest | 0.8789 ± 0.0005 | 0.8653 ± 0.0012 | 0.8522 |
| 1:1 | chronological | LightGBM | 0.8800 ± 0.0000 | 0.8970 ± 0.0000 | 0.8970 |
| 1:1 | random | random forest | 0.9420 ± 0.0021 | 0.9581 ± 0.0022 | 0.9434 |
| 1:1 | random | LightGBM | 0.9490 ± 0.0028 | 0.9814 ± 0.0019 | 0.9503 |
| 1:10 | chronological | random forest | 0.8922 ± 0.0012 | 0.9055 ± 0.0025 | 0.9037 |
| 1:10 | chronological | LightGBM | 0.8514 ± 0.0000 | 0.9258 ± 0.0000 | 0.8999 |
| 1:10 | random | random forest | 0.9199 ± 0.0034 | 0.9444 ± 0.0042 | 0.9174 |
| 1:10 | random | LightGBM | 0.9297 ± 0.0051 | 0.9637 ± 0.0021 | 0.9281 |
| 1:100 | chronological | random forest | 0.8291 ± 0.0010 | 0.8576 ± 0.0059 | 0.8263 |
| 1:100 | chronological | LightGBM | 0.8156 ± 0.0000 | 0.8726 ± 0.0000 | 0.8015 |
| 1:100 | random | random forest | 0.8428 ± 0.0072 | 0.8636 ± 0.0100 | 0.8599 |
| 1:100 | random | LightGBM | 0.8475 ± 0.0046 | 0.8912 ± 0.0088 | 0.8536 |
| 1:1000 | chronological | random forest | 0.7568 ± 0.0017 | 0.8042 ± 0.0017 | 0.8224 |
| 1:1000 | chronological | LightGBM | 0.7607 ± 0.0000 | 0.8032 ± 0.0000 | 0.8315 |
| 1:1000 | random | random forest | 0.7637 ± 0.0222 | 0.8023 ± 0.0173 | 0.7821 |
| 1:1000 | random | LightGBM | 0.7732 ± 0.0133 | 0.8130 ± 0.0163 | 0.7764 |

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
| 1:10 | 12 | 203 (1.6%) | 386 (1.6%) |
| 1:100 | 2 | 2 (0.0%) | 0 (0.0%) |
| 1:1000 | 0 | 0 (0.0%) | 0 (0.0%) |

## Device-to-device flows

Flows with an IoT device at both ends were kept: 245959 flows across the reported rates (1:1 146640, 1:10 75781, 1:100 21068, 1:1000 2470).

Flows between two IoT devices are labelled with the initiating device (NFStream source = sender of the first observed packet; under sampling this is the first sampled packet).

## Per-class recall, chronological split at 1:1 (LightGBM)

| device | recall |
|---|---:|
| EchoDot4 | 0.9702 |
| EchoShow8 | 0.9655 |
| HPEnvyPrinter | 0.9922 |
| NetatmoIndoorCamera | 0.9238 |
| NetatmoWeatherStation | 1.0000 |
| PerfkMotionSensor | 0.8471 |
| PixStarPhotoFrame | 0.9575 |
| RingDoorbell | 0.9804 |
| SamsungPanTiltCamera | 0.7753 |
| SamsungSmartMonitorM80B | 0.9243 |
| TapoPanTiltCamera | 0.9424 |
| TopersunSmartPlug | 0.9651 |

## What this shows

For the LightGBM baseline, the random/chronological test macro-F1 gap varies by rate (at 1:1 the random split is 6.9 macro-F1 points (x100) ahead of the chronological split; at 1:10 the random split is 7.8 macro-F1 points (x100) ahead of the chronological split; at 1:100 the random split is 3.2 macro-F1 points (x100) ahead of the chronological split; at 1:1000 the random split is 1.2 macro-F1 points (x100) ahead of the chronological split.). The random split mixes all seven days and has no conversation grouping, so it trains on the future and can see pieces of the same conversations in train and test. The chronological split removes both and is the honest estimate.

## Caveats (read before interpreting)

- Rates are not compared on the same flows. Sampling changes which flows exist (it removes short flows and splits long ones, see results/sampling_sanity.md), so each rate has its own train and test set. A higher macro-F1 at 1:100 than at 1:1 does NOT mean sampling helps; it means the task is different at each rate.
- Seeds mean different things per split type. For the chronological split the split is fixed, so the seed only changes model randomness: LightGBM without bagging is deterministic (std 0) and the random forest varies slightly. For the random split the seed also changes the split, so its std is larger. Do not compare the std columns across split types.
- At 1:1000 the chronological test set has only 1312 flows, so results there are noisy.
- The label set is fixed from the chronological training days at the reference rate; devices with no traffic in the window cannot be evaluated.
- A sensitivity run without flows between two IoT devices is written with the tag d2d-dropped (baseline_report_d2d-dropped.md), if it was run.
