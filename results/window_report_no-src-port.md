# Window report (Task F)

## Method

- **Universe.** The reference universe is built once from the 1:1 flows of the chronological test split (after the session-boundary drop): every `(device, bin)` pair with at least one 1:1 flow start, restricted to the label set. `bin` is `flow_start_ms // (bin_minutes * 60_000)`. The same universe is scored at every sampling rate, so rates are compared on the same windows.
- **Missed = wrong.** A universe window with no predicted flow is labelled `none` and counts as a miss for its device; `none` only lowers recall and never adds a class. Predicted windows that are not in the universe (a sampled flow can start in a bin with no 1:1 flow start) are dropped and counted as `n_extra`.
- **Aggregation.** Flow-level probabilities are turned into one label per window with `mean` (mean probability, or a flow vote with probability tie-break). Flow-level macro-F1 is kept for continuity with Round 1.
- `src_port` in the features: **False**; device-to-device flows dropped: **False**.

## Main table (10-minute windows)

| rate | model | window macro-F1 | covered-only macro-F1 | coverage | flow macro-F1 |
|---:|---|---:|---:|---:|---:|
| 1:1 | LightGBM | 0.9822 ± 0.0000 | 0.9822 ± 0.0000 | 1.0000 | 0.7072 ± 0.0000 |
| 1:1 | random forest | 0.9823 ± 0.0001 | 0.9823 ± 0.0001 | 1.0000 | 0.7066 ± 0.0014 |
| 1:10 | LightGBM | 0.8602 ± 0.0000 | 0.8914 ± 0.0000 | 0.9407 | 0.7150 ± 0.0000 |
| 1:10 | random forest | 0.8678 ± 0.0002 | 0.8993 ± 0.0002 | 0.9407 | 0.7304 ± 0.0014 |
| 1:100 | LightGBM | 0.7149 ± 0.0000 | 0.9165 ± 0.0000 | 0.6808 | 0.7695 ± 0.0000 |
| 1:100 | random forest | 0.7301 ± 0.0104 | 0.9318 ± 0.0124 | 0.6808 | 0.7953 ± 0.0005 |
| 1:1000 | LightGBM | 0.2288 ± 0.0000 | 0.6810 ± 0.0000 | 0.1736 | 0.6944 ± 0.0000 |
| 1:1000 | random forest | 0.2474 ± 0.0009 | 0.7235 ± 0.0065 | 0.1736 | 0.7336 ± 0.0057 |

## Comparison with Round 1 (chronological, flow level)

Window macro-F1 at 10 min next to the Round 1 flow-level macro-F1 (read from `results/baseline_summary.csv`), and the window drop from 1:1.

| rate | model | window macro-F1 | Round 1 flow macro-F1 | window F1 − window F1(1:1) |
|---:|---|---:|---:|---:|
| 1:1 | LightGBM | 0.9822 | 0.7657 | 0.0000 |
| 1:1 | random forest | 0.9823 | 0.7679 | 0.0000 |
| 1:10 | LightGBM | 0.8602 | 0.7708 | -0.1220 |
| 1:10 | random forest | 0.8678 | 0.7933 | -0.1146 |
| 1:100 | LightGBM | 0.7149 | 0.8211 | -0.2673 |
| 1:100 | random forest | 0.7301 | 0.8396 | -0.2522 |
| 1:1000 | LightGBM | 0.2288 | 0.7702 | -0.7534 |
| 1:1000 | random forest | 0.2474 | 0.7674 | -0.7350 |

## Other window lengths

| rate | model | bin (min) | window macro-F1 | coverage |
|---:|---|---:|---:|---:|
| 1:1 | LightGBM | 1 | 0.8280 ± 0.0000 | 1.0000 |
| 1:1 | random forest | 1 | 0.8217 ± 0.0003 | 1.0000 |
| 1:10 | LightGBM | 1 | 0.5838 ± 0.0000 | 0.6403 |
| 1:10 | random forest | 1 | 0.5838 ± 0.0038 | 0.6403 |
| 1:100 | LightGBM | 1 | 0.3057 ± 0.0000 | 0.2455 |
| 1:100 | random forest | 1 | 0.3096 ± 0.0043 | 0.2455 |
| 1:1000 | LightGBM | 1 | 0.0418 ± 0.0000 | 0.0316 |
| 1:1000 | random forest | 1 | 0.0465 ± 0.0002 | 0.0316 |
| 1:1 | LightGBM | 60 | 0.9913 ± 0.0000 | 1.0000 |
| 1:1 | random forest | 60 | 0.9900 ± 0.0000 | 1.0000 |
| 1:10 | LightGBM | 60 | 0.9244 ± 0.0000 | 0.9874 |
| 1:10 | random forest | 60 | 0.9244 ± 0.0000 | 0.9874 |
| 1:100 | LightGBM | 60 | 0.9226 ± 0.0000 | 0.9403 |
| 1:100 | random forest | 60 | 0.9304 ± 0.0120 | 0.9403 |
| 1:1000 | LightGBM | 60 | 0.5093 ± 0.0000 | 0.5840 |
| 1:1000 | random forest | 60 | 0.5453 ± 0.0014 | 0.5840 |

## Per-device coverage at 1:1000 (10-minute windows)

| device | coverage |
|---|---:|
| AmazonEcho | 0.2535 |
| AwairAirQuality | 0.2469 |
| BelkinWemoMotionSensor | 0.3299 |
| BelkinWemoSwitch | 0.2222 |
| HPPrinter | 0.0590 |
| LiFXBulb | 0.0590 |
| NestDropCam | 0.8750 |
| NestProtect | 0.5000 |
| NetatmoWeatherStation | 0.0641 |
| NetatmoWelcome | 0.3264 |
| PhilipsHue | 0.2847 |
| SamsungCamera | 0.2326 |
| SamsungSmartThings | 0.1667 |
| TPLinkSmartPlug | 0.0174 |
| TribySpeaker | 0.0243 |
| WithingsSmartScale | 0.0000 |

## Caveats

- A 1-minute window usually holds a single flow at 1:1 and often none under sampling, so the 1-minute numbers mostly reflect whether the one flow survived.
- Predicted windows outside the 1:1 universe are dropped and only counted (`n_extra`); they do not enter the F1.
- The label set is the Task D label set (chosen from the training days at the reference rate); devices absent from the test days cannot be evaluated.
- Coverage does not depend on the model or seed, so it is reported once per (rate, bin).
