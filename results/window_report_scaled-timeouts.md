# Window report (Task F)

## Method

- **Window rule.** A flow is mapped to a window with `start`: `start` uses the flow-start bin (Round 2), `export` uses the bin the flow record is exported in (end plus the idle timeout when the flow expired by idle, else just the end), and `span` uses every bin from start to end. `export` is the Round 3 main rule: it is what a collector sees.
- **Universe.** The reference universe is built once from the 1:1 flows of the chronological test split (after the session-boundary drop): every `(device, bin)` pair that holds a 1:1 flow under the same window rule, restricted to the label set. The same universe is scored at every sampling rate, so rates are compared on the same windows.
- **Missed = wrong.** A universe window with no predicted flow is labelled `none` and counts as a miss for its device; `none` only lowers recall and never adds a class. Predicted windows that are not in the universe (a sampled flow can start in a bin with no 1:1 flow start) are dropped and counted as `n_extra`.
- **Aggregation.** Flow-level probabilities are turned into one label per window with `mean` (mean probability, or a flow vote with probability tie-break). Flow-level macro-F1 is kept for continuity with Round 1.
- `src_port` in the features: **True**; device-to-device flows dropped: **False**; flow timeouts: **scaled** (scaled multiplies the idle/active timeout by the sampling rate, capped, so the flows at every rate come from `flows_scaled`).

## Main table (10-minute windows)

| rate | model | window macro-F1 | covered-only macro-F1 | coverage | flow macro-F1 |
|---:|---|---:|---:|---:|---:|
| 1:1 | LightGBM | 0.9945 ± 0.0000 | 0.9945 ± 0.0000 | 1.0000 | 0.7657 ± 0.0000 |
| 1:1 | random forest | 0.9957 ± 0.0000 | 0.9957 ± 0.0000 | 1.0000 | 0.7679 ± 0.0013 |
| 1:10 | LightGBM | 0.7121 ± 0.0000 | 0.8352 ± 0.0000 | 0.7731 | 0.7676 ± 0.0000 |
| 1:10 | random forest | 0.7067 ± 0.0003 | 0.8273 ± 0.0004 | 0.7731 | 0.7999 ± 0.0031 |
| 1:100 | LightGBM | 0.4713 ± 0.0000 | 0.7856 ± 0.0000 | 0.4666 | 0.7728 ± 0.0000 |
| 1:100 | random forest | 0.5037 ± 0.0008 | 0.8143 ± 0.0020 | 0.4666 | 0.7974 ± 0.0028 |
| 1:1000 | LightGBM | 0.1561 ± 0.0000 | 0.6452 ± 0.0000 | 0.1476 | 0.7352 ± 0.0000 |
| 1:1000 | random forest | 0.1571 ± 0.0005 | 0.6389 ± 0.0027 | 0.1476 | 0.7401 ± 0.0022 |

## Comparison with Round 1 (chronological, flow level)

Window macro-F1 at 10 min next to the Round 1 flow-level macro-F1 (read from `results/baseline_summary.csv`), and the window drop from 1:1.

| rate | model | window macro-F1 | Round 1 flow macro-F1 | window F1 − window F1(1:1) |
|---:|---|---:|---:|---:|
| 1:1 | LightGBM | 0.9945 | 0.7657 | 0.0000 |
| 1:1 | random forest | 0.9957 | 0.7679 | 0.0000 |
| 1:10 | LightGBM | 0.7121 | 0.7708 | -0.2824 |
| 1:10 | random forest | 0.7067 | 0.7933 | -0.2890 |
| 1:100 | LightGBM | 0.4713 | 0.8211 | -0.5232 |
| 1:100 | random forest | 0.5037 | 0.8396 | -0.4921 |
| 1:1000 | LightGBM | 0.1561 | 0.7702 | -0.8384 |
| 1:1000 | random forest | 0.1571 | 0.7674 | -0.8386 |

## Other window lengths

| rate | model | bin (min) | window macro-F1 | coverage |
|---:|---|---:|---:|---:|
| 1:1 | LightGBM | 1 | 0.8534 ± 0.0000 | 1.0000 |
| 1:1 | random forest | 1 | 0.8553 ± 0.0012 | 1.0000 |
| 1:10 | LightGBM | 1 | 0.4769 ± 0.0000 | 0.4283 |
| 1:10 | random forest | 1 | 0.4857 ± 0.0028 | 0.4283 |
| 1:100 | LightGBM | 1 | 0.2246 ± 0.0000 | 0.1696 |
| 1:100 | random forest | 1 | 0.2439 ± 0.0005 | 0.1696 |
| 1:1000 | LightGBM | 1 | 0.0264 ± 0.0000 | 0.0286 |
| 1:1000 | random forest | 1 | 0.0275 ± 0.0001 | 0.0286 |
| 1:1 | LightGBM | 60 | 0.9952 ± 0.0000 | 1.0000 |
| 1:1 | random forest | 60 | 0.9952 ± 0.0000 | 1.0000 |
| 1:10 | LightGBM | 60 | 0.8952 ± 0.0000 | 0.9749 |
| 1:10 | random forest | 60 | 0.8937 ± 0.0006 | 0.9749 |
| 1:100 | LightGBM | 60 | 0.7659 ± 0.0000 | 0.8289 |
| 1:100 | random forest | 60 | 0.8004 ± 0.0009 | 0.8289 |
| 1:1000 | LightGBM | 60 | 0.4370 ± 0.0000 | 0.5181 |
| 1:1000 | random forest | 60 | 0.4372 ± 0.0007 | 0.5181 |

## Per-device coverage at 1:1000 (10-minute windows)

| device | coverage |
|---|---:|
| AmazonEcho | 0.2292 |
| AwairAirQuality | 0.1235 |
| BelkinWemoMotionSensor | 0.3229 |
| BelkinWemoSwitch | 0.2083 |
| HPPrinter | 0.0590 |
| LiFXBulb | 0.0556 |
| NestDropCam | 0.0000 |
| NestProtect | 0.5000 |
| NetatmoWeatherStation | 0.0641 |
| NetatmoWelcome | 0.3021 |
| PhilipsHue | 0.2639 |
| SamsungCamera | 0.1667 |
| SamsungSmartThings | 0.0660 |
| TPLinkSmartPlug | 0.0174 |
| TribySpeaker | 0.0243 |
| WithingsSmartScale | 0.0000 |

## Caveats

- A 1-minute window usually holds a single flow at 1:1 and often none under sampling, so the 1-minute numbers mostly reflect whether the one flow survived.
- Predicted windows outside the 1:1 universe are dropped and only counted (`n_extra`); they do not enter the F1.
- The label set is the Task D label set (chosen from the training days at the reference rate); devices absent from the test days cannot be evaluated.
- Coverage does not depend on the model or seed, so it is reported once per (rate, bin).
