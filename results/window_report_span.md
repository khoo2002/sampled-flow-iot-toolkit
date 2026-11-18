# Window report (Task F)

## Method

- **Window rule.** A flow is mapped to a window with `span`: `start` uses the flow-start bin (Round 2), `export` uses the bin the flow record is exported in (end plus the idle timeout when the flow expired by idle, else just the end), and `span` uses every bin from start to end. `export` is the Round 3 main rule: it is what a collector sees.
- **Universe.** The reference universe is built once from the 1:1 flows of the chronological test split (after the session-boundary drop): every `(device, bin)` pair that holds a 1:1 flow under the same window rule, restricted to the label set. The same universe is scored at every sampling rate, so rates are compared on the same windows.
- **Missed = wrong.** A universe window with no predicted flow is labelled `none` and counts as a miss for its device; `none` only lowers recall and never adds a class. Predicted windows that are not in the universe (a sampled flow can start in a bin with no 1:1 flow start) are dropped and counted as `n_extra`.
- **Aggregation.** Flow-level probabilities are turned into one label per window with `mean` (mean probability, or a flow vote with probability tie-break). Flow-level macro-F1 is kept for continuity with Round 1.
- `src_port` in the features: **True**; device-to-device flows dropped: **False**; flow timeouts: **fixed** (scaled multiplies the idle/active timeout by the sampling rate, capped, so the flows at every rate come from `flows_scaled`).

## Main table (10-minute windows)

| rate | model | window macro-F1 | covered-only macro-F1 | coverage | flow macro-F1 |
|---:|---|---:|---:|---:|---:|
| 1:1 | LightGBM | 0.9947 ± 0.0000 | 0.9947 ± 0.0000 | 1.0000 | 0.7657 ± 0.0000 |
| 1:1 | random forest | 0.9957 ± 0.0001 | 0.9957 ± 0.0001 | 1.0000 | 0.7679 ± 0.0013 |
| 1:10 | LightGBM | 0.9014 ± 0.0000 | 0.9135 ± 0.0000 | 0.9715 | 0.7708 ± 0.0000 |
| 1:10 | random forest | 0.9007 ± 0.0000 | 0.9127 ± 0.0000 | 0.9715 | 0.7933 ± 0.0010 |
| 1:100 | LightGBM | 0.7830 ± 0.0000 | 0.9679 ± 0.0000 | 0.6911 | 0.8211 ± 0.0000 |
| 1:100 | random forest | 0.7713 ± 0.0084 | 0.9526 ± 0.0096 | 0.6911 | 0.8396 ± 0.0009 |
| 1:1000 | LightGBM | 0.2475 ± 0.0000 | 0.7380 ± 0.0000 | 0.1745 | 0.7702 ± 0.0000 |
| 1:1000 | random forest | 0.2477 ± 0.0012 | 0.7346 ± 0.0042 | 0.1745 | 0.7674 ± 0.0039 |

## Comparison with Round 1 (chronological, flow level)

Window macro-F1 at 10 min next to the Round 1 flow-level macro-F1 (read from `results/baseline_summary.csv`), and the window drop from 1:1.

| rate | model | window macro-F1 | Round 1 flow macro-F1 | window F1 − window F1(1:1) |
|---:|---|---:|---:|---:|
| 1:1 | LightGBM | 0.9947 | 0.7657 | 0.0000 |
| 1:1 | random forest | 0.9957 | 0.7679 | 0.0000 |
| 1:10 | LightGBM | 0.9014 | 0.7708 | -0.0933 |
| 1:10 | random forest | 0.9007 | 0.7933 | -0.0950 |
| 1:100 | LightGBM | 0.7830 | 0.8211 | -0.2117 |
| 1:100 | random forest | 0.7713 | 0.8396 | -0.2244 |
| 1:1000 | LightGBM | 0.2475 | 0.7702 | -0.7472 |
| 1:1000 | random forest | 0.2477 | 0.7674 | -0.7480 |

## Other window lengths

| rate | model | bin (min) | window macro-F1 | coverage |
|---:|---|---:|---:|---:|
| 1:1 | LightGBM | 1 | 0.9068 ± 0.0000 | 1.0000 |
| 1:1 | random forest | 1 | 0.9024 ± 0.0004 | 1.0000 |
| 1:10 | LightGBM | 1 | 0.7022 ± 0.0000 | 0.7680 |
| 1:10 | random forest | 1 | 0.7057 ± 0.0003 | 0.7680 |
| 1:100 | LightGBM | 1 | 0.3409 ± 0.0000 | 0.2165 |
| 1:100 | random forest | 1 | 0.3310 ± 0.0021 | 0.2165 |
| 1:1000 | LightGBM | 1 | 0.0428 ± 0.0000 | 0.0265 |
| 1:1000 | random forest | 1 | 0.0373 ± 0.0002 | 0.0265 |
| 1:1 | LightGBM | 60 | 0.9952 ± 0.0000 | 1.0000 |
| 1:1 | random forest | 60 | 0.9952 ± 0.0000 | 1.0000 |
| 1:10 | LightGBM | 60 | 0.9244 ± 0.0000 | 0.9874 |
| 1:10 | random forest | 60 | 0.9244 ± 0.0000 | 0.9874 |
| 1:100 | LightGBM | 60 | 0.9516 ± 0.0000 | 0.9403 |
| 1:100 | random forest | 60 | 0.9316 ± 0.0090 | 0.9403 |
| 1:1000 | LightGBM | 60 | 0.5478 ± 0.0000 | 0.5840 |
| 1:1000 | random forest | 60 | 0.5522 ± 0.0011 | 0.5840 |

## Per-device coverage at 1:1000 (10-minute windows)

| device | coverage |
|---|---:|
| AmazonEcho | 0.2535 |
| AwairAirQuality | 0.2260 |
| BelkinWemoMotionSensor | 0.3299 |
| BelkinWemoSwitch | 0.2222 |
| HPPrinter | 0.0590 |
| LiFXBulb | 0.0590 |
| NestDropCam | 0.8750 |
| NestProtect | 0.5000 |
| NetatmoWeatherStation | 0.0662 |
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
