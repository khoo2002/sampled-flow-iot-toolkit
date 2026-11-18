# Window report (Task F)

## Method

- **Window rule.** A flow is mapped to a window with `span`: `start` uses the flow-start bin (Round 2), `export` uses the bin the flow record is exported in (end plus the idle timeout when the flow expired by idle, else just the end), and `span` uses every bin from start to end. `export` is the Round 3 main rule: it is what a collector sees.
- **Universe.** The reference universe is built once from the 1:1 flows of the chronological test split (after the session-boundary drop): every `(device, bin)` pair that holds a 1:1 flow under the same window rule, restricted to the label set. The same universe is scored at every sampling rate, so rates are compared on the same windows.
- **Missed = wrong.** A universe window with no predicted flow is labelled `none` and counts as a miss for its device; `none` only lowers recall and never adds a class. Predicted windows that are not in the universe (a sampled flow can start in a bin with no 1:1 flow start) are dropped and counted as `n_extra`.
- **Aggregation.** Flow-level probabilities are turned into one label per window with `mean` (mean probability, or a flow vote with probability tie-break). Flow-level macro-F1 is kept for continuity with Round 1.
- `src_port` in the features: **True**; device-to-device flows dropped: **False**; flow timeouts: **scaled** (scaled multiplies the idle/active timeout by the sampling rate, capped, so the flows at every rate come from `flows_scaled`).

## Main table (10-minute windows)

| rate | model | window macro-F1 | covered-only macro-F1 | coverage | flow macro-F1 |
|---:|---|---:|---:|---:|---:|
| 1:1 | LightGBM | 0.9947 ± 0.0000 | 0.9947 ± 0.0000 | 1.0000 | 0.7657 ± 0.0000 |
| 1:1 | random forest | 0.9957 ± 0.0001 | 0.9957 ± 0.0001 | 1.0000 | 0.7679 ± 0.0013 |
| 1:10 | LightGBM | 0.8868 ± 0.0000 | 0.9180 ± 0.0000 | 0.9372 | 0.7676 ± 0.0000 |
| 1:10 | random forest | 0.8737 ± 0.0002 | 0.9049 ± 0.0002 | 0.9372 | 0.7999 ± 0.0031 |
| 1:100 | LightGBM | 0.7985 ± 0.0000 | 0.9025 ± 0.0000 | 0.8080 | 0.7728 ± 0.0000 |
| 1:100 | random forest | 0.8248 ± 0.0003 | 0.9213 ± 0.0005 | 0.8080 | 0.7974 ± 0.0028 |
| 1:1000 | LightGBM | 0.2996 ± 0.0000 | 0.7287 ± 0.0000 | 0.2195 | 0.7352 ± 0.0000 |
| 1:1000 | random forest | 0.2859 ± 0.0011 | 0.7122 ± 0.0037 | 0.2195 | 0.7401 ± 0.0022 |

## Comparison with Round 1 (chronological, flow level)

Window macro-F1 at 10 min next to the Round 1 flow-level macro-F1 (read from `results/baseline_summary.csv`), and the window drop from 1:1.

| rate | model | window macro-F1 | Round 1 flow macro-F1 | window F1 − window F1(1:1) |
|---:|---|---:|---:|---:|
| 1:1 | LightGBM | 0.9947 | 0.7657 | 0.0000 |
| 1:1 | random forest | 0.9957 | 0.7679 | 0.0000 |
| 1:10 | LightGBM | 0.8868 | 0.7708 | -0.1080 |
| 1:10 | random forest | 0.8737 | 0.7933 | -0.1220 |
| 1:100 | LightGBM | 0.7985 | 0.8211 | -0.1962 |
| 1:100 | random forest | 0.8248 | 0.8396 | -0.1709 |
| 1:1000 | LightGBM | 0.2996 | 0.7702 | -0.6951 |
| 1:1000 | random forest | 0.2859 | 0.7674 | -0.7098 |

## Other window lengths

| rate | model | bin (min) | window macro-F1 | coverage |
|---:|---|---:|---:|---:|
| 1:1 | LightGBM | 1 | 0.9068 ± 0.0000 | 1.0000 |
| 1:1 | random forest | 1 | 0.9024 ± 0.0004 | 1.0000 |
| 1:10 | LightGBM | 1 | 0.8064 ± 0.0000 | 0.9794 |
| 1:10 | random forest | 1 | 0.8395 ± 0.0004 | 0.9794 |
| 1:100 | LightGBM | 1 | 0.7126 ± 0.0000 | 0.7886 |
| 1:100 | random forest | 1 | 0.7324 ± 0.0006 | 0.7886 |
| 1:1000 | LightGBM | 1 | 0.1678 ± 0.0000 | 0.0987 |
| 1:1000 | random forest | 1 | 0.1729 ± 0.0032 | 0.0987 |
| 1:1 | LightGBM | 60 | 0.9952 ± 0.0000 | 1.0000 |
| 1:1 | random forest | 60 | 0.9952 ± 0.0000 | 1.0000 |
| 1:10 | LightGBM | 60 | 0.9158 ± 0.0000 | 0.9827 |
| 1:10 | random forest | 60 | 0.9146 ± 0.0000 | 0.9827 |
| 1:100 | LightGBM | 60 | 0.9084 ± 0.0000 | 0.9403 |
| 1:100 | random forest | 60 | 0.9283 ± 0.0006 | 0.9403 |
| 1:1000 | LightGBM | 60 | 0.5426 ± 0.0000 | 0.5840 |
| 1:1000 | random forest | 60 | 0.5308 ± 0.0007 | 0.5840 |

## Per-device coverage at 1:1000 (10-minute windows)

| device | coverage |
|---|---:|
| AmazonEcho | 0.2986 |
| AwairAirQuality | 0.4633 |
| BelkinWemoMotionSensor | 0.3611 |
| BelkinWemoSwitch | 0.2257 |
| HPPrinter | 0.0590 |
| LiFXBulb | 0.0660 |
| NestDropCam | 1.0000 |
| NestProtect | 0.5000 |
| NetatmoWeatherStation | 0.0662 |
| NetatmoWelcome | 0.3646 |
| PhilipsHue | 0.3021 |
| SamsungCamera | 0.3611 |
| SamsungSmartThings | 0.3160 |
| TPLinkSmartPlug | 0.0174 |
| TribySpeaker | 0.0243 |
| WithingsSmartScale | 0.0000 |

## Caveats

- A 1-minute window usually holds a single flow at 1:1 and often none under sampling, so the 1-minute numbers mostly reflect whether the one flow survived.
- Predicted windows outside the 1:1 universe are dropped and only counted (`n_extra`); they do not enter the F1.
- The label set is the Task D label set (chosen from the training days at the reference rate); devices absent from the test days cannot be evaluated.
- Coverage does not depend on the model or seed, so it is reported once per (rate, bin).
