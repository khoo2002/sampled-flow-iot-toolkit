# Window report (Task F)

## Method

- **Universe.** The reference universe is built once from the 1:1 flows of the chronological test split (after the session-boundary drop): every `(device, bin)` pair with at least one 1:1 flow start, restricted to the label set. `bin` is `flow_start_ms // (bin_minutes * 60_000)`. The same universe is scored at every sampling rate, so rates are compared on the same windows.
- **Missed = wrong.** A universe window with no predicted flow is labelled `none` and counts as a miss for its device; `none` only lowers recall and never adds a class. Predicted windows that are not in the universe (a sampled flow can start in a bin with no 1:1 flow start) are dropped and counted as `n_extra`.
- **Aggregation.** Flow-level probabilities are turned into one label per window with `mean` (mean probability, or a flow vote with probability tie-break). Flow-level macro-F1 is kept for continuity with Round 1.
- `src_port` in the features: **True**; device-to-device flows dropped: **True**; flow timeouts: **fixed** (scaled multiplies the idle/active timeout by the sampling rate, capped, so the flows at every rate come from `flows_scaled`).

## Main table (10-minute windows)

| rate | model | window macro-F1 | covered-only macro-F1 | coverage | flow macro-F1 |
|---:|---|---:|---:|---:|---:|
| 1:1 | LightGBM | 0.9459 ± 0.0000 | 0.9459 ± 0.0000 | 1.0000 | 0.7358 ± 0.0000 |
| 1:1 | random forest | 0.9522 ± 0.0004 | 0.9522 ± 0.0004 | 1.0000 | 0.7252 ± 0.0011 |
| 1:10 | LightGBM | 0.8542 ± 0.0000 | 0.8859 ± 0.0000 | 0.9392 | 0.7330 ± 0.0000 |
| 1:10 | random forest | 0.8522 ± 0.0003 | 0.8841 ± 0.0002 | 0.9392 | 0.7543 ± 0.0003 |
| 1:100 | LightGBM | 0.6743 ± 0.0000 | 0.8917 ± 0.0000 | 0.6244 | 0.7938 ± 0.0000 |
| 1:100 | random forest | 0.6780 ± 0.0015 | 0.8898 ± 0.0038 | 0.6244 | 0.8159 ± 0.0009 |
| 1:1000 | LightGBM | 0.2183 ± 0.0000 | 0.7205 ± 0.0000 | 0.1415 | 0.7543 ± 0.0000 |
| 1:1000 | random forest | 0.2208 ± 0.0011 | 0.7188 ± 0.0052 | 0.1415 | 0.7555 ± 0.0060 |

## Comparison with Round 1 (chronological, flow level)

Window macro-F1 at 10 min next to the Round 1 flow-level macro-F1 (read from `results/baseline_summary.csv`), and the window drop from 1:1.

| rate | model | window macro-F1 | Round 1 flow macro-F1 | window F1 − window F1(1:1) |
|---:|---|---:|---:|---:|
| 1:1 | LightGBM | 0.9459 | 0.7657 | 0.0000 |
| 1:1 | random forest | 0.9522 | 0.7679 | 0.0000 |
| 1:10 | LightGBM | 0.8542 | 0.7708 | -0.0917 |
| 1:10 | random forest | 0.8522 | 0.7933 | -0.0999 |
| 1:100 | LightGBM | 0.6743 | 0.8211 | -0.2716 |
| 1:100 | random forest | 0.6780 | 0.8396 | -0.2742 |
| 1:1000 | LightGBM | 0.2183 | 0.7702 | -0.7276 |
| 1:1000 | random forest | 0.2208 | 0.7674 | -0.7314 |

## Other window lengths

| rate | model | bin (min) | window macro-F1 | coverage |
|---:|---|---:|---:|---:|
| 1:1 | LightGBM | 1 | 0.8199 ± 0.0000 | 1.0000 |
| 1:1 | random forest | 1 | 0.8079 ± 0.0012 | 1.0000 |
| 1:10 | LightGBM | 1 | 0.5501 ± 0.0000 | 0.5672 |
| 1:10 | random forest | 1 | 0.5518 ± 0.0005 | 0.5672 |
| 1:100 | LightGBM | 1 | 0.2839 ± 0.0000 | 0.1861 |
| 1:100 | random forest | 1 | 0.2888 ± 0.0015 | 0.1861 |
| 1:1000 | LightGBM | 1 | 0.0408 ± 0.0000 | 0.0249 |
| 1:1000 | random forest | 1 | 0.0367 ± 0.0002 | 0.0249 |
| 1:1 | LightGBM | 60 | 0.9619 ± 0.0000 | 1.0000 |
| 1:1 | random forest | 60 | 0.9631 ± 0.0001 | 1.0000 |
| 1:10 | LightGBM | 60 | 0.9245 ± 0.0000 | 0.9874 |
| 1:10 | random forest | 60 | 0.9178 ± 0.0000 | 0.9874 |
| 1:100 | LightGBM | 60 | 0.9255 ± 0.0000 | 0.9403 |
| 1:100 | random forest | 60 | 0.9386 ± 0.0021 | 0.9403 |
| 1:1000 | LightGBM | 60 | 0.5073 ± 0.0000 | 0.5228 |
| 1:1000 | random forest | 60 | 0.5116 ± 0.0021 | 0.5228 |

## Per-device coverage at 1:1000 (10-minute windows)

| device | coverage |
|---|---:|
| AmazonEcho | 0.2500 |
| AwairAirQuality | 0.2469 |
| BelkinWemoMotionSensor | 0.1875 |
| BelkinWemoSwitch | 0.0972 |
| HPPrinter | 0.0590 |
| LiFXBulb | 0.0590 |
| NestDropCam | 0.8750 |
| NestProtect | 0.5000 |
| NetatmoWeatherStation | 0.0641 |
| NetatmoWelcome | 0.3264 |
| PhilipsHue | 0.1913 |
| SamsungCamera | 0.2118 |
| SamsungSmartThings | 0.1667 |
| TPLinkSmartPlug | 0.0174 |
| TribySpeaker | 0.0243 |
| WithingsSmartScale | 0.0000 |

## Caveats

- A 1-minute window usually holds a single flow at 1:1 and often none under sampling, so the 1-minute numbers mostly reflect whether the one flow survived.
- Predicted windows outside the 1:1 universe are dropped and only counted (`n_extra`); they do not enter the F1.
- The label set is the Task D label set (chosen from the training days at the reference rate); devices absent from the test days cannot be evaluated.
- Coverage does not depend on the model or seed, so it is reported once per (rate, bin).
