# Window report (Task F)

## Method

- **Window rule.** A flow is mapped to a window with `export`: `start` uses the flow-start bin (Round 2), `export` uses the bin the flow record is exported in (end plus the idle timeout when the flow expired by idle, else just the end), and `span` uses every bin from start to end. `export` is the Round 3 main rule: it is what a collector sees.
- **Universe.** The reference universe is built once from the 1:1 flows of the chronological test split (after the session-boundary drop): every `(device, bin)` pair that holds a 1:1 flow under the same window rule, restricted to the label set. The same universe is scored at every sampling rate, so rates are compared on the same windows.
- **Missed = wrong.** A universe window with no predicted flow is labelled `none` and counts as a miss for its device; `none` only lowers recall and never adds a class. Predicted windows that are not in the universe (a sampled flow can start in a bin with no 1:1 flow start) are dropped and counted as `n_extra`.
- **Aggregation.** Flow-level probabilities are turned into one label per window with `mean` (mean probability, or a flow vote with probability tie-break). Flow-level macro-F1 is kept for continuity with Round 1.
- `src_port` in the features: **False**; device-to-device flows dropped: **False**; flow timeouts: **fixed** (scaled multiplies the idle/active timeout by the sampling rate, capped, so the flows at every rate come from `flows_scaled`).

## Main table (10-minute windows)

| rate | model | window macro-F1 | covered-only macro-F1 | coverage | flow macro-F1 |
|---:|---|---:|---:|---:|---:|
| 1:1 | LightGBM | 0.9570 ± 0.0000 | 0.9570 ± 0.0000 | 1.0000 | 0.7080 ± 0.0000 |
| 1:1 | random forest | 0.9569 ± 0.0000 | 0.9569 ± 0.0000 | 1.0000 | 0.7067 ± 0.0013 |
| 1:10 | LightGBM | 0.8419 ± 0.0000 | 0.8839 ± 0.0000 | 0.9389 | 0.7150 ± 0.0000 |
| 1:10 | random forest | 0.8449 ± 0.0000 | 0.8870 ± 0.0000 | 0.9389 | 0.7304 ± 0.0014 |
| 1:100 | LightGBM | 0.7041 ± 0.0000 | 0.9270 ± 0.0000 | 0.6766 | 0.7695 ± 0.0000 |
| 1:100 | random forest | 0.7075 ± 0.0087 | 0.9206 ± 0.0117 | 0.6766 | 0.7953 ± 0.0005 |
| 1:1000 | LightGBM | 0.2287 ± 0.0000 | 0.6731 ± 0.0000 | 0.1755 | 0.6944 ± 0.0000 |
| 1:1000 | random forest | 0.2491 ± 0.0009 | 0.7170 ± 0.0066 | 0.1755 | 0.7336 ± 0.0057 |

## Comparison with Round 1 (chronological, flow level)

Window macro-F1 at 10 min next to the Round 1 flow-level macro-F1 (read from `results/baseline_summary.csv`), and the window drop from 1:1.

| rate | model | window macro-F1 | Round 1 flow macro-F1 | window F1 − window F1(1:1) |
|---:|---|---:|---:|---:|
| 1:1 | LightGBM | 0.9570 | 0.7652 | 0.0000 |
| 1:1 | random forest | 0.9569 | 0.7665 | 0.0000 |
| 1:10 | LightGBM | 0.8419 | 0.7708 | -0.1152 |
| 1:10 | random forest | 0.8449 | 0.7933 | -0.1120 |
| 1:100 | LightGBM | 0.7041 | 0.8211 | -0.2530 |
| 1:100 | random forest | 0.7075 | 0.8396 | -0.2495 |
| 1:1000 | LightGBM | 0.2287 | 0.7702 | -0.7283 |
| 1:1000 | random forest | 0.2491 | 0.7674 | -0.7078 |

## Other window lengths

| rate | model | bin (min) | window macro-F1 | coverage |
|---:|---|---:|---:|---:|
| 1:1 | LightGBM | 1 | 0.7793 ± 0.0000 | 1.0000 |
| 1:1 | random forest | 1 | 0.7738 ± 0.0003 | 1.0000 |
| 1:10 | LightGBM | 1 | 0.5773 ± 0.0000 | 0.6409 |
| 1:10 | random forest | 1 | 0.5809 ± 0.0002 | 0.6409 |
| 1:100 | LightGBM | 1 | 0.2940 ± 0.0000 | 0.2427 |
| 1:100 | random forest | 1 | 0.2976 ± 0.0044 | 0.2427 |
| 1:1000 | LightGBM | 1 | 0.0405 ± 0.0000 | 0.0315 |
| 1:1000 | random forest | 1 | 0.0453 ± 0.0002 | 0.0315 |
| 1:1 | LightGBM | 60 | 0.9888 ± 0.0000 | 1.0000 |
| 1:1 | random forest | 60 | 0.9880 ± 0.0007 | 1.0000 |
| 1:10 | LightGBM | 60 | 0.9129 ± 0.0000 | 0.9831 |
| 1:10 | random forest | 60 | 0.9129 ± 0.0000 | 0.9831 |
| 1:100 | LightGBM | 60 | 0.9152 ± 0.0000 | 0.9247 |
| 1:100 | random forest | 60 | 0.9153 ± 0.0120 | 0.9247 |
| 1:1000 | LightGBM | 60 | 0.5062 ± 0.0000 | 0.5791 |
| 1:1000 | random forest | 60 | 0.5427 ± 0.0017 | 0.5791 |

## Per-device coverage at 1:1000 (10-minute windows)

| device | coverage |
|---|---:|
| AmazonEcho | 0.2664 |
| AwairAirQuality | 0.2472 |
| BelkinWemoMotionSensor | 0.3426 |
| BelkinWemoSwitch | 0.2145 |
| HPPrinter | 0.0588 |
| LiFXBulb | 0.0588 |
| NestDropCam | 1.0000 |
| NestProtect | 0.2500 |
| NetatmoWeatherStation | 0.0639 |
| NetatmoWelcome | 0.3391 |
| PhilipsHue | 0.2803 |
| SamsungCamera | 0.2318 |
| SamsungSmartThings | 0.1557 |
| TPLinkSmartPlug | 0.0173 |
| TribySpeaker | 0.0242 |
| WithingsSmartScale | 0.0000 |

## Caveats

- A 1-minute window usually holds a single flow at 1:1 and often none under sampling, so the 1-minute numbers mostly reflect whether the one flow survived.
- Predicted windows outside the 1:1 universe are dropped and only counted (`n_extra`); they do not enter the F1.
- The label set is the Task D label set (chosen from the training days at the reference rate); devices absent from the test days cannot be evaluated.
- Coverage does not depend on the model or seed, so it is reported once per (rate, bin).
