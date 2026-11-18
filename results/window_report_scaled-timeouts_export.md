# Window report (Task F)

## Method

- **Window rule.** A flow is mapped to a window with `export`: `start` uses the flow-start bin (Round 2), `export` uses the bin the flow record is exported in (end plus the idle timeout when the flow expired by idle, else just the end), and `span` uses every bin from start to end. `export` is the Round 3 main rule: it is what a collector sees.
- **Universe.** The reference universe is built once from the 1:1 flows of the chronological test split (after the session-boundary drop): every `(device, bin)` pair that holds a 1:1 flow under the same window rule, restricted to the label set. The same universe is scored at every sampling rate, so rates are compared on the same windows.
- **Missed = wrong.** A universe window with no predicted flow is labelled `none` and counts as a miss for its device; `none` only lowers recall and never adds a class. Predicted windows that are not in the universe (a sampled flow can start in a bin with no 1:1 flow start) are dropped and counted as `n_extra`.
- **Aggregation.** Flow-level probabilities are turned into one label per window with `mean` (mean probability, or a flow vote with probability tie-break). Flow-level macro-F1 is kept for continuity with Round 1.
- `src_port` in the features: **True**; device-to-device flows dropped: **False**; flow timeouts: **scaled** (scaled multiplies the idle/active timeout by the sampling rate, capped, so the flows at every rate come from `flows_scaled`).

## Main table (10-minute windows)

| rate | model | window macro-F1 | covered-only macro-F1 | coverage | flow macro-F1 |
|---:|---|---:|---:|---:|---:|
| 1:1 | LightGBM | 0.9697 ± 0.0000 | 0.9697 ± 0.0000 | 1.0000 | 0.7657 ± 0.0000 |
| 1:1 | random forest | 0.9707 ± 0.0000 | 0.9707 ± 0.0000 | 1.0000 | 0.7679 ± 0.0013 |
| 1:10 | LightGBM | 0.6075 ± 0.0000 | 0.7471 ± 0.0000 | 0.7583 | 0.7676 ± 0.0000 |
| 1:10 | random forest | 0.6134 ± 0.0006 | 0.7533 ± 0.0009 | 0.7583 | 0.7999 ± 0.0031 |
| 1:100 | LightGBM | 0.3924 ± 0.0000 | 0.7068 ± 0.0000 | 0.4563 | 0.7728 ± 0.0000 |
| 1:100 | random forest | 0.4060 ± 0.0011 | 0.7215 ± 0.0031 | 0.4563 | 0.7974 ± 0.0028 |
| 1:1000 | LightGBM | 0.1522 ± 0.0000 | 0.6548 ± 0.0000 | 0.1448 | 0.7352 ± 0.0000 |
| 1:1000 | random forest | 0.1526 ± 0.0003 | 0.6443 ± 0.0028 | 0.1448 | 0.7401 ± 0.0022 |

## Comparison with Round 1 (chronological, flow level)

Window macro-F1 at 10 min next to the Round 1 flow-level macro-F1 (read from `results/baseline_summary.csv`), and the window drop from 1:1.

| rate | model | window macro-F1 | Round 1 flow macro-F1 | window F1 − window F1(1:1) |
|---:|---|---:|---:|---:|
| 1:1 | LightGBM | 0.9697 | 0.7657 | 0.0000 |
| 1:1 | random forest | 0.9707 | 0.7679 | 0.0000 |
| 1:10 | LightGBM | 0.6075 | 0.7708 | -0.3623 |
| 1:10 | random forest | 0.6134 | 0.7933 | -0.3573 |
| 1:100 | LightGBM | 0.3924 | 0.8211 | -0.5773 |
| 1:100 | random forest | 0.4060 | 0.8396 | -0.5646 |
| 1:1000 | LightGBM | 0.1522 | 0.7702 | -0.8176 |
| 1:1000 | random forest | 0.1526 | 0.7674 | -0.8181 |

## Other window lengths

| rate | model | bin (min) | window macro-F1 | coverage |
|---:|---|---:|---:|---:|
| 1:1 | LightGBM | 1 | 0.8002 ± 0.0000 | 1.0000 |
| 1:1 | random forest | 1 | 0.8046 ± 0.0004 | 1.0000 |
| 1:10 | LightGBM | 1 | 0.2263 ± 0.0000 | 0.3100 |
| 1:10 | random forest | 1 | 0.2302 ± 0.0002 | 0.3100 |
| 1:100 | LightGBM | 1 | 0.1041 ± 0.0000 | 0.1311 |
| 1:100 | random forest | 1 | 0.1079 ± 0.0002 | 0.1311 |
| 1:1000 | LightGBM | 1 | 0.0204 ± 0.0000 | 0.0232 |
| 1:1000 | random forest | 1 | 0.0209 ± 0.0001 | 0.0232 |
| 1:1 | LightGBM | 60 | 0.9939 ± 0.0000 | 1.0000 |
| 1:1 | random forest | 60 | 0.9939 ± 0.0000 | 1.0000 |
| 1:10 | LightGBM | 60 | 0.8256 ± 0.0000 | 0.9708 |
| 1:10 | random forest | 60 | 0.8184 ± 0.0005 | 0.9708 |
| 1:100 | LightGBM | 60 | 0.6906 ± 0.0000 | 0.8049 |
| 1:100 | random forest | 60 | 0.7149 ± 0.0012 | 0.8049 |
| 1:1000 | LightGBM | 60 | 0.4436 ± 0.0000 | 0.5038 |
| 1:1000 | random forest | 60 | 0.4462 ± 0.0011 | 0.5038 |

## Per-device coverage at 1:1000 (10-minute windows)

| device | coverage |
|---|---:|
| AmazonEcho | 0.2180 |
| AwairAirQuality | 0.0787 |
| BelkinWemoMotionSensor | 0.3149 |
| BelkinWemoSwitch | 0.2042 |
| HPPrinter | 0.0588 |
| LiFXBulb | 0.0554 |
| NestDropCam | 0.0000 |
| NestProtect | 0.0000 |
| NetatmoWeatherStation | 0.0677 |
| NetatmoWelcome | 0.3045 |
| PhilipsHue | 0.2664 |
| SamsungCamera | 0.1661 |
| SamsungSmartThings | 0.0623 |
| TPLinkSmartPlug | 0.0173 |
| TribySpeaker | 0.0242 |
| WithingsSmartScale | 0.0000 |

## Caveats

- A 1-minute window usually holds a single flow at 1:1 and often none under sampling, so the 1-minute numbers mostly reflect whether the one flow survived.
- Predicted windows outside the 1:1 universe are dropped and only counted (`n_extra`); they do not enter the F1.
- The label set is the Task D label set (chosen from the training days at the reference rate); devices absent from the test days cannot be evaluated.
- Coverage does not depend on the model or seed, so it is reported once per (rate, bin).
