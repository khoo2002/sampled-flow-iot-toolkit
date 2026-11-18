# Window report (Task F)

## Method

- **Window rule.** A flow is mapped to a window with `export`: `start` uses the flow-start bin (Round 2), `export` uses the bin the flow record is exported in (end plus the idle timeout when the flow expired by idle, else just the end), and `span` uses every bin from start to end. `export` is the Round 3 main rule: it is what a collector sees.
- **Universe.** The reference universe is built once from the 1:1 flows of the chronological test split (after the session-boundary drop): every `(device, bin)` pair that holds a 1:1 flow under the same window rule, restricted to the label set. The same universe is scored at every sampling rate, so rates are compared on the same windows.
- **Missed = wrong.** A universe window with no predicted flow is labelled `none` and counts as a miss for its device; `none` only lowers recall and never adds a class. Predicted windows that are not in the universe (a sampled flow can start in a bin with no 1:1 flow start) are dropped and counted as `n_extra`.
- **Aggregation.** Flow-level probabilities are turned into one label per window with `mean` (mean probability, or a flow vote with probability tie-break). Flow-level macro-F1 is kept for continuity with Round 1.
- `src_port` in the features: **True**; device-to-device flows dropped: **False**; flow timeouts: **fixed** (scaled multiplies the idle/active timeout by the sampling rate, capped, so the flows at every rate come from `flows_scaled`).

## Main table (10-minute windows)

| rate | model | window macro-F1 | covered-only macro-F1 | coverage | flow macro-F1 |
|---:|---|---:|---:|---:|---:|
| 1:1 | LightGBM | 0.9749 ± 0.0000 | 0.9749 ± 0.0000 | 1.0000 | 0.8832 ± 0.0000 |
| 1:1 | random forest | 0.9587 ± 0.0006 | 0.9587 ± 0.0006 | 1.0000 | 0.8790 ± 0.0002 |
| 1:10 | LightGBM | 0.8898 ± 0.0000 | 0.9318 ± 0.0000 | 0.9059 | 0.8144 ± 0.0000 |
| 1:10 | random forest | 0.9148 ± 0.0001 | 0.9567 ± 0.0001 | 0.9059 | 0.8269 ± 0.0005 |
| 1:100 | LightGBM | 0.6080 ± 0.0000 | 0.8952 ± 0.0000 | 0.5962 | 0.8125 ± 0.0000 |
| 1:100 | random forest | 0.6134 ± 0.0022 | 0.9038 ± 0.0026 | 0.5962 | 0.8227 ± 0.0011 |
| 1:1000 | LightGBM | 0.1713 ± 0.0000 | 0.6320 ± 0.0000 | 0.1660 | 0.7163 ± 0.0000 |
| 1:1000 | random forest | 0.1877 ± 0.0010 | 0.6397 ± 0.0022 | 0.1660 | 0.7145 ± 0.0029 |

## Comparison with Round 1 (chronological, flow level)

Window macro-F1 at 10 min next to the Round 1 flow-level macro-F1 (read from `results/baseline_summary.csv`), and the window drop from 1:1.

| rate | model | window macro-F1 | Round 1 flow macro-F1 | window F1 − window F1(1:1) |
|---:|---|---:|---:|---:|
| 1:1 | LightGBM | 0.9749 | 0.8832 | 0.0000 |
| 1:1 | random forest | 0.9587 | 0.8790 | 0.0000 |
| 1:10 | LightGBM | 0.8898 | 0.8144 | -0.0851 |
| 1:10 | random forest | 0.9148 | 0.8269 | -0.0439 |
| 1:100 | LightGBM | 0.6080 | 0.8125 | -0.3668 |
| 1:100 | random forest | 0.6134 | 0.8227 | -0.3453 |
| 1:1000 | LightGBM | 0.1713 | 0.7163 | -0.8036 |
| 1:1000 | random forest | 0.1877 | 0.7145 | -0.7710 |

## Other window lengths

| rate | model | bin (min) | window macro-F1 | coverage |
|---:|---|---:|---:|---:|
| 1:1 | LightGBM | 1 | 0.9187 ± 0.0000 | 1.0000 |
| 1:1 | random forest | 1 | 0.9006 ± 0.0006 | 1.0000 |
| 1:10 | LightGBM | 1 | 0.5731 ± 0.0000 | 0.6622 |
| 1:10 | random forest | 1 | 0.5832 ± 0.0038 | 0.6622 |
| 1:100 | LightGBM | 1 | 0.2268 ± 0.0000 | 0.2142 |
| 1:100 | random forest | 1 | 0.2363 ± 0.0004 | 0.2142 |
| 1:1000 | LightGBM | 1 | 0.0278 ± 0.0000 | 0.0284 |
| 1:1000 | random forest | 1 | 0.0368 ± 0.0004 | 0.0284 |
| 1:1 | LightGBM | 60 | 1.0000 ± 0.0000 | 1.0000 |
| 1:1 | random forest | 60 | 1.0000 ± 0.0000 | 1.0000 |
| 1:10 | LightGBM | 60 | 0.9366 ± 0.0000 | 0.9931 |
| 1:10 | random forest | 60 | 0.9685 ± 0.0000 | 0.9931 |
| 1:100 | LightGBM | 60 | 0.8848 ± 0.0000 | 0.9190 |
| 1:100 | random forest | 60 | 0.8910 ± 0.0012 | 0.9190 |
| 1:1000 | LightGBM | 60 | 0.4139 ± 0.0000 | 0.4931 |
| 1:1000 | random forest | 60 | 0.4618 ± 0.0009 | 0.4931 |

## Per-device coverage at 1:1000 (10-minute windows)

| device | coverage |
|---|---:|
| EchoDot4 | 0.4343 |
| EchoShow8 | 0.4429 |
| HPEnvyPrinter | 0.0450 |
| NetatmoIndoorCamera | 0.1003 |
| NetatmoWeatherStation | 0.0000 |
| PerfkMotionSensor | 0.2857 |
| PixStarPhotoFrame | 0.0249 |
| RingDoorbell | 0.0484 |
| SamsungPanTiltCamera | 0.2727 |
| SamsungSmartMonitorM80B | 0.5000 |
| TapoPanTiltCamera | 0.0251 |
| TopersunSmartPlug | 0.2684 |

## Caveats

- A 1-minute window usually holds a single flow at 1:1 and often none under sampling, so the 1-minute numbers mostly reflect whether the one flow survived.
- Predicted windows outside the 1:1 universe are dropped and only counted (`n_extra`); they do not enter the F1.
- The label set is the Task D label set (chosen from the training days at the reference rate); devices absent from the test days cannot be evaluated.
- Coverage does not depend on the model or seed, so it is reported once per (rate, bin).
