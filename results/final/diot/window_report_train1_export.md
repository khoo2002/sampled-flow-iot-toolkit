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
| 1:10 | LightGBM | 0.4570 ± 0.0000 | 0.4921 ± 0.0000 | 0.9059 | 0.4553 ± 0.0000 |
| 1:10 | random forest | 0.3662 ± 0.0081 | 0.3897 ± 0.0084 | 0.9059 | 0.3454 ± 0.0165 |
| 1:100 | LightGBM | 0.1909 ± 0.0000 | 0.3180 ± 0.0000 | 0.5962 | 0.3091 ± 0.0000 |
| 1:100 | random forest | 0.1626 ± 0.0102 | 0.2248 ± 0.0179 | 0.5962 | 0.1876 ± 0.0277 |
| 1:1000 | LightGBM | 0.0408 ± 0.0000 | 0.1633 ± 0.0000 | 0.1660 | 0.2308 ± 0.0000 |
| 1:1000 | random forest | 0.0299 ± 0.0065 | 0.1023 ± 0.0188 | 0.1660 | 0.1355 ± 0.0408 |

## Comparison with Round 1 (chronological, flow level)

Window macro-F1 at 10 min next to the Round 1 flow-level macro-F1 (read from `results/baseline_summary.csv`), and the window drop from 1:1.

| rate | model | window macro-F1 | Round 1 flow macro-F1 | window F1 − window F1(1:1) |
|---:|---|---:|---:|---:|
| 1:1 | LightGBM | 0.9749 | 0.8832 | 0.0000 |
| 1:1 | random forest | 0.9587 | 0.8790 | 0.0000 |
| 1:10 | LightGBM | 0.4570 | 0.8144 | -0.5179 |
| 1:10 | random forest | 0.3662 | 0.8269 | -0.5925 |
| 1:100 | LightGBM | 0.1909 | 0.8125 | -0.7840 |
| 1:100 | random forest | 0.1626 | 0.8227 | -0.7961 |
| 1:1000 | LightGBM | 0.0408 | 0.7163 | -0.9341 |
| 1:1000 | random forest | 0.0299 | 0.7145 | -0.9288 |

## Other window lengths

| rate | model | bin (min) | window macro-F1 | coverage |
|---:|---|---:|---:|---:|
| 1:1 | LightGBM | 1 | 0.9187 ± 0.0000 | 1.0000 |
| 1:1 | random forest | 1 | 0.9006 ± 0.0006 | 1.0000 |
| 1:10 | LightGBM | 1 | 0.3292 ± 0.0000 | 0.6622 |
| 1:10 | random forest | 1 | 0.2718 ± 0.0026 | 0.6622 |
| 1:100 | LightGBM | 1 | 0.0751 ± 0.0000 | 0.2142 |
| 1:100 | random forest | 1 | 0.0687 ± 0.0062 | 0.2142 |
| 1:1000 | LightGBM | 1 | 0.0188 ± 0.0000 | 0.0284 |
| 1:1000 | random forest | 1 | 0.0085 ± 0.0037 | 0.0284 |
| 1:1 | LightGBM | 60 | 1.0000 ± 0.0000 | 1.0000 |
| 1:1 | random forest | 60 | 1.0000 ± 0.0000 | 1.0000 |
| 1:10 | LightGBM | 60 | 0.5189 ± 0.0000 | 0.9931 |
| 1:10 | random forest | 60 | 0.3960 ± 0.0039 | 0.9931 |
| 1:100 | LightGBM | 60 | 0.2583 ± 0.0000 | 0.9190 |
| 1:100 | random forest | 60 | 0.2113 ± 0.0450 | 0.9190 |
| 1:1000 | LightGBM | 60 | 0.1127 ± 0.0000 | 0.4931 |
| 1:1000 | random forest | 60 | 0.0809 ± 0.0155 | 0.4931 |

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
