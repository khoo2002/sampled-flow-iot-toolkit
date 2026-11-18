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
| 1:1 | LightGBM | 0.9750 ± 0.0000 | 0.9750 ± 0.0000 | 1.0000 | 0.8800 ± 0.0000 |
| 1:1 | random forest | 0.9631 ± 0.0057 | 0.9631 ± 0.0057 | 1.0000 | 0.8789 ± 0.0005 |
| 1:10 | LightGBM | 0.5867 ± 0.0000 | 0.6056 ± 0.0000 | 0.9486 | 0.4607 ± 0.0000 |
| 1:10 | random forest | 0.5349 ± 0.0131 | 0.5508 ± 0.0130 | 0.9486 | 0.4217 ± 0.0162 |
| 1:100 | LightGBM | 0.1867 ± 0.0000 | 0.2485 ± 0.0000 | 0.7303 | 0.3049 ± 0.0000 |
| 1:100 | random forest | 0.1975 ± 0.0037 | 0.2384 ± 0.0052 | 0.7303 | 0.2586 ± 0.0288 |
| 1:1000 | LightGBM | 0.0411 ± 0.0000 | 0.0871 ± 0.0000 | 0.3302 | 0.1510 ± 0.0000 |
| 1:1000 | random forest | 0.0688 ± 0.0213 | 0.1146 ± 0.0227 | 0.3302 | 0.1501 ± 0.0374 |

## Comparison with Round 1 (chronological, flow level)

Window macro-F1 at 10 min next to the Round 1 flow-level macro-F1 (read from `results/baseline_summary.csv`), and the window drop from 1:1.

| rate | model | window macro-F1 | Round 1 flow macro-F1 | window F1 − window F1(1:1) |
|---:|---|---:|---:|---:|
| 1:1 | LightGBM | 0.9750 | 0.8800 | 0.0000 |
| 1:1 | random forest | 0.9631 | 0.8789 | 0.0000 |
| 1:10 | LightGBM | 0.5867 | 0.8514 | -0.3883 |
| 1:10 | random forest | 0.5349 | 0.8922 | -0.4282 |
| 1:100 | LightGBM | 0.1867 | 0.8156 | -0.7883 |
| 1:100 | random forest | 0.1975 | 0.8291 | -0.7656 |
| 1:1000 | LightGBM | 0.0411 | 0.7607 | -0.9339 |
| 1:1000 | random forest | 0.0688 | 0.7568 | -0.8943 |

## Other window lengths

| rate | model | bin (min) | window macro-F1 | coverage |
|---:|---|---:|---:|---:|
| 1:1 | LightGBM | 1 | 0.9182 ± 0.0000 | 1.0000 |
| 1:1 | random forest | 1 | 0.9025 ± 0.0022 | 1.0000 |
| 1:10 | LightGBM | 1 | 0.4682 ± 0.0000 | 0.8214 |
| 1:10 | random forest | 1 | 0.4320 ± 0.0096 | 0.8214 |
| 1:100 | LightGBM | 1 | 0.1217 ± 0.0000 | 0.3591 |
| 1:100 | random forest | 1 | 0.1354 ± 0.0075 | 0.3591 |
| 1:1000 | LightGBM | 1 | 0.0133 ± 0.0000 | 0.0628 |
| 1:1000 | random forest | 1 | 0.0250 ± 0.0075 | 0.0628 |
| 1:1 | LightGBM | 60 | 1.0000 ± 0.0000 | 1.0000 |
| 1:1 | random forest | 60 | 1.0000 ± 0.0000 | 1.0000 |
| 1:10 | LightGBM | 60 | 0.5721 ± 0.0000 | 0.9977 |
| 1:10 | random forest | 60 | 0.4752 ± 0.0084 | 0.9977 |
| 1:100 | LightGBM | 60 | 0.2889 ± 0.0000 | 0.9606 |
| 1:100 | random forest | 60 | 0.2517 ± 0.0301 | 0.9606 |
| 1:1000 | LightGBM | 60 | 0.0827 ± 0.0000 | 0.6713 |
| 1:1000 | random forest | 60 | 0.0895 ± 0.0363 | 0.6713 |

## Per-device coverage at 1:1000 (10-minute windows)

| device | coverage |
|---|---:|
| EchoDot4 | 0.6400 |
| EchoShow8 | 0.6401 |
| HPEnvyPrinter | 0.1349 |
| NetatmoIndoorCamera | 0.3426 |
| NetatmoWeatherStation | 0.0000 |
| PerfkMotionSensor | 0.2857 |
| PixStarPhotoFrame | 0.0539 |
| RingDoorbell | 0.0692 |
| SamsungPanTiltCamera | 0.7818 |
| SamsungSmartMonitorM80B | 0.5000 |
| TapoPanTiltCamera | 0.0609 |
| TopersunSmartPlug | 0.7132 |

## Caveats

- A 1-minute window usually holds a single flow at 1:1 and often none under sampling, so the 1-minute numbers mostly reflect whether the one flow survived.
- Predicted windows outside the 1:1 universe are dropped and only counted (`n_extra`); they do not enter the F1.
- The label set is the Task D label set (chosen from the training days at the reference rate); devices absent from the test days cannot be evaluated.
- Coverage does not depend on the model or seed, so it is reported once per (rate, bin).
