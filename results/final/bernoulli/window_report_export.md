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
| 1:1 | LightGBM | 0.9697 ± 0.0000 | 0.9697 ± 0.0000 | 1.0000 | 0.7652 ± 0.0000 |
| 1:1 | random forest | 0.9707 ± 0.0000 | 0.9707 ± 0.0000 | 1.0000 | 0.7665 ± 0.0012 |
| 1:10 | LightGBM | 0.8724 ± 0.0000 | 0.9300 ± 0.0000 | 0.9361 | 0.7745 ± 0.0000 |
| 1:10 | random forest | 0.8902 ± 0.0005 | 0.9490 ± 0.0006 | 0.9361 | 0.7946 ± 0.0017 |
| 1:100 | LightGBM | 0.7208 ± 0.0000 | 0.9373 ± 0.0000 | 0.6780 | 0.8431 ± 0.0000 |
| 1:100 | random forest | 0.7226 ± 0.0004 | 0.9377 ± 0.0005 | 0.6780 | 0.8362 ± 0.0003 |
| 1:1000 | LightGBM | 0.2460 ± 0.0000 | 0.7680 ± 0.0000 | 0.1710 | 0.8064 ± 0.0000 |
| 1:1000 | random forest | 0.2352 ± 0.0008 | 0.7166 ± 0.0024 | 0.1710 | 0.7648 ± 0.0025 |

## Comparison with Round 1 (chronological, flow level)

Window macro-F1 at 10 min next to the Round 1 flow-level macro-F1 (read from `results/baseline_summary.csv`), and the window drop from 1:1.

| rate | model | window macro-F1 | Round 1 flow macro-F1 | window F1 − window F1(1:1) |
|---:|---|---:|---:|---:|
| 1:1 | LightGBM | 0.9697 | — | 0.0000 |
| 1:1 | random forest | 0.9707 | — | 0.0000 |
| 1:10 | LightGBM | 0.8724 | — | -0.0974 |
| 1:10 | random forest | 0.8902 | — | -0.0805 |
| 1:100 | LightGBM | 0.7208 | — | -0.2490 |
| 1:100 | random forest | 0.7226 | — | -0.2481 |
| 1:1000 | LightGBM | 0.2460 | — | -0.7238 |
| 1:1000 | random forest | 0.2352 | — | -0.7354 |

## Other window lengths

| rate | model | bin (min) | window macro-F1 | coverage |
|---:|---|---:|---:|---:|
| 1:1 | LightGBM | 1 | 0.8002 ± 0.0000 | 1.0000 |
| 1:1 | random forest | 1 | 0.8047 ± 0.0003 | 1.0000 |
| 1:10 | LightGBM | 1 | 0.6039 ± 0.0000 | 0.6252 |
| 1:10 | random forest | 1 | 0.6329 ± 0.0005 | 0.6252 |
| 1:100 | LightGBM | 1 | 0.2816 ± 0.0000 | 0.2219 |
| 1:100 | random forest | 1 | 0.2844 ± 0.0001 | 0.2219 |
| 1:1000 | LightGBM | 1 | 0.0338 ± 0.0000 | 0.0307 |
| 1:1000 | random forest | 1 | 0.0338 ± 0.0001 | 0.0307 |
| 1:1 | LightGBM | 60 | 0.9939 ± 0.0000 | 1.0000 |
| 1:1 | random forest | 60 | 0.9939 ± 0.0000 | 1.0000 |
| 1:10 | LightGBM | 60 | 0.9286 ± 0.0000 | 0.9877 |
| 1:10 | random forest | 60 | 0.9443 ± 0.0000 | 0.9877 |
| 1:100 | LightGBM | 60 | 0.9316 ± 0.0000 | 0.9324 |
| 1:100 | random forest | 60 | 0.9325 ± 0.0000 | 0.9324 |
| 1:1000 | LightGBM | 60 | 0.5815 ± 0.0000 | 0.5714 |
| 1:1000 | random forest | 60 | 0.5705 ± 0.0012 | 0.5714 |

## Per-device coverage at 1:1000 (10-minute windows)

| device | coverage |
|---|---:|
| AmazonEcho | 0.2907 |
| AwairAirQuality | 0.2247 |
| BelkinWemoMotionSensor | 0.3599 |
| BelkinWemoSwitch | 0.2145 |
| HPPrinter | 0.0346 |
| LiFXBulb | 0.0761 |
| NestDropCam | 0.7500 |
| NestProtect | 0.2500 |
| NetatmoWeatherStation | 0.0564 |
| NetatmoWelcome | 0.2664 |
| PhilipsHue | 0.2872 |
| SamsungCamera | 0.2526 |
| SamsungSmartThings | 0.1280 |
| TPLinkSmartPlug | 0.0069 |
| TribySpeaker | 0.0381 |
| WithingsSmartScale | 0.0000 |

## Caveats

- A 1-minute window usually holds a single flow at 1:1 and often none under sampling, so the 1-minute numbers mostly reflect whether the one flow survived.
- Predicted windows outside the 1:1 universe are dropped and only counted (`n_extra`); they do not enter the F1.
- The label set is the Task D label set (chosen from the training days at the reference rate); devices absent from the test days cannot be evaluated.
- Coverage does not depend on the model or seed, so it is reported once per (rate, bin).
