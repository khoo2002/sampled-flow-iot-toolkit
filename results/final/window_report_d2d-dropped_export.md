# Window report (Task F)

## Method

- **Window rule.** A flow is mapped to a window with `export`: `start` uses the flow-start bin (Round 2), `export` uses the bin the flow record is exported in (end plus the idle timeout when the flow expired by idle, else just the end), and `span` uses every bin from start to end. `export` is the Round 3 main rule: it is what a collector sees.
- **Universe.** The reference universe is built once from the 1:1 flows of the chronological test split (after the session-boundary drop): every `(device, bin)` pair that holds a 1:1 flow under the same window rule, restricted to the label set. The same universe is scored at every sampling rate, so rates are compared on the same windows.
- **Missed = wrong.** A universe window with no predicted flow is labelled `none` and counts as a miss for its device; `none` only lowers recall and never adds a class. Predicted windows that are not in the universe (a sampled flow can start in a bin with no 1:1 flow start) are dropped and counted as `n_extra`.
- **Aggregation.** Flow-level probabilities are turned into one label per window with `mean` (mean probability, or a flow vote with probability tie-break). Flow-level macro-F1 is kept for continuity with Round 1.
- `src_port` in the features: **True**; device-to-device flows dropped: **True**; flow timeouts: **fixed** (scaled multiplies the idle/active timeout by the sampling rate, capped, so the flows at every rate come from `flows_scaled`).

## Main table (10-minute windows)

| rate | model | window macro-F1 | covered-only macro-F1 | coverage | flow macro-F1 |
|---:|---|---:|---:|---:|---:|
| 1:1 | LightGBM | 0.9198 ± 0.0000 | 0.9198 ± 0.0000 | 1.0000 | 0.7336 ± 0.0000 |
| 1:1 | random forest | 0.9300 ± 0.0007 | 0.9300 ± 0.0007 | 1.0000 | 0.7265 ± 0.0009 |
| 1:10 | LightGBM | 0.8330 ± 0.0000 | 0.8751 ± 0.0000 | 0.9378 | 0.7330 ± 0.0000 |
| 1:10 | random forest | 0.8332 ± 0.0002 | 0.8755 ± 0.0002 | 0.9378 | 0.7543 ± 0.0003 |
| 1:100 | LightGBM | 0.6472 ± 0.0000 | 0.8768 ± 0.0000 | 0.6230 | 0.7938 ± 0.0000 |
| 1:100 | random forest | 0.6679 ± 0.0014 | 0.8933 ± 0.0037 | 0.6230 | 0.8159 ± 0.0009 |
| 1:1000 | LightGBM | 0.2209 ± 0.0000 | 0.7179 ± 0.0000 | 0.1431 | 0.7543 ± 0.0000 |
| 1:1000 | random forest | 0.2114 ± 0.0011 | 0.6985 ± 0.0050 | 0.1431 | 0.7555 ± 0.0060 |

## Comparison with Round 1 (chronological, flow level)

Window macro-F1 at 10 min next to the Round 1 flow-level macro-F1 (read from `results/baseline_summary.csv`), and the window drop from 1:1.

| rate | model | window macro-F1 | Round 1 flow macro-F1 | window F1 − window F1(1:1) |
|---:|---|---:|---:|---:|
| 1:1 | LightGBM | 0.9198 | — | 0.0000 |
| 1:1 | random forest | 0.9300 | — | 0.0000 |
| 1:10 | LightGBM | 0.8330 | — | -0.0868 |
| 1:10 | random forest | 0.8332 | — | -0.0968 |
| 1:100 | LightGBM | 0.6472 | — | -0.2725 |
| 1:100 | random forest | 0.6679 | — | -0.2621 |
| 1:1000 | LightGBM | 0.2209 | — | -0.6989 |
| 1:1000 | random forest | 0.2114 | — | -0.7185 |

## Other window lengths

| rate | model | bin (min) | window macro-F1 | coverage |
|---:|---|---:|---:|---:|
| 1:1 | LightGBM | 1 | 0.7657 ± 0.0000 | 1.0000 |
| 1:1 | random forest | 1 | 0.7568 ± 0.0005 | 1.0000 |
| 1:10 | LightGBM | 1 | 0.5435 ± 0.0000 | 0.5678 |
| 1:10 | random forest | 1 | 0.5541 ± 0.0004 | 0.5678 |
| 1:100 | LightGBM | 1 | 0.2697 ± 0.0000 | 0.1832 |
| 1:100 | random forest | 1 | 0.2755 ± 0.0015 | 0.1832 |
| 1:1000 | LightGBM | 1 | 0.0396 ± 0.0000 | 0.0247 |
| 1:1000 | random forest | 1 | 0.0356 ± 0.0002 | 0.0247 |
| 1:1 | LightGBM | 60 | 0.9615 ± 0.0000 | 1.0000 |
| 1:1 | random forest | 60 | 0.9626 ± 0.0000 | 1.0000 |
| 1:10 | LightGBM | 60 | 0.9158 ± 0.0000 | 0.9831 |
| 1:10 | random forest | 60 | 0.9078 ± 0.0000 | 0.9831 |
| 1:100 | LightGBM | 60 | 0.8954 ± 0.0000 | 0.9247 |
| 1:100 | random forest | 60 | 0.9219 ± 0.0015 | 0.9247 |
| 1:1000 | LightGBM | 60 | 0.5015 ± 0.0000 | 0.5161 |
| 1:1000 | random forest | 60 | 0.5034 ± 0.0015 | 0.5161 |

## Per-device coverage at 1:1000 (10-minute windows)

| device | coverage |
|---|---:|
| AmazonEcho | 0.2630 |
| AwairAirQuality | 0.2472 |
| BelkinWemoMotionSensor | 0.1938 |
| BelkinWemoSwitch | 0.0934 |
| HPPrinter | 0.0588 |
| LiFXBulb | 0.0588 |
| NestDropCam | 1.0000 |
| NestProtect | 0.2500 |
| NetatmoWeatherStation | 0.0639 |
| NetatmoWelcome | 0.3391 |
| PhilipsHue | 0.1894 |
| SamsungCamera | 0.2076 |
| SamsungSmartThings | 0.1557 |
| TPLinkSmartPlug | 0.0173 |
| TribySpeaker | 0.0242 |
| WithingsSmartScale | 0.0000 |

## Caveats

- A 1-minute window usually holds a single flow at 1:1 and often none under sampling, so the 1-minute numbers mostly reflect whether the one flow survived.
- Predicted windows outside the 1:1 universe are dropped and only counted (`n_extra`); they do not enter the F1.
- The label set is the Task D label set (chosen from the training days at the reference rate); devices absent from the test days cannot be evaluated.
- Coverage does not depend on the model or seed, so it is reported once per (rate, bin).
