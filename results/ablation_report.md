# Ablation report (Task H)

## Method

- Each setting runs the Task F window evaluation (`scripts/run_windows.py`) with one config flag flipped; the code path is identical.
- The main setting is `use_src_port=true`, `timeout_mode=fixed`, `drop_device_to_device=false`. The variants are `no-src-port`, `scaled-timeouts`, `d2d-dropped`.
- Tables use the default bin length (10 minutes). Delta is variant minus main, so a positive delta means the ablation helped.
![Window macro-F1 by setting](figures/ablation_window_f1.png)

## Delta tables

### Window macro-F1 (missed = wrong)

| rate | model | main | no-src-port | delta_no-src-port | scaled-timeouts | delta_scaled-timeouts | d2d-dropped | delta_d2d-dropped |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1:1 | lightgbm | 0.9945 | 0.9822 | -0.0123 | 0.9945 | 0 | 0.9459 | -0.0486 |
| 1:1 | random_forest | 0.9957 | 0.9823 | -0.0134 | 0.9957 | 0 | 0.9522 | -0.0436 |
| 1:10 | lightgbm | 0.8685 | 0.8602 | -0.0083 | 0.7121 | -0.1564 | 0.8542 | -0.0142 |
| 1:10 | random_forest | 0.8710 | 0.8678 | -0.0032 | 0.7067 | -0.1643 | 0.8522 | -0.0188 |
| 1:100 | lightgbm | 0.7512 | 0.7149 | -0.0363 | 0.4713 | -0.2799 | 0.6743 | -0.0769 |
| 1:100 | random_forest | 0.7387 | 0.7301 | -0.0086 | 0.5037 | -0.2351 | 0.6780 | -0.0608 |
| 1:1000 | lightgbm | 0.2483 | 0.2288 | -0.0195 | 0.1561 | -0.0922 | 0.2183 | -0.0300 |
| 1:1000 | random_forest | 0.2523 | 0.2474 | -0.0050 | 0.1571 | -0.0952 | 0.2208 | -0.0315 |


### Coverage

| rate | model | main | no-src-port | delta_no-src-port | scaled-timeouts | delta_scaled-timeouts | d2d-dropped | delta_d2d-dropped |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1:1 | lightgbm | 1 | 1 | 0 | 1 | 0 | 1 | 0 |
| 1:1 | random_forest | 1 | 1 | 0 | 1 | 0 | 1 | 0 |
| 1:10 | lightgbm | 0.9407 | 0.9407 | 0 | 0.7731 | -0.1677 | 0.9392 | -0.0016 |
| 1:10 | random_forest | 0.9407 | 0.9407 | 0 | 0.7731 | -0.1677 | 0.9392 | -0.0016 |
| 1:100 | lightgbm | 0.6808 | 0.6808 | 0 | 0.4666 | -0.2142 | 0.6244 | -0.0564 |
| 1:100 | random_forest | 0.6808 | 0.6808 | 0 | 0.4666 | -0.2142 | 0.6244 | -0.0564 |
| 1:1000 | lightgbm | 0.1736 | 0.1736 | 0 | 0.1476 | -0.0260 | 0.1415 | -0.0321 |
| 1:1000 | random_forest | 0.1736 | 0.1736 | 0 | 0.1476 | -0.0260 | 0.1415 | -0.0321 |


### Flow-level macro-F1

| rate | model | main | no-src-port | delta_no-src-port | scaled-timeouts | delta_scaled-timeouts | d2d-dropped | delta_d2d-dropped |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1:1 | lightgbm | 0.7657 | 0.7072 | -0.0585 | 0.7657 | 0 | 0.7358 | -0.0299 |
| 1:1 | random_forest | 0.7679 | 0.7066 | -0.0613 | 0.7679 | 0 | 0.7252 | -0.0427 |
| 1:10 | lightgbm | 0.7708 | 0.7150 | -0.0558 | 0.7676 | -0.0032 | 0.7330 | -0.0378 |
| 1:10 | random_forest | 0.7933 | 0.7304 | -0.0630 | 0.7999 | 0.0066 | 0.7543 | -0.0390 |
| 1:100 | lightgbm | 0.8211 | 0.7695 | -0.0515 | 0.7728 | -0.0482 | 0.7938 | -0.0273 |
| 1:100 | random_forest | 0.8396 | 0.7953 | -0.0444 | 0.7974 | -0.0422 | 0.8159 | -0.0237 |
| 1:1000 | lightgbm | 0.7702 | 0.6944 | -0.0758 | 0.7352 | -0.0350 | 0.7543 | -0.0158 |
| 1:1000 | random_forest | 0.7674 | 0.7336 | -0.0338 | 0.7401 | -0.0273 | 0.7555 | -0.0119 |

## Caveats

- `scaled_timeouts` re-exports the flows with rate-scaled NFStream timeouts, so every rate's flows (and coverage) change together.
- `no_src_port` and `d2d_dropped` reuse the same flow parquet files; only the feature matrix or the training rows change.
- A delta near zero on a single 7-day window is not evidence of no effect; seed spread is not shown in the delta tables.
