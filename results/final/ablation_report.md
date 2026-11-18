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
| 1:1 | lightgbm | 0.9697 | 0.9570 | -0.0127 | 0.9697 | 0 | 0.9198 | -0.0500 |
| 1:1 | random_forest | 0.9707 | 0.9569 | -0.0137 | 0.9707 | 0 | 0.9300 | -0.0407 |
| 1:10 | lightgbm | 0.8456 | 0.8419 | -0.0037 | 0.6059 | -0.2397 | 0.8330 | -0.0126 |
| 1:10 | random_forest | 0.8495 | 0.8449 | -0.0046 | 0.6128 | -0.2367 | 0.8332 | -0.0164 |
| 1:100 | lightgbm | 0.7159 | 0.7041 | -0.0118 | 0.3924 | -0.3234 | 0.6472 | -0.0687 |
| 1:100 | random_forest | 0.7189 | 0.7075 | -0.0115 | 0.4060 | -0.3129 | 0.6679 | -0.0511 |
| 1:1000 | lightgbm | 0.2501 | 0.2287 | -0.0214 | 0.1522 | -0.0979 | 0.2209 | -0.0292 |
| 1:1000 | random_forest | 0.2431 | 0.2491 | 0.0060 | 0.1526 | -0.0905 | 0.2114 | -0.0317 |


### Coverage

| rate | model | main | no-src-port | delta_no-src-port | scaled-timeouts | delta_scaled-timeouts | d2d-dropped | delta_d2d-dropped |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1:1 | lightgbm | 1 | 1 | 0 | 1 | 0 | 1 | 0 |
| 1:1 | random_forest | 1 | 1 | 0 | 1 | 0 | 1 | 0 |
| 1:10 | lightgbm | 0.9389 | 0.9389 | 0 | 0.7583 | -0.1806 | 0.9378 | -0.0011 |
| 1:10 | random_forest | 0.9389 | 0.9389 | 0 | 0.7583 | -0.1806 | 0.9378 | -0.0011 |
| 1:100 | lightgbm | 0.6766 | 0.6766 | 0 | 0.4563 | -0.2203 | 0.6230 | -0.0536 |
| 1:100 | random_forest | 0.6766 | 0.6766 | 0 | 0.4563 | -0.2203 | 0.6230 | -0.0536 |
| 1:1000 | lightgbm | 0.1755 | 0.1755 | 0 | 0.1448 | -0.0307 | 0.1431 | -0.0324 |
| 1:1000 | random_forest | 0.1755 | 0.1755 | 0 | 0.1448 | -0.0307 | 0.1431 | -0.0324 |


### Flow-level macro-F1

| rate | model | main | no-src-port | delta_no-src-port | scaled-timeouts | delta_scaled-timeouts | d2d-dropped | delta_d2d-dropped |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1:1 | lightgbm | 0.7652 | 0.7080 | -0.0572 | 0.7652 | 0 | 0.7336 | -0.0316 |
| 1:1 | random_forest | 0.7665 | 0.7067 | -0.0599 | 0.7665 | 0 | 0.7265 | -0.0401 |
| 1:10 | lightgbm | 0.7708 | 0.7150 | -0.0558 | 0.7649 | -0.0059 | 0.7330 | -0.0378 |
| 1:10 | random_forest | 0.7933 | 0.7304 | -0.0630 | 0.7983 | 0.0050 | 0.7543 | -0.0390 |
| 1:100 | lightgbm | 0.8211 | 0.7695 | -0.0515 | 0.7728 | -0.0482 | 0.7938 | -0.0273 |
| 1:100 | random_forest | 0.8396 | 0.7953 | -0.0444 | 0.7974 | -0.0422 | 0.8159 | -0.0237 |
| 1:1000 | lightgbm | 0.7702 | 0.6944 | -0.0758 | 0.7352 | -0.0350 | 0.7543 | -0.0158 |
| 1:1000 | random_forest | 0.7674 | 0.7336 | -0.0338 | 0.7401 | -0.0273 | 0.7555 | -0.0119 |

## Caveats

- `scaled_timeouts` re-exports the flows with rate-scaled NFStream timeouts, so every rate's flows (and coverage) change together.
- `no_src_port` and `d2d_dropped` reuse the same flow parquet files; only the feature matrix or the training rows change.
- A delta near zero on a single 7-day window is not evidence of no effect; seed spread is not shown in the delta tables.
