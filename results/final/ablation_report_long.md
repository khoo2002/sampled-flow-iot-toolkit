# Ablation report (Task I, long horizon)

## Method

- Each setting runs `scripts/run_long_horizon.py` with one config flag flipped; the code path is identical.
- The main setting is `use_src_port=true`, `timeout_mode=fixed`, `drop_device_to_device=false`. The variants are `no-src-port`, `scaled-timeouts`, `d2d-dropped`.
- Tables use the `per_horizon` device set. Delta is variant minus main, so a positive delta means the ablation helped.
- The figure averages the window macro-F1 over models; the tables keep models separate.
![Window macro-F1 by setting](figures/ablation_long.png)

## Window macro-F1 (missed = wrong) by horizon

### +0

| rate | model | main | no-src-port | delta_no-src-port | scaled-timeouts | delta_scaled-timeouts | d2d-dropped | delta_d2d-dropped |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1:1 | random_forest | 0.9647 | 0.9611 | -0.0037 | 0.9647 | 0 | 0.9597 | -0.0050 |
| 1:1 | lightgbm | 0.9612 | 0.9539 | -0.0073 | 0.9612 | 0 | 0.9563 | -0.0048 |
| 1:1 | dns_tfidf | 0.5361 | 0.5361 | 0 | 0.5361 | 0 | 0.5361 | 0 |
| 1:10 | random_forest | 0.9200 | 0.9233 | 0.0033 | 0.6215 | -0.2985 | 0.9182 | -0.0017 |
| 1:10 | lightgbm | 0.9363 | 0.9296 | -0.0067 | 0.6255 | -0.3109 | 0.9302 | -0.0061 |
| 1:10 | dns_tfidf | 0.3238 | 0.3238 | 0 | 0.1977 | -0.1261 | 0.3238 | 0 |
| 1:100 | random_forest | 0.7696 | 0.7699 | 0.0003 | 0.4336 | -0.3360 | 0.7400 | -0.0297 |
| 1:100 | lightgbm | 0.7741 | 0.7707 | -0.0034 | 0.4293 | -0.3448 | 0.7420 | -0.0321 |
| 1:100 | dns_tfidf | 0.0748 | 0.0748 | 0 | 0.0713 | -0.0035 | 0.0748 | 0 |
| 1:1000 | random_forest | 0.2755 | 0.2708 | -0.0048 | 0.1774 | -0.0982 | 0.2457 | -0.0298 |
| 1:1000 | lightgbm | 0.2621 | 0.2713 | 0.0092 | 0.1782 | -0.0839 | 0.2410 | -0.0211 |
| 1:1000 | dns_tfidf | 0.0091 | 0.0091 | 0 | 0.0085 | -0.0006 | 0.0091 | 0 |


### +1

| rate | model | main | no-src-port | delta_no-src-port | scaled-timeouts | delta_scaled-timeouts | d2d-dropped | delta_d2d-dropped |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1:1 | random_forest | 0.8741 | 0.8938 | 0.0197 | 0.8741 | 0 | 0.9057 | 0.0316 |
| 1:1 | lightgbm | 0.9187 | 0.8981 | -0.0206 | 0.9187 | 0 | 0.9334 | 0.0147 |
| 1:1 | dns_tfidf | 0.5217 | 0.5217 | 0 | 0.5217 | 0 | 0.5217 | 0 |
| 1:10 | random_forest | 0.8722 | 0.8661 | -0.0061 | 0.4398 | -0.4324 | 0.8774 | 0.0052 |
| 1:10 | lightgbm | 0.8943 | 0.8925 | -0.0018 | 0.4326 | -0.4617 | 0.8993 | 0.0050 |
| 1:10 | dns_tfidf | 0.2857 | 0.2857 | 0 | 0.1097 | -0.1759 | 0.2857 | 0 |
| 1:100 | random_forest | 0.7473 | 0.7531 | 0.0057 | 0.2344 | -0.5129 | 0.7538 | 0.0065 |
| 1:100 | lightgbm | 0.7448 | 0.7497 | 0.0050 | 0.2228 | -0.5220 | 0.7450 | 0.0003 |
| 1:100 | dns_tfidf | 0.0141 | 0.0141 | 0 | 0.0117 | -0.0025 | 0.0141 | 0 |
| 1:1000 | random_forest | 0.1785 | 0.1789 | 0.0005 | 0.0771 | -0.1014 | 0.1785 | 0 |
| 1:1000 | lightgbm | 0.1754 | 0.1767 | 0.0014 | 0.0729 | -0.1025 | 0.1742 | -0.0012 |
| 1:1000 | dns_tfidf | 0.0020 | 0.0020 | 0 | 0.0020 | 0 | 0.0020 | 0 |


### +2

| rate | model | main | no-src-port | delta_no-src-port | scaled-timeouts | delta_scaled-timeouts | d2d-dropped | delta_d2d-dropped |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1:1 | random_forest | 0.9431 | 0.9424 | -0.0007 | 0.9431 | 0 | 0.9265 | -0.0167 |
| 1:1 | lightgbm | 0.9447 | 0.9446 | -0.0001 | 0.9447 | 0 | 0.9036 | -0.0411 |
| 1:1 | dns_tfidf | 0.5688 | 0.5688 | 0 | 0.5688 | 0 | 0.5688 | 0 |
| 1:10 | random_forest | 0.9058 | 0.9032 | -0.0026 | 0.5445 | -0.3613 | 0.8894 | -0.0164 |
| 1:10 | lightgbm | 0.9114 | 0.9056 | -0.0058 | 0.5201 | -0.3913 | 0.8943 | -0.0171 |
| 1:10 | dns_tfidf | 0.3499 | 0.3499 | 0 | 0.1471 | -0.2029 | 0.3499 | 0 |
| 1:100 | random_forest | 0.7659 | 0.7627 | -0.0032 | 0.3794 | -0.3865 | 0.7061 | -0.0598 |
| 1:100 | lightgbm | 0.7614 | 0.7658 | 0.0045 | 0.3680 | -0.3934 | 0.7049 | -0.0565 |
| 1:100 | dns_tfidf | 0.0532 | 0.0532 | 0 | 0.0239 | -0.0293 | 0.0532 | 0 |
| 1:1000 | random_forest | 0.2261 | 0.2243 | -0.0018 | 0.1321 | -0.0940 | 0.1947 | -0.0314 |
| 1:1000 | lightgbm | 0.2396 | 0.2248 | -0.0148 | 0.1292 | -0.1104 | 0.2023 | -0.0373 |
| 1:1000 | dns_tfidf | 0.0033 | 0.0033 | 0 | 0.0033 | 0 | 0.0033 | 0 |


### +4

| rate | model | main | no-src-port | delta_no-src-port | scaled-timeouts | delta_scaled-timeouts | d2d-dropped | delta_d2d-dropped |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1:1 | random_forest | 0.9053 | 0.9013 | -0.0039 | 0.9053 | 0 | 0.9300 | 0.0247 |
| 1:1 | lightgbm | 0.9201 | 0.9196 | -0.0005 | 0.9201 | 0 | 0.9595 | 0.0394 |
| 1:1 | dns_tfidf | 0.4223 | 0.4223 | 0 | 0.4223 | 0 | 0.4223 | 0 |
| 1:10 | random_forest | 0.8802 | 0.8622 | -0.0179 | 0.4850 | -0.3952 | 0.8659 | -0.0143 |
| 1:10 | lightgbm | 0.9026 | 0.8995 | -0.0032 | 0.4898 | -0.4129 | 0.9031 | 0.0005 |
| 1:10 | dns_tfidf | 0.1817 | 0.1817 | 0 | 0.0484 | -0.1333 | 0.1817 | 0 |
| 1:100 | random_forest | 0.6373 | 0.6367 | -0.0006 | 0.2798 | -0.3575 | 0.6380 | 0.0007 |
| 1:100 | lightgbm | 0.6268 | 0.6310 | 0.0043 | 0.2850 | -0.3417 | 0.6214 | -0.0053 |
| 1:100 | dns_tfidf | 0.0533 | 0.0533 | 0 | 0.0253 | -0.0280 | 0.0533 | 0 |
| 1:1000 | random_forest | 0.2950 | 0.2975 | 0.0025 | 0.1257 | -0.1693 | 0.2934 | -0.0016 |
| 1:1000 | lightgbm | 0.2834 | 0.2914 | 0.0080 | 0.1259 | -0.1575 | 0.2796 | -0.0038 |
| 1:1000 | dns_tfidf | 0.0005 | 0.0005 | 0 | 0.0005 | 0 | 0.0005 | 0 |


### latest

| rate | model | main | no-src-port | delta_no-src-port | scaled-timeouts | delta_scaled-timeouts | d2d-dropped | delta_d2d-dropped |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1:1 | random_forest | 0.8022 | 0.7580 | -0.0442 | 0.8022 | 0 | 0.8226 | 0.0203 |
| 1:1 | lightgbm | 0.8533 | 0.8203 | -0.0330 | 0.8533 | 0 | 0.8597 | 0.0064 |
| 1:1 | dns_tfidf | 0.4562 | 0.4562 | 0 | 0.4562 | 0 | 0.4562 | 0 |
| 1:10 | random_forest | 0.8022 | 0.7741 | -0.0281 | 0.4643 | -0.3380 | 0.7960 | -0.0063 |
| 1:10 | lightgbm | 0.7808 | 0.8052 | 0.0244 | 0.4646 | -0.3161 | 0.8067 | 0.0259 |
| 1:10 | dns_tfidf | 0.2101 | 0.2101 | 0 | 0.0640 | -0.1461 | 0.2101 | 0 |
| 1:100 | random_forest | 0.6700 | 0.6507 | -0.0193 | 0.2227 | -0.4474 | 0.6695 | -0.0005 |
| 1:100 | lightgbm | 0.6477 | 0.6317 | -0.0160 | 0.2464 | -0.4012 | 0.6528 | 0.0052 |
| 1:100 | dns_tfidf | 0.0230 | 0.0230 | 0 | 0.0225 | -0.0005 | 0.0230 | 0 |
| 1:1000 | random_forest | 0.2675 | 0.2671 | -0.0004 | 0.1023 | -0.1651 | 0.2653 | -0.0021 |
| 1:1000 | lightgbm | 0.2651 | 0.2663 | 0.0012 | 0.1077 | -0.1574 | 0.2880 | 0.0229 |
| 1:1000 | dns_tfidf | 0.0005 | 0.0005 | 0 | 0.0005 | 0 | 0.0005 | 0 |

## AUT (aut_equal, per_horizon)

| rate | model | main | no-src-port | delta_no-src-port | scaled-timeouts | delta_scaled-timeouts | d2d-dropped | delta_d2d-dropped |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1:1 | dns_tfidf | 0.4934 | 0.4934 | 0 | 0.4934 | 0 | 0.4934 | 0 |
| 1:10 | dns_tfidf | 0.2598 | 0.2598 | 0 | 0.0941 | -0.1657 | 0.2598 | 0 |
| 1:100 | dns_tfidf | 0.0417 | 0.0417 | 0 | 0.0221 | -0.0196 | 0.0417 | 0 |
| 1:1000 | dns_tfidf | 0.0017 | 0.0017 | 0 | 0.0017 | 0 | 0.0017 | 0 |
| 1:1 | lightgbm | 0.9169 | 0.9078 | -0.0091 | 0.9169 | 0 | 0.9199 | 0.0030 |
| 1:10 | lightgbm | 0.8839 | 0.8846 | 0.0008 | 0.4862 | -0.3977 | 0.8835 | -0.0004 |
| 1:100 | lightgbm | 0.6948 | 0.6959 | 0.0011 | 0.2959 | -0.3989 | 0.6751 | -0.0197 |
| 1:1000 | lightgbm | 0.2478 | 0.2459 | -0.0018 | 0.1152 | -0.1326 | 0.2377 | -0.0101 |
| 1:1 | random_forest | 0.8955 | 0.8899 | -0.0056 | 0.8955 | 0 | 0.9069 | 0.0113 |
| 1:10 | random_forest | 0.8744 | 0.8618 | -0.0126 | 0.4938 | -0.3806 | 0.8640 | -0.0104 |
| 1:100 | random_forest | 0.7039 | 0.7004 | -0.0035 | 0.2959 | -0.4080 | 0.6853 | -0.0187 |
| 1:1000 | random_forest | 0.2480 | 0.2483 | 0.0003 | 0.1158 | -0.1322 | 0.2366 | -0.0114 |

## Caveats

- `scaled_timeouts` re-exports the flows with rate-scaled NFStream timeouts, so every rate's flows (and coverage) change together.
- `no_src_port` and `d2d_dropped` reuse the same flow parquet files; only the feature matrix or the training rows change.
- AUT is computed on the four test horizons only; the +0 week is excluded.
- Seed spread is not shown in the delta tables.
