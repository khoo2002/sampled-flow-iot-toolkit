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
| 1:1 | random_forest | 0.9837 | 0.9803 | -0.0034 | 0.9840 | 0.0004 | 0.9783 | -0.0054 |
| 1:1 | lightgbm | 0.9776 | 0.9700 | -0.0075 | 0.9750 | -0.0025 | 0.9731 | -0.0044 |
| 1:1 | dns_tfidf | 0.5586 | 0.5586 | 0 | 0.5586 | 0 | 0.5586 | 0 |
| 1:10 | random_forest | 0.9345 | 0.9365 | 0.0020 | 0.7528 | -0.1817 | 0.9334 | -0.0012 |
| 1:10 | lightgbm | 0.9500 | 0.9435 | -0.0066 | 0.7630 | -0.1870 | 0.9441 | -0.0059 |
| 1:10 | dns_tfidf | 0.3395 | 0.3395 | 0 | 0.3419 | 0.0024 | 0.3395 | 0 |
| 1:100 | random_forest | 0.7940 | 0.7939 | -0.0001 | 0.5717 | -0.2223 | 0.7638 | -0.0302 |
| 1:100 | lightgbm | 0.7986 | 0.7956 | -0.0030 | 0.5668 | -0.2317 | 0.7674 | -0.0312 |
| 1:100 | dns_tfidf | 0.0742 | 0.0742 | 0 | 0.0725 | -0.0017 | 0.0742 | 0 |
| 1:1000 | random_forest | 0.2864 | 0.2806 | -0.0058 | 0.2127 | -0.0737 | 0.2567 | -0.0297 |
| 1:1000 | lightgbm | 0.2643 | 0.2804 | 0.0161 | 0.1932 | -0.0710 | 0.2519 | -0.0124 |
| 1:1000 | dns_tfidf | 0.0092 | 0.0092 | 0 | 0.0091 | -0.0001 | 0.0092 | 0 |


### +1

| rate | model | main | no-src-port | delta_no-src-port | scaled-timeouts | delta_scaled-timeouts | d2d-dropped | delta_d2d-dropped |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1:1 | random_forest | 0.9094 | 0.9314 | 0.0220 | 0.9089 | -0.0005 | 0.9472 | 0.0378 |
| 1:1 | lightgbm | 0.9557 | 0.9361 | -0.0197 | 0.9589 | 0.0032 | 0.9731 | 0.0174 |
| 1:1 | dns_tfidf | 0.5236 | 0.5236 | 0 | 0.5236 | 0 | 0.5236 | 0 |
| 1:10 | random_forest | 0.8729 | 0.8676 | -0.0053 | 0.6422 | -0.2307 | 0.8922 | 0.0193 |
| 1:10 | lightgbm | 0.8948 | 0.8923 | -0.0025 | 0.6332 | -0.2616 | 0.9003 | 0.0054 |
| 1:10 | dns_tfidf | 0.2863 | 0.2863 | 0 | 0.2092 | -0.0770 | 0.2863 | 0 |
| 1:100 | random_forest | 0.7536 | 0.7603 | 0.0068 | 0.4624 | -0.2912 | 0.7580 | 0.0045 |
| 1:100 | lightgbm | 0.7525 | 0.7572 | 0.0047 | 0.4500 | -0.3025 | 0.7532 | 0.0007 |
| 1:100 | dns_tfidf | 0.0136 | 0.0136 | 0 | 0.0118 | -0.0018 | 0.0136 | 0 |
| 1:1000 | random_forest | 0.1738 | 0.1743 | 0.0005 | 0.0813 | -0.0925 | 0.1738 | 0 |
| 1:1000 | lightgbm | 0.1712 | 0.1725 | 0.0014 | 0.0769 | -0.0943 | 0.1698 | -0.0014 |
| 1:1000 | dns_tfidf | 0.0019 | 0.0019 | 0 | 0.0019 | 0 | 0.0019 | 0 |


### +2

| rate | model | main | no-src-port | delta_no-src-port | scaled-timeouts | delta_scaled-timeouts | d2d-dropped | delta_d2d-dropped |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1:1 | random_forest | 0.9952 | 0.9943 | -0.0009 | 0.9949 | -0.0003 | 0.9788 | -0.0164 |
| 1:1 | lightgbm | 0.9970 | 0.9967 | -0.0002 | 0.9967 | -0.0003 | 0.9639 | -0.0331 |
| 1:1 | dns_tfidf | 0.5794 | 0.5794 | 0 | 0.5794 | 0 | 0.5794 | 0 |
| 1:10 | random_forest | 0.9165 | 0.9142 | -0.0023 | 0.7690 | -0.1475 | 0.9056 | -0.0109 |
| 1:10 | lightgbm | 0.9120 | 0.9129 | 0.0009 | 0.7404 | -0.1716 | 0.8916 | -0.0204 |
| 1:10 | dns_tfidf | 0.3593 | 0.3593 | 0 | 0.3177 | -0.0416 | 0.3593 | 0 |
| 1:100 | random_forest | 0.7828 | 0.7806 | -0.0023 | 0.6186 | -0.1642 | 0.7220 | -0.0608 |
| 1:100 | lightgbm | 0.7818 | 0.7771 | -0.0047 | 0.6157 | -0.1661 | 0.7205 | -0.0613 |
| 1:100 | dns_tfidf | 0.0585 | 0.0585 | 0 | 0.0562 | -0.0023 | 0.0585 | 0 |
| 1:1000 | random_forest | 0.2498 | 0.2353 | -0.0145 | 0.2038 | -0.0460 | 0.1929 | -0.0570 |
| 1:1000 | lightgbm | 0.2478 | 0.2370 | -0.0108 | 0.2082 | -0.0396 | 0.2094 | -0.0384 |
| 1:1000 | dns_tfidf | 0.0032 | 0.0032 | 0 | 0.0032 | 0 | 0.0032 | 0 |


### +4

| rate | model | main | no-src-port | delta_no-src-port | scaled-timeouts | delta_scaled-timeouts | d2d-dropped | delta_d2d-dropped |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1:1 | random_forest | 0.9028 | 0.9004 | -0.0024 | 0.9020 | -0.0008 | 0.9345 | 0.0317 |
| 1:1 | lightgbm | 0.9216 | 0.9206 | -0.0010 | 0.9215 | -0.0002 | 0.9650 | 0.0434 |
| 1:1 | dns_tfidf | 0.4214 | 0.4214 | 0 | 0.4214 | 0 | 0.4214 | 0 |
| 1:10 | random_forest | 0.8832 | 0.8790 | -0.0042 | 0.6171 | -0.2661 | 0.8900 | 0.0068 |
| 1:10 | lightgbm | 0.9081 | 0.9055 | -0.0025 | 0.6016 | -0.3065 | 0.9056 | -0.0024 |
| 1:10 | dns_tfidf | 0.1817 | 0.1817 | 0 | 0.2713 | 0.0896 | 0.1817 | 0 |
| 1:100 | random_forest | 0.6340 | 0.6339 | -0.0001 | 0.4074 | -0.2266 | 0.6344 | 0.0004 |
| 1:100 | lightgbm | 0.6240 | 0.6286 | 0.0046 | 0.4314 | -0.1926 | 0.6178 | -0.0062 |
| 1:100 | dns_tfidf | 0.0533 | 0.0533 | 0 | 0.0531 | -0.0002 | 0.0533 | 0 |
| 1:1000 | random_forest | 0.2953 | 0.2979 | 0.0026 | 0.2055 | -0.0898 | 0.2939 | -0.0015 |
| 1:1000 | lightgbm | 0.2867 | 0.2924 | 0.0057 | 0.2050 | -0.0817 | 0.2832 | -0.0035 |
| 1:1000 | dns_tfidf | 0.0005 | 0.0005 | 0 | 0.0005 | 0 | 0.0005 | 0 |


### latest

| rate | model | main | no-src-port | delta_no-src-port | scaled-timeouts | delta_scaled-timeouts | d2d-dropped | delta_d2d-dropped |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1:1 | random_forest | 0.7984 | 0.7602 | -0.0383 | 0.7931 | -0.0053 | 0.8255 | 0.0270 |
| 1:1 | lightgbm | 0.8742 | 0.8168 | -0.0574 | 0.8556 | -0.0186 | 0.8696 | -0.0046 |
| 1:1 | dns_tfidf | 0.4620 | 0.4620 | 0 | 0.4620 | 0 | 0.4620 | 0 |
| 1:10 | random_forest | 0.8073 | 0.7853 | -0.0220 | 0.6279 | -0.1794 | 0.8108 | 0.0035 |
| 1:10 | lightgbm | 0.7796 | 0.8027 | 0.0231 | 0.5583 | -0.2214 | 0.8031 | 0.0235 |
| 1:10 | dns_tfidf | 0.2130 | 0.2130 | 0 | 0.2639 | 0.0508 | 0.2130 | 0 |
| 1:100 | random_forest | 0.6655 | 0.6497 | -0.0158 | 0.3577 | -0.3079 | 0.6676 | 0.0021 |
| 1:100 | lightgbm | 0.6501 | 0.6370 | -0.0131 | 0.4071 | -0.2430 | 0.6554 | 0.0053 |
| 1:100 | dns_tfidf | 0.0230 | 0.0230 | 0 | 0.0225 | -0.0005 | 0.0230 | 0 |
| 1:1000 | random_forest | 0.2712 | 0.2703 | -0.0009 | 0.1581 | -0.1132 | 0.2692 | -0.0021 |
| 1:1000 | lightgbm | 0.2692 | 0.2683 | -0.0010 | 0.1580 | -0.1112 | 0.2929 | 0.0237 |
| 1:1000 | dns_tfidf | 0.0005 | 0.0005 | 0 | 0.0005 | 0 | 0.0005 | 0 |

## AUT (aut_equal, per_horizon)

| rate | model | main | no-src-port | delta_no-src-port | scaled-timeouts | delta_scaled-timeouts | d2d-dropped | delta_d2d-dropped |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1:1 | dns_tfidf | 0.4979 | 0.4979 | 0 | 0.4979 | 0 | 0.4979 | 0 |
| 1:10 | dns_tfidf | 0.2635 | 0.2635 | 0 | 0.2752 | 0.0117 | 0.2635 | 0 |
| 1:100 | dns_tfidf | 0.0434 | 0.0434 | 0 | 0.0422 | -0.0012 | 0.0434 | 0 |
| 1:1000 | dns_tfidf | 0.0016 | 0.0016 | 0 | 0.0016 | 0 | 0.0016 | 0 |
| 1:1 | lightgbm | 0.9445 | 0.9313 | -0.0133 | 0.9418 | -0.0027 | 0.9501 | 0.0056 |
| 1:10 | lightgbm | 0.8858 | 0.8887 | 0.0029 | 0.6459 | -0.2399 | 0.8830 | -0.0028 |
| 1:100 | lightgbm | 0.7024 | 0.7009 | -0.0014 | 0.4919 | -0.2105 | 0.6809 | -0.0215 |
| 1:1000 | lightgbm | 0.2516 | 0.2499 | -0.0016 | 0.1769 | -0.0747 | 0.2413 | -0.0103 |
| 1:1 | random_forest | 0.9173 | 0.9135 | -0.0038 | 0.9160 | -0.0013 | 0.9332 | 0.0159 |
| 1:10 | random_forest | 0.8799 | 0.8732 | -0.0067 | 0.6737 | -0.2062 | 0.8823 | 0.0024 |
| 1:100 | random_forest | 0.7088 | 0.7065 | -0.0023 | 0.4787 | -0.2301 | 0.6897 | -0.0191 |
| 1:1000 | random_forest | 0.2559 | 0.2519 | -0.0040 | 0.1764 | -0.0795 | 0.2361 | -0.0198 |

## Caveats

- `scaled_timeouts` re-exports the flows with rate-scaled NFStream timeouts, so every rate's flows (and coverage) change together.
- `no_src_port` and `d2d_dropped` reuse the same flow parquet files; only the feature matrix or the training rows change.
- AUT is computed on the four test horizons only; the +0 week is excluded.
- Seed spread is not shown in the delta tables.
