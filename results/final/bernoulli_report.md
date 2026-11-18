# Bernoulli (random) 1-in-N sampling sensitivity (F3)

Systematic root: `results/final`; Bernoulli root: `results/final/bernoulli`.

Bernoulli (random) 1-in-N sampling keeps every packet independently: one uniform draw `u` per packet from `numpy.random.default_rng([0, YYYYMMDD])` (seed 0, one generator per day) and the packet is kept iff `u < 1/N`. The systematic sampler instead keeps packet `i` iff `i % N == 0`. Everything else is shared between the two runs: the same flow timeouts, the same export window rule and the same model seeds, so any difference below is the sampling draw alone. For the window metrics and the flow-level coverage the two sides are the two roots; the packet-level coverage numbers live in the systematic run alone (one `coverage_fit` call measures both masks), so there systematic and Bernoulli compare the two masks rather than the two roots.  `coverage_fit.py` prints `MAE(measured_packet, measured_bernoulli)` but not `MAE(A, measured_bernoulli)`, so the packet-level rows are computed from its `coverage_fit.csv`.

## 1. Window evaluation (7-day, export rule)

| key | description | systematic | bernoulli | delta | flag |
|---|---|---|---|---|---|
| window/random_forest/1/1/window_macro_f1_mean | RF 1:1, T = 1 min, window macro-F1 | 0.805 | 0.805 | +0.000 |  |
| window/random_forest/1/1/coverage | RF 1:1, T = 1 min, coverage | 1.000 | 1.000 | +0.000 |  |
| window/random_forest/1/1/covered_macro_f1_mean | RF 1:1, T = 1 min, covered-window macro-F1 | 0.805 | 0.805 | +0.000 |  |
| window/random_forest/1/10/window_macro_f1_mean | RF 1:1, T = 10 min, window macro-F1 | 0.971 | 0.971 | +0.000 |  |
| window/random_forest/1/10/coverage | RF 1:1, T = 10 min, coverage | 1.000 | 1.000 | +0.000 |  |
| window/random_forest/1/10/covered_macro_f1_mean | RF 1:1, T = 10 min, covered-window macro-F1 | 0.971 | 0.971 | +0.000 |  |
| window/random_forest/1/60/window_macro_f1_mean | RF 1:1, T = 60 min, window macro-F1 | 0.994 | 0.994 | +0.000 |  |
| window/random_forest/1/60/coverage | RF 1:1, T = 60 min, coverage | 1.000 | 1.000 | +0.000 |  |
| window/random_forest/1/60/covered_macro_f1_mean | RF 1:1, T = 60 min, covered-window macro-F1 | 0.994 | 0.994 | +0.000 |  |
| window/random_forest/10/1/window_macro_f1_mean | RF 1:10, T = 1 min, window macro-F1 | 0.608 | 0.633 | +0.025 | **FLAG** |
| window/random_forest/10/1/coverage | RF 1:10, T = 1 min, coverage | 0.641 | 0.625 | -0.016 | **FLAG** |
| window/random_forest/10/1/covered_macro_f1_mean | RF 1:10, T = 1 min, covered-window macro-F1 | 0.798 | 0.853 | +0.055 | **FLAG** |
| window/random_forest/10/10/window_macro_f1_mean | RF 1:10, T = 10 min, window macro-F1 | 0.850 | 0.890 | +0.041 | **FLAG** |
| window/random_forest/10/10/coverage | RF 1:10, T = 10 min, coverage | 0.939 | 0.936 | -0.003 |  |
| window/random_forest/10/10/covered_macro_f1_mean | RF 1:10, T = 10 min, covered-window macro-F1 | 0.892 | 0.949 | +0.057 | **FLAG** |
| window/random_forest/10/60/window_macro_f1_mean | RF 1:10, T = 60 min, window macro-F1 | 0.913 | 0.944 | +0.031 | **FLAG** |
| window/random_forest/10/60/coverage | RF 1:10, T = 60 min, coverage | 0.983 | 0.988 | +0.005 |  |
| window/random_forest/10/60/covered_macro_f1_mean | RF 1:10, T = 60 min, covered-window macro-F1 | 0.923 | 0.964 | +0.041 | **FLAG** |
| window/random_forest/100/1/window_macro_f1_mean | RF 1:100, T = 1 min, window macro-F1 | 0.312 | 0.284 | -0.028 | **FLAG** |
| window/random_forest/100/1/coverage | RF 1:100, T = 1 min, coverage | 0.243 | 0.222 | -0.021 | **FLAG** |
| window/random_forest/100/1/covered_macro_f1_mean | RF 1:100, T = 1 min, covered-window macro-F1 | 0.792 | 0.774 | -0.018 | **FLAG** |
| window/random_forest/100/10/window_macro_f1_mean | RF 1:100, T = 10 min, window macro-F1 | 0.719 | 0.723 | +0.004 |  |
| window/random_forest/100/10/coverage | RF 1:100, T = 10 min, coverage | 0.677 | 0.678 | +0.001 |  |
| window/random_forest/100/10/covered_macro_f1_mean | RF 1:100, T = 10 min, covered-window macro-F1 | 0.938 | 0.938 | +0.000 |  |
| window/random_forest/100/60/window_macro_f1_mean | RF 1:100, T = 60 min, window macro-F1 | 0.916 | 0.932 | +0.016 | **FLAG** |
| window/random_forest/100/60/coverage | RF 1:100, T = 60 min, coverage | 0.925 | 0.932 | +0.008 |  |
| window/random_forest/100/60/covered_macro_f1_mean | RF 1:100, T = 60 min, covered-window macro-F1 | 0.973 | 0.996 | +0.023 | **FLAG** |
| window/random_forest/1000/1/window_macro_f1_mean | RF 1:1000, T = 1 min, window macro-F1 | 0.041 | 0.034 | -0.008 |  |
| window/random_forest/1000/1/coverage | RF 1:1000, T = 1 min, coverage | 0.031 | 0.031 | -0.001 |  |
| window/random_forest/1000/1/covered_macro_f1_mean | RF 1:1000, T = 1 min, covered-window macro-F1 | 0.619 | 0.613 | -0.005 |  |
| window/random_forest/1000/10/window_macro_f1_mean | RF 1:1000, T = 10 min, window macro-F1 | 0.243 | 0.235 | -0.008 |  |
| window/random_forest/1000/10/coverage | RF 1:1000, T = 10 min, coverage | 0.175 | 0.171 | -0.005 |  |
| window/random_forest/1000/10/covered_macro_f1_mean | RF 1:1000, T = 10 min, covered-window macro-F1 | 0.716 | 0.717 | +0.000 |  |
| window/random_forest/1000/60/window_macro_f1_mean | RF 1:1000, T = 60 min, window macro-F1 | 0.545 | 0.570 | +0.025 | **FLAG** |
| window/random_forest/1000/60/coverage | RF 1:1000, T = 60 min, coverage | 0.579 | 0.571 | -0.008 |  |
| window/random_forest/1000/60/covered_macro_f1_mean | RF 1:1000, T = 60 min, covered-window macro-F1 | 0.761 | 0.808 | +0.047 | **FLAG** |
| window/lightgbm/1/1/window_macro_f1_mean | LightGBM 1:1, T = 1 min, window macro-F1 | 0.800 | 0.800 | +0.000 |  |
| window/lightgbm/1/1/coverage | LightGBM 1:1, T = 1 min, coverage | 1.000 | 1.000 | +0.000 |  |
| window/lightgbm/1/1/covered_macro_f1_mean | LightGBM 1:1, T = 1 min, covered-window macro-F1 | 0.800 | 0.800 | +0.000 |  |
| window/lightgbm/1/10/window_macro_f1_mean | LightGBM 1:1, T = 10 min, window macro-F1 | 0.970 | 0.970 | +0.000 |  |
| window/lightgbm/1/10/coverage | LightGBM 1:1, T = 10 min, coverage | 1.000 | 1.000 | +0.000 |  |
| window/lightgbm/1/10/covered_macro_f1_mean | LightGBM 1:1, T = 10 min, covered-window macro-F1 | 0.970 | 0.970 | +0.000 |  |
| window/lightgbm/1/60/window_macro_f1_mean | LightGBM 1:1, T = 60 min, window macro-F1 | 0.994 | 0.994 | +0.000 |  |
| window/lightgbm/1/60/coverage | LightGBM 1:1, T = 60 min, coverage | 1.000 | 1.000 | +0.000 |  |
| window/lightgbm/1/60/covered_macro_f1_mean | LightGBM 1:1, T = 60 min, covered-window macro-F1 | 0.994 | 0.994 | +0.000 |  |
| window/lightgbm/10/1/window_macro_f1_mean | LightGBM 1:10, T = 1 min, window macro-F1 | 0.598 | 0.604 | +0.006 |  |
| window/lightgbm/10/1/coverage | LightGBM 1:10, T = 1 min, coverage | 0.641 | 0.625 | -0.016 | **FLAG** |
| window/lightgbm/10/1/covered_macro_f1_mean | LightGBM 1:10, T = 1 min, covered-window macro-F1 | 0.784 | 0.818 | +0.034 | **FLAG** |
| window/lightgbm/10/10/window_macro_f1_mean | LightGBM 1:10, T = 10 min, window macro-F1 | 0.846 | 0.872 | +0.027 | **FLAG** |
| window/lightgbm/10/10/coverage | LightGBM 1:10, T = 10 min, coverage | 0.939 | 0.936 | -0.003 |  |
| window/lightgbm/10/10/covered_macro_f1_mean | LightGBM 1:10, T = 10 min, covered-window macro-F1 | 0.888 | 0.930 | +0.042 | **FLAG** |
| window/lightgbm/10/60/window_macro_f1_mean | LightGBM 1:10, T = 60 min, window macro-F1 | 0.912 | 0.929 | +0.017 | **FLAG** |
| window/lightgbm/10/60/coverage | LightGBM 1:10, T = 60 min, coverage | 0.983 | 0.988 | +0.005 |  |
| window/lightgbm/10/60/covered_macro_f1_mean | LightGBM 1:10, T = 60 min, covered-window macro-F1 | 0.922 | 0.948 | +0.026 | **FLAG** |
| window/lightgbm/100/1/window_macro_f1_mean | LightGBM 1:100, T = 1 min, window macro-F1 | 0.302 | 0.282 | -0.020 | **FLAG** |
| window/lightgbm/100/1/coverage | LightGBM 1:100, T = 1 min, coverage | 0.243 | 0.222 | -0.021 | **FLAG** |
| window/lightgbm/100/1/covered_macro_f1_mean | LightGBM 1:100, T = 1 min, covered-window macro-F1 | 0.782 | 0.783 | +0.001 |  |
| window/lightgbm/100/10/window_macro_f1_mean | LightGBM 1:100, T = 10 min, window macro-F1 | 0.716 | 0.721 | +0.005 |  |
| window/lightgbm/100/10/coverage | LightGBM 1:100, T = 10 min, coverage | 0.677 | 0.678 | +0.001 |  |
| window/lightgbm/100/10/covered_macro_f1_mean | LightGBM 1:100, T = 10 min, covered-window macro-F1 | 0.944 | 0.937 | -0.007 |  |
| window/lightgbm/100/60/window_macro_f1_mean | LightGBM 1:100, T = 60 min, window macro-F1 | 0.923 | 0.932 | +0.009 |  |
| window/lightgbm/100/60/coverage | LightGBM 1:100, T = 60 min, coverage | 0.925 | 0.932 | +0.008 |  |
| window/lightgbm/100/60/covered_macro_f1_mean | LightGBM 1:100, T = 60 min, covered-window macro-F1 | 0.981 | 0.996 | +0.015 | **FLAG** |
| window/lightgbm/1000/1/window_macro_f1_mean | LightGBM 1:1000, T = 1 min, window macro-F1 | 0.045 | 0.034 | -0.011 | **FLAG** |
| window/lightgbm/1000/1/coverage | LightGBM 1:1000, T = 1 min, coverage | 0.031 | 0.031 | -0.001 |  |
| window/lightgbm/1000/1/covered_macro_f1_mean | LightGBM 1:1000, T = 1 min, covered-window macro-F1 | 0.686 | 0.680 | -0.006 |  |
| window/lightgbm/1000/10/window_macro_f1_mean | LightGBM 1:1000, T = 10 min, window macro-F1 | 0.250 | 0.246 | -0.004 |  |
| window/lightgbm/1000/10/coverage | LightGBM 1:1000, T = 10 min, coverage | 0.175 | 0.171 | -0.005 |  |
| window/lightgbm/1000/10/covered_macro_f1_mean | LightGBM 1:1000, T = 10 min, covered-window macro-F1 | 0.732 | 0.768 | +0.036 | **FLAG** |
| window/lightgbm/1000/60/window_macro_f1_mean | LightGBM 1:1000, T = 60 min, window macro-F1 | 0.544 | 0.582 | +0.038 | **FLAG** |
| window/lightgbm/1000/60/coverage | LightGBM 1:1000, T = 60 min, coverage | 0.579 | 0.571 | -0.008 |  |
| window/lightgbm/1000/60/covered_macro_f1_mean | LightGBM 1:1000, T = 60 min, covered-window macro-F1 | 0.772 | 0.831 | +0.059 | **FLAG** |

## 2. Coverage theory

| key | description | systematic | bernoulli | delta | flag |
|---|---|---|---|---|---|
| theory/mae_A_packet | MAE(A, packet coverage): systematic mask vs Bernoulli mask (same run) | 0.032 | 0.033 | +0.001 |  |
| theory/mae_A_flow_export | MAE(A, flow coverage), export rule (each root) | 0.121 | 0.112 | -0.010 |  |
| theory/tstar/pred_A/10 | T* at 90 % coverage, 1:10, predicted (predictor A, in-sample) | 1.8 | 1.8 | +0.0 |  |
| theory/tstar/measured_packet/10 | T* at 90 % coverage, 1:10, measured packet (systematic vs Bernoulli mask) | 1.6 | 1.8 | +0.2 |  |
| theory/tstar/measured_flow/10 | T* at 90 % coverage, 1:10, measured flow (each root) | 5.5 | 5.8 | +0.3 |  |
| theory/tstar/pred_A/100 | T* at 90 % coverage, 1:100, predicted (predictor A, in-sample) | 24.1 | 24.1 | +0.0 |  |
| theory/tstar/measured_packet/100 | T* at 90 % coverage, 1:100, measured packet (systematic vs Bernoulli mask) | 24.1 | 23.9 | -0.2 |  |
| theory/tstar/measured_flow/100 | T* at 90 % coverage, 1:100, measured flow (each root) | 37.4 | 34.8 | -2.7 | **FLAG** |
| theory/tstar/pred_A/1000 | T* at 90 % coverage, 1:1000, predicted (predictor A, in-sample) | pending | pending |  |  |
| theory/tstar/measured_packet/1000 | T* at 90 % coverage, 1:1000, measured packet (systematic vs Bernoulli mask) | pending | 198.1 |  |  |
| theory/tstar/measured_flow/1000 | T* at 90 % coverage, 1:1000, measured flow (each root) | pending | pending |  |  |

## 3. Adaptive stopping

| key | description | systematic | bernoulli | delta | flag |
|---|---|---|---|---|---|
| acc/t09/sprt/1 | T_0.9, 1:1, sprt | 12.4 | 12.4 | +0.0 |  |
| acc/t09/sprt/10 | T_0.9, 1:10, sprt | 19.4 | 18.2 | -1.2 | **FLAG** |
| acc/t09/sprt/100 | T_0.9, 1:100, sprt | 20.2 | 18.7 | -1.6 | **FLAG** |
| acc/t09/sprt/1000 | T_0.9, 1:1000, sprt | pending | pending |  |  |
| acc/t09/fixed/1 | T_0.9, 1:1, fixed | 73.1 | 73.1 | +0.0 |  |
| acc/t09/fixed/10 | T_0.9, 1:10, fixed | 162.4 | 117.4 | -45.0 | **FLAG** |
| acc/t09/fixed/100 | T_0.9, 1:100, fixed | 93.3 | 73.5 | -19.8 | **FLAG** |
| acc/t09/fixed/1000 | T_0.9, 1:1000, fixed | pending | pending |  |  |
| acc/t09/bayes/1 | T_0.9, 1:1, bayes | 73.1 | 73.1 | +0.0 |  |
| acc/t09/bayes/10 | T_0.9, 1:10, bayes | 162.4 | 116.7 | -45.7 | **FLAG** |
| acc/t09/bayes/100 | T_0.9, 1:100, bayes | 78.7 | 74.1 | -4.6 | **FLAG** |
| acc/t09/bayes/1000 | T_0.9, 1:1000, bayes | pending | pending |  |  |
| acc/t09/hmm/1 | T_0.9, 1:1, hmm | 73.2 | 73.2 | +0.0 |  |
| acc/t09/hmm/10 | T_0.9, 1:10, hmm | 165.1 | 121.1 | -44.0 | **FLAG** |
| acc/t09/hmm/100 | T_0.9, 1:100, hmm | 78.6 | 74.0 | -4.6 | **FLAG** |
| acc/t09/hmm/1000 | T_0.9, 1:1000, hmm | pending | pending |  |  |
| acc/sprt/macro_f1/0.5 | SPRT macro-F1, threshold 0.5, 1:100 | 0.925 | 0.922 | -0.003 |  |
| acc/sprt/time/0.5 | SPRT mean time (min), threshold 0.5, 1:100 | 20.9 | 19.0 | -1.8 | **FLAG** |
| acc/sprt/macro_f1/1 | SPRT macro-F1, threshold 1, 1:100 | 0.945 | 0.938 | -0.007 |  |
| acc/sprt/time/1 | SPRT mean time (min), threshold 1, 1:100 | 21.6 | 20.1 | -1.5 | **FLAG** |
| acc/sprt/macro_f1/2 | SPRT macro-F1, threshold 2, 1:100 | 0.960 | 0.961 | +0.000 |  |
| acc/sprt/time/2 | SPRT mean time (min), threshold 2, 1:100 | 24.3 | 21.8 | -2.5 | **FLAG** |
| acc/sprt/macro_f1/3 | SPRT macro-F1, threshold 3, 1:100 | 0.965 | 0.964 | -0.001 |  |
| acc/sprt/time/3 | SPRT mean time (min), threshold 3, 1:100 | 26.5 | 22.9 | -3.6 | **FLAG** |
| acc/sprt/macro_f1/5 | SPRT macro-F1, threshold 5, 1:100 | 0.975 | 0.975 | +0.001 |  |
| acc/sprt/time/5 | SPRT mean time (min), threshold 5, 1:100 | 29.7 | 27.0 | -2.6 | **FLAG** |
| acc/sprt/macro_f1/8 | SPRT macro-F1, threshold 8, 1:100 | 0.980 | 0.982 | +0.001 |  |
| acc/sprt/time/8 | SPRT mean time (min), threshold 8, 1:100 | 43.1 | 40.6 | -2.5 | **FLAG** |
| acc/sprt/macro_f1/12 | SPRT macro-F1, threshold 12, 1:100 | 0.981 | 0.983 | +0.001 |  |
| acc/sprt/time/12 | SPRT mean time (min), threshold 12, 1:100 | 48.9 | 48.0 | -1.0 |  |
| acc/sprt/macro_f1/20 | SPRT macro-F1, threshold 20, 1:100 | 0.981 | 0.983 | +0.002 |  |
| acc/sprt/time/20 | SPRT mean time (min), threshold 20, 1:100 | 63.9 | 66.3 | +2.3 | **FLAG** |

## How much each headline number moves

- 1. Window evaluation (7-day, export rule): largest |delta| is +0.059 f1 at `window/lightgbm/1000/60/covered_macro_f1_mean` (LightGBM 1:1000, T = 60 min, covered-window macro-F1).
- 2. Coverage theory: largest |delta| is -2.7 min at `theory/tstar/measured_flow/100` (T* at 90 % coverage, 1:100, measured flow (each root)).
- 3. Adaptive stopping: largest |delta| is -45.7 min at `acc/t09/bayes/10` (T_0.9, 1:10, bayes).

### Paper headlines

| headline | systematic | bernoulli | delta | flag |
|---|---|---|---|---|
| C1 window F1, RF 1:100 T=10 | 0.719 | 0.723 | +0.004 |  |
| C1 covered-window F1, RF 1:100 T=10 | 0.938 | 0.938 | +0.000 |  |
| C1 coverage, RF 1:100 T=10 | 0.677 | 0.678 | +0.001 |  |
| C3 packet MAE (A vs measured) | 0.032 | 0.033 | +0.001 |  |
| C3 T* 1:100 (predicted) | 24.1 | 24.1 | +0.0 |  |
| C3 T* 1:100 (measured packet) | 24.1 | 23.9 | -0.2 |  |
| C4 T_0.9 SPRT 1:100 | 20.2 | 18.7 | -1.6 | **FLAG** |
| C4 T_0.9 fixed 1:100 | 93.3 | 73.5 | -19.8 | **FLAG** |
