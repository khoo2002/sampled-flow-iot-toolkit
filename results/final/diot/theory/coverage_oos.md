# Out-of-sample coverage model

MAE of predicted vs measured packet-level coverage (device x N x T, T in [1, 2, 5, 10, 30, 60]):

- pred_A_insample: 0.0347
- pred_A_oos: 0.0355
- pred_A_sampled: 0.2229

T* (min) from the pooled coverage curve:

method  measured_packet  pred_A_insample  pred_A_oos  pred_A_sampled
N                                                                   
10                 3.65             3.84        3.94            3.78
100               40.88            46.36       46.50           43.96
1000                NaN              NaN         NaN             NaN
