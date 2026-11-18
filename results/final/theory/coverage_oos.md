# Out-of-sample coverage model

MAE of predicted vs measured packet-level coverage (device x N x T, T in [1, 2, 5, 10, 30, 60]):

- pred_A_insample: 0.0323
- pred_A_oos: 0.0385
- pred_A_sampled: 0.1946

T* (min) from the pooled coverage curve:

method  measured_packet  pred_A_insample  pred_A_oos  pred_A_sampled
N                                                                   
10                 1.64             1.83        1.91            1.91
100               24.15            24.10       25.03           24.50
1000                NaN              NaN         NaN          216.20
