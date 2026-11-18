# Predictor B from the training days

MAE / mean signed error of predicted minus measured packet-level coverage (device x N x T, T in [1, 2, 5, 10, 30, 60]); N = 0 pools the rates:

              estimator    N  mae_packet  mean_signed_error
         pred_B_matched    0      0.0500             0.0270
         pred_B_matched   10      0.0225             0.0139
         pred_B_matched  100      0.0496             0.0325
         pred_B_matched 1000      0.0779             0.0346
        pred_B_calendar    0      0.0923            -0.0675
        pred_B_calendar   10      0.0968            -0.0842
        pred_B_calendar  100      0.1014            -0.0748
        pred_B_calendar 1000      0.0788            -0.0434
pred_B_calendar_testday    0      0.1105            -0.0879
pred_B_calendar_testday   10      0.1182            -0.1054
pred_B_calendar_testday  100      0.1224            -0.1010
pred_B_calendar_testday 1000      0.0908            -0.0575

Pooled coverage at T = 1 min:

   N  measured_packet  pred_B_matched  pred_B_calendar  pred_B_calendar_testday
  10           0.7449          0.7857           0.7219                   0.7203
 100           0.2588          0.2819           0.2371                   0.2122
1000           0.0334          0.0376           0.0300                   0.0257

T* (min) from the pooled coverage curve:

method  measured_packet  pred_B_calendar  pred_B_calendar_testday  pred_B_matched
N                                                                                
10                 3.65             3.38                     3.38            2.58
100               40.88            44.62                    45.93           42.14
1000                NaN              NaN                      NaN             NaN
