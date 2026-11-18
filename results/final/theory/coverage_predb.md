# Predictor B from the training days

MAE / mean signed error of predicted minus measured packet-level coverage (device x N x T, T in [1, 2, 5, 10, 30, 60]); N = 0 pools the rates:

              estimator    N  mae_packet  mean_signed_error
         pred_B_matched    0      0.0368            -0.0023
         pred_B_matched   10      0.0203             0.0130
         pred_B_matched  100      0.0383            -0.0066
         pred_B_matched 1000      0.0517            -0.0132
        pred_B_calendar    0      0.0967            -0.0842
        pred_B_calendar   10      0.1123            -0.1025
        pred_B_calendar  100      0.1235            -0.1163
        pred_B_calendar 1000      0.0543            -0.0339
pred_B_calendar_testday    0      0.0985            -0.0754
pred_B_calendar_testday   10      0.1139            -0.1017
pred_B_calendar_testday  100      0.1256            -0.1039
pred_B_calendar_testday 1000      0.0559            -0.0207

Pooled coverage at T = 1 min:

   N  measured_packet  pred_B_matched  pred_B_calendar  pred_B_calendar_testday
  10           0.8372          0.8794           0.8289                   0.8450
 100           0.3244          0.3098           0.2672                   0.2969
1000           0.0428          0.0393           0.0330                   0.0370

T* (min) from the pooled coverage curve:

method  measured_packet  pred_B_calendar  pred_B_calendar_testday  pred_B_matched
N                                                                                
10                 1.64             2.03                     1.94            1.38
100               24.15            24.76                    23.96           24.03
1000                NaN              NaN                      NaN             NaN
