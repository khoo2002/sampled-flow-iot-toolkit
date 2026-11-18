# Saidi-style rule without shared services (owner review items 4 and port-only)

Arms: `main` (Task M-b), `services` (main + endpoints on port 123 / 53 and destination IPs seen for >= 2 devices in training removed) and `ports` (main + endpoints on port 123 / 53 removed only). 7-day Task L episodes; `delta_f1` = macro-F1 minus SPRT's macro-F1 at the same mean decision time (Task L curve). The main arm reproduces `saidi/adaptive.csv` exactly.

## Signature sizes (sum over devices, smallest device)

| arm | sum | min |
|---|---|---|
| main | 790 | 3 |
| ports | 760 | 3 |
| services | 734 | 3 |

## f = 0.01

| arm | rate | macro_f1 | accuracy | mean_time_min | false_declarations | undecided_share | delta_f1 |
|---|---|---|---|---|---|---|---|
| main | 1 | 0.782 | 0.766 | 74.783 | 24 | 0.225 | -0.218 |
| ports | 1 | 0.699 | 0.668 | 99.829 | 24 | 0.323 | -0.301 |
| services | 1 | 0.673 | 0.636 | 108.018 | 24 | 0.355 | -0.327 |
| main | 10 | 0.905 | 0.899 | 35.799 | 26 | 0.092 | -0.066 |
| ports | 10 | 0.905 | 0.899 | 35.831 | 25 | 0.092 | -0.066 |
| services | 10 | 0.885 | 0.883 | 37.915 | 30 | 0.106 | -0.086 |
| main | 100 | 0.859 | 0.861 | 62.123 | 10 | 0.135 | -0.074 |
| ports | 100 | 0.859 | 0.861 | 62.223 | 10 | 0.135 | -0.074 |
| services | 100 | 0.860 | 0.862 | 61.800 | 7 | 0.135 | -0.073 |
| main | 1000 | 0.626 | 0.547 | 176.090 | 0 | 0.524 | -0.051 |
| ports | 1000 | 0.626 | 0.547 | 176.090 | 0 | 0.524 | -0.051 |
| services | 1000 | 0.624 | 0.545 | 176.227 | 0 | 0.528 | -0.053 |

- `services` better than `main` at matched time at 1 of 4 rates -> **not stronger than main**.
- `ports` better than `main` at matched time at 1 of 4 rates -> **not stronger than main**.
