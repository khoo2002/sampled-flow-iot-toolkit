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
| main | 10 | 0.913 | 0.909 | 37.536 | 24 | 0.082 | -0.087 |
| ports | 10 | 0.913 | 0.909 | 37.644 | 24 | 0.082 | -0.087 |
| services | 10 | 0.849 | 0.823 | 54.313 | 30 | 0.166 | -0.151 |
| main | 100 | 0.887 | 0.879 | 49.046 | 8 | 0.119 | -0.069 |
| ports | 100 | 0.887 | 0.879 | 49.117 | 8 | 0.119 | -0.069 |
| services | 100 | 0.887 | 0.880 | 48.967 | 7 | 0.120 | -0.069 |
| main | 1000 | 0.773 | 0.737 | 125.633 | 6 | 0.291 | -0.022 |
| ports | 1000 | 0.772 | 0.735 | 126.677 | 6 | 0.294 | -0.023 |
| services | 1000 | 0.772 | 0.735 | 128.170 | 6 | 0.302 | -0.023 |

- `services` better than `main` at matched time at 1 of 4 rates -> **not stronger than main**.
- `ports` better than `main` at matched time at 1 of 4 rates -> **not stronger than main**.
