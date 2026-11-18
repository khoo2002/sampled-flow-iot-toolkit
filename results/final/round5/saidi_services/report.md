# Saidi-style rule without shared services (owner review items 4 and port-only)

Arms: `main` (Task M-b), `services` (main + endpoints on port 123 / 53 and destination IPs seen for >= 2 devices in training removed) and `ports` (main + endpoints on port 123 / 53 removed only). 7-day Task L episodes; `delta_f1` = macro-F1 minus SPRT's macro-F1 at the same mean decision time (Task L curve). The main arm reproduces `saidi/adaptive.csv` exactly.

## Signature sizes (sum over devices, smallest device)

| arm | sum | min |
|---|---|---|
| main | 714 | 2 |
| ports | 427 | 2 |
| services | 235 | 2 |

## f = 0.01

| arm | rate | macro_f1 | accuracy | mean_time_min | false_declarations | undecided_share | delta_f1 |
|---|---|---|---|---|---|---|---|
| main | 1 | 0.888 | 0.899 | 31.641 | 57 | 0.086 | -0.105 |
| ports | 1 | 0.905 | 0.906 | 32.519 | 0 | 0.094 | -0.088 |
| services | 1 | 0.905 | 0.906 | 32.628 | 0 | 0.094 | -0.088 |
| main | 10 | 0.935 | 0.953 | 23.943 | 5 | 0.046 | 0.019 |
| ports | 10 | 0.936 | 0.954 | 23.024 | 0 | 0.046 | 0.022 |
| services | 10 | 0.936 | 0.954 | 25.601 | 0 | 0.046 | 0.017 |
| main | 100 | 0.960 | 0.975 | 43.938 | 0 | 0.051 | -0.021 |
| ports | 100 | 0.960 | 0.975 | 35.797 | 0 | 0.025 | -0.018 |
| services | 100 | 0.945 | 0.944 | 51.797 | 0 | 0.056 | -0.037 |
| main | 1000 | 0.718 | 0.706 | 130.605 | 0 | 0.338 | -0.062 |
| ports | 1000 | 0.718 | 0.706 | 122.723 | 0 | 0.295 | -0.061 |
| services | 1000 | 0.636 | 0.612 | 137.795 | 0 | 0.388 | -0.145 |

- `services` better than `main` at matched time at 1 of 4 rates -> **not stronger than main**.
- `ports` better than `main` at matched time at 4 of 4 rates -> **stronger than main**.
