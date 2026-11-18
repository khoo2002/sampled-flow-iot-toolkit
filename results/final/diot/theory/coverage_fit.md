# Coverage theory fit (Task P0-1)

Config-driven, no model training.

## Assumptions

- Systematic 1-in-N over the merged per-day packet stream is modelled as a per-device Bernoulli(1/N), so a window is covered with `1 - (1 - 1/N)^n_w` (predictor A).  Predictor B is the Poisson limit `1 - exp(-lambda_d * T / N)`.
- A packet counts for EITHER endpoint device (owner decision R2).  A packet with one device at both ends counts once; it is device-to-device when both ends are IoT devices.
- `n_w` is the number of 1:1 packet events of the device in the window.  Packet time uses `floor(ts*1000) // (T*60000)`, the same epoch and formula as the flow start bins.
- MAIN universe = Round 2's: the 1:1 chronological TEST split after the session-boundary drop, filtered to the label set (12 devices).
- ALL-DAYS universe (secondary) = all 7 days of 1:1 flows restricted to the label set, no split.  It has no flow-level measure.
- Windows with `n_w == 0` (a 1:1 flow start whose packets were all attributed to the other device): T=1 min: 0, T=2 min: 0, T=5 min: 0, T=10 min: 0, T=30 min: 0, T=60 min: 0.

### Device-to-device share per device

| device | d2d share |
|---|---|
| EchoDot4 | 0.974 |
| EchoShow8 | 0.982 |
| HPEnvyPrinter | 0.959 |
| NetatmoIndoorCamera | 0.536 |
| NetatmoWeatherStation | 0.181 |
| PerfkMotionSensor | 0.834 |
| PixStarPhotoFrame | 0.924 |
| RingDoorbell | 0.595 |
| SamsungPanTiltCamera | 0.772 |
| SamsungSmartMonitorM80B | 0.981 |
| TapoPanTiltCamera | 0.999 |
| TopersunSmartPlug | 0.209 |

## Round 2 reproduction check

Flow-level coverage, pooled over all main-universe windows:

| N | T (min) | measured_flow | expected |
|---|---|---|---|
| 10 | 1 | 0.6804 | 0.6403 |
| 10 | 10 | 0.9059 | 0.9407 |
| 10 | 60 | 0.9953 | 0.9874 |
| 100 | 1 | 0.2176 | 0.2455 |
| 100 | 10 | 0.5955 | 0.6808 |
| 100 | 60 | 0.9204 | 0.9403 |
| 1000 | 1 | 0.0289 | 0.0316 |
| 1000 | 10 | 0.1677 | 0.1736 |
| 1000 | 60 | 0.4965 | 0.5840 |

All nine values match to 4 decimals.

## MAE (main universe, device != ALL)

| metric | MAE |
|---|---|
| A vs packet | 0.0347 |
| A vs flow | 0.0798 |
| B vs packet | 0.1105 |
| B vs flow | 0.1464 |
| packet systematic vs packet Bernoulli | 0.0410 |

### Per device

| device | A vs packet | A vs flow | B vs packet | B vs flow | sys vs bern |
|---|---|---|---|---|---|
| EchoDot4 | 0.0207 | 0.0389 | 0.0628 | 0.0261 | 0.0286 |
| EchoShow8 | 0.0271 | 0.0146 | 0.0181 | 0.0207 | 0.0309 |
| HPEnvyPrinter | 0.0211 | 0.0211 | 0.0211 | 0.0211 | 0.0181 |
| NetatmoIndoorCamera | 0.0153 | 0.0273 | 0.0270 | 0.0292 | 0.0194 |
| NetatmoWeatherStation | 0.0621 | 0.3109 | 0.0633 | 0.3108 | 0.1111 |
| PerfkMotionSensor | 0.0912 | 0.0921 | 0.4680 | 0.4170 | 0.0831 |
| PixStarPhotoFrame | 0.0228 | 0.0280 | 0.0267 | 0.0219 | 0.0293 |
| RingDoorbell | 0.0173 | 0.1466 | 0.0496 | 0.1852 | 0.0148 |
| SamsungPanTiltCamera | 0.0320 | 0.1694 | 0.0306 | 0.1694 | 0.0267 |
| SamsungSmartMonitorM80B | 0.0745 | 0.0745 | 0.4974 | 0.4974 | 0.0949 |
| TapoPanTiltCamera | 0.0249 | 0.0166 | 0.0452 | 0.0367 | 0.0226 |
| TopersunSmartPlug | 0.0075 | 0.0174 | 0.0157 | 0.0207 | 0.0131 |

### All-days universe (packet only)

| metric | MAE |
|---|---|
| A vs packet | 0.0188 |
| B vs packet | 0.0872 |
| packet systematic vs packet Bernoulli | 0.0219 |

## Go / no-go

Criterion: `MAE(A, packet) <= 0.05` AND `MAE(A, flow) <= 0.10` -> **GO** (A vs packet = 0.0347, A vs flow = 0.0798).

## Window rule comparison (P0-1 re-test)

Packets do not depend on the rule, so `measured_packet`/`pred_A` are the same for every rule; the 1:1 universe and the measured flow coverage do change. The go bar is `MAE(A, flow) <= 0.10` (all devices, unweighted).

| rule | MAE(A, flow) | MAE(A, packet) | MAE(A, flow), >= 20 windows | n_w==0 windows |
|---|---:|---:|---:|---:|
| start | 0.0798 | 0.0347 | 0.0533 | 0 |
| export | 0.0968 | 0.0310 | 0.0542 | 81 |
| span | 0.0725 | 0.0341 | 0.0507 | 0 |

### rule = `start`

- MAE(A, flow), all devices (unweighted, go bar 0.10): **0.0798**
- MAE(A, packet): 0.0347
- Devices with >= 20 windows (9): MAE(A, flow) = 0.0533, MAE(A, packet) = 0.0210
- Universe windows with `n_w == 0`: T=1 min: 0, T=2 min: 0, T=5 min: 0, T=10 min: 0, T=30 min: 0, T=60 min: 0

| device | A vs flow | A vs packet |
|---|---:|---:|
| EchoDot4 | 0.0389 | 0.0207 |
| EchoShow8 | 0.0146 | 0.0271 |
| HPEnvyPrinter | 0.0211 | 0.0211 |
| NetatmoIndoorCamera | 0.0273 | 0.0153 |
| NetatmoWeatherStation | 0.3109 | 0.0621 |
| PerfkMotionSensor | 0.0921 | 0.0912 |
| PixStarPhotoFrame | 0.0280 | 0.0228 |
| RingDoorbell | 0.1466 | 0.0173 |
| SamsungPanTiltCamera | 0.1694 | 0.0320 |
| SamsungSmartMonitorM80B | 0.0745 | 0.0745 |
| TapoPanTiltCamera | 0.0166 | 0.0249 |
| TopersunSmartPlug | 0.0174 | 0.0075 |

### rule = `export`

- MAE(A, flow), all devices (unweighted, go bar 0.10): **0.0968**
- MAE(A, packet): 0.0310
- Devices with >= 20 windows (9): MAE(A, flow) = 0.0542, MAE(A, packet) = 0.0198
- Universe windows with `n_w == 0`: T=1 min: 32, T=2 min: 19, T=5 min: 12, T=10 min: 6, T=30 min: 6, T=60 min: 6

| device | A vs flow | A vs packet |
|---|---:|---:|
| EchoDot4 | 0.0281 | 0.0202 |
| EchoShow8 | 0.0188 | 0.0270 |
| HPEnvyPrinter | 0.0249 | 0.0208 |
| NetatmoIndoorCamera | 0.0293 | 0.0130 |
| NetatmoWeatherStation | 0.2601 | 0.0624 |
| PerfkMotionSensor | 0.1820 | 0.0684 |
| PixStarPhotoFrame | 0.0221 | 0.0274 |
| RingDoorbell | 0.1270 | 0.0172 |
| SamsungPanTiltCamera | 0.1718 | 0.0275 |
| SamsungSmartMonitorM80B | 0.2317 | 0.0630 |
| TapoPanTiltCamera | 0.0452 | 0.0178 |
| TopersunSmartPlug | 0.0203 | 0.0071 |

### rule = `span`

- MAE(A, flow), all devices (unweighted, go bar 0.10): **0.0725**
- MAE(A, packet): 0.0341
- Devices with >= 20 windows (10): MAE(A, flow) = 0.0507, MAE(A, packet) = 0.0272
- Universe windows with `n_w == 0`: T=1 min: 0, T=2 min: 0, T=5 min: 0, T=10 min: 0, T=30 min: 0, T=60 min: 0

| device | A vs flow | A vs packet |
|---|---:|---:|
| EchoDot4 | 0.0430 | 0.0196 |
| EchoShow8 | 0.0101 | 0.0271 |
| HPEnvyPrinter | 0.0211 | 0.0211 |
| NetatmoIndoorCamera | 0.0172 | 0.0139 |
| NetatmoWeatherStation | 0.2886 | 0.0621 |
| PerfkMotionSensor | 0.0891 | 0.0870 |
| PixStarPhotoFrame | 0.0222 | 0.0226 |
| RingDoorbell | 0.1466 | 0.0172 |
| SamsungPanTiltCamera | 0.1236 | 0.0317 |
| SamsungSmartMonitorM80B | 0.0745 | 0.0745 |
| TapoPanTiltCamera | 0.0258 | 0.0249 |
| TopersunSmartPlug | 0.0089 | 0.0074 |

## Export rule: shifted-window diagnostic (post hoc)

**Post hoc, not the pre-registered test.** An idle-expired flow is exported `idle` seconds after its last packet, so under the export rule window `w` is mainly fed by packets in `[w_start - idle, w_end - idle)`. `pred_A_shift` counts `n_w` over that shifted window (`idle = 120 s`, the rate-1 fixed idle timeout) and is compared with the REAL export-rule flow coverage, next to the unshifted `pred_A` (bars: the same 0.10 as P0-1).

| slice | MAE(A, flow) | MAE(A_shift, flow) |
|---|---:|---:|
| overall (device != ALL) | 0.0968 | 0.1160 |
| T = 1 min | 0.1394 | 0.1441 |
| T = 2 min | 0.1339 | 0.1651 |
| T = 5 min | 0.0925 | 0.1132 |
| T = 10 min | 0.0763 | 0.0947 |
| T = 30 min | 0.0765 | 0.0964 |
| T = 60 min | 0.0620 | 0.0823 |
| N = 10 | 0.1172 | 0.1565 |
| N = 100 | 0.0978 | 0.1085 |
| N = 1000 | 0.0753 | 0.0830 |

| device | MAE(A, flow) | MAE(A_shift, flow) |
|---|---:|---:|
| EchoDot4 | 0.0281 | 0.0335 |
| EchoShow8 | 0.0188 | 0.0193 |
| HPEnvyPrinter | 0.0249 | 0.0249 |
| NetatmoIndoorCamera | 0.0293 | 0.0297 |
| NetatmoWeatherStation | 0.2601 | 0.2597 |
| PerfkMotionSensor | 0.1820 | 0.2135 |
| PixStarPhotoFrame | 0.0221 | 0.0215 |
| RingDoorbell | 0.1270 | 0.1310 |
| SamsungPanTiltCamera | 0.1718 | 0.1636 |
| SamsungSmartMonitorM80B | 0.2317 | 0.4307 |
| TapoPanTiltCamera | 0.0452 | 0.0444 |
| TopersunSmartPlug | 0.0203 | 0.0198 |

## T* (target = 0.9)

| device | N | method | T* (min) | flag |
|---|---|---|---|---|
| ALL | 10 | measured_bernoulli | 3.69 | reached |
| ALL | 10 | measured_flow | 9.44 | reached |
| ALL | 10 | measured_packet | 3.65 | reached |
| ALL | 10 | pred_A | 3.84 | reached |
| ALL | 10 | pred_B | 1.00 | <=1 |
| ALL | 100 | measured_bernoulli | 39.42 | reached |
| ALL | 100 | measured_flow | 53.65 | reached |
| ALL | 100 | measured_packet | 40.88 | reached |
| ALL | 100 | pred_A | 46.36 | reached |
| ALL | 100 | pred_B | 1.00 | <=1 |
| ALL | 1000 | measured_bernoulli | nan | not_reached |
| ALL | 1000 | measured_flow | nan | not_reached |
| ALL | 1000 | measured_packet | nan | not_reached |
| ALL | 1000 | pred_A | nan | not_reached |
| ALL | 1000 | pred_B | 7.88 | closed |
| EchoDot4 | 10 | measured_bernoulli | 1.00 | <=1 |
| EchoDot4 | 10 | measured_flow | 1.00 | <=1 |
| EchoDot4 | 10 | measured_packet | 1.00 | <=1 |
| EchoDot4 | 10 | pred_A | 1.00 | <=1 |
| EchoDot4 | 10 | pred_B | 1.00 | <=1 |
| EchoDot4 | 100 | measured_bernoulli | 4.34 | reached |
| EchoDot4 | 100 | measured_flow | 6.20 | reached |
| EchoDot4 | 100 | measured_packet | 3.43 | reached |
| EchoDot4 | 100 | pred_A | 4.05 | reached |
| EchoDot4 | 100 | pred_B | 5.18 | closed |
| EchoDot4 | 1000 | measured_bernoulli | 41.31 | reached |
| EchoDot4 | 1000 | measured_flow | 40.04 | reached |
| EchoDot4 | 1000 | measured_packet | 37.02 | reached |
| EchoDot4 | 1000 | pred_A | 33.72 | reached |
| EchoDot4 | 1000 | pred_B | 51.77 | closed |
| EchoShow8 | 10 | measured_bernoulli | 1.00 | <=1 |
| EchoShow8 | 10 | measured_flow | 1.23 | reached |
| EchoShow8 | 10 | measured_packet | 1.00 | <=1 |
| EchoShow8 | 10 | pred_A | 1.00 | <=1 |
| EchoShow8 | 10 | pred_B | 1.00 | <=1 |
| EchoShow8 | 100 | measured_bernoulli | 5.38 | reached |
| EchoShow8 | 100 | measured_flow | 4.81 | reached |
| EchoShow8 | 100 | measured_packet | 4.38 | reached |
| EchoShow8 | 100 | pred_A | 5.35 | reached |
| EchoShow8 | 100 | pred_B | 4.13 | closed |
| EchoShow8 | 1000 | measured_bernoulli | 47.67 | reached |
| EchoShow8 | 1000 | measured_flow | 38.14 | reached |
| EchoShow8 | 1000 | measured_packet | 33.43 | reached |
| EchoShow8 | 1000 | pred_A | 47.68 | reached |
| EchoShow8 | 1000 | pred_B | 41.26 | closed |
| HPEnvyPrinter | 10 | measured_bernoulli | 2.77 | reached |
| HPEnvyPrinter | 10 | measured_flow | 2.77 | reached |
| HPEnvyPrinter | 10 | measured_packet | 2.77 | reached |
| HPEnvyPrinter | 10 | pred_A | 2.74 | reached |
| HPEnvyPrinter | 10 | pred_B | 2.74 | closed |
| HPEnvyPrinter | 100 | measured_bernoulli | 28.12 | reached |
| HPEnvyPrinter | 100 | measured_flow | 24.55 | reached |
| HPEnvyPrinter | 100 | measured_packet | 24.55 | reached |
| HPEnvyPrinter | 100 | pred_A | 27.86 | reached |
| HPEnvyPrinter | 100 | pred_B | 27.38 | closed |
| HPEnvyPrinter | 1000 | measured_bernoulli | nan | not_reached |
| HPEnvyPrinter | 1000 | measured_flow | nan | not_reached |
| HPEnvyPrinter | 1000 | measured_packet | nan | not_reached |
| HPEnvyPrinter | 1000 | pred_A | nan | not_reached |
| HPEnvyPrinter | 1000 | pred_B | 273.83 | closed |
| NetatmoIndoorCamera | 10 | measured_bernoulli | 1.70 | reached |
| NetatmoIndoorCamera | 10 | measured_flow | 3.44 | reached |
| NetatmoIndoorCamera | 10 | measured_packet | 1.66 | reached |
| NetatmoIndoorCamera | 10 | pred_A | 1.80 | reached |
| NetatmoIndoorCamera | 10 | pred_B | 1.78 | closed |
| NetatmoIndoorCamera | 100 | measured_bernoulli | 17.31 | reached |
| NetatmoIndoorCamera | 100 | measured_flow | 18.92 | reached |
| NetatmoIndoorCamera | 100 | measured_packet | 18.80 | reached |
| NetatmoIndoorCamera | 100 | pred_A | 18.47 | reached |
| NetatmoIndoorCamera | 100 | pred_B | 17.84 | closed |
| NetatmoIndoorCamera | 1000 | measured_bernoulli | 148.17 | reached |
| NetatmoIndoorCamera | 1000 | measured_flow | 229.20 | reached |
| NetatmoIndoorCamera | 1000 | measured_packet | 229.20 | reached |
| NetatmoIndoorCamera | 1000 | pred_A | 178.94 | reached |
| NetatmoIndoorCamera | 1000 | pred_B | 178.39 | closed |
| NetatmoWeatherStation | 10 | measured_bernoulli | 1.00 | <=1 |
| NetatmoWeatherStation | 10 | measured_flow | 12.25 | reached |
| NetatmoWeatherStation | 10 | measured_packet | 2.00 | reached |
| NetatmoWeatherStation | 10 | pred_A | 1.56 | reached |
| NetatmoWeatherStation | 10 | pred_B | 1.50 | closed |
| NetatmoWeatherStation | 100 | measured_bernoulli | 7.00 | reached |
| NetatmoWeatherStation | 100 | measured_flow | 60.00 | reached |
| NetatmoWeatherStation | 100 | measured_packet | 20.00 | reached |
| NetatmoWeatherStation | 100 | pred_A | 15.07 | reached |
| NetatmoWeatherStation | 100 | pred_B | 14.96 | closed |
| NetatmoWeatherStation | 1000 | measured_bernoulli | 120.00 | reached |
| NetatmoWeatherStation | 1000 | measured_flow | nan | not_reached |
| NetatmoWeatherStation | 1000 | measured_packet | 146.97 | reached |
| NetatmoWeatherStation | 1000 | pred_A | 153.72 | reached |
| NetatmoWeatherStation | 1000 | pred_B | 149.60 | closed |
| PerfkMotionSensor | 10 | measured_bernoulli | 1.00 | <=1 |
| PerfkMotionSensor | 10 | measured_flow | 1.04 | reached |
| PerfkMotionSensor | 10 | measured_packet | 1.00 | <=1 |
| PerfkMotionSensor | 10 | pred_A | 1.74 | reached |
| PerfkMotionSensor | 10 | pred_B | 93.01 | closed |
| PerfkMotionSensor | 100 | measured_bernoulli | nan | not_reached |
| PerfkMotionSensor | 100 | measured_flow | nan | not_reached |
| PerfkMotionSensor | 100 | measured_packet | nan | not_reached |
| PerfkMotionSensor | 100 | pred_A | nan | not_reached |
| PerfkMotionSensor | 100 | pred_B | 930.08 | closed |
| PerfkMotionSensor | 1000 | measured_bernoulli | nan | not_reached |
| PerfkMotionSensor | 1000 | measured_flow | nan | not_reached |
| PerfkMotionSensor | 1000 | measured_packet | nan | not_reached |
| PerfkMotionSensor | 1000 | pred_A | nan | not_reached |
| PerfkMotionSensor | 1000 | pred_B | 9300.76 | closed |
| PixStarPhotoFrame | 10 | measured_bernoulli | 10.72 | reached |
| PixStarPhotoFrame | 10 | measured_flow | 9.74 | reached |
| PixStarPhotoFrame | 10 | measured_packet | 9.26 | reached |
| PixStarPhotoFrame | 10 | pred_A | 9.82 | reached |
| PixStarPhotoFrame | 10 | pred_B | 10.47 | closed |
| PixStarPhotoFrame | 100 | measured_bernoulli | 85.73 | reached |
| PixStarPhotoFrame | 100 | measured_flow | 77.78 | reached |
| PixStarPhotoFrame | 100 | measured_packet | 77.78 | reached |
| PixStarPhotoFrame | 100 | pred_A | 105.57 | reached |
| PixStarPhotoFrame | 100 | pred_B | 104.66 | closed |
| PixStarPhotoFrame | 1000 | measured_bernoulli | nan | not_reached |
| PixStarPhotoFrame | 1000 | measured_flow | nan | not_reached |
| PixStarPhotoFrame | 1000 | measured_packet | nan | not_reached |
| PixStarPhotoFrame | 1000 | pred_A | nan | not_reached |
| PixStarPhotoFrame | 1000 | pred_B | 1046.63 | closed |
| RingDoorbell | 10 | measured_bernoulli | 8.24 | reached |
| RingDoorbell | 10 | measured_flow | 43.65 | reached |
| RingDoorbell | 10 | measured_packet | 8.06 | reached |
| RingDoorbell | 10 | pred_A | 8.30 | reached |
| RingDoorbell | 10 | pred_B | 4.34 | closed |
| RingDoorbell | 100 | measured_bernoulli | 52.26 | reached |
| RingDoorbell | 100 | measured_flow | 103.65 | reached |
| RingDoorbell | 100 | measured_packet | 56.18 | reached |
| RingDoorbell | 100 | pred_A | 61.52 | reached |
| RingDoorbell | 100 | pred_B | 43.38 | closed |
| RingDoorbell | 1000 | measured_bernoulli | nan | not_reached |
| RingDoorbell | 1000 | measured_flow | 233.19 | reached |
| RingDoorbell | 1000 | measured_packet | 213.91 | reached |
| RingDoorbell | 1000 | pred_A | nan | not_reached |
| RingDoorbell | 1000 | pred_B | 433.77 | closed |
| SamsungPanTiltCamera | 10 | measured_bernoulli | 1.00 | <=1 |
| SamsungPanTiltCamera | 10 | measured_flow | 4.31 | reached |
| SamsungPanTiltCamera | 10 | measured_packet | 1.00 | <=1 |
| SamsungPanTiltCamera | 10 | pred_A | 1.00 | <=1 |
| SamsungPanTiltCamera | 10 | pred_B | 1.00 | <=1 |
| SamsungPanTiltCamera | 100 | measured_bernoulli | 2.52 | reached |
| SamsungPanTiltCamera | 100 | measured_flow | 7.15 | reached |
| SamsungPanTiltCamera | 100 | measured_packet | 1.55 | reached |
| SamsungPanTiltCamera | 100 | pred_A | 2.32 | reached |
| SamsungPanTiltCamera | 100 | pred_B | 2.03 | closed |
| SamsungPanTiltCamera | 1000 | measured_bernoulli | 15.55 | reached |
| SamsungPanTiltCamera | 1000 | measured_flow | 87.88 | reached |
| SamsungPanTiltCamera | 1000 | measured_packet | 12.13 | reached |
| SamsungPanTiltCamera | 1000 | pred_A | 21.22 | reached |
| SamsungPanTiltCamera | 1000 | pred_B | 20.31 | closed |
| SamsungSmartMonitorM80B | 10 | measured_bernoulli | 1.00 | <=1 |
| SamsungSmartMonitorM80B | 10 | measured_flow | 1.15 | reached |
| SamsungSmartMonitorM80B | 10 | measured_packet | 1.15 | reached |
| SamsungSmartMonitorM80B | 10 | pred_A | 1.00 | <=1 |
| SamsungSmartMonitorM80B | 10 | pred_B | 26.69 | closed |
| SamsungSmartMonitorM80B | 100 | measured_bernoulli | 1.52 | reached |
| SamsungSmartMonitorM80B | 100 | measured_flow | 106.96 | reached |
| SamsungSmartMonitorM80B | 100 | measured_packet | 106.96 | reached |
| SamsungSmartMonitorM80B | 100 | pred_A | 2.87 | reached |
| SamsungSmartMonitorM80B | 100 | pred_B | 266.86 | closed |
| SamsungSmartMonitorM80B | 1000 | measured_bernoulli | 113.29 | reached |
| SamsungSmartMonitorM80B | 1000 | measured_flow | nan | not_reached |
| SamsungSmartMonitorM80B | 1000 | measured_packet | nan | not_reached |
| SamsungSmartMonitorM80B | 1000 | pred_A | nan | not_reached |
| SamsungSmartMonitorM80B | 1000 | pred_B | 2668.59 | closed |
| TapoPanTiltCamera | 10 | measured_bernoulli | 7.03 | reached |
| TapoPanTiltCamera | 10 | measured_flow | 7.05 | reached |
| TapoPanTiltCamera | 10 | measured_packet | 6.29 | reached |
| TapoPanTiltCamera | 10 | pred_A | 7.42 | reached |
| TapoPanTiltCamera | 10 | pred_B | 7.53 | closed |
| TapoPanTiltCamera | 100 | measured_bernoulli | 70.56 | reached |
| TapoPanTiltCamera | 100 | measured_flow | 56.84 | reached |
| TapoPanTiltCamera | 100 | measured_packet | 56.84 | reached |
| TapoPanTiltCamera | 100 | pred_A | 76.83 | reached |
| TapoPanTiltCamera | 100 | pred_B | 75.25 | closed |
| TapoPanTiltCamera | 1000 | measured_bernoulli | nan | not_reached |
| TapoPanTiltCamera | 1000 | measured_flow | nan | not_reached |
| TapoPanTiltCamera | 1000 | measured_packet | nan | not_reached |
| TapoPanTiltCamera | 1000 | pred_A | nan | not_reached |
| TapoPanTiltCamera | 1000 | pred_B | 752.55 | closed |
| TopersunSmartPlug | 10 | measured_bernoulli | 1.00 | <=1 |
| TopersunSmartPlug | 10 | measured_flow | 1.52 | reached |
| TopersunSmartPlug | 10 | measured_packet | 1.00 | <=1 |
| TopersunSmartPlug | 10 | pred_A | 1.00 | <=1 |
| TopersunSmartPlug | 10 | pred_B | 1.00 | <=1 |
| TopersunSmartPlug | 100 | measured_bernoulli | 8.41 | reached |
| TopersunSmartPlug | 100 | measured_flow | 7.84 | reached |
| TopersunSmartPlug | 100 | measured_packet | 7.60 | reached |
| TopersunSmartPlug | 100 | pred_A | 7.62 | reached |
| TopersunSmartPlug | 100 | pred_B | 7.64 | closed |
| TopersunSmartPlug | 1000 | measured_bernoulli | 75.29 | reached |
| TopersunSmartPlug | 1000 | measured_flow | 98.11 | reached |
| TopersunSmartPlug | 1000 | measured_packet | 98.11 | reached |
| TopersunSmartPlug | 1000 | pred_A | 78.20 | reached |
| TopersunSmartPlug | 1000 | pred_B | 76.35 | closed |
