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
| EchoDot4 | 0.952 |
| EchoShow8 | 0.966 |
| HPEnvyPrinter | 0.921 |
| NetatmoIndoorCamera | 0.366 |
| NetatmoWeatherStation | 0.299 |
| PerfkMotionSensor | 0.779 |
| PixStarPhotoFrame | 0.859 |
| RingDoorbell | 0.746 |
| SamsungPanTiltCamera | 0.628 |
| SamsungSmartMonitorM80B | 0.961 |
| TapoPanTiltCamera | 0.999 |
| TopersunSmartPlug | 0.117 |

## Round 2 reproduction check

Flow-level coverage, pooled over all main-universe windows:

| N | T (min) | measured_flow | expected |
|---|---|---|---|
| 10 | 1 | 0.8325 | 0.6403 |
| 10 | 10 | 0.9511 | 0.9407 |
| 10 | 60 | 1.0000 | 0.9874 |
| 100 | 1 | 0.3649 | 0.2455 |
| 100 | 10 | 0.7317 | 0.6808 |
| 100 | 60 | 0.9672 | 0.9403 |
| 1000 | 1 | 0.0642 | 0.0316 |
| 1000 | 10 | 0.3277 | 0.1736 |
| 1000 | 60 | 0.6768 | 0.5840 |

All nine values match to 4 decimals.

## MAE (main universe, device != ALL)

| metric | MAE |
|---|---|
| A vs packet | 0.0266 |
| A vs flow | 0.0608 |
| B vs packet | 0.1122 |
| B vs flow | 0.1428 |
| packet systematic vs packet Bernoulli | 0.0292 |

### Per device

| device | A vs packet | A vs flow | B vs packet | B vs flow | sys vs bern |
|---|---|---|---|---|---|
| EchoDot4 | 0.0201 | 0.0401 | 0.0615 | 0.0233 | 0.0248 |
| EchoShow8 | 0.0142 | 0.0139 | 0.0062 | 0.0288 | 0.0159 |
| HPEnvyPrinter | 0.0146 | 0.0146 | 0.0140 | 0.0139 | 0.0163 |
| NetatmoIndoorCamera | 0.0182 | 0.0234 | 0.0324 | 0.0419 | 0.0181 |
| NetatmoWeatherStation | 0.0609 | 0.2831 | 0.0619 | 0.2844 | 0.1111 |
| PerfkMotionSensor | 0.0476 | 0.0405 | 0.4410 | 0.4338 | 0.0521 |
| PixStarPhotoFrame | 0.0372 | 0.0287 | 0.0785 | 0.0694 | 0.0234 |
| RingDoorbell | 0.0114 | 0.1036 | 0.0651 | 0.1726 | 0.0168 |
| SamsungPanTiltCamera | 0.0175 | 0.0852 | 0.0179 | 0.0848 | 0.0071 |
| SamsungSmartMonitorM80B | 0.0433 | 0.0433 | 0.5059 | 0.5059 | 0.0301 |
| TapoPanTiltCamera | 0.0170 | 0.0216 | 0.0383 | 0.0264 | 0.0146 |
| TopersunSmartPlug | 0.0175 | 0.0312 | 0.0238 | 0.0290 | 0.0195 |

### All-days universe (packet only)

| metric | MAE |
|---|---|
| A vs packet | 0.0164 |
| B vs packet | 0.0930 |
| packet systematic vs packet Bernoulli | 0.0221 |

## Go / no-go

Criterion: `MAE(A, packet) <= 0.05` AND `MAE(A, flow) <= 0.10` -> **GO** (A vs packet = 0.0266, A vs flow = 0.0608).

## Window rule comparison (P0-1 re-test)

Packets do not depend on the rule, so `measured_packet`/`pred_A` are the same for every rule; the 1:1 universe and the measured flow coverage do change. The go bar is `MAE(A, flow) <= 0.10` (all devices, unweighted).

| rule | MAE(A, flow) | MAE(A, packet) | MAE(A, flow), >= 20 windows | n_w==0 windows |
|---|---:|---:|---:|---:|
| start | 0.0608 | 0.0266 | 0.0403 | 0 |
| export | 0.0923 | 0.0248 | 0.0480 | 81 |
| span | 0.0559 | 0.0261 | 0.0372 | 0 |

### rule = `start`

- MAE(A, flow), all devices (unweighted, go bar 0.10): **0.0608**
- MAE(A, packet): 0.0266
- Devices with >= 20 windows (9): MAE(A, flow) = 0.0403, MAE(A, packet) = 0.0186
- Universe windows with `n_w == 0`: T=1 min: 0, T=2 min: 0, T=5 min: 0, T=10 min: 0, T=30 min: 0, T=60 min: 0

| device | A vs flow | A vs packet |
|---|---:|---:|
| EchoDot4 | 0.0401 | 0.0201 |
| EchoShow8 | 0.0139 | 0.0142 |
| HPEnvyPrinter | 0.0146 | 0.0146 |
| NetatmoIndoorCamera | 0.0234 | 0.0182 |
| NetatmoWeatherStation | 0.2831 | 0.0609 |
| PerfkMotionSensor | 0.0405 | 0.0476 |
| PixStarPhotoFrame | 0.0287 | 0.0372 |
| RingDoorbell | 0.1036 | 0.0114 |
| SamsungPanTiltCamera | 0.0852 | 0.0175 |
| SamsungSmartMonitorM80B | 0.0433 | 0.0433 |
| TapoPanTiltCamera | 0.0216 | 0.0170 |
| TopersunSmartPlug | 0.0312 | 0.0175 |

### rule = `export`

- MAE(A, flow), all devices (unweighted, go bar 0.10): **0.0923**
- MAE(A, packet): 0.0248
- Devices with >= 20 windows (9): MAE(A, flow) = 0.0480, MAE(A, packet) = 0.0163
- Universe windows with `n_w == 0`: T=1 min: 32, T=2 min: 19, T=5 min: 12, T=10 min: 6, T=30 min: 6, T=60 min: 6

| device | A vs flow | A vs packet |
|---|---:|---:|
| EchoDot4 | 0.0320 | 0.0210 |
| EchoShow8 | 0.0166 | 0.0140 |
| HPEnvyPrinter | 0.0171 | 0.0145 |
| NetatmoIndoorCamera | 0.0433 | 0.0097 |
| NetatmoWeatherStation | 0.2820 | 0.0824 |
| PerfkMotionSensor | 0.1698 | 0.0448 |
| PixStarPhotoFrame | 0.0705 | 0.0215 |
| RingDoorbell | 0.1000 | 0.0131 |
| SamsungPanTiltCamera | 0.0841 | 0.0236 |
| SamsungSmartMonitorM80B | 0.2231 | 0.0240 |
| TapoPanTiltCamera | 0.0292 | 0.0167 |
| TopersunSmartPlug | 0.0394 | 0.0122 |

### rule = `span`

- MAE(A, flow), all devices (unweighted, go bar 0.10): **0.0559**
- MAE(A, packet): 0.0261
- Devices with >= 20 windows (10): MAE(A, flow) = 0.0372, MAE(A, packet) = 0.0208
- Universe windows with `n_w == 0`: T=1 min: 0, T=2 min: 0, T=5 min: 0, T=10 min: 0, T=30 min: 0, T=60 min: 0

| device | A vs flow | A vs packet |
|---|---:|---:|
| EchoDot4 | 0.0390 | 0.0194 |
| EchoShow8 | 0.0064 | 0.0144 |
| HPEnvyPrinter | 0.0146 | 0.0146 |
| NetatmoIndoorCamera | 0.0168 | 0.0138 |
| NetatmoWeatherStation | 0.2554 | 0.0609 |
| PerfkMotionSensor | 0.0412 | 0.0479 |
| PixStarPhotoFrame | 0.0368 | 0.0366 |
| RingDoorbell | 0.1036 | 0.0114 |
| SamsungPanTiltCamera | 0.0517 | 0.0170 |
| SamsungSmartMonitorM80B | 0.0433 | 0.0433 |
| TapoPanTiltCamera | 0.0204 | 0.0170 |
| TopersunSmartPlug | 0.0413 | 0.0163 |

## Export rule: shifted-window diagnostic (post hoc)

**Post hoc, not the pre-registered test.** An idle-expired flow is exported `idle` seconds after its last packet, so under the export rule window `w` is mainly fed by packets in `[w_start - idle, w_end - idle)`. `pred_A_shift` counts `n_w` over that shifted window (`idle = 120 s`, the rate-1 fixed idle timeout) and is compared with the REAL export-rule flow coverage, next to the unshifted `pred_A` (bars: the same 0.10 as P0-1).

| slice | MAE(A, flow) | MAE(A_shift, flow) |
|---|---:|---:|
| overall (device != ALL) | 0.0923 | 0.1183 |
| T = 1 min | 0.1868 | 0.1903 |
| T = 2 min | 0.1361 | 0.1679 |
| T = 5 min | 0.0811 | 0.1136 |
| T = 10 min | 0.0617 | 0.0912 |
| T = 30 min | 0.0486 | 0.0775 |
| T = 60 min | 0.0392 | 0.0692 |
| N = 10 | 0.1084 | 0.1471 |
| N = 100 | 0.1095 | 0.1440 |
| N = 1000 | 0.0589 | 0.0638 |

| device | MAE(A, flow) | MAE(A_shift, flow) |
|---|---:|---:|
| EchoDot4 | 0.0320 | 0.0390 |
| EchoShow8 | 0.0166 | 0.0171 |
| HPEnvyPrinter | 0.0171 | 0.0172 |
| NetatmoIndoorCamera | 0.0433 | 0.0343 |
| NetatmoWeatherStation | 0.2820 | 0.2803 |
| PerfkMotionSensor | 0.1698 | 0.2127 |
| PixStarPhotoFrame | 0.0705 | 0.0738 |
| RingDoorbell | 0.1000 | 0.1012 |
| SamsungPanTiltCamera | 0.0841 | 0.0769 |
| SamsungSmartMonitorM80B | 0.2231 | 0.4994 |
| TapoPanTiltCamera | 0.0292 | 0.0282 |
| TopersunSmartPlug | 0.0394 | 0.0393 |

## T* (target = 0.9)

| device | N | method | T* (min) | flag |
|---|---|---|---|---|
| ALL | 10 | measured_bernoulli | 1.40 | reached |
| ALL | 10 | measured_flow | 5.48 | reached |
| ALL | 10 | measured_packet | 1.17 | reached |
| ALL | 10 | pred_A | 1.43 | reached |
| ALL | 10 | pred_B | 1.00 | <=1 |
| ALL | 100 | measured_bernoulli | 26.39 | reached |
| ALL | 100 | measured_flow | 33.71 | reached |
| ALL | 100 | measured_packet | 26.44 | reached |
| ALL | 100 | pred_A | 27.24 | reached |
| ALL | 100 | pred_B | 1.00 | <=1 |
| ALL | 1000 | measured_bernoulli | nan | not_reached |
| ALL | 1000 | measured_flow | 240.00 | reached |
| ALL | 1000 | measured_packet | 200.19 | reached |
| ALL | 1000 | pred_A | nan | not_reached |
| ALL | 1000 | pred_B | 3.33 | closed |
| EchoDot4 | 10 | measured_bernoulli | 1.00 | <=1 |
| EchoDot4 | 10 | measured_flow | 1.00 | <=1 |
| EchoDot4 | 10 | measured_packet | 1.00 | <=1 |
| EchoDot4 | 10 | pred_A | 1.00 | <=1 |
| EchoDot4 | 10 | pred_B | 1.00 | <=1 |
| EchoDot4 | 100 | measured_bernoulli | 1.98 | reached |
| EchoDot4 | 100 | measured_flow | 3.58 | reached |
| EchoDot4 | 100 | measured_packet | 1.63 | reached |
| EchoDot4 | 100 | pred_A | 1.90 | reached |
| EchoDot4 | 100 | pred_B | 2.53 | closed |
| EchoDot4 | 1000 | measured_bernoulli | 17.72 | reached |
| EchoDot4 | 1000 | measured_flow | 21.84 | reached |
| EchoDot4 | 1000 | measured_packet | 13.40 | reached |
| EchoDot4 | 1000 | pred_A | 16.93 | reached |
| EchoDot4 | 1000 | pred_B | 25.29 | closed |
| EchoShow8 | 10 | measured_bernoulli | 1.00 | <=1 |
| EchoShow8 | 10 | measured_flow | 1.00 | <=1 |
| EchoShow8 | 10 | measured_packet | 1.00 | <=1 |
| EchoShow8 | 10 | pred_A | 1.00 | <=1 |
| EchoShow8 | 10 | pred_B | 1.00 | <=1 |
| EchoShow8 | 100 | measured_bernoulli | 2.71 | reached |
| EchoShow8 | 100 | measured_flow | 2.88 | reached |
| EchoShow8 | 100 | measured_packet | 2.37 | reached |
| EchoShow8 | 100 | pred_A | 2.83 | reached |
| EchoShow8 | 100 | pred_B | 2.03 | closed |
| EchoShow8 | 1000 | measured_bernoulli | 25.00 | reached |
| EchoShow8 | 1000 | measured_flow | 21.59 | reached |
| EchoShow8 | 1000 | measured_packet | 19.57 | reached |
| EchoShow8 | 1000 | pred_A | 24.32 | reached |
| EchoShow8 | 1000 | pred_B | 20.26 | closed |
| HPEnvyPrinter | 10 | measured_bernoulli | 1.43 | reached |
| HPEnvyPrinter | 10 | measured_flow | 1.35 | reached |
| HPEnvyPrinter | 10 | measured_packet | 1.35 | reached |
| HPEnvyPrinter | 10 | pred_A | 1.46 | reached |
| HPEnvyPrinter | 10 | pred_B | 1.32 | closed |
| HPEnvyPrinter | 100 | measured_bernoulli | 14.06 | reached |
| HPEnvyPrinter | 100 | measured_flow | 15.26 | reached |
| HPEnvyPrinter | 100 | measured_packet | 15.26 | reached |
| HPEnvyPrinter | 100 | pred_A | 13.63 | reached |
| HPEnvyPrinter | 100 | pred_B | 13.16 | closed |
| HPEnvyPrinter | 1000 | measured_bernoulli | 114.60 | reached |
| HPEnvyPrinter | 1000 | measured_flow | 148.17 | reached |
| HPEnvyPrinter | 1000 | measured_packet | 148.17 | reached |
| HPEnvyPrinter | 1000 | pred_A | 134.92 | reached |
| HPEnvyPrinter | 1000 | pred_B | 131.64 | closed |
| NetatmoIndoorCamera | 10 | measured_bernoulli | 1.00 | <=1 |
| NetatmoIndoorCamera | 10 | measured_flow | 1.73 | reached |
| NetatmoIndoorCamera | 10 | measured_packet | 1.00 | <=1 |
| NetatmoIndoorCamera | 10 | pred_A | 1.00 | <=1 |
| NetatmoIndoorCamera | 10 | pred_B | 1.00 | <=1 |
| NetatmoIndoorCamera | 100 | measured_bernoulli | 6.65 | reached |
| NetatmoIndoorCamera | 100 | measured_flow | 6.10 | reached |
| NetatmoIndoorCamera | 100 | measured_packet | 5.96 | reached |
| NetatmoIndoorCamera | 100 | pred_A | 7.00 | reached |
| NetatmoIndoorCamera | 100 | pred_B | 6.09 | closed |
| NetatmoIndoorCamera | 1000 | measured_bernoulli | 56.18 | reached |
| NetatmoIndoorCamera | 1000 | measured_flow | 61.41 | reached |
| NetatmoIndoorCamera | 1000 | measured_packet | 61.41 | reached |
| NetatmoIndoorCamera | 1000 | pred_A | 61.88 | reached |
| NetatmoIndoorCamera | 1000 | pred_B | 60.90 | closed |
| NetatmoWeatherStation | 10 | measured_bernoulli | 1.00 | <=1 |
| NetatmoWeatherStation | 10 | measured_flow | 7.00 | reached |
| NetatmoWeatherStation | 10 | measured_packet | 1.41 | reached |
| NetatmoWeatherStation | 10 | pred_A | 1.28 | reached |
| NetatmoWeatherStation | 10 | pred_B | 1.21 | closed |
| NetatmoWeatherStation | 100 | measured_bernoulli | 7.00 | reached |
| NetatmoWeatherStation | 100 | measured_flow | 45.00 | reached |
| NetatmoWeatherStation | 100 | measured_packet | 12.25 | reached |
| NetatmoWeatherStation | 100 | pred_A | 12.58 | reached |
| NetatmoWeatherStation | 100 | pred_B | 12.08 | closed |
| NetatmoWeatherStation | 1000 | measured_bernoulli | 90.00 | reached |
| NetatmoWeatherStation | 1000 | measured_flow | nan | not_reached |
| NetatmoWeatherStation | 1000 | measured_packet | 146.97 | reached |
| NetatmoWeatherStation | 1000 | pred_A | 122.44 | reached |
| NetatmoWeatherStation | 1000 | pred_B | 120.80 | closed |
| PerfkMotionSensor | 10 | measured_bernoulli | 1.00 | <=1 |
| PerfkMotionSensor | 10 | measured_flow | 1.04 | reached |
| PerfkMotionSensor | 10 | measured_packet | 1.04 | reached |
| PerfkMotionSensor | 10 | pred_A | 1.00 | <=1 |
| PerfkMotionSensor | 10 | pred_B | 43.77 | closed |
| PerfkMotionSensor | 100 | measured_bernoulli | nan | not_reached |
| PerfkMotionSensor | 100 | measured_flow | nan | not_reached |
| PerfkMotionSensor | 100 | measured_packet | nan | not_reached |
| PerfkMotionSensor | 100 | pred_A | nan | not_reached |
| PerfkMotionSensor | 100 | pred_B | 437.72 | closed |
| PerfkMotionSensor | 1000 | measured_bernoulli | nan | not_reached |
| PerfkMotionSensor | 1000 | measured_flow | nan | not_reached |
| PerfkMotionSensor | 1000 | measured_packet | nan | not_reached |
| PerfkMotionSensor | 1000 | pred_A | nan | not_reached |
| PerfkMotionSensor | 1000 | pred_B | 4377.19 | closed |
| PixStarPhotoFrame | 10 | measured_bernoulli | 2.89 | reached |
| PixStarPhotoFrame | 10 | measured_flow | 2.38 | reached |
| PixStarPhotoFrame | 10 | measured_packet | 1.10 | reached |
| PixStarPhotoFrame | 10 | pred_A | 3.51 | reached |
| PixStarPhotoFrame | 10 | pred_B | 4.87 | closed |
| PixStarPhotoFrame | 100 | measured_bernoulli | 41.79 | reached |
| PixStarPhotoFrame | 100 | measured_flow | 40.54 | reached |
| PixStarPhotoFrame | 100 | measured_packet | 39.02 | reached |
| PixStarPhotoFrame | 100 | pred_A | 49.02 | reached |
| PixStarPhotoFrame | 100 | pred_B | 48.66 | closed |
| PixStarPhotoFrame | 1000 | measured_bernoulli | nan | not_reached |
| PixStarPhotoFrame | 1000 | measured_flow | nan | not_reached |
| PixStarPhotoFrame | 1000 | measured_packet | nan | not_reached |
| PixStarPhotoFrame | 1000 | pred_A | nan | not_reached |
| PixStarPhotoFrame | 1000 | pred_B | 486.60 | closed |
| RingDoorbell | 10 | measured_bernoulli | 6.85 | reached |
| RingDoorbell | 10 | measured_flow | 21.59 | reached |
| RingDoorbell | 10 | measured_packet | 6.36 | reached |
| RingDoorbell | 10 | pred_A | 7.17 | reached |
| RingDoorbell | 10 | pred_B | 2.73 | closed |
| RingDoorbell | 100 | measured_bernoulli | 56.18 | reached |
| RingDoorbell | 100 | measured_flow | 82.15 | reached |
| RingDoorbell | 100 | measured_packet | 50.49 | reached |
| RingDoorbell | 100 | pred_A | 55.01 | reached |
| RingDoorbell | 100 | pred_B | 27.31 | closed |
| RingDoorbell | 1000 | measured_bernoulli | nan | not_reached |
| RingDoorbell | 1000 | measured_flow | 233.19 | reached |
| RingDoorbell | 1000 | measured_packet | 233.19 | reached |
| RingDoorbell | 1000 | pred_A | nan | not_reached |
| RingDoorbell | 1000 | pred_B | 273.07 | closed |
| SamsungPanTiltCamera | 10 | measured_bernoulli | 1.00 | <=1 |
| SamsungPanTiltCamera | 10 | measured_flow | 2.28 | reached |
| SamsungPanTiltCamera | 10 | measured_packet | 1.00 | <=1 |
| SamsungPanTiltCamera | 10 | pred_A | 1.00 | <=1 |
| SamsungPanTiltCamera | 10 | pred_B | 1.00 | <=1 |
| SamsungPanTiltCamera | 100 | measured_bernoulli | 1.00 | <=1 |
| SamsungPanTiltCamera | 100 | measured_flow | 3.53 | reached |
| SamsungPanTiltCamera | 100 | measured_packet | 1.00 | <=1 |
| SamsungPanTiltCamera | 100 | pred_A | 1.00 | <=1 |
| SamsungPanTiltCamera | 100 | pred_B | 1.00 | <=1 |
| SamsungPanTiltCamera | 1000 | measured_bernoulli | 7.15 | reached |
| SamsungPanTiltCamera | 1000 | measured_flow | 21.31 | reached |
| SamsungPanTiltCamera | 1000 | measured_packet | 6.23 | reached |
| SamsungPanTiltCamera | 1000 | pred_A | 8.37 | reached |
| SamsungPanTiltCamera | 1000 | pred_B | 8.15 | closed |
| SamsungSmartMonitorM80B | 10 | measured_bernoulli | 1.00 | <=1 |
| SamsungSmartMonitorM80B | 10 | measured_flow | 1.00 | <=1 |
| SamsungSmartMonitorM80B | 10 | measured_packet | 1.00 | <=1 |
| SamsungSmartMonitorM80B | 10 | pred_A | 1.00 | <=1 |
| SamsungSmartMonitorM80B | 10 | pred_B | 12.69 | closed |
| SamsungSmartMonitorM80B | 100 | measured_bernoulli | 2.35 | reached |
| SamsungSmartMonitorM80B | 100 | measured_flow | 1.00 | <=1 |
| SamsungSmartMonitorM80B | 100 | measured_packet | 1.00 | <=1 |
| SamsungSmartMonitorM80B | 100 | pred_A | 1.56 | reached |
| SamsungSmartMonitorM80B | 100 | pred_B | 126.94 | closed |
| SamsungSmartMonitorM80B | 1000 | measured_bernoulli | 113.29 | reached |
| SamsungSmartMonitorM80B | 1000 | measured_flow | 113.29 | reached |
| SamsungSmartMonitorM80B | 1000 | measured_packet | 113.29 | reached |
| SamsungSmartMonitorM80B | 1000 | pred_A | nan | not_reached |
| SamsungSmartMonitorM80B | 1000 | pred_B | 1269.42 | closed |
| TapoPanTiltCamera | 10 | measured_bernoulli | 3.33 | reached |
| TapoPanTiltCamera | 10 | measured_flow | 4.92 | reached |
| TapoPanTiltCamera | 10 | measured_packet | 3.04 | reached |
| TapoPanTiltCamera | 10 | pred_A | 3.63 | reached |
| TapoPanTiltCamera | 10 | pred_B | 3.76 | closed |
| TapoPanTiltCamera | 100 | measured_bernoulli | 34.16 | reached |
| TapoPanTiltCamera | 100 | measured_flow | 36.63 | reached |
| TapoPanTiltCamera | 100 | measured_packet | 36.63 | reached |
| TapoPanTiltCamera | 100 | pred_A | 38.45 | reached |
| TapoPanTiltCamera | 100 | pred_B | 37.64 | closed |
| TapoPanTiltCamera | 1000 | measured_bernoulli | nan | not_reached |
| TapoPanTiltCamera | 1000 | measured_flow | 233.19 | reached |
| TapoPanTiltCamera | 1000 | measured_packet | 233.19 | reached |
| TapoPanTiltCamera | 1000 | pred_A | nan | not_reached |
| TapoPanTiltCamera | 1000 | pred_B | 376.40 | closed |
| TopersunSmartPlug | 10 | measured_bernoulli | 1.00 | <=1 |
| TopersunSmartPlug | 10 | measured_flow | 1.00 | <=1 |
| TopersunSmartPlug | 10 | measured_packet | 1.00 | <=1 |
| TopersunSmartPlug | 10 | pred_A | 1.00 | <=1 |
| TopersunSmartPlug | 10 | pred_B | 1.00 | <=1 |
| TopersunSmartPlug | 100 | measured_bernoulli | 2.08 | reached |
| TopersunSmartPlug | 100 | measured_flow | 3.29 | reached |
| TopersunSmartPlug | 100 | measured_packet | 1.61 | reached |
| TopersunSmartPlug | 100 | pred_A | 1.97 | reached |
| TopersunSmartPlug | 100 | pred_B | 2.13 | closed |
| TopersunSmartPlug | 1000 | measured_bernoulli | 24.10 | reached |
| TopersunSmartPlug | 1000 | measured_flow | 19.43 | reached |
| TopersunSmartPlug | 1000 | measured_packet | 19.43 | reached |
| TopersunSmartPlug | 1000 | pred_A | 21.63 | reached |
| TopersunSmartPlug | 1000 | pred_B | 21.26 | closed |
