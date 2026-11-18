# Coverage theory fit (Task P0-1)

Config-driven, no model training.

## Assumptions

- Systematic 1-in-N over the merged per-day packet stream is modelled as a per-device Bernoulli(1/N), so a window is covered with `1 - (1 - 1/N)^n_w` (predictor A).  Predictor B is the Poisson limit `1 - exp(-lambda_d * T / N)`.
- A packet counts for EITHER endpoint device (owner decision R2).  A packet with one device at both ends counts once; it is device-to-device when both ends are IoT devices.
- `n_w` is the number of 1:1 packet events of the device in the window.  Packet time uses `floor(ts*1000) // (T*60000)`, the same epoch and formula as the flow start bins.
- MAIN universe = Round 2's: the 1:1 chronological TEST split after the session-boundary drop, filtered to the label set (16 devices).
- ALL-DAYS universe (secondary) = all 7 days of 1:1 flows restricted to the label set, no split.  It has no flow-level measure.
- Windows with `n_w == 0` (a 1:1 flow start whose packets were all attributed to the other device): T=1 min: 0, T=2 min: 0, T=5 min: 0, T=10 min: 0, T=30 min: 0, T=60 min: 0.

### Device-to-device share per device

| device | d2d share |
|---|---|
| AmazonEcho | 0.037 |
| AwairAirQuality | 0.000 |
| BelkinWemoMotionSensor | 0.714 |
| BelkinWemoSwitch | 0.735 |
| CanaryCamera | 0.000 |
| HPPrinter | 0.000 |
| LiFXBulb | 0.000 |
| NestDropCam | 0.000 |
| NestProtect | 0.000 |
| NetatmoWeatherStation | 0.000 |
| NetatmoWelcome | 0.000 |
| PhilipsHue | 0.512 |
| PixStarPhotoFrame | 0.000 |
| SamsungCamera | 0.227 |
| SamsungSmartThings | 0.000 |
| TPLinkSmartPlug | 0.000 |
| TribySpeaker | 0.000 |
| WithingsSleepSensor | 0.000 |
| WithingsSmartScale | 0.000 |
| iHome | 0.000 |

## Round 2 reproduction check

Flow-level coverage, pooled over all main-universe windows:

| N | T (min) | measured_flow | expected |
|---|---|---|---|
| 10 | 1 | 0.6310 | 0.6403 |
| 10 | 10 | 0.9421 | 0.9407 |
| 10 | 60 | 0.9922 | 0.9874 |
| 100 | 1 | 0.2235 | 0.2455 |
| 100 | 10 | 0.6833 | 0.6808 |
| 100 | 60 | 0.9498 | 0.9403 |
| 1000 | 1 | 0.0302 | 0.0316 |
| 1000 | 10 | 0.1682 | 0.1736 |
| 1000 | 60 | 0.5793 | 0.5840 |

All nine values match to 4 decimals.

## MAE (main universe, device != ALL)

| metric | MAE |
|---|---|
| A vs packet | 0.0323 |
| A vs flow | 0.0921 |
| B vs packet | 0.0985 |
| B vs flow | 0.1514 |
| packet systematic vs packet Bernoulli | 0.0518 |

### Per device

| device | A vs packet | A vs flow | B vs packet | B vs flow | sys vs bern |
|---|---|---|---|---|---|
| AmazonEcho | 0.0232 | 0.0340 | 0.0224 | 0.0399 | 0.0211 |
| AwairAirQuality | 0.0142 | 0.1212 | 0.0219 | 0.1047 | 0.0172 |
| BelkinWemoMotionSensor | 0.0255 | 0.0636 | 0.0286 | 0.0877 | 0.0272 |
| BelkinWemoSwitch | 0.0180 | 0.0716 | 0.0201 | 0.0920 | 0.0181 |
| HPPrinter | 0.0110 | 0.0494 | 0.0133 | 0.0469 | 0.0230 |
| LiFXBulb | 0.0146 | 0.0289 | 0.0360 | 0.0313 | 0.0217 |
| NestDropCam | 0.0280 | 0.3560 | 0.0373 | 0.3532 | 0.0347 |
| NestProtect | 0.1619 | 0.1229 | 0.6757 | 0.6757 | 0.3056 |
| NetatmoWeatherStation | 0.0211 | 0.0790 | 0.0724 | 0.0719 | 0.0160 |
| NetatmoWelcome | 0.0136 | 0.0624 | 0.0738 | 0.1392 | 0.0217 |
| PhilipsHue | 0.0177 | 0.0446 | 0.0241 | 0.0455 | 0.0192 |
| SamsungCamera | 0.0146 | 0.0545 | 0.0150 | 0.0563 | 0.0202 |
| SamsungSmartThings | 0.0142 | 0.1390 | 0.0247 | 0.1266 | 0.0235 |
| TPLinkSmartPlug | 0.0160 | 0.0510 | 0.0441 | 0.0590 | 0.0111 |
| TribySpeaker | 0.0294 | 0.0923 | 0.0419 | 0.0801 | 0.0398 |
| WithingsSmartScale | 0.0942 | 0.1026 | 0.4240 | 0.4129 | 0.2093 |

### All-days universe (packet only)

| metric | MAE |
|---|---|
| A vs packet | 0.0159 |
| B vs packet | 0.0920 |
| packet systematic vs packet Bernoulli | 0.0230 |

## Go / no-go

Criterion: `MAE(A, packet) <= 0.05` AND `MAE(A, flow) <= 0.10` -> **GO** (A vs packet = 0.0323, A vs flow = 0.0921).

## Window rule comparison (P0-1 re-test)

Packets do not depend on the rule, so `measured_packet`/`pred_A` are the same for every rule; the 1:1 universe and the measured flow coverage do change. The go bar is `MAE(A, flow) <= 0.10` (all devices, unweighted).

| rule | MAE(A, flow) | MAE(A, packet) | MAE(A, flow), >= 20 windows | n_w==0 windows |
|---|---:|---:|---:|---:|
| start | 0.0921 | 0.0323 | 0.0686 | 0 |
| export | 0.1118 | 0.0243 | 0.0700 | 1958 |
| span | 0.0639 | 0.0317 | 0.0424 | 107 |

### rule = `start`

- MAE(A, flow), all devices (unweighted, go bar 0.10): **0.0921**
- MAE(A, packet): 0.0323
- Devices with >= 20 windows (13): MAE(A, flow) = 0.0686, MAE(A, packet) = 0.0179
- Universe windows with `n_w == 0`: T=1 min: 0, T=2 min: 0, T=5 min: 0, T=10 min: 0, T=30 min: 0, T=60 min: 0

| device | A vs flow | A vs packet |
|---|---:|---:|
| AmazonEcho | 0.0340 | 0.0232 |
| AwairAirQuality | 0.1212 | 0.0142 |
| BelkinWemoMotionSensor | 0.0636 | 0.0255 |
| BelkinWemoSwitch | 0.0716 | 0.0180 |
| HPPrinter | 0.0494 | 0.0110 |
| LiFXBulb | 0.0289 | 0.0146 |
| NestDropCam | 0.3560 | 0.0280 |
| NestProtect | 0.1229 | 0.1619 |
| NetatmoWeatherStation | 0.0790 | 0.0211 |
| NetatmoWelcome | 0.0624 | 0.0136 |
| PhilipsHue | 0.0446 | 0.0177 |
| SamsungCamera | 0.0545 | 0.0146 |
| SamsungSmartThings | 0.1390 | 0.0142 |
| TPLinkSmartPlug | 0.0510 | 0.0160 |
| TribySpeaker | 0.0923 | 0.0294 |
| WithingsSmartScale | 0.1026 | 0.0942 |

### rule = `export`

- MAE(A, flow), all devices (unweighted, go bar 0.10): **0.1118**
- MAE(A, packet): 0.0243
- Devices with >= 20 windows (13): MAE(A, flow) = 0.0700, MAE(A, packet) = 0.0169
- Universe windows with `n_w == 0`: T=1 min: 1078, T=2 min: 736, T=5 min: 100, T=10 min: 16, T=30 min: 14, T=60 min: 14

| device | A vs flow | A vs packet |
|---|---:|---:|
| AmazonEcho | 0.0289 | 0.0222 |
| AwairAirQuality | 0.1144 | 0.0131 |
| BelkinWemoMotionSensor | 0.0639 | 0.0253 |
| BelkinWemoSwitch | 0.0691 | 0.0180 |
| HPPrinter | 0.0502 | 0.0110 |
| LiFXBulb | 0.0316 | 0.0118 |
| NestDropCam | 0.3815 | 0.0390 |
| NestProtect | 0.2994 | 0.0633 |
| NetatmoWeatherStation | 0.1201 | 0.0188 |
| NetatmoWelcome | 0.0603 | 0.0145 |
| PhilipsHue | 0.0361 | 0.0174 |
| SamsungCamera | 0.0559 | 0.0148 |
| SamsungSmartThings | 0.1330 | 0.0137 |
| TPLinkSmartPlug | 0.0731 | 0.0118 |
| TribySpeaker | 0.0733 | 0.0271 |
| WithingsSmartScale | 0.1977 | 0.0667 |

### rule = `span`

- MAE(A, flow), all devices (unweighted, go bar 0.10): **0.0639**
- MAE(A, packet): 0.0317
- Devices with >= 20 windows (13): MAE(A, flow) = 0.0424, MAE(A, packet) = 0.0172
- Universe windows with `n_w == 0`: T=1 min: 107, T=2 min: 0, T=5 min: 0, T=10 min: 0, T=30 min: 0, T=60 min: 0

| device | A vs flow | A vs packet |
|---|---:|---:|
| AmazonEcho | 0.0158 | 0.0220 |
| AwairAirQuality | 0.0098 | 0.0090 |
| BelkinWemoMotionSensor | 0.0577 | 0.0254 |
| BelkinWemoSwitch | 0.0640 | 0.0181 |
| HPPrinter | 0.0464 | 0.0108 |
| LiFXBulb | 0.0180 | 0.0145 |
| NestDropCam | 0.2438 | 0.0280 |
| NestProtect | 0.1229 | 0.1619 |
| NetatmoWeatherStation | 0.0785 | 0.0222 |
| NetatmoWelcome | 0.0414 | 0.0141 |
| PhilipsHue | 0.0345 | 0.0158 |
| SamsungCamera | 0.0222 | 0.0148 |
| SamsungSmartThings | 0.0295 | 0.0141 |
| TPLinkSmartPlug | 0.0517 | 0.0158 |
| TribySpeaker | 0.0814 | 0.0275 |
| WithingsSmartScale | 0.1051 | 0.0927 |

## Export rule: shifted-window diagnostic (post hoc)

**Post hoc, not the pre-registered test.** An idle-expired flow is exported `idle` seconds after its last packet, so under the export rule window `w` is mainly fed by packets in `[w_start - idle, w_end - idle)`. `pred_A_shift` counts `n_w` over that shifted window (`idle = 120 s`, the rate-1 fixed idle timeout) and is compared with the REAL export-rule flow coverage, next to the unshifted `pred_A` (bars: the same 0.10 as P0-1).

| slice | MAE(A, flow) | MAE(A_shift, flow) |
|---|---:|---:|
| overall (device != ALL) | 0.1118 | 0.1157 |
| T = 1 min | 0.1687 | 0.1644 |
| T = 2 min | 0.1518 | 0.1772 |
| T = 5 min | 0.1156 | 0.1181 |
| T = 10 min | 0.0964 | 0.0962 |
| T = 30 min | 0.0712 | 0.0711 |
| T = 60 min | 0.0671 | 0.0671 |
| N = 10 | 0.1795 | 0.1859 |
| N = 100 | 0.0997 | 0.1043 |
| N = 1000 | 0.0562 | 0.0567 |

| device | MAE(A, flow) | MAE(A_shift, flow) |
|---|---:|---:|
| AmazonEcho | 0.0289 | 0.0292 |
| AwairAirQuality | 0.1144 | 0.1139 |
| BelkinWemoMotionSensor | 0.0639 | 0.0619 |
| BelkinWemoSwitch | 0.0691 | 0.0676 |
| HPPrinter | 0.0502 | 0.0490 |
| LiFXBulb | 0.0316 | 0.0337 |
| NestDropCam | 0.3815 | 0.3810 |
| NestProtect | 0.2994 | 0.3543 |
| NetatmoWeatherStation | 0.1201 | 0.1498 |
| NetatmoWelcome | 0.0603 | 0.0594 |
| PhilipsHue | 0.0361 | 0.0389 |
| SamsungCamera | 0.0559 | 0.0556 |
| SamsungSmartThings | 0.1330 | 0.1313 |
| TPLinkSmartPlug | 0.0731 | 0.0466 |
| TribySpeaker | 0.0733 | 0.0745 |
| WithingsSmartScale | 0.1977 | 0.2041 |

## T* (target = 0.9)

| device | N | method | T* (min) | flag |
|---|---|---|---|---|
| ALL | 10 | measured_bernoulli | 1.83 | reached |
| ALL | 10 | measured_flow | 5.78 | reached |
| ALL | 10 | measured_packet | 1.64 | reached |
| ALL | 10 | pred_A | 1.83 | reached |
| ALL | 10 | pred_B | 1.00 | <=1 |
| ALL | 100 | measured_bernoulli | 23.92 | reached |
| ALL | 100 | measured_flow | 34.76 | reached |
| ALL | 100 | measured_packet | 24.15 | reached |
| ALL | 100 | pred_A | 24.10 | reached |
| ALL | 100 | pred_B | 1.00 | <=1 |
| ALL | 1000 | measured_bernoulli | 198.14 | reached |
| ALL | 1000 | measured_flow | nan | not_reached |
| ALL | 1000 | measured_packet | nan | not_reached |
| ALL | 1000 | pred_A | nan | not_reached |
| ALL | 1000 | pred_B | 4.24 | closed |
| AmazonEcho | 10 | measured_bernoulli | 1.00 | <=1 |
| AmazonEcho | 10 | measured_flow | 2.02 | reached |
| AmazonEcho | 10 | measured_packet | 1.00 | <=1 |
| AmazonEcho | 10 | pred_A | 1.00 | <=1 |
| AmazonEcho | 10 | pred_B | 1.00 | <=1 |
| AmazonEcho | 100 | measured_bernoulli | 6.10 | reached |
| AmazonEcho | 100 | measured_flow | 6.31 | reached |
| AmazonEcho | 100 | measured_packet | 4.50 | reached |
| AmazonEcho | 100 | pred_A | 6.23 | reached |
| AmazonEcho | 100 | pred_B | 5.69 | closed |
| AmazonEcho | 1000 | measured_bernoulli | 53.48 | reached |
| AmazonEcho | 1000 | measured_flow | 70.56 | reached |
| AmazonEcho | 1000 | measured_packet | 57.91 | reached |
| AmazonEcho | 1000 | pred_A | 57.82 | reached |
| AmazonEcho | 1000 | pred_B | 56.91 | closed |
| AwairAirQuality | 10 | measured_bernoulli | 1.00 | <=1 |
| AwairAirQuality | 10 | measured_flow | 20.20 | reached |
| AwairAirQuality | 10 | measured_packet | 1.00 | <=1 |
| AwairAirQuality | 10 | pred_A | 1.00 | <=1 |
| AwairAirQuality | 10 | pred_B | 1.00 | <=1 |
| AwairAirQuality | 100 | measured_bernoulli | 8.28 | reached |
| AwairAirQuality | 100 | measured_flow | 9.40 | reached |
| AwairAirQuality | 100 | measured_packet | 9.31 | reached |
| AwairAirQuality | 100 | pred_A | 7.96 | reached |
| AwairAirQuality | 100 | pred_B | 8.28 | closed |
| AwairAirQuality | 1000 | measured_bernoulli | 87.60 | reached |
| AwairAirQuality | 1000 | measured_flow | 70.56 | reached |
| AwairAirQuality | 1000 | measured_packet | 73.26 | reached |
| AwairAirQuality | 1000 | pred_A | 84.06 | reached |
| AwairAirQuality | 1000 | pred_B | 82.84 | closed |
| BelkinWemoMotionSensor | 10 | measured_bernoulli | 1.38 | reached |
| BelkinWemoMotionSensor | 10 | measured_flow | 1.75 | reached |
| BelkinWemoMotionSensor | 10 | measured_packet | 1.34 | reached |
| BelkinWemoMotionSensor | 10 | pred_A | 1.40 | reached |
| BelkinWemoMotionSensor | 10 | pred_B | 1.00 | <=1 |
| BelkinWemoMotionSensor | 100 | measured_bernoulli | 2.99 | reached |
| BelkinWemoMotionSensor | 100 | measured_flow | 5.33 | reached |
| BelkinWemoMotionSensor | 100 | measured_packet | 2.34 | reached |
| BelkinWemoMotionSensor | 100 | pred_A | 3.26 | reached |
| BelkinWemoMotionSensor | 100 | pred_B | 2.81 | closed |
| BelkinWemoMotionSensor | 1000 | measured_bernoulli | 26.44 | reached |
| BelkinWemoMotionSensor | 1000 | measured_flow | 44.10 | reached |
| BelkinWemoMotionSensor | 1000 | measured_packet | 38.14 | reached |
| BelkinWemoMotionSensor | 1000 | pred_A | 28.87 | reached |
| BelkinWemoMotionSensor | 1000 | pred_B | 28.06 | closed |
| BelkinWemoSwitch | 10 | measured_bernoulli | 1.46 | reached |
| BelkinWemoSwitch | 10 | measured_flow | 1.95 | reached |
| BelkinWemoSwitch | 10 | measured_packet | 1.35 | reached |
| BelkinWemoSwitch | 10 | pred_A | 1.44 | reached |
| BelkinWemoSwitch | 10 | pred_B | 1.00 | <=1 |
| BelkinWemoSwitch | 100 | measured_bernoulli | 6.45 | reached |
| BelkinWemoSwitch | 100 | measured_flow | 9.61 | reached |
| BelkinWemoSwitch | 100 | measured_packet | 4.81 | reached |
| BelkinWemoSwitch | 100 | pred_A | 6.43 | reached |
| BelkinWemoSwitch | 100 | pred_B | 5.64 | closed |
| BelkinWemoSwitch | 1000 | measured_bernoulli | 74.99 | reached |
| BelkinWemoSwitch | 1000 | measured_flow | 98.11 | reached |
| BelkinWemoSwitch | 1000 | measured_packet | 66.85 | reached |
| BelkinWemoSwitch | 1000 | pred_A | 58.79 | reached |
| BelkinWemoSwitch | 1000 | pred_B | 56.44 | closed |
| HPPrinter | 10 | measured_bernoulli | 3.56 | reached |
| HPPrinter | 10 | measured_flow | 4.12 | reached |
| HPPrinter | 10 | measured_packet | 3.12 | reached |
| HPPrinter | 10 | pred_A | 3.38 | reached |
| HPPrinter | 10 | pred_B | 3.34 | closed |
| HPPrinter | 100 | measured_bernoulli | 37.24 | reached |
| HPPrinter | 100 | measured_flow | 44.10 | reached |
| HPPrinter | 100 | measured_packet | 36.53 | reached |
| HPPrinter | 100 | pred_A | 34.17 | reached |
| HPPrinter | 100 | pred_B | 33.42 | closed |
| HPPrinter | 1000 | measured_bernoulli | 233.19 | reached |
| HPPrinter | 1000 | measured_flow | nan | not_reached |
| HPPrinter | 1000 | measured_packet | nan | not_reached |
| HPPrinter | 1000 | pred_A | nan | not_reached |
| HPPrinter | 1000 | pred_B | 334.25 | closed |
| LiFXBulb | 10 | measured_bernoulli | 2.36 | reached |
| LiFXBulb | 10 | measured_flow | 5.21 | reached |
| LiFXBulb | 10 | measured_packet | 2.01 | reached |
| LiFXBulb | 10 | pred_A | 2.58 | reached |
| LiFXBulb | 10 | pred_B | 2.74 | closed |
| LiFXBulb | 100 | measured_bernoulli | 30.58 | reached |
| LiFXBulb | 100 | measured_flow | 32.74 | reached |
| LiFXBulb | 100 | measured_packet | 27.46 | reached |
| LiFXBulb | 100 | pred_A | 27.86 | reached |
| LiFXBulb | 100 | pred_B | 27.45 | closed |
| LiFXBulb | 1000 | measured_bernoulli | 171.45 | reached |
| LiFXBulb | 1000 | measured_flow | nan | not_reached |
| LiFXBulb | 1000 | measured_packet | 205.86 | reached |
| LiFXBulb | 1000 | pred_A | nan | not_reached |
| LiFXBulb | 1000 | pred_B | 274.46 | closed |
| NestDropCam | 10 | measured_bernoulli | 1.00 | <=1 |
| NestDropCam | 10 | measured_flow | nan | not_reached |
| NestDropCam | 10 | measured_packet | 1.00 | <=1 |
| NestDropCam | 10 | pred_A | 1.00 | <=1 |
| NestDropCam | 10 | pred_B | 1.00 | <=1 |
| NestDropCam | 100 | measured_bernoulli | 2.17 | reached |
| NestDropCam | 100 | measured_flow | 32.53 | reached |
| NestDropCam | 100 | measured_packet | 1.15 | reached |
| NestDropCam | 100 | pred_A | 1.76 | reached |
| NestDropCam | 100 | pred_B | 1.75 | closed |
| NestDropCam | 1000 | measured_bernoulli | 15.89 | reached |
| NestDropCam | 1000 | measured_flow | 21.69 | reached |
| NestDropCam | 1000 | measured_packet | 21.69 | reached |
| NestDropCam | 1000 | pred_A | 15.50 | reached |
| NestDropCam | 1000 | pred_B | 17.54 | closed |
| NestProtect | 10 | measured_bernoulli | 1.00 | <=1 |
| NestProtect | 10 | measured_flow | 1.00 | <=1 |
| NestProtect | 10 | measured_packet | 2.55 | reached |
| NestProtect | 10 | pred_A | 1.00 | <=1 |
| NestProtect | 10 | pred_B | 160.57 | closed |
| NestProtect | 100 | measured_bernoulli | nan | not_reached |
| NestProtect | 100 | measured_flow | 2.77 | reached |
| NestProtect | 100 | measured_packet | 2.55 | reached |
| NestProtect | 100 | pred_A | nan | not_reached |
| NestProtect | 100 | pred_B | 1605.68 | closed |
| NestProtect | 1000 | measured_bernoulli | nan | not_reached |
| NestProtect | 1000 | measured_flow | nan | not_reached |
| NestProtect | 1000 | measured_packet | nan | not_reached |
| NestProtect | 1000 | pred_A | nan | not_reached |
| NestProtect | 1000 | pred_B | 16056.77 | closed |
| NetatmoWeatherStation | 10 | measured_bernoulli | 1.00 | <=1 |
| NetatmoWeatherStation | 10 | measured_flow | 1.73 | reached |
| NetatmoWeatherStation | 10 | measured_packet | 1.00 | <=1 |
| NetatmoWeatherStation | 10 | pred_A | 1.00 | <=1 |
| NetatmoWeatherStation | 10 | pred_B | 2.20 | closed |
| NetatmoWeatherStation | 100 | measured_bernoulli | 23.16 | reached |
| NetatmoWeatherStation | 100 | measured_flow | 37.59 | reached |
| NetatmoWeatherStation | 100 | measured_packet | 18.53 | reached |
| NetatmoWeatherStation | 100 | pred_A | 23.95 | reached |
| NetatmoWeatherStation | 100 | pred_B | 22.00 | closed |
| NetatmoWeatherStation | 1000 | measured_bernoulli | 190.66 | reached |
| NetatmoWeatherStation | 1000 | measured_flow | nan | not_reached |
| NetatmoWeatherStation | 1000 | measured_packet | 130.14 | reached |
| NetatmoWeatherStation | 1000 | pred_A | 222.67 | reached |
| NetatmoWeatherStation | 1000 | pred_B | 219.98 | closed |
| NetatmoWelcome | 10 | measured_bernoulli | 1.19 | reached |
| NetatmoWelcome | 10 | measured_flow | 3.37 | reached |
| NetatmoWelcome | 10 | measured_packet | 1.12 | reached |
| NetatmoWelcome | 10 | pred_A | 1.22 | reached |
| NetatmoWelcome | 10 | pred_B | 1.00 | <=1 |
| NetatmoWelcome | 100 | measured_bernoulli | 12.69 | reached |
| NetatmoWelcome | 100 | measured_flow | 20.55 | reached |
| NetatmoWelcome | 100 | measured_packet | 12.94 | reached |
| NetatmoWelcome | 100 | pred_A | 12.57 | reached |
| NetatmoWelcome | 100 | pred_B | 4.40 | closed |
| NetatmoWelcome | 1000 | measured_bernoulli | 77.78 | reached |
| NetatmoWelcome | 1000 | measured_flow | 114.60 | reached |
| NetatmoWelcome | 1000 | measured_packet | 130.14 | reached |
| NetatmoWelcome | 1000 | pred_A | 118.67 | reached |
| NetatmoWelcome | 1000 | pred_B | 44.01 | closed |
| PhilipsHue | 10 | measured_bernoulli | 1.00 | <=1 |
| PhilipsHue | 10 | measured_flow | 1.07 | reached |
| PhilipsHue | 10 | measured_packet | 1.00 | <=1 |
| PhilipsHue | 10 | pred_A | 1.00 | <=1 |
| PhilipsHue | 10 | pred_B | 1.00 | <=1 |
| PhilipsHue | 100 | measured_bernoulli | 5.61 | reached |
| PhilipsHue | 100 | measured_flow | 6.94 | reached |
| PhilipsHue | 100 | measured_packet | 4.46 | reached |
| PhilipsHue | 100 | pred_A | 5.54 | reached |
| PhilipsHue | 100 | pred_B | 4.74 | closed |
| PhilipsHue | 1000 | measured_bernoulli | 53.48 | reached |
| PhilipsHue | 1000 | measured_flow | 65.07 | reached |
| PhilipsHue | 1000 | measured_packet | 61.41 | reached |
| PhilipsHue | 1000 | pred_A | 51.77 | reached |
| PhilipsHue | 1000 | pred_B | 47.36 | closed |
| SamsungCamera | 10 | measured_bernoulli | 1.00 | <=1 |
| SamsungCamera | 10 | measured_flow | 2.58 | reached |
| SamsungCamera | 10 | measured_packet | 1.00 | <=1 |
| SamsungCamera | 10 | pred_A | 1.00 | <=1 |
| SamsungCamera | 10 | pred_B | 1.00 | <=1 |
| SamsungCamera | 100 | measured_bernoulli | 6.50 | reached |
| SamsungCamera | 100 | measured_flow | 8.28 | reached |
| SamsungCamera | 100 | measured_packet | 6.93 | reached |
| SamsungCamera | 100 | pred_A | 6.46 | reached |
| SamsungCamera | 100 | pred_B | 6.20 | closed |
| SamsungCamera | 1000 | measured_bernoulli | 48.22 | reached |
| SamsungCamera | 1000 | measured_flow | 73.26 | reached |
| SamsungCamera | 1000 | measured_packet | 56.00 | reached |
| SamsungCamera | 1000 | pred_A | 63.55 | reached |
| SamsungCamera | 1000 | pred_B | 62.05 | closed |
| SamsungSmartThings | 10 | measured_bernoulli | 1.00 | <=1 |
| SamsungSmartThings | 10 | measured_flow | 17.10 | reached |
| SamsungSmartThings | 10 | measured_packet | 1.00 | <=1 |
| SamsungSmartThings | 10 | pred_A | 1.00 | <=1 |
| SamsungSmartThings | 10 | pred_B | 1.15 | closed |
| SamsungSmartThings | 100 | measured_bernoulli | 10.33 | reached |
| SamsungSmartThings | 100 | measured_flow | 15.29 | reached |
| SamsungSmartThings | 100 | measured_packet | 10.62 | reached |
| SamsungSmartThings | 100 | pred_A | 11.75 | reached |
| SamsungSmartThings | 100 | pred_B | 11.48 | closed |
| SamsungSmartThings | 1000 | measured_bernoulli | 114.60 | reached |
| SamsungSmartThings | 1000 | measured_flow | 99.82 | reached |
| SamsungSmartThings | 1000 | measured_packet | 112.36 | reached |
| SamsungSmartThings | 1000 | pred_A | 115.50 | reached |
| SamsungSmartThings | 1000 | pred_B | 114.80 | closed |
| TPLinkSmartPlug | 10 | measured_bernoulli | 13.24 | reached |
| TPLinkSmartPlug | 10 | measured_flow | 19.28 | reached |
| TPLinkSmartPlug | 10 | measured_packet | 13.14 | reached |
| TPLinkSmartPlug | 10 | pred_A | 13.54 | reached |
| TPLinkSmartPlug | 10 | pred_B | 11.71 | closed |
| TPLinkSmartPlug | 100 | measured_bernoulli | 82.99 | reached |
| TPLinkSmartPlug | 100 | measured_flow | 213.91 | reached |
| TPLinkSmartPlug | 100 | measured_packet | 103.65 | reached |
| TPLinkSmartPlug | 100 | pred_A | 117.68 | reached |
| TPLinkSmartPlug | 100 | pred_B | 117.14 | closed |
| TPLinkSmartPlug | 1000 | measured_bernoulli | nan | not_reached |
| TPLinkSmartPlug | 1000 | measured_flow | nan | not_reached |
| TPLinkSmartPlug | 1000 | measured_packet | nan | not_reached |
| TPLinkSmartPlug | 1000 | pred_A | nan | not_reached |
| TPLinkSmartPlug | 1000 | pred_B | 1171.43 | closed |
| TribySpeaker | 10 | measured_bernoulli | 2.80 | reached |
| TribySpeaker | 10 | measured_flow | 6.29 | reached |
| TribySpeaker | 10 | measured_packet | 2.56 | reached |
| TribySpeaker | 10 | pred_A | 2.86 | reached |
| TribySpeaker | 10 | pred_B | 3.11 | closed |
| TribySpeaker | 100 | measured_bernoulli | 26.56 | reached |
| TribySpeaker | 100 | measured_flow | 70.56 | reached |
| TribySpeaker | 100 | measured_packet | 38.14 | reached |
| TribySpeaker | 100 | pred_A | 32.19 | reached |
| TribySpeaker | 100 | pred_B | 31.09 | closed |
| TribySpeaker | 1000 | measured_bernoulli | nan | not_reached |
| TribySpeaker | 1000 | measured_flow | nan | not_reached |
| TribySpeaker | 1000 | measured_packet | nan | not_reached |
| TribySpeaker | 1000 | pred_A | nan | not_reached |
| TribySpeaker | 1000 | pred_B | 310.88 | closed |
| WithingsSmartScale | 10 | measured_bernoulli | 4.08 | reached |
| WithingsSmartScale | 10 | measured_flow | 4.08 | reached |
| WithingsSmartScale | 10 | measured_packet | 4.08 | reached |
| WithingsSmartScale | 10 | pred_A | 3.54 | reached |
| WithingsSmartScale | 10 | pred_B | 135.61 | closed |
| WithingsSmartScale | 100 | measured_bernoulli | nan | not_reached |
| WithingsSmartScale | 100 | measured_flow | nan | not_reached |
| WithingsSmartScale | 100 | measured_packet | nan | not_reached |
| WithingsSmartScale | 100 | pred_A | nan | not_reached |
| WithingsSmartScale | 100 | pred_B | 1356.12 | closed |
| WithingsSmartScale | 1000 | measured_bernoulli | nan | not_reached |
| WithingsSmartScale | 1000 | measured_flow | nan | not_reached |
| WithingsSmartScale | 1000 | measured_packet | nan | not_reached |
| WithingsSmartScale | 1000 | pred_A | nan | not_reached |
| WithingsSmartScale | 1000 | pred_B | 13561.24 | closed |
