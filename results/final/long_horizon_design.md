# Long-horizon design (Task G part 1)

## Method

- Presence: a device is present on a day when it sent at least 100 packets (days before 2016-09-22 are dropped as bogus timestamps).
- Training devices: present on at least 20 days of the training month.
- Test week: 7 consecutive days; a device counts as present in the week when it is present on at least 5 of those days.
- Nominal week: training-month start + k months + 14 days, searched within +/- 21 days; the latest week must start within 30 days of the last capture day.
- Joint search: one candidate per horizon; combinations with overlapping weeks are rejected; we maximise the devices present in the training month AND in every test week (ties: smaller total distance from the nominal dates). The top 5 weeks per horizon feed the search.

## Training month 2016-10

Training devices (14): AmazonEcho, BelkinWemoMotionSensor, BelkinWemoSwitch, HPPrinter, LiFXBulb, NestDropCam, NestProtectSmokeAlarm, NetatmoWeatherStation, NetatmoWelcome, SamsungCamera, SamsungSmartThings, TribySpeaker, WithingsSleepSensor, WithingsSmartScale.

| horizon | nominal start | chosen week | offset (days) | devices in train ∩ week | best-alone count |
|---|---|---|---:|---:|---:|
| +1 | 2016-11-15 | 2016-11-20..2016-11-26 | +5 | 14 | 14 |
| +2 | 2016-12-15 | 2016-11-30..2016-12-06 | -15 | 12 | 14 |
| +4 | 2017-02-15 | 2017-02-09..2017-02-15 | -6 | 6 | 6 |
| latest | 2017-04-07 | 2017-03-20..2017-03-26 | -18 | 11 | 11 |

Surviving devices (5): HPPrinter, NestDropCam, NetatmoWeatherStation, NetatmoWelcome, WithingsSmartScale.

**Drop one horizon** — survivors if that horizon is left out of the joint search:

| dropped horizon | survivors | devices |
|---|---:|---|
| +1 | 6 | HPPrinter, NestDropCam, NetatmoWeatherStation, NetatmoWelcome, SamsungCamera, WithingsSmartScale |
| +2 | 6 | HPPrinter, NestDropCam, NetatmoWeatherStation, NetatmoWelcome, SamsungCamera, WithingsSmartScale |
| +4 | 10 | AmazonEcho, HPPrinter, LiFXBulb, NestDropCam, NestProtectSmokeAlarm, NetatmoWeatherStation, NetatmoWelcome, TribySpeaker, WithingsSleepSensor, WithingsSmartScale |
| latest | 5 | HPPrinter, NestDropCam, NetatmoWeatherStation, NetatmoWelcome, WithingsSmartScale |

## Training month 2016-11

Training devices (14): AmazonEcho, AwairAirQuality, BelkinWemoMotionSensor, BelkinWemoSwitch, HPPrinter, LiFXBulb, NestDropCam, NestProtectSmokeAlarm, NetatmoWeatherStation, NetatmoWelcome, SamsungCamera, SamsungSmartThings, TribySpeaker, WithingsSmartScale.

| horizon | nominal start | chosen week | offset (days) | devices in train ∩ week | best-alone count |
|---|---|---|---:|---:|---:|
| +1 | 2016-12-15 | 2016-12-23..2016-12-29 | +8 | 8 | 8 |
| +2 | 2017-01-15 | 2017-01-16..2017-01-22 | +1 | 8 | 8 |
| +4 | 2017-03-15 | 2017-03-13..2017-03-19 | -2 | 9 | 10 |
| latest | 2017-04-07 | 2017-03-20..2017-03-26 | -18 | 10 | 10 |

Surviving devices (5): NestDropCam, NestProtectSmokeAlarm, NetatmoWeatherStation, NetatmoWelcome, WithingsSmartScale.

**Drop one horizon** — survivors if that horizon is left out of the joint search:

| dropped horizon | survivors | devices |
|---|---:|---|
| +1 | 6 | NestDropCam, NestProtectSmokeAlarm, NetatmoWeatherStation, NetatmoWelcome, TribySpeaker, WithingsSmartScale |
| +2 | 6 | HPPrinter, NestDropCam, NestProtectSmokeAlarm, NetatmoWeatherStation, NetatmoWelcome, WithingsSmartScale |
| +4 | 5 | NestDropCam, NestProtectSmokeAlarm, NetatmoWeatherStation, NetatmoWelcome, WithingsSmartScale |
| latest | 5 | NestDropCam, NestProtectSmokeAlarm, NetatmoWeatherStation, NetatmoWelcome, WithingsSmartScale |

## Recommendation

Train on **2016-11** and test on the four weeks below; this keeps the most devices through every test week (5 survivors; ties are broken in favour of 2016-11 because it contains the Round 1 week).

| horizon | week | nominal start | offset (days) |
|---|---|---|---:|
| +1 | 2016-12-23..2016-12-29 | 2016-12-15 | +8 |
| +2 | 2017-01-16..2017-01-22 | 2017-01-15 | +1 |
| +4 | 2017-03-13..2017-03-19 | 2017-03-15 | -2 |
| latest | 2017-03-20..2017-03-26 | 2017-04-07 | -18 |

Days that would be extracted: 30 (training month) + 4 x 7 (test weeks) = **58** calendar days.

### Recommended design: per-device presence

| device | train days present | +1 | +2 | +4 | latest |
|---|---:|---:|---:|---:|---:|
| NestDropCam | 30 | 6/7 | 7/7 | 7/7 | 7/7 |
| NestProtectSmokeAlarm | 28 | 5/7 | 7/7 | 7/7 | 7/7 |
| NetatmoWeatherStation | 30 | 6/7 | 7/7 | 7/7 | 7/7 |
| NetatmoWelcome | 30 | 6/7 | 7/7 | 6/7 | 7/7 |
| WithingsSmartScale | 30 | 6/7 | 7/7 | 7/7 | 7/7 |

## Chosen design (owner-approved 2026-10-03)

Test devices are present on at least 5 days of their week (availability) and are in the training-month device list.  Device names are the flow labels from devices.csv: the pcap member name ``NestProtectSmokeAlarm`` maps to the flow label ``NestProtect`` (the two are joined on the MAC address).

Training month 2016-11 devices (14): AmazonEcho, AwairAirQuality, BelkinWemoMotionSensor, BelkinWemoSwitch, HPPrinter, LiFXBulb, NestDropCam, NestProtect, NetatmoWeatherStation, NetatmoWelcome, SamsungCamera, SamsungSmartThings, TribySpeaker, WithingsSmartScale.

| period | week | devices | count |
|---|---|---|---:|
| test_p1 | 2016-12-24..2016-12-30 | BelkinWemoSwitch, HPPrinter, NestDropCam, NestProtect, NetatmoWeatherStation, NetatmoWelcome, SamsungSmartThings, WithingsSmartScale | 8 |
| test_p2 | 2017-01-22..2017-01-28 | BelkinWemoMotionSensor, BelkinWemoSwitch, NestDropCam, NestProtect, NetatmoWeatherStation, NetatmoWelcome, TribySpeaker, WithingsSmartScale | 8 |
| test_p4 | 2017-03-22..2017-03-28 | HPPrinter, LiFXBulb, NestDropCam, NestProtect, NetatmoWeatherStation, NetatmoWelcome, SamsungCamera, WithingsSmartScale | 8 |
| test_latest | 2017-04-07..2017-04-13 | HPPrinter, LiFXBulb, NestDropCam, NestProtect, NetatmoWeatherStation, SamsungCamera, SamsungSmartThings, WithingsSmartScale | 8 |

Core set (present in every test week, 4 devices): NestDropCam, NestProtect, NetatmoWeatherStation, WithingsSmartScale.

Generated: 2026-10-03
