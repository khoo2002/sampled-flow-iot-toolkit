# Long-horizon sampling sanity report

## Method

The sampler and the exporter are unchanged from Round 1. Sampling is systematic count-based 1-in-N on the merged daily stream: packet ``i`` (0-based within the day) is kept iff ``i % N == offset`` (offset 0 here), so rate 1 keeps everything. The sampled packets are aggregated with NFStream using the same settings (statistical_analysis=True, splt_analysis=0, n_dissections=20, idle_timeout=120 s, active_timeout=1800 s, accounting_mode=1, decode_tunnels=True, n_meters=0). Timeouts are deliberately NOT rescaled with N: heavier sampling can split long flows, so per-device counts are not necessarily monotonic even when the total is.

## Periods

| period | start | end | days |
|---|---|---|---:|
| train | 2016-11-01 | 2016-11-30 | 30 |
| test_p1 | 2016-12-24 | 2016-12-30 | 7 |
| test_p2 | 2017-01-22 | 2017-01-28 | 7 |
| test_p4 | 2017-03-22 | 2017-03-28 | 7 |
| test_latest | 2017-04-07 | 2017-04-13 | 7 |

## Total flows per period and rate

| period | days | rate1 | rate10 | rate100 | rate1000 |
|---|---:|---:|---:|---:|---:|
| train | 30 | 890095 | 409225 | 84930 | 14013 |
| test_p1 | 7 | 151424 | 68609 | 16167 | 2194 |
| test_p2 | 7 | 263932 | 196065 | 44419 | 5046 |
| test_p4 | 7 | 183654 | 83572 | 19951 | 3018 |
| test_latest | 7 | 201069 | 109353 | 23662 | 3105 |

## Monotonic decrease with N

Total flows decrease monotonically with N on every day: yes.

Days that violate it: none

## Appendix: total flows per day and rate

| period | day | rate1 | rate10 | rate100 | rate1000 |
|---|---|---:|---:|---:|---:|
| train | 2016-11-01 | 30067 | 12618 | 2431 | 405 |
| train | 2016-11-02 | 16200 | 6941 | 1320 | 224 |
| train | 2016-11-03 | 13807 | 5813 | 1141 | 189 |
| train | 2016-11-04 | 29378 | 12664 | 2422 | 420 |
| train | 2016-11-05 | 29519 | 12524 | 2435 | 413 |
| train | 2016-11-06 | 30017 | 12742 | 2442 | 410 |
| train | 2016-11-07 | 29114 | 12234 | 2388 | 402 |
| train | 2016-11-08 | 29615 | 12311 | 2337 | 411 |
| train | 2016-11-09 | 31047 | 12774 | 2543 | 428 |
| train | 2016-11-10 | 29758 | 12554 | 2542 | 438 |
| train | 2016-11-11 | 29783 | 12620 | 2661 | 435 |
| train | 2016-11-12 | 30216 | 12496 | 2566 | 441 |
| train | 2016-11-13 | 19579 | 7613 | 1580 | 334 |
| train | 2016-11-14 | 19098 | 8301 | 1686 | 345 |
| train | 2016-11-15 | 40635 | 20273 | 3754 | 573 |
| train | 2016-11-16 | 19131 | 9132 | 1865 | 301 |
| train | 2016-11-17 | 15103 | 7409 | 1456 | 234 |
| train | 2016-11-18 | 34723 | 17139 | 3455 | 557 |
| train | 2016-11-19 | 33901 | 16435 | 3240 | 516 |
| train | 2016-11-20 | 33329 | 16289 | 3158 | 486 |
| train | 2016-11-21 | 34466 | 16876 | 3449 | 555 |
| train | 2016-11-22 | 46774 | 25135 | 5682 | 926 |
| train | 2016-11-23 | 37022 | 18600 | 3917 | 598 |
| train | 2016-11-24 | 37831 | 18839 | 4023 | 613 |
| train | 2016-11-25 | 37089 | 18383 | 3982 | 585 |
| train | 2016-11-26 | 36465 | 17615 | 3870 | 566 |
| train | 2016-11-27 | 38635 | 18820 | 4115 | 619 |
| train | 2016-11-28 | 34110 | 14578 | 3679 | 630 |
| train | 2016-11-29 | 24261 | 10941 | 2784 | 523 |
| train | 2016-11-30 | 19422 | 8556 | 2007 | 436 |
| test_p1 | 2016-12-24 | 9741 | 4685 | 1122 | 150 |
| test_p1 | 2016-12-25 | 21800 | 10323 | 2461 | 334 |
| test_p1 | 2016-12-26 | 22385 | 10406 | 2432 | 336 |
| test_p1 | 2016-12-27 | 23178 | 10605 | 2500 | 336 |
| test_p1 | 2016-12-28 | 24657 | 10818 | 2621 | 342 |
| test_p1 | 2016-12-29 | 24352 | 10753 | 2504 | 352 |
| test_p1 | 2016-12-30 | 25311 | 11019 | 2527 | 344 |
| test_p2 | 2017-01-22 | 39948 | 29924 | 6806 | 754 |
| test_p2 | 2017-01-23 | 40364 | 30211 | 6914 | 804 |
| test_p2 | 2017-01-24 | 40425 | 29896 | 6765 | 781 |
| test_p2 | 2017-01-25 | 40629 | 30184 | 6896 | 785 |
| test_p2 | 2017-01-26 | 40063 | 29678 | 6683 | 748 |
| test_p2 | 2017-01-27 | 40762 | 30028 | 6725 | 758 |
| test_p2 | 2017-01-28 | 21741 | 16144 | 3630 | 416 |
| test_p4 | 2017-03-22 | 31181 | 13474 | 3396 | 523 |
| test_p4 | 2017-03-23 | 34748 | 15700 | 4433 | 778 |
| test_p4 | 2017-03-24 | 26480 | 10941 | 2809 | 422 |
| test_p4 | 2017-03-25 | 19927 | 7708 | 1974 | 271 |
| test_p4 | 2017-03-26 | 17932 | 7125 | 1653 | 231 |
| test_p4 | 2017-03-27 | 23191 | 11551 | 2288 | 321 |
| test_p4 | 2017-03-28 | 30195 | 17073 | 3398 | 472 |
| test_latest | 2017-04-07 | 25143 | 11910 | 2877 | 412 |
| test_latest | 2017-04-08 | 32196 | 17525 | 3776 | 462 |
| test_latest | 2017-04-09 | 30734 | 17209 | 3696 | 470 |
| test_latest | 2017-04-10 | 32658 | 17758 | 3768 | 489 |
| test_latest | 2017-04-11 | 31275 | 17469 | 3690 | 499 |
| test_latest | 2017-04-12 | 31099 | 17396 | 3735 | 484 |
| test_latest | 2017-04-13 | 17964 | 10086 | 2120 | 289 |

## Per-device flows per period

### train (2016-11-01 .. 2016-11-30)

| device | rate1 | rate10 | rate100 | rate1000 |
|---|---:||---:||---:||---:|
| AmazonEcho | 113815 | 73489 | 12543 | 1269 |
| AwairAirQuality | 4357 | 2161 | 4205 | 647 |
| BelkinWemoMotionSensor | 241617 | 101361 | 14536 | 1520 |
| BelkinWemoSwitch | 97736 | 57186 | 8574 | 909 |
| CanaryCamera | 1784 | 2235 | 756 | 137 |
| HPPrinter | 143002 | 21396 | 2388 | 242 |
| LiFXBulb | 30316 | 13525 | 2408 | 283 |
| NestDropCam | 1646 | 1433 | 3456 | 4639 |
| NestProtect | 356 | 183 | 48 | 7 |
| NetatmoWeatherStation | 16381 | 11842 | 2013 | 237 |
| NetatmoWelcome | 74836 | 28408 | 8773 | 1190 |
| PhilipsHue | 24261 | 36662 | 6420 | 687 |
| PixStarPhotoFrame | 4158 | 1402 | 212 | 16 |
| SamsungCamera | 100393 | 38251 | 9927 | 1115 |
| SamsungSmartThings | 9842 | 3986 | 5134 | 702 |
| TPLinkSmartPlug | 5942 | 2055 | 243 | 31 |
| TribySpeaker | 13762 | 10069 | 1445 | 143 |
| WithingsSleepSensor | 5425 | 3241 | 1754 | 229 |
| WithingsSmartScale | 252 | 89 | 44 | 6 |
| iHome | 214 | 251 | 51 | 4 |

### test_p1 (2016-12-24 .. 2016-12-30)

| device | rate1 | rate10 | rate100 | rate1000 |
|---|---:||---:||---:||---:|
| AugustDoorBell | 31505 | 19599 | 3720 | 374 |
| BelkinWemoSwitch | 17085 | 4574 | 760 | 91 |
| HPPrinter | 32157 | 4584 | 515 | 54 |
| NestDropCam | 347 | 319 | 1475 | 674 |
| NestProtect | 82 | 42 | 9 | 0 |
| NetatmoWeatherStation | 3843 | 2734 | 449 | 49 |
| NetatmoWelcome | 28969 | 6619 | 1120 | 113 |
| SamsungSmartThings | 2295 | 953 | 1132 | 149 |
| WithingsSleepSensor | 3741 | 2808 | 906 | 113 |
| WithingsSmartScale | 59 | 22 | 9 | 0 |
| iHome | 31341 | 26355 | 6072 | 577 |

### test_p2 (2017-01-22 .. 2017-01-28)

| device | rate1 | rate10 | rate100 | rate1000 |
|---|---:||---:||---:||---:|
| AugustDoorBell | 161688 | 147142 | 35031 | 3488 |
| BelkinWemoMotionSensor | 51617 | 21062 | 3544 | 355 |
| BelkinWemoSwitch | 24751 | 15473 | 2280 | 254 |
| NestDropCam | 376 | 333 | 1336 | 704 |
| NestProtect | 81 | 39 | 11 | 2 |
| NetatmoWeatherStation | 3776 | 2768 | 447 | 38 |
| NetatmoWelcome | 16078 | 5180 | 1051 | 116 |
| TribySpeaker | 5508 | 4044 | 706 | 86 |
| WithingsSmartScale | 57 | 24 | 13 | 3 |

### test_p4 (2017-03-22 .. 2017-03-28)

| device | rate1 | rate10 | rate100 | rate1000 |
|---|---:||---:||---:||---:|
| AmazonEcho | 9598 | 5915 | 1088 | 131 |
| AugustDoorBell | 59427 | 31364 | 5954 | 617 |
| BelkinWemoSwitch | 2644 | 1579 | 233 | 19 |
| BlipCareBPMeter | 4 | 3 | 1 | 0 |
| HPPrinter | 26563 | 3089 | 360 | 32 |
| HelloBarbie | 53 | 48 | 14 | 3 |
| LiFXBulb | 7016 | 3095 | 995 | 357 |
| NestDropCam | 422 | 376 | 1475 | 721 |
| NestProtect | 95 | 46 | 15 | 3 |
| NetatmoWeatherStation | 4966 | 1917 | 274 | 25 |
| NetatmoWelcome | 15026 | 6256 | 2095 | 256 |
| PhilipsHue | 30096 | 18577 | 3139 | 332 |
| RingDoorBell | 292 | 122 | 36 | 8 |
| SamsungCamera | 13687 | 4287 | 2755 | 317 |
| SamsungSmartThings | 612 | 222 | 240 | 41 |
| TPLinkCamera | 8868 | 4221 | 515 | 46 |
| TribySpeaker | 2447 | 1062 | 170 | 24 |
| WithingsSleepSensor | 1785 | 1374 | 585 | 85 |
| WithingsSmartScale | 53 | 19 | 7 | 1 |

### test_latest (2017-04-07 .. 2017-04-13)

| device | rate1 | rate10 | rate100 | rate1000 |
|---|---:||---:||---:||---:|
| AugustDoorBell | 56361 | 29149 | 5446 | 554 |
| BlipCareBPMeter | 18 | 7 | 3 | 0 |
| HPPrinter | 24809 | 2751 | 276 | 31 |
| HelloBarbie | 29 | 6 | 2 | 1 |
| LiFXBulb | 7622 | 3364 | 550 | 64 |
| NestDropCam | 341 | 329 | 1504 | 569 |
| NestProtect | 84 | 42 | 10 | 2 |
| NetatmoWeatherStation | 4668 | 1779 | 276 | 30 |
| PhilipsHue | 76803 | 59966 | 9345 | 936 |
| RingDoorBell | 364 | 117 | 24 | 7 |
| SamsungCamera | 12808 | 5252 | 3641 | 421 |
| SamsungSmartThings | 8223 | 2288 | 2043 | 426 |
| TPLinkCamera | 8533 | 4077 | 505 | 63 |
| TribySpeaker | 348 | 209 | 27 | 1 |
| WithingsSmartScale | 58 | 17 | 10 | 0 |

## Devices present at 1:1 in a period but with zero flows at rate N

A device is listed for a rate when it has at least one flow at 1:1 in that period but no flows at all at that heavier rate.

| period | rate | devices present at 1:1 but with zero flows |
|---|---:|---|
| train | 1:10 | none |
| train | 1:100 | none |
| train | 1:1000 | none |
| test_p1 | 1:10 | none |
| test_p1 | 1:100 | none |
| test_p1 | 1:1000 | NestProtect, WithingsSmartScale |
| test_p2 | 1:10 | none |
| test_p2 | 1:100 | none |
| test_p2 | 1:1000 | none |
| test_p4 | 1:10 | none |
| test_p4 | 1:100 | none |
| test_p4 | 1:1000 | BlipCareBPMeter |
| test_latest | 1:10 | none |
| test_latest | 1:100 | none |
| test_latest | 1:1000 | BlipCareBPMeter, WithingsSmartScale |

## Export seconds per job (sum per rate)

Summed ``seconds`` column of the export log in the long-horizon flow directory.

| rate | jobs | total seconds |
|---:|---:|---:|
| 1 | 58 | 7696.6 |
| 10 | 58 | 5735.0 |
| 100 | 58 | 5470.2 |
| 1000 | 58 | 5490.3 |

Generated: 2026-10-06
