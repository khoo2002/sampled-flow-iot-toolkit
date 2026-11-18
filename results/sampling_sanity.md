# Sampling sanity report

## Method

Task C needs inter-arrival statistics, TCP flag counts and DNS/TLS server names; NFStream computes all of them, while softflowd's NetFlow export does not. Sampling is systematic count-based 1-in-N on the merged daily stream, which is what routers do for sampled NetFlow/IPFIX: packet ``i`` (0-based within the day) is kept iff ``i % N == offset``. Rate 1 keeps everything. The sampled packets are written to a temporary classic pcap, aggregated with NFStream (statistical_analysis=True, splt_analysis=0, n_dissections=20, idle_timeout=120, active_timeout=1800, accounting_mode=1, decode_tunnels=True, n_meters=0) and the temporary file is deleted. Timeouts are deliberately NOT rescaled with N; this is a modelling choice we may revisit.

## Total flows per day and rate

| day | rate1 | rate10 | rate100 | rate1000 |
|---|---:|---:|---:|---:|
| 2016-11-18 | 34723 | 17139 | 3455 | 557 |
| 2016-11-19 | 33901 | 16435 | 3240 | 516 |
| 2016-11-20 | 33329 | 16289 | 3158 | 486 |
| 2016-11-21 | 34466 | 16876 | 3449 | 555 |
| 2016-11-22 | 46774 | 25135 | 5682 | 926 |
| 2016-11-23 | 37022 | 18600 | 3917 | 598 |
| 2016-11-24 | 37831 | 18839 | 4023 | 613 |

monotonic decrease with N on every day: yes

## Per-device flows for 2016-11-18

| device | rate1 | rate10 | rate100 | rate1000 |
|---|---:|---:|---:|---:|
| AmazonEcho | 4463 | 2834 | 481 | 52 |
| AugustDoorBell | 0 | 0 | 0 | 0 |
| AwairAirQuality | 346 | 170 | 252 | 36 |
| BelkinCamera | 0 | 0 | 0 | 0 |
| BelkinWemoMotionSensor | 11413 | 5012 | 721 | 69 |
| BelkinWemoSwitch | 3619 | 2263 | 339 | 31 |
| BlipCareBPMeter | 0 | 0 | 0 | 0 |
| CanaryCamera | 0 | 0 | 0 | 0 |
| HPPrinter | 5003 | 715 | 93 | 13 |
| HelloBarbie | 0 | 0 | 0 | 0 |
| LiFXBulb | 1102 | 498 | 86 | 9 |
| NestDropCam | 52 | 50 | 104 | 182 |
| NestProtect | 12 | 6 | 1 | 1 |
| NetatmoWeatherStation | 581 | 439 | 79 | 7 |
| NetatmoWelcome | 2297 | 858 | 248 | 36 |
| PhilipsHue | 1375 | 2454 | 440 | 46 |
| PixStarPhotoFrame | 0 | 0 | 0 | 0 |
| RingDoorBell | 0 | 0 | 0 | 0 |
| SamsungCamera | 3131 | 1112 | 354 | 42 |
| SamsungSmartThings | 349 | 135 | 171 | 17 |
| TPLinkCamera | 0 | 0 | 0 | 0 |
| TPLinkSmartPlug | 449 | 175 | 21 | 5 |
| TribySpeaker | 521 | 416 | 63 | 10 |
| WithingsBabyMonitor | 0 | 0 | 0 | 0 |
| WithingsSleepSensor | 0 | 0 | 0 | 0 |
| WithingsSmartScale | 10 | 2 | 2 | 1 |
| iHome | 0 | 0 | 0 | 0 |
| packets_kept | 628211 | 62822 | 6283 | 629 |

### Why some devices get more flows under heavier sampling

Devices with this pattern on this day: AwairAirQuality, NestDropCam, PhilipsHue, SamsungSmartThings.

Sampling removes packets from inside long flows. When the gap between two kept packets exceeds the 120 s idle timeout, one long flow is split into several short ones. Example: NestDropCam has a few 30-minute video flows at 1:1, but at 1:1000 almost every kept packet becomes its own one-packet flow. Because the timeouts are not rescaled with N, per-device flow counts are not monotonic even though the total is.

## Devices with zero flows at 1:1000 (2016-11-18)

- No traffic in the capture on this day: AugustDoorBell, BelkinCamera, BlipCareBPMeter, CanaryCamera, HelloBarbie, PixStarPhotoFrame, RingDoorBell, TPLinkCamera, WithingsBabyMonitor, WithingsSleepSensor, iHome
- Present at 1:1 but lost to sampling: none

## Labelling note: flows between two IoT devices

On 2016-11-18 at 1:1, 8352 of 34723 flows have an IoT device at BOTH ends (mostly Belkin WeMo devices talking to each other, to the Philips Hue bridge and to the Samsung camera over UPnP/HTTP and SSDP). These flows are labelled with the initiating (source) device. This is a modelling choice to revisit in Task D (alternatives: drop them, or keep one copy per device).

## softflowd cross-check

| tool | flows at 1:1 | flows at 1:100 | share of flows kept |
|---|---:|---:|---:|
| softflowd | 26306 | 2367 | 9.0% |
| NFStream (ours) | 34723 | 3455 | 10.0% |

The absolute counts differ because the two exporters define flows differently (softflowd uses separate TCP/UDP/ICMP timeouts and its own expiry rules; NFStream uses one idle timeout of 120 s for all protocols). What the cross-check supports is that sampling shrinks the flow count by a similar factor in both tools, i.e. our Python sampler behaves like a real sampled exporter. It does NOT show that the absolute flow counts agree. Note: softflowd sends its records to nfcapd over localhost UDP; without nfcapd's large receive buffer (-B) some datagrams were dropped at 1:1 and the count changed between runs. With -B it is repeatable.

Generated: 2026-10-02
