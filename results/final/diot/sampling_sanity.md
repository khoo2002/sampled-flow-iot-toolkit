# Sampling sanity report

## Method

Task C needs inter-arrival statistics, TCP flag counts and DNS/TLS server names; NFStream computes all of them, while softflowd's NetFlow export does not. Sampling is systematic count-based 1-in-N on the merged daily stream, which is what routers do for sampled NetFlow/IPFIX: packet ``i`` (0-based within the day) is kept iff ``i % N == offset``. Rate 1 keeps everything. The sampled packets are written to a temporary classic pcap, aggregated with NFStream (statistical_analysis=True, splt_analysis=0, n_dissections=20, idle_timeout=120, active_timeout=1800, accounting_mode=1, decode_tunnels=True, n_meters=0) and the temporary file is deleted. Timeouts are deliberately NOT rescaled with N; this is a modelling choice we may revisit.

## Total flows per day and rate

| day | rate1 | rate10 | rate100 | rate1000 |
|---|---:|---:|---:|---:|
| 2023-07-26 | 23266 | 9872 | 2581 | 291 |
| 2023-07-27 | 22654 | 9528 | 2478 | 284 |
| 2023-07-28 | 22563 | 9419 | 2438 | 274 |
| 2023-07-29 | 22623 | 9604 | 2472 | 279 |
| 2023-07-30 | 22799 | 9536 | 2473 | 275 |
| 2023-07-31 | 22962 | 9796 | 2498 | 286 |
| 2023-08-01 | 22259 | 7977 | 1835 | 207 |

monotonic decrease with N on every day: yes

## Per-device flows for 2023-07-26

| device | rate1 | rate10 | rate100 | rate1000 |
|---|---:|---:|---:|---:|
| AeotecSmartHub | 0 | 0 | 0 | 0 |
| EchoDot4 | 2927 | 2591 | 639 | 79 |
| EchoShow8 | 5006 | 2543 | 660 | 67 |
| EzvizCamera | 0 | 0 | 0 | 0 |
| GalaxyWatch5Pro | 0 | 0 | 0 | 0 |
| HPEnvyPrinter | 11585 | 1162 | 126 | 14 |
| NestProtect | 0 | 0 | 0 | 0 |
| NetatmoIndoorCamera | 1122 | 807 | 185 | 20 |
| NetatmoWeatherStation | 57 | 253 | 40 | 9 |
| PerfkMotionSensor | 38 | 19 | 4 | 1 |
| PixStarPhotoFrame | 178 | 228 | 32 | 1 |
| RingDoorbell | 334 | 102 | 20 | 1 |
| SamsungPanTiltCamera | 193 | 421 | 345 | 40 |
| SamsungSmartMonitorM80B | 822 | 436 | 140 | 16 |
| TapoPanTiltCamera | 392 | 311 | 35 | 1 |
| TopersunSmartPlug | 612 | 999 | 355 | 42 |
| TuyaDoorbell | 0 | 0 | 0 | 0 |
| WithingsBodyPlus | 0 | 0 | 0 | 0 |
| WithingsConnectBP | 0 | 0 | 0 | 0 |
| packets_kept | 313707 | 31371 | 3138 | 314 |

### Why some devices get more flows under heavier sampling

Devices with this pattern on this day: NetatmoWeatherStation, PixStarPhotoFrame, SamsungPanTiltCamera, TopersunSmartPlug.

Sampling removes packets from inside long flows. When the gap between two kept packets exceeds the 120 s idle timeout, one long flow is split into several short ones. Example: NestDropCam has a few 30-minute video flows at 1:1, but at 1:1000 almost every kept packet becomes its own one-packet flow. Because the timeouts are not rescaled with N, per-device flow counts are not monotonic even though the total is.

## Devices with zero flows at 1:1000 (2023-07-26)

- No traffic in the capture on this day: AeotecSmartHub, EzvizCamera, GalaxyWatch5Pro, NestProtect, TuyaDoorbell, WithingsBodyPlus, WithingsConnectBP
- Present at 1:1 but lost to sampling: none

## Labelling note: flows between two IoT devices

On 2023-07-26 at 1:1, 21467 of 23266 flows have an IoT device at BOTH ends (mostly Belkin WeMo devices talking to each other, to the Philips Hue bridge and to the Samsung camera over UPnP/HTTP and SSDP). These flows are labelled with the initiating (source) device. This is a modelling choice to revisit in Task D (alternatives: drop them, or keep one copy per device).

## softflowd cross-check

| tool | flows at 1:1 | flows at 1:100 | share of flows kept |
|---|---:|---:|---:|
| softflowd | 26306 | 2367 | 9.0% |
| NFStream (ours) | 34723 | 3455 | 10.0% |

The absolute counts differ because the two exporters define flows differently (softflowd uses separate TCP/UDP/ICMP timeouts and its own expiry rules; NFStream uses one idle timeout of 120 s for all protocols). What the cross-check supports is that sampling shrinks the flow count by a similar factor in both tools, i.e. our Python sampler behaves like a real sampled exporter. It does NOT show that the absolute flow counts agree. Note: softflowd sends its records to nfcapd over localhost UDP; without nfcapd's large receive buffer (-B) some datagrams were dropped at 1:1 and the count changed between runs. With -B it is repeatable.

Generated: 2026-10-12
