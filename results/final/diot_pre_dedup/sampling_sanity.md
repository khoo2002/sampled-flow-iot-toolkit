# Sampling sanity report

## Method

Task C needs inter-arrival statistics, TCP flag counts and DNS/TLS server names; NFStream computes all of them, while softflowd's NetFlow export does not. Sampling is systematic count-based 1-in-N on the merged daily stream, which is what routers do for sampled NetFlow/IPFIX: packet ``i`` (0-based within the day) is kept iff ``i % N == offset``. Rate 1 keeps everything. The sampled packets are written to a temporary classic pcap, aggregated with NFStream (statistical_analysis=True, splt_analysis=0, n_dissections=20, idle_timeout=120, active_timeout=1800, accounting_mode=1, decode_tunnels=True, n_meters=0) and the temporary file is deleted. Timeouts are deliberately NOT rescaled with N; this is a modelling choice we may revisit.

## Total flows per day and rate

| day | rate1 | rate10 | rate100 | rate1000 |
|---|---:|---:|---:|---:|
| 2023-07-26 | 23266 | 12981 | 4934 | 755 |
| 2023-07-27 | 22654 | 12478 | 4742 | 726 |
| 2023-07-28 | 22563 | 12458 | 4691 | 720 |
| 2023-07-29 | 22623 | 12520 | 4613 | 713 |
| 2023-07-30 | 22799 | 12606 | 4720 | 715 |
| 2023-07-31 | 22962 | 12902 | 4780 | 727 |
| 2023-08-01 | 22259 | 11139 | 3595 | 585 |

monotonic decrease with N on every day: yes

## Per-device flows for 2023-07-26

| device | rate1 | rate10 | rate100 | rate1000 |
|---|---:|---:|---:|---:|
| AeotecSmartHub | 0 | 0 | 0 | 0 |
| EchoDot4 | 2927 | 2937 | 1250 | 138 |
| EchoShow8 | 5006 | 3449 | 1120 | 155 |
| EzvizCamera | 0 | 0 | 0 | 0 |
| GalaxyWatch5Pro | 0 | 0 | 0 | 0 |
| HPEnvyPrinter | 11585 | 2490 | 257 | 24 |
| NestProtect | 0 | 0 | 0 | 0 |
| NetatmoIndoorCamera | 1122 | 936 | 440 | 44 |
| NetatmoWeatherStation | 57 | 290 | 61 | 6 |
| PerfkMotionSensor | 38 | 29 | 11 | 1 |
| PixStarPhotoFrame | 178 | 347 | 67 | 3 |
| RingDoorbell | 334 | 131 | 29 | 11 |
| SamsungPanTiltCamera | 193 | 434 | 640 | 157 |
| SamsungSmartMonitorM80B | 822 | 535 | 230 | 35 |
| TapoPanTiltCamera | 392 | 375 | 88 | 7 |
| TopersunSmartPlug | 612 | 1028 | 741 | 174 |
| TuyaDoorbell | 0 | 0 | 0 | 0 |
| WithingsBodyPlus | 0 | 0 | 0 | 0 |
| WithingsConnectBP | 0 | 0 | 0 | 0 |
| packets_kept | 783008 | 78301 | 7831 | 784 |

### Why some devices get more flows under heavier sampling

Devices with this pattern on this day: EchoDot4, NetatmoWeatherStation, PixStarPhotoFrame, SamsungPanTiltCamera, TopersunSmartPlug.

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

Generated: 2026-10-08
