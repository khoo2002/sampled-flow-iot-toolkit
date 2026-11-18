# Item 13: D-IoT single-packet check (12 Oct 2026)

Raw capture IoT_2023-07-31.pcap (Linux SLL) and IoT_2023-07-27.pcap, dpkt only (scripts/diot_check13.py), plus NFStream (scripts/diot_check13_nfstream.py).

| | 07-31 | 07-27 |
|---|---|---|
| IP packets that appear once / 2x / 4x in the capture (identical IP bytes within 5 ms) | 7 % / 64 % / 29 % | 7 % / 64 % / 30 % |
| single-packet conversations, as captured | 0.02 % | 0.00 % |
| single-packet conversations, copies collapsed | 69.7 % | 70.6 % |
| own flow meter (120/1800 s), as captured -> copies collapsed | 0.07 % -> 62.7 % | 0.04 % -> 63.2 % |

NFStream, 07-31: raw SLL capture 23000 flows, 0.26 % single-packet; rebuilt Ethernet day file 22962 flows, 0.0 % single-packet.

Reading: the Ethernet rebuild does not change flow formation (23000 vs 22962 flows). The 0.0 % comes from the capture itself:
tcpdump shows the same frame as "B"/"Out"/"Out" (SLL packet types) microseconds apart, i.e. the capture host recorded each packet on
several interfaces. 93 % of IP packets have 2 or 4 identical copies, and the converter (src/iotdrift/data/diot.py) keeps all of them.
Consequences for every D-IoT result: packet counts n_w, bytes, and flow lengths are inflated 2-4x, inter-arrival times contain zeros,
1-in-N sampling selects copies of the same packet independently (coverage is overstated), and no flow can be a single packet.
The sentence "because D-IoT records both directions of a conversation" is wrong.

## Copy removal (validation, results/final/diot/dedup_validation.txt)
Rule: drop a packet when a packet with identical IP content (TTL and IPv4 header checksum masked) was kept less than 5 ms earlier; keep the first copy.
Packets kept (07-27): 298731 / 298613 / 298440 at 1 / 5 / 20 ms; (07-31): 301308 / 301097 / 300932. The masked rule removes 0 more than the exact rule:
the copies are byte-identical (same LAN), none was forwarded with a decremented TTL.
After removal (07-27 / 07-31): IP packets 752778 -> 298613 / 757536 -> 301097; single-packet flows 63.2 % / 62.7 %; zero inter-arrival share 30.9 % / 30.1 % -> 0.07 % / 0.03 %.
