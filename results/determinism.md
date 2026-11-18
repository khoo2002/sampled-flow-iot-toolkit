# Determinism and provenance (Task J-b)

Day **2016-11-23**; rates 1:1, 1:100; n_meters 0, 1; 2 NFStream runs per cell.

Flow tables are canonicalised before hashing: `id_flow_id` is dropped (it is a running index), the rows are sorted by `(flow_start_ms, flow_end_ms, id_src_ip, id_dst_ip, src_port, dst_port, protocol, packets, bytes)`, the index is reset, and the row hashes are combined with `pandas.util.hash_pandas_object`.

## NFStream export

| rate | n_meters | repeat | n_flows | hash (prefix) | seconds |
|---:|---:|---:|---:|---|---:|
| 1:1 | 0 | 0 | 37022 | `4c269714d8dc2d7b` | 53.95 |
| 1:1 | 0 | 1 | 37022 | `4c269714d8dc2d7b` | 55.46 |
| 1:1 | 1 | 0 | 37022 | `4c269714d8dc2d7b` | 58.49 |
| 1:1 | 1 | 1 | 37022 | `4c269714d8dc2d7b` | 62.25 |
| 1:100 | 0 | 0 | 3917 | `eb3c79a6352d8e5f` | 0.52 |
| 1:100 | 0 | 1 | 3917 | `eb3c79a6352d8e5f` | 0.41 |
| 1:100 | 1 | 0 | 3917 | `eb3c79a6352d8e5f` | 0.43 |
| 1:100 | 1 | 1 | 3917 | `eb3c79a6352d8e5f` | 0.40 |

### Repeats identical per (rate, n_meters)

| rate | n_meters | repeats identical |
|---:|---:|---|
| 1:1 | 0 | True |
| 1:1 | 1 | True |
| 1:100 | 0 | True |
| 1:100 | 1 | True |

### n_meters=0 vs n_meters=1 (same rate, repeat 0)

| rate | identical | differing rows | flow-count (0 - 1) |
|---:|---|---:|---:|
| 1:1 | True | 0 | 0 |
| 1:100 | True | 0 | 0 |

### n_meters=1 vs the existing parquet (same canonicalisation)

| rate | identical | differing rows | flow-count (new - existing) |
|---:|---|---:|---:|
| 1:1 | False | 40 | 0 |
| 1:100 | True | 0 | 0 |

## Random Forest (rate 1:100, seed 0)

The test probability matrix is hashed as `sha1(np.round(proba, 12).tobytes())`.

| n_jobs | repeat | hash (prefix) | fit+predict seconds |
|---:|---:|---|---:|
| 8 | 0 | `de2b1474cb783962` | 2.16 |
| 8 | 1 | `de2b1474cb783962` | 2.13 |
| 1 | 0 | `de2b1474cb783962` | 2.95 |
| 1 | 1 | `de2b1474cb783962` | 2.94 |

| n_jobs | repeats identical (hash) | max abs diff | mean seconds |
|---:|---|---:|---:|
| 8 | True | 2.220e-16 | 2.15 |
| 1 | True | 0.000e+00 | 2.95 |

## Conclusion

- **NFStream reproducible at n_meters=1: True.** Every repeat of the n_meters=1 table hashed identically at every rate.
  - 1:1: mean 60.4 s at n_meters=1 vs 54.7 s at n_meters=0 (+5.7 s).
  - 1:100: mean 0.4 s at n_meters=1 vs 0.5 s at n_meters=0 (+-0.0 s).
- **Random Forest reproducible at n_jobs=1: True.** Both n_jobs=1 repeats hashed identically; the bitwise max abs difference is 0.0e+00.
  - n_jobs=8 repeats hash-identical here too: True (bitwise max abs diff 2.2e-16), so on this data the RF is already reproducible to 1e-12; n_jobs=1 is a safety margin, not a fix.
  - mean fit+predict: 2.9 s at n_jobs=1 vs 2.1 s at n_jobs=8.

## Differences vs the existing 1:1 parquet

Day 2016-11-23; one export at 1:1 with `n_meters=1`, canonicalised and joined to the existing parquet on the canonical sort key columns (`flow_start_ms`, `flow_end_ms`, `id_src_ip`, `id_dst_ip`, `src_port`, `dst_port`, `protocol`, `packets`, `bytes`). Rows are matched on the key; a value column that moves inside a matched row is a difference. Columns named `id_*` are hidden unless they are part of the key.

- rows: new 37022, existing 37022, matched 37022 (key-only new 0, key-only existing 0)
- matched rows that differ in at least one value column: **20**

| column | rows differing |
|---|---:|
| `application_name` | 20 |

Example difference rows (old -> new; key columns first):

1. key: flow_start_ms=1479859251632, flow_end_ms=1479861028893, id_src_ip=192.168.1.239, id_dst_ip=205.251.242.52, src_port=46790, dst_port=443, protocol=6, packets=389, bytes=40262
   - `application_name`: TLS -> TLS.Amazon
2. key: flow_start_ms=1479863872438, flow_end_ms=1479865649073, id_src_ip=192.168.1.239, id_dst_ip=176.32.100.25, src_port=50117, dst_port=443, protocol=6, packets=372, bytes=36790
   - `application_name`: TLS -> TLS.Amazon
3. key: flow_start_ms=1479868349894, flow_end_ms=1479870126649, id_src_ip=192.168.1.239, id_dst_ip=54.239.29.231, src_port=33775, dst_port=443, protocol=6, packets=351, bytes=31470
   - `application_name`: TLS -> TLS.Amazon
4. key: flow_start_ms=1479873226800, flow_end_ms=1479875002922, id_src_ip=192.168.1.239, id_dst_ip=205.251.242.52, src_port=54525, dst_port=443, protocol=6, packets=350, bytes=37296
   - `application_name`: TLS -> TLS.Amazon
5. key: flow_start_ms=1479877115908, flow_end_ms=1479878893130, id_src_ip=192.168.1.239, id_dst_ip=176.32.98.204, src_port=57436, dst_port=443, protocol=6, packets=369, bytes=38270
   - `application_name`: TLS -> TLS.Amazon
