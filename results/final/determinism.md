# Determinism and provenance (Task J-b)

Day **2016-11-23**; rates 1:1, 1:100; n_meters 0, 1; 2 NFStream runs per cell.

Flow tables are canonicalised before hashing: `id_flow_id` is dropped (it is a running index), the rows are sorted by `(flow_start_ms, flow_end_ms, id_src_ip, id_dst_ip, src_port, dst_port, protocol, packets, bytes)`, the index is reset, and the row hashes are combined with `pandas.util.hash_pandas_object`.

## NFStream export

| rate | n_meters | repeat | n_flows | hash (prefix) | seconds |
|---:|---:|---:|---:|---|---:|
| 1:1 | 0 | 0 | 37022 | `4c269714d8dc2d7b` | 102.64 |
| 1:1 | 0 | 1 | 37022 | `4c269714d8dc2d7b` | 102.03 |
| 1:1 | 1 | 0 | 37022 | `4c269714d8dc2d7b` | 103.02 |
| 1:1 | 1 | 1 | 37022 | `4c269714d8dc2d7b` | 102.98 |
| 1:100 | 0 | 0 | 3917 | `eb3c79a6352d8e5f` | 0.82 |
| 1:100 | 0 | 1 | 3917 | `eb3c79a6352d8e5f` | 0.81 |
| 1:100 | 1 | 0 | 3917 | `eb3c79a6352d8e5f` | 0.75 |
| 1:100 | 1 | 1 | 3917 | `eb3c79a6352d8e5f` | 0.72 |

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
| 8 | 0 | `de2b1474cb783962` | 3.29 |
| 8 | 1 | `de2b1474cb783962` | 3.16 |
| 1 | 0 | `de2b1474cb783962` | 4.41 |
| 1 | 1 | `de2b1474cb783962` | 4.30 |

| n_jobs | repeats identical (hash) | max abs diff | mean seconds |
|---:|---|---:|---:|
| 8 | True | 2.220e-16 | 3.23 |
| 1 | True | 0.000e+00 | 4.36 |

## Conclusion

- **NFStream reproducible at n_meters=1: True.** Every repeat of the n_meters=1 table hashed identically at every rate.
  - 1:1: mean 103.0 s at n_meters=1 vs 102.3 s at n_meters=0 (+0.7 s).
  - 1:100: mean 0.7 s at n_meters=1 vs 0.8 s at n_meters=0 (+-0.1 s).
- **Random Forest reproducible at n_jobs=1: True.** Both n_jobs=1 repeats hashed identically; the bitwise max abs difference is 0.0e+00.
  - n_jobs=8 repeats hash-identical here too: True (bitwise max abs diff 2.2e-16), so on this data the RF is already reproducible to 1e-12; n_jobs=1 is a safety margin, not a fix.
  - mean fit+predict: 4.4 s at n_jobs=1 vs 3.2 s at n_jobs=8.

