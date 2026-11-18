# Deliberate-leak demonstration (Task E)

Date: 2026-10-02

Goal: show that the guard-rail tests actually catch a leak, not just pass.

## What was done

1. Simulated a realistic mistake: deleted `"flow_start_ms"` (an absolute
   timestamp) from `BLOCKED_COLUMNS` in `src/iotdrift/features/blocklist.py`.
   An absolute timestamp lets a model learn *when* a flow happened instead of
   *what* the device does, and it separates the chronological splits perfectly.
2. Ran `pytest tests/test_guardrails.py tests/test_blocklist.py`.
3. Restored the original file from a backup and checked with `diff` that it is
   byte-for-byte identical.
4. Re-ran the same tests: `13 passed`.

## Result with the leak

The leaked column reached the model input, and three tests failed:

- `test_no_blocked_column_reaches_model_inputs` (synthetic data)
- `test_no_blocked_column_reaches_model_inputs_real` (real flows, 2016-11-18)
- the blocklist unit test (`tests/test_blocklist.py`)

```
E   AssertionError: flow_start_ms
E   assert 'flow_start_ms' not in {'day', 'device', 'expiration_id', 'flow_end_ms', 'flow_start_ms', 'requested_server_name', ...}
tests/test_guardrails.py:239: AssertionError
```

The guard rail checks the columns the fitted sklearn pipeline actually saw
(`pipeline.feature_names_in_`) against both `is_blocked()` and an independent
hard-coded list of forbidden columns. So even if someone edits the blocklist,
the second list still fails the test.

## After revert

`13 passed`. The full suite (`make test`) passes as well.
