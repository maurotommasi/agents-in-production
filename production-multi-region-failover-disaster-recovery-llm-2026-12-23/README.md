# Production Multi-Region Failover and Disaster Recovery for LLM Applications

Companion code for the How-to guide by Mauro Tommasi: build a production
multi-region failover and disaster recovery system for LLM applications,
with health signals and failure detection, provider and region failover
with model and prompt version parity, traffic shifting and load shedding,
session, cache and vector index continuity, data residency boundaries,
degraded mode, chaos and game day testing, and recovery with stated RTO
and RPO targets.

## What the code does

- Scores region health from five signals (synthetic probe, error rate,
  latency percentile, queue depth, quota remaining) into one number.
- Detects failure with a streak rule: score below 50 for three minutes in
  a row. A single bad minute never triggers failover.
- Checks version parity (model, prompt, guardrail, policy) before any
  traffic moves. A mismatch blocks the shift and names the key.
- Shifts traffic in steps of 5, 50 and 100 percent, and sheds load by
  priority (interactive first, batch last) with a per-tenant cap of
  40 percent of surviving capacity.
- States continuity per data type: sessions and response cache replicated
  live, semantic cache rebuilt, vector index snapshot plus delta at
  45 seconds, feature data allowed stale up to 300 seconds.
- Enforces a residency guard in code: EU traffic never lands in a US
  region, even during an outage.
- Runs a chaos test (region kill, key expiry, quota fill) and writes a
  signed recovery record with RTO and RPO verdicts.

## Run

    python3 failover_dr.py

Pure Python standard library. Deterministic. Expected output is in
expected_output.txt and ends with ALL TESTS PASSED.

## Real run numbers

Healthy region score 98.8, degraded 23.0, dead 0.0. Failover triggers at
minute 5. Parity fails on a stale prompt, naming the prompt key. Shift
steps move 2.7, 27.0 and 54.0 requests per second. Demand 54.0 against
surviving capacity 40.0: kept 40.0, shed 14.0. Worst committed-write lag
45 seconds against a 60 second RPO. Recovery record: detection 5 minutes,
decision 2, shift 5, RTO used 12 of 15 minutes, RPO used 45 of 60
seconds, 1,277 of 1,280 writes replayed with 3 conflicts, extra cost
$12.80, signature fo-1abed129c44cd434.
