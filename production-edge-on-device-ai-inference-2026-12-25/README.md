# Production Edge and On-Device AI Inference System

Complete runnable code for the How-to guide "Production Edge and On-Device AI Inference" (2026-12-25), from the agents-in-production series by Mauro Tommasi.

`edge_inference.py` is pure Python standard library. It implements:

- Device capability tiers (flagship, standard, lite, below-minimum) assigned from RAM and accelerator presence, with a package per tier and cloud fallback below the minimum tier.
- Model packaging and a quantization quality gate: fp32 baseline 92.0 pct on a fixed 200 item evaluation set, fp16 at 91.5 pct and int8 at 90.5 pct pass (max drop 2.0 points, floor 89.0 pct), int4 at 86.0 pct is blocked.
- Runtime budgets: latency budget 120 ms, battery floor 20 pct when unplugged, refusal when the device is hot, with cloud fallback when online and a queue when offline.
- Secure model storage: packages are signed, the signature is verified before load, and a tampered package is refused.
- Staged fleet rollout (1, 10, 50, 100 pct of a 1,000 device fleet) with a rollback rule at a crash rate above 2.0 pct.
- Privacy-safe telemetry: route counts, latency histogram buckets and a p95 only. No raw inputs are ever included.
- Offline behaviour: results queue while offline and sync on reconnect, deduplicated by result id (6 entries in, 5 synced, 1 duplicate dropped).

## Run

```bash
python3 edge_inference.py
```

Python 3.10 or newer, no packages to install. The run is deterministic and ends with `ALL TESTS PASSED`. Compare the output with `expected_output.txt`.

Key numbers from the run: routes device 6, cloud 3, queued 3 of 12 requests; local p95 96 ms against the 120 ms budget; cloud fallback cost $0.012 for 3 requests; the bad build rolls back at the 10 pct stage with a 3.4 pct crash rate.
