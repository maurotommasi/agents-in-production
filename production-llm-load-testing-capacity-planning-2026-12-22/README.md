# Production LLM Load Testing and Capacity Planning

Complete runnable code for the How-to guide "Build a Production LLM Load
Testing and Capacity Planning System" (December 22, 2026).

## What it does

- Builds a workload model from four real traffic segments (chat, rag,
  summarise, code), each with its share, prompt tokens, output tokens and
  the business task one request must complete.
- Generates token-aware requests: token counts are known before a request
  is sent, so load is shaped in tokens, not only in requests per second.
- Measures time to first token, inter-token latency, end-to-end latency,
  queue effect and output throughput, with p50, p95 and p99 percentiles.
- Runs spike, soak and breakpoint tests. The breakpoint scan raises
  concurrency step by step and records the first failing level and the
  safe operating level below it.
- Models provider quota (requests and tokens per minute) against planned
  demand, and GPU capacity from decode tokens per second per GPU.
- Counts cost per successful task with retries, errors and wasted tokens
  included, not hidden.
- Injects failures: provider rate limits (429), a slow tool call and
  dropped streams, and measures what still completes.
- Applies nine capacity gates and prints a signed capacity record with a
  launch verdict. A failed gate gives NOT READY, in print.

## Run

    python3 llm_loadtest.py

Pure Python standard library. Deterministic. Expected output is in
expected_output.txt and ends with ALL TESTS PASSED.

## Real run numbers

Planned peak 18.0 requests per second, total demand 1,635,120 input
tokens per minute and 308,880 output tokens per minute. At planned peak
concurrency 72: time to first token p95 211.9 ms, inter-token latency
p95 23.1 ms, end-to-end p95 14,373.1 ms, output throughput 2,287.2
tokens per second, error rate 0.0. Breakpoint at concurrency 160, safe
operating concurrency 144. Spike burst error rate 0.1437, soak drift
0.0 ms. Provider token demand 1,944,000 tokens per minute against a
900,000 quota, so the token quota is the binding limit. Decode demand
5,148.0 tokens per second needs 3 GPUs at $7.20 per hour. Cost per
successful task $0.0088. Failure injection: rate limit 120 errors,
dropped stream 54 errors, slow tool pushes time to first token p95 to
1,404.0 ms. Capacity gates 8 of 9 passed, record signature
cap-83059465edf1b0ef, launch verdict NOT READY because the spike gate
failed and the token quota must be raised before launch.
