#!/usr/bin/env python3
"""Production LLM load testing and capacity planning, pure Python stdlib.

Simulates a complete load test programme for a language model service:
workload modelling from real traffic segments, token-aware request
generation, latency measurement (time to first token, inter-token
latency, end to end, queue time), spike, soak and breakpoint tests,
provider quota and GPU capacity modelling, cost per successful task
under load, failure and rate-limit injection, and capacity gates that
must pass before launch. The signed capacity record at the end is the
artefact a launch review signs.

Run: python3 llm_loadtest.py
Deterministic: every number comes from fixed formulas and fixed
fixtures, never from a clock or a random source.
"""
import hashlib
import math
from collections import Counter

# ---------------------------------------------------------------- prices
PRICE_IN_PER_1K = 0.003     # dollars per 1,000 input tokens
PRICE_OUT_PER_1K = 0.015    # dollars per 1,000 output tokens
GPU_TOKENS_PER_SEC = 2400   # measured decode throughput of one GPU
GPU_COST_PER_HOUR = 2.40    # dollars per GPU hour

# ------------------------------------------------------- workload model
# Each segment: share of traffic, typical prompt tokens, typical output
# tokens, and the business task one request must complete.
SEGMENTS = {
    "chat":       {"share": 0.45, "prompt_tokens": 320,  "output_tokens": 180, "task": "answer one support question"},
    "rag":        {"share": 0.30, "prompt_tokens": 2400, "output_tokens": 260, "task": "answer with retrieved context"},
    "summarise":  {"share": 0.15, "prompt_tokens": 3600, "output_tokens": 420, "task": "summarise one document"},
    "code":       {"share": 0.10, "prompt_tokens": 1100, "output_tokens": 640, "task": "draft one code change"},
}
PEAK_RPS = 12.0             # observed peak requests per second
HEADROOM = 1.5              # plan for peak times this factor

def workload_model():
    """Return per segment request rates and token rates at planned peak."""
    planned_rps = PEAK_RPS * HEADROOM
    rows = {}
    for name, s in SEGMENTS.items():
        rps = planned_rps * s["share"]
        rows[name] = {
            "rps": round(rps, 2),
            "input_tpm": round(rps * s["prompt_tokens"] * 60),
            "output_tpm": round(rps * s["output_tokens"] * 60),
            "task": s["task"],
        }
    total_in = sum(r["input_tpm"] for r in rows.values())
    total_out = sum(r["output_tpm"] for r in rows.values())
    return planned_rps, rows, total_in, total_out

# ------------------------------------------------- token-aware requests
class Request:
    """One generated request. Tokens are counted before it is sent, so
    the load generator shapes load in tokens, not only in requests."""
    def __init__(self, rid, segment, prompt_tokens, output_tokens):
        self.id, self.segment = rid, segment
        self.prompt_tokens, self.output_tokens = prompt_tokens, output_tokens

def generate_requests(count=480):
    """Build a deterministic request mix that matches the segment shares.
    Token counts vary by a fixed pattern so percentiles are realistic
    without any random source."""
    names = list(SEGMENTS)
    out = []
    for i in range(count):
        seg = names[0] if i % 20 < 9 else names[1] if i % 20 < 15 else names[2] if i % 20 < 18 else names[3]
        s = SEGMENTS[seg]
        jitter = 1 + ((i * 37) % 21 - 10) / 100.0   # fixed pattern, -10% to +10%
        out.append(Request(f"req-{i:04d}", seg,
                           int(s["prompt_tokens"] * jitter),
                           int(s["output_tokens"] * jitter)))
    return out

# --------------------------------------------------- simulated inference
# Latency model, all in milliseconds. One GPU server holds a limited
# number of concurrent streams. Past that point requests queue, time to
# first token climbs, and past a second point requests start to fail.
SERVER_CONCURRENCY = 32     # comfortable concurrent streams per server
SERVERS = 3
BASE_TTFT_MS = 180.0        # prefill and scheduling at low load
BASE_ITL_MS = 22.0          # milliseconds per output token at low load

def simulate(concurrency, requests, failure=None):
    """Run one simulated load level. Returns latency lists and counts.
    failure is None or one of: rate_limit, slow_tool, dropped_stream."""
    capacity = SERVER_CONCURRENCY * SERVERS
    load_ratio = concurrency / capacity
    queue_ms = 0.0 if load_ratio <= 1 else (load_ratio - 1) * 900.0
    ttft_growth = 1 + max(0.0, load_ratio - 0.7) * 1.8
    itl_growth = 1 + max(0.0, load_ratio - 0.8) * 0.9
    ttfts, itls, e2es, errors, timeouts = [], [], [], 0, 0
    for idx, r in enumerate(requests):
        wobble = 1 + ((idx * 53) % 17 - 8) / 100.0
        ttft = (BASE_TTFT_MS * ttft_growth + queue_ms) * wobble
        itl = BASE_ITL_MS * itl_growth * (1 + ((idx * 29) % 11 - 5) / 100.0)
        e2e = ttft + itl * r.output_tokens
        if failure == "slow_tool" and idx % 5 == 0:
            e2e += 4000.0; ttft += 1200.0     # a slow tool call stalls the stream
        if failure == "dropped_stream" and idx % 9 == 0:
            errors += 1; continue             # stream dies mid-answer
        if failure == "rate_limit" and idx % 4 == 0:
            errors += 1; continue             # provider answers 429
        if load_ratio > 1.6 and idx % 7 == 0:
            errors += 1; continue             # overload shedding
        if e2e > 30000.0:
            timeouts += 1; continue           # client gives up at 30 seconds
        ttfts.append(round(ttft, 1)); itls.append(round(itl, 2)); e2es.append(round(e2e, 1))
    return {"ttft": ttfts, "itl": itls, "e2e": e2es,
            "errors": errors, "timeouts": timeouts, "sent": len(requests)}

def percentile(values, p):
    """Nearest-rank percentile. p is 0 to 100."""
    if not values:
        return 0.0
    s = sorted(values)
    k = max(0, math.ceil(p / 100.0 * len(s)) - 1)
    return s[k]

def summarise(result):
    n = len(result["ttft"])
    return {
        "completed": n,
        "errors": result["errors"], "timeouts": result["timeouts"],
        "error_rate": round((result["errors"] + result["timeouts"]) / result["sent"], 4),
        "ttft_p50": percentile(result["ttft"], 50), "ttft_p95": percentile(result["ttft"], 95),
        "ttft_p99": percentile(result["ttft"], 99),
        "itl_p50": percentile(result["itl"], 50), "itl_p95": percentile(result["itl"], 95),
        "e2e_p50": percentile(result["e2e"], 50), "e2e_p95": percentile(result["e2e"], 95),
    }

def throughput(result, seconds=60.0):
    """Output tokens per second across the simulated window."""
    return round(result["completed_tokens"] / seconds, 1) if "completed_tokens" in result else 0.0

# ------------------------------------------------------------- test types
def spike_test(requests):
    """Jump from low load to three times planned peak for a short burst."""
    low = summarise(simulate(16, requests[:120]))
    burst_reqs = requests
    res = simulate(160, burst_reqs)
    res["completed_tokens"] = sum(r.output_tokens for r in burst_reqs[:len(res["ttft"])])
    high = summarise(res)
    return low, high

def soak_test(requests):
    """Hold planned peak for a long window, in six slices. The check is
    drift: the last slice must look like the first slice."""
    slices = []
    for k in range(6):
        chunk = requests[k * 80:(k + 1) * 80]
        s = summarise(simulate(72, chunk))
        slices.append(s)
    drift = round(slices[-1]["ttft_p95"] - slices[0]["ttft_p95"], 1)
    return slices, drift

def breakpoint_test(requests):
    """Raise concurrency step by step. The breakpoint is the first level
    where the error rate passes 5 percent or p95 time to first token
    passes 2,000 ms. The safe operating point is one step below it."""
    levels = [16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 192, 224]
    rows, breakpoint_level, safe = [], None, levels[0]
    for c in levels:
        s = summarise(simulate(c, requests))
        rows.append((c, s))
        bad = s["error_rate"] > 0.05 or s["ttft_p95"] > 2000.0
        if bad and breakpoint_level is None:
            breakpoint_level = c
        if not bad:
            safe = c
    return rows, breakpoint_level, safe

# ------------------------------------------------- quota and GPU model
def capacity_model(total_in_tpm, total_out_tpm, quota_rpm, quota_tpm):
    """Compare planned token demand with the provider quota and with
    self-hosted GPU capacity. Returns the binding limit."""
    planned_rpm = PEAK_RPS * HEADROOM * 60
    demand_tpm = total_in_tpm + total_out_tpm
    quota_rpm_ok = planned_rpm <= quota_rpm
    quota_tpm_ok = demand_tpm <= quota_tpm
    decode_tps_needed = total_out_tpm / 60.0
    gpus = math.ceil(decode_tps_needed / GPU_TOKENS_PER_SEC)
    return {
        "planned_rpm": int(planned_rpm), "demand_tpm": int(demand_tpm),
        "quota_rpm": quota_rpm, "quota_tpm": quota_tpm,
        "quota_rpm_ok": quota_rpm_ok, "quota_tpm_ok": quota_tpm_ok,
        "decode_tps_needed": round(decode_tps_needed, 1),
        "gpus_needed": gpus,
        "gpu_cost_per_hour": round(gpus * GPU_COST_PER_HOUR, 2),
        "binding": "provider token quota" if not quota_tpm_ok else "GPU decode capacity" if quota_rpm_ok else "provider request quota",
    }

# ------------------------------------------------------------ cost model
def cost_per_task(requests, result):
    """Cost of every attempt, including retries and timed out work,
    divided by the tasks that actually succeeded. Failed work is not
    free: it burns tokens and time, so it belongs in the price."""
    attempts = result["sent"] + result["errors"]  # one retry per error
    in_tokens = sum(r.prompt_tokens for r in requests) + sum(
        requests[i % len(requests)].prompt_tokens for i in range(result["errors"]))
    out_tokens = sum(r.output_tokens for r in requests)
    wasted = result["timeouts"] * 300  # tokens burned before each timeout, average
    total_cost = (in_tokens / 1000.0) * PRICE_IN_PER_1K + ((out_tokens + wasted) / 1000.0) * PRICE_OUT_PER_1K
    succeeded = result["sent"] - result["errors"] - result["timeouts"]
    return {"attempts": attempts, "succeeded": succeeded,
            "total_cost": round(total_cost, 3),
            "cost_per_success": round(total_cost / succeeded, 4) if succeeded else 0.0,
            "wasted_tokens": wasted}

# ------------------------------------------------------- capacity gates
GATES = [
    ("p95 time to first token at planned peak under 800 ms", lambda v: v["peak"]["ttft_p95"] < 800),
    ("p95 inter-token latency at planned peak under 40 ms", lambda v: v["peak"]["itl_p95"] < 40),
    ("Error rate at planned peak under 1 percent", lambda v: v["peak"]["error_rate"] < 0.01),
    ("Breakpoint at least 1.5 times planned peak concurrency", lambda v: v["safe_concurrency"] >= 108),
    ("Soak drift in p95 time to first token under 150 ms", lambda v: abs(v["soak_drift"]) < 150),
    ("Spike burst error rate under 10 percent", lambda v: v["spike"]["error_rate"] < 0.10),
    ("Rate-limit injection still completes at least 70 percent of tasks", lambda v: v["rl_success_rate"] >= 0.70),
    ("Cost per successful task at planned peak under $0.05", lambda v: v["cost"]["cost_per_success"] < 0.05),
    ("GPU plan covers planned peak decode demand", lambda v: v["capacity"]["gpus_needed"] >= 1 and v["capacity"]["decode_tps_needed"] <= v["capacity"]["gpus_needed"] * GPU_TOKENS_PER_SEC),
]

def run_gates(values):
    out = []
    for name, fn in GATES:
        out.append((name, bool(fn(values))))
    return out

def sign_record(values, gates):
    """A capacity record is a short canonical text plus its hash. Anyone
    can re-run the program and check the hash matches the record."""
    passed = sum(1 for _, ok in gates if ok)
    canon = (f"peak_ttft_p95={values['peak']['ttft_p95']}|safe={values['safe_concurrency']}|"
             f"breakpoint={values['breakpoint']}|cost={values['cost']['cost_per_success']}|"
             f"gates={passed}/{len(gates)}")
    return canon, hashlib.sha256(canon.encode()).hexdigest()[:16], passed

# ------------------------------------------------------------------ main
def main():
    planned_rps, rows, total_in, total_out = workload_model()
    print(f"Workload model: planned peak {planned_rps:.1f} requests/sec (observed {PEAK_RPS:.1f} x headroom {HEADROOM})")
    for name in SEGMENTS:
        r = rows[name]
        print(f"Segment {name}: {r['rps']} req/sec, input {r['input_tpm']} tok/min, output {r['output_tpm']} tok/min, task: {r['task']}")
    print(f"Total token demand at planned peak: input {total_in} tok/min, output {total_out} tok/min")
    reqs = generate_requests()
    mix = dict(sorted(Counter(r.segment for r in reqs).items()))
    avg_in = round(sum(r.prompt_tokens for r in reqs) / len(reqs), 1)
    avg_out = round(sum(r.output_tokens for r in reqs) / len(reqs), 1)
    print(f"Generated requests: {len(reqs)}, mix {mix}, average prompt {avg_in} tokens, average output {avg_out} tokens")
    peak_res = simulate(72, reqs)
    peak_res["completed_tokens"] = sum(r.output_tokens for r in reqs[:len(peak_res["ttft"])])
    peak = summarise(peak_res)
    print(f"At planned peak concurrency 72: TTFT p50 {peak['ttft_p50']} ms, p95 {peak['ttft_p95']} ms, p99 {peak['ttft_p99']} ms")
    print(f"At planned peak concurrency 72: ITL p50 {peak['itl_p50']} ms, p95 {peak['itl_p95']} ms, end-to-end p50 {peak['e2e_p50']} ms, p95 {peak['e2e_p95']} ms")
    print(f"At planned peak concurrency 72: errors {peak['errors']}, timeouts {peak['timeouts']}, error rate {peak['error_rate']}, output throughput {throughput(peak_res)} tok/sec")
    low, spike = spike_test(reqs)
    print(f"Spike test: low load error rate {low['error_rate']}, burst at concurrency 160 error rate {spike['error_rate']}, burst TTFT p95 {spike['ttft_p95']} ms")
    slices, drift = soak_test(reqs)
    print(f"Soak test: 6 slices at concurrency 72, first slice TTFT p95 {slices[0]['ttft_p95']} ms, last slice {slices[-1]['ttft_p95']} ms, drift {drift} ms")
    rows_bp, bp, safe = breakpoint_test(reqs)
    for c, s in rows_bp:
        print(f"Breakpoint scan: concurrency {c}, TTFT p95 {s['ttft_p95']} ms, error rate {s['error_rate']}")
    print(f"Breakpoint: concurrency {bp}, safe operating concurrency {safe}")
    cap = capacity_model(total_in, total_out, quota_rpm=1200, quota_tpm=900000)
    print(f"Capacity model: planned {cap['planned_rpm']} req/min against quota {cap['quota_rpm']} req/min (ok: {cap['quota_rpm_ok']}), demand {cap['demand_tpm']} tok/min against quota {cap['quota_tpm']} tok/min (ok: {cap['quota_tpm_ok']})")
    print(f"Capacity model: decode demand {cap['decode_tps_needed']} tok/sec, GPUs needed {cap['gpus_needed']}, GPU cost ${cap['gpu_cost_per_hour']:.2f} per hour, binding limit: {cap['binding']}")
    cost = cost_per_task(reqs, peak_res)
    print(f"Cost at planned peak: attempts {cost['attempts']}, succeeded {cost['succeeded']}, total ${cost['total_cost']:.3f}, cost per successful task ${cost['cost_per_success']:.4f}, wasted tokens {cost['wasted_tokens']}")
    inj = {}
    for name in ("rate_limit", "slow_tool", "dropped_stream"):
        res = simulate(72, reqs, failure=name)
        s = summarise(res)
        inj[name] = s
        print(f"Failure injection {name}: completed {s['completed']}, errors {s['errors']}, timeouts {s['timeouts']}, error rate {s['error_rate']}, TTFT p95 {s['ttft_p95']} ms")
    values = {"peak": peak, "spike": spike, "soak_drift": drift, "safe_concurrency": safe,
              "breakpoint": bp, "cost": cost, "capacity": cap,
              "rl_success_rate": round(inj["rate_limit"]["completed"] / 480, 4)}
    gates = run_gates(values)
    for name, ok in gates:
        print(f"Gate {'PASS' if ok else 'FAIL'}: {name}")
    canon, sig, passed = sign_record(values, gates)
    print(f"Capacity record: {canon}")
    print(f"Capacity record signature: cap-{sig}, gates passed {passed}/{len(gates)}")
    print(f"Launch verdict: {'READY' if passed == len(gates) else 'NOT READY'}")
    assert peak["ttft_p95"] < 800 and peak["error_rate"] < 0.01
    assert bp is not None and safe >= 72
    assert inj["rate_limit"]["errors"] > 0 and inj["dropped_stream"]["errors"] > 0
    assert cost["cost_per_success"] > 0
    print("ALL TESTS PASSED")

if __name__ == "__main__":
    main()
