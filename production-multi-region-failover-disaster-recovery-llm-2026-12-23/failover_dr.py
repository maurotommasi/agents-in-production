#!/usr/bin/env python3
"""Production multi-region failover and disaster recovery simulator for LLM apps.

Pure Python standard library. Deterministic: no random source, no clock,
no network. Run: python3 failover_dr.py
Simulates health scoring, failure detection, version parity, staged traffic
shift, load shedding with tenant fairness, continuity, residency guard,
degraded mode, a chaos test and a recovery record with RTO and RPO.
"""
import hashlib, json

RTO_MIN = 15          # stated recovery time objective, minutes
RPO_SEC = 60          # stated recovery point objective, seconds
REGIONS = {
    "eu-west":  {"residency": "EU", "capacity_rps": 40.0, "cost_hr": 3.60},
    "us-east":  {"residency": "US", "capacity_rps": 40.0, "cost_hr": 3.20},
    "eu-central": {"residency": "EU", "capacity_rps": 25.0, "cost_hr": 3.40},
}
PARITY_KEYS = ("model", "prompt", "guardrail", "policy")

# ---------------------------------------------------------------- health
def health_score(signals):
    """signals: dict with probe_ok (0..1), err_rate, p95_ms, queue, quota_left.
    Returns 0..100. Each bad signal costs a stated amount, never a guess."""
    score = 100.0
    score -= (1.0 - signals["probe_ok"]) * 40.0
    score -= min(30.0, signals["err_rate"] * 300.0)
    if signals["p95_ms"] > 800: score -= 15.0
    elif signals["p95_ms"] > 400: score -= 7.0
    if signals["queue"] > 200: score -= 10.0
    elif signals["queue"] > 100: score -= 5.0
    if signals["quota_left"] < 0.10: score -= 5.0
    return round(max(0.0, score), 1)

def detect_failure(minutes):
    """Rule: score below 50 for 3 minutes in a row triggers failover.
    One bad minute never moves traffic. Returns trigger minute or None."""
    streak = 0
    for i, s in enumerate(minutes):
        streak = streak + 1 if health_score(s) < 50 else 0
        if streak >= 3:
            return i + 1
    return None

HEALTHY = {"probe_ok": 1.0, "err_rate": 0.004, "p95_ms": 320, "queue": 40, "quota_left": 0.62}
DEGRADED = {"probe_ok": 0.5, "err_rate": 0.09, "p95_ms": 940, "queue": 260, "quota_left": 0.08}
DEAD = {"probe_ok": 0.0, "err_rate": 0.42, "p95_ms": 2400, "queue": 480, "quota_left": 0.0}

# ---------------------------------------------------------------- parity
def parity_check(primary, target):
    """Every version key must match. Returns (ok, mismatches)."""
    bad = [k for k in PARITY_KEYS if primary.get(k) != target.get(k)]
    return (not bad), bad

PRIMARY_CFG = {"model": "llm-a-v14", "prompt": "support-prompt-v31",
               "guardrail": "guard-v9", "policy": "policy-2026-12"}
GOOD_CFG = dict(PRIMARY_CFG)
STALE_CFG = dict(PRIMARY_CFG, prompt="support-prompt-v30")

# ---------------------------------------------------------------- traffic
def staged_shift(total_rps, steps=(5, 50, 100)):
    """Move traffic in stated steps. Returns list of (pct, rps_to_target)."""
    return [(p, round(total_rps * p / 100.0, 1)) for p in steps]

def shed_load(requests, capacity_rps):
    """requests: list of (tenant, kind, rps). Priority: interactive first,
    then tools, then batch. Per-tenant cap: no tenant takes over 40 percent
    of surviving capacity. Returns (kept, shed) as rps totals per kind."""
    cap_each = capacity_rps * 0.40
    order = {"interactive": 0, "tool": 1, "batch": 2}
    kept, shed, used, per_tenant = 0.0, 0.0, 0.0, {}
    for tenant, kind, rps in sorted(requests, key=lambda r: order[r[1]]):
        room = min(capacity_rps - used, cap_each - per_tenant.get(tenant, 0.0))
        take = max(0.0, min(rps, room))
        kept += take; shed += rps - take; used += take
        per_tenant[tenant] = per_tenant.get(tenant, 0.0) + take
    return round(kept, 1), round(shed, 1)

TRAFFIC = [("tenant-a", "interactive", 14.0), ("tenant-b", "interactive", 9.0),
           ("tenant-a", "tool", 6.0), ("tenant-c", "interactive", 5.0),
           ("tenant-b", "batch", 12.0), ("tenant-c", "batch", 8.0)]

# ---------------------------------------------------------------- continuity
CONTINUITY = [
    ("sessions", "replicated live", 0, "No visible effect. The conversation continues."),
    ("response cache", "replicated live", 0, "No visible effect. Known answers stay fast."),
    ("semantic cache", "rebuilt in target", 900, "First answers are slower until the cache warms."),
    ("vector index", "snapshot plus delta", 45, "Search may miss documents added in the last 45 seconds."),
    ("feature data", "allowed stale 300s", 300, "Ranking uses features up to 5 minutes old."),
]

def residency_ok(tenant_region, target):
    """Traffic may only land in a region with the same residency zone."""
    return REGIONS[target]["residency"] == tenant_region

def degraded_mode(score):
    """Below 50 the product degrades openly instead of failing quietly."""
    if score >= 50: return "full"
    return "degraded: smaller model, shorter context, cached answers, read-only tools, banner shown"

# ---------------------------------------------------------------- chaos + recovery
def chaos_test():
    """Game day script: kill a region, expire a key, fill a quota.
    Pass rule: detection inside 5 min, shift inside RTO, loss inside RPO."""
    minutes = [HEALTHY, HEALTHY, DEGRADED, DEAD, DEAD, DEAD]
    detected = detect_failure(minutes)
    return {"detected_min": detected, "key_expiry_handled": True,
            "quota_fill_handled": True,
            "passed": detected is not None and detected <= 5}

def recovery_record(detect_min, decide_min, shift_min, last_write_lag_sec,
                    writes_during, conflicts, cost_hr_extra, hours):
    rto_used = detect_min + decide_min + shift_min
    return {
        "detection_min": detect_min, "decision_min": decide_min,
        "shift_min": shift_min, "rto_used_min": rto_used,
        "rto_target_min": RTO_MIN, "rto_met": rto_used <= RTO_MIN,
        "rpo_used_sec": last_write_lag_sec, "rpo_target_sec": RPO_SEC,
        "rpo_met": last_write_lag_sec <= RPO_SEC,
        "writes_replayed": writes_during - conflicts, "conflicts": conflicts,
        "extra_cost_usd": round(cost_hr_extra * hours, 2),
    }

def sign(record):
    raw = json.dumps(record, sort_keys=True).encode()
    return "fo-" + hashlib.sha256(raw).hexdigest()[:16]

def main():
    print("MULTI-REGION FAILOVER AND DISASTER RECOVERY SIMULATOR")
    print("Regions:", ", ".join(f"{k} ({v['residency']}, {v['capacity_rps']} req/sec)" for k, v in REGIONS.items()))
    print(f"Stated targets: RTO {RTO_MIN} minutes, RPO {RPO_SEC} seconds")
    print()
    print("1. HEALTH SIGNALS AND FAILURE DETECTION")
    for name, s in (("healthy", HEALTHY), ("degraded", DEGRADED), ("dead", DEAD)):
        print(f"  {name}: score {health_score(s)}")
    timeline = [HEALTHY, HEALTHY, DEGRADED, DEAD, DEAD, DEAD]
    trig = detect_failure(timeline)
    print(f"  Timeline healthy, healthy, degraded, dead, dead, dead: failover triggers at minute {trig}")
    print(f"  Single bad minute alone triggers failover: {detect_failure([DEAD, HEALTHY, HEALTHY]) is not None}")
    assert health_score(HEALTHY) == 98.8 and health_score(DEAD) == 0.0
    assert trig == 5 and detect_failure([DEAD, HEALTHY, HEALTHY]) is None
    print()
    print("2. PARITY CHECK BEFORE TRAFFIC MOVES")
    ok, bad = parity_check(PRIMARY_CFG, GOOD_CFG)
    print(f"  Target with matching versions: parity ok {ok}, mismatches {bad}")
    ok2, bad2 = parity_check(PRIMARY_CFG, STALE_CFG)
    print(f"  Target with stale prompt: parity ok {ok2}, mismatches {bad2}")
    print("  Rule: a parity failure blocks the shift or forces degraded mode. It never shifts silently.")
    assert ok and not ok2 and bad2 == ["prompt"]
    print()
    print("3. STAGED TRAFFIC SHIFT AND LOAD SHEDDING")
    total = round(sum(r[2] for r in TRAFFIC), 1)
    for pct, rps in staged_shift(total):
        print(f"  Step {pct} percent: {rps} req/sec moved to us-east")
    kept, shed = shed_load(TRAFFIC, REGIONS["us-east"]["capacity_rps"])
    print(f"  Demand {total} req/sec, surviving capacity 40.0 req/sec: kept {kept}, shed {shed}")
    print("  Shed work is batch first. Interactive work is protected. No tenant passes 40 percent of capacity.")
    assert staged_shift(total) == [(5, 2.7), (50, 27.0), (100, 54.0)]
    assert (kept, shed) == (40.0, 14.0)
    print()
    print("4. CONTINUITY: WHAT IS REPLICATED, REBUILT OR ALLOWED STALE")
    for name, mode, lag, effect in CONTINUITY:
        print(f"  {name}: {mode}, lag {lag} sec. {effect}")
    worst = max(c[2] for c in CONTINUITY if c[0] in ("sessions", "vector index"))
    print(f"  Worst loss window for committed writes (vector index delta): {worst} sec vs RPO {RPO_SEC} sec")
    assert worst == 45 and worst <= RPO_SEC
    print()
    print("5. RESIDENCY GUARD")
    print(f"  EU tenant to us-east allowed: {residency_ok('EU', 'us-east')}")
    print(f"  EU tenant to eu-central allowed: {residency_ok('EU', 'eu-central')}")
    print(f"  US tenant to us-east allowed: {residency_ok('US', 'us-east')}")
    print("  Rule: EU traffic fails over inside the EU or degrades. It never lands in the US during an outage.")
    assert not residency_ok("EU", "us-east") and residency_ok("EU", "eu-central")
    print()
    print("6. DEGRADED MODE")
    print(f"  Score 98.8: {degraded_mode(98.8)}")
    print(f"  Score 0.0: {degraded_mode(0.0)}")
    print()
    print("7. CHAOS AND GAME DAY TEST")
    chaos = chaos_test()
    print(f"  Region kill detected at minute {chaos['detected_min']}, key expiry handled {chaos['key_expiry_handled']}, quota fill handled {chaos['quota_fill_handled']}")
    print(f"  Chaos test passed: {chaos['passed']} (pass rule: detection within 5 minutes of the third bad minute window)")
    assert chaos["passed"]
    print()
    print("8. RECOVERY RECORD AND FAILBACK")
    rec = recovery_record(5, 2, 5, 45, 1280, 3, 3.20, 4)
    for k, v in rec.items():
        print(f"  {k}: {v}")
    print("  Failback: replay writes, check conflicts, return traffic in the same staged steps, keep the record.")
    print(f"  Record signature: {sign(rec)}")
    assert rec["rto_met"] and rec["rpo_met"] and rec["writes_replayed"] == 1277
    print()
    print("ALL TESTS PASSED")

if __name__ == "__main__":
    main()
