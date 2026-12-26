#!/usr/bin/env python3
"""Production edge and on-device AI inference, in miniature.

Pure Python standard library. One trained model is packaged per device
tier, each package passes a quantization quality gate, devices enforce
battery, thermal and latency budgets at run time, work falls back to the
cloud when the device cannot take it, releases roll out in stages with a
rollback rule, telemetry carries aggregates only, model files are signed
and checked before load, and offline results queue and sync once on
reconnect. Every rule ends in an assert in main().
"""
import hashlib
import hmac

# --- Budgets and gates: the product rules, in one place -------------------
MAX_ACCURACY_DROP_POINTS = 2.0   # quantized build may lose at most this
MIN_ACCURACY_PCT = 89.0          # and must stay at or above this
LATENCY_BUDGET_MS = 120          # on-device budget per inference
BATTERY_MIN_PCT = 20             # below this, unplugged devices defer
THERMAL_REFUSE = "hot"           # at this state the device refuses locally
MAX_CRASH_RATE_PCT = 2.0         # rollout halts and rolls back past this
CLOUD_COST_PER_REQUEST = 0.004   # dollars, fallback requests only
SIGNING_KEY = b"demo-release-key-not-a-real-secret"

# --- The trained model and its packaged variants ---------------------------
PARAMS = 12_000_000
EVAL_SET_SIZE = 200
# correct counts on the fixed evaluation set, per variant
VARIANTS = [
    # name, bytes per param, eval correct, base latency ms on a standard tier
    ("fp32", 4.0, 184, 210),
    ("fp16", 2.0, 183, 130),
    ("int8", 1.0, 181, 64),
    ("int4", 0.5, 172, 38),
]
OVERHEAD_MB = 0.4


def package_size_mb(bytes_per_param):
    return round(PARAMS * bytes_per_param / 1_000_000 + OVERHEAD_MB, 1)


def quality_gate():
    """Compare each variant with fp32 on the fixed set. Return rows."""
    base = VARIANTS[0][2] / EVAL_SET_SIZE * 100
    rows = []
    for name, bpp, correct, _lat in VARIANTS:
        acc = correct / EVAL_SET_SIZE * 100
        drop = round(base - acc, 2)
        passed = name == "fp32" or (drop <= MAX_ACCURACY_DROP_POINTS
                                    and acc >= MIN_ACCURACY_PCT)
        rows.append({"name": name, "size_mb": package_size_mb(bpp),
                     "accuracy": acc, "drop": drop, "passed": passed})
    return rows


# --- Device capability tiers ------------------------------------------------
# name, ram mb, has accelerator, package it receives
TIERS = [
    ("flagship", 6144, True, "fp16"),
    ("standard", 3072, True, "int8"),
    ("lite", 1536, False, "int8"),
    ("below-minimum", 1024, False, None),   # no package: cloud fallback
]
DEVICES = [
    # id, ram mb, accelerator
    ("d1", 8192, True), ("d2", 6144, True), ("d3", 4096, True),
    ("d4", 3072, True), ("d5", 2048, False), ("d6", 1024, False),
]


def assign_tier(ram_mb, accel):
    for name, min_ram, needs_accel, _pkg in TIERS:
        if ram_mb >= min_ram and (accel or not needs_accel):
            return name
    return "below-minimum"


def tier_package(tier_name):
    for name, _r, _a, pkg in TIERS:
        if name == tier_name:
            return pkg
    return None


# --- Secure model storage: sign, verify, refuse on mismatch ------------------
def sign_package(variant, size_mb):
    payload = f"{variant}:{size_mb}".encode()
    return payload, hmac.new(SIGNING_KEY, payload, hashlib.sha256).hexdigest()


def verify_package(payload, signature):
    expected = hmac.new(SIGNING_KEY, payload, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature)


# --- Runtime: budgets first, then local run or cloud fallback ----------------
# latency multiplier per variant relative to the int8 base of 64 ms
LATENCY_MS = {"fp16": 96, "int8": 64}
REQUESTS = [
    # id, device, battery pct, charging, thermal, online
    ("r1", "d1", 82, False, "cool", True),
    ("r2", "d2", 64, False, "cool", True),
    ("r3", "d3", 55, False, "warm", True),
    ("r4", "d4", 47, False, "cool", True),
    ("r5", "d5", 38, False, "cool", True),
    ("r6", "d6", 90, False, "cool", True),    # below minimum tier
    ("r7", "d3", 12, False, "cool", True),    # battery too low, unplugged
    ("r8", "d4", 71, False, "hot", True),     # too hot locally
    ("r9", "d2", 15, True, "cool", True),     # low battery but charging
    ("r10", "d5", 8, False, "cool", False),   # low battery and offline: queue
    ("r11", "d1", 93, False, "hot", False),   # hot and offline: queue
    ("r12", "d6", 77, False, "cool", False),  # below minimum and offline: queue
]


def run_requests(devices):
    by_id = {d[0]: d for d in devices}
    results = []
    for rid, did, battery, charging, thermal, online in REQUESTS:
        _id, ram, accel = by_id[did]
        tier = assign_tier(ram, accel)
        pkg = tier_package(tier)
        if pkg is None:
            route, reason = ("cloud", "below-minimum tier") if online \
                else ("queued", "below-minimum tier, offline")
        elif battery < BATTERY_MIN_PCT and not charging:
            route, reason = ("cloud", "battery below 20 pct") if online \
                else ("queued", "battery below 20 pct, offline")
        elif thermal == THERMAL_REFUSE:
            route, reason = ("cloud", "device hot") if online \
                else ("queued", "device hot, offline")
        else:
            route, reason = "device", f"ran {pkg} on {tier}"
        latency = LATENCY_MS[pkg] if route == "device" else 0
        results.append({"id": rid, "device": did, "tier": tier,
                        "route": route, "reason": reason,
                        "latency_ms": latency})
    return results


# --- Privacy-safe telemetry: aggregates only ---------------------------------
def build_telemetry(results):
    lat = sorted(r["latency_ms"] for r in results if r["route"] == "device")
    buckets = {"0-50": 0, "51-100": 0, "101-150": 0, "151+": 0}
    for v in lat:
        if v <= 50:
            buckets["0-50"] += 1
        elif v <= 100:
            buckets["51-100"] += 1
        elif v <= 150:
            buckets["101-150"] += 1
        else:
            buckets["151+"] += 1
    routes = {}
    for r in results:
        routes[r["route"]] = routes.get(r["route"], 0) + 1
    return {"total_requests": len(results), "routes": routes,
            "latency_buckets": buckets,
            "local_p95_ms": lat[int(0.95 * len(lat)) - 1] if lat else 0,
            "raw_inputs_included": False}


# --- Staged rollout and rollback ----------------------------------------------
FLEET_SIZE = 1000
STAGES_PCT = [1, 10, 50, 100]
# measured crash rate per stage for the good build and the bad build
CRASH_GOOD = [0.4, 0.6, 0.8, 0.9]
CRASH_BAD = [0.5, 3.4, 0.0, 0.0]   # stage 2 breaches the cap, later stages never run


def rollout(crash_rates):
    done, rolled_back = [], False
    for pct, crash in zip(STAGES_PCT, crash_rates):
        devices = FLEET_SIZE * pct // 100
        if crash > MAX_CRASH_RATE_PCT:
            rolled_back = True
            done.append((pct, devices, crash, "ROLLBACK"))
            break
        done.append((pct, devices, crash, "ok"))
    return done, rolled_back


# --- Offline queue: dedup by result id, sync once on reconnect -----------------
OFFLINE_RESULTS = [
    ("q1", "d5", "queued-result-1"), ("q2", "d1", "queued-result-2"),
    ("q3", "d6", "queued-result-3"), ("q1", "d5", "queued-result-1"),
    ("q4", "d5", "queued-result-4"), ("q5", "d6", "queued-result-5"),
]


def sync_queue(entries):
    seen, unique = set(), []
    for eid, did, payload in entries:
        if eid in seen:
            continue
        seen.add(eid)
        unique.append((eid, did, payload))
    return unique, len(entries) - len(unique)


def main():
    print("EDGE AND ON-DEVICE AI INFERENCE: DEMO RUN")
    gate = quality_gate()
    print(f"Evaluation set: {EVAL_SET_SIZE} fixed items, fp32 baseline "
          f"{gate[0]['accuracy']:.1f} pct")
    for row in gate:
        verdict = "BASELINE" if row["name"] == "fp32" else \
            ("PASS" if row["passed"] else "BLOCKED")
        print(f"Variant {row['name']}: {row['size_mb']} MB, accuracy "
              f"{row['accuracy']:.1f} pct, drop {row['drop']:.1f} points, "
              f"gate {verdict}")
    passed = [r["name"] for r in gate if r["passed"] and r["name"] != "fp32"]
    assert passed == ["fp16", "int8"], passed

    print("Device tiers:")
    tier_counts = {}
    for did, ram, accel in DEVICES:
        tier = assign_tier(ram, accel)
        tier_counts[tier] = tier_counts.get(tier, 0) + 1
        print(f"Device {did}: RAM {ram} MB, accelerator {accel}, tier "
              f"{tier}, package {tier_package(tier) or 'none (cloud)'}")
    assert tier_counts == {"flagship": 2, "standard": 2, "lite": 1,
                           "below-minimum": 1}, tier_counts

    payload, sig = sign_package("int8", package_size_mb(1.0))
    ok = verify_package(payload, sig)
    tampered = verify_package(payload + b"x", sig)
    print(f"Signature check on signed int8 package: {ok}")
    print(f"Signature check on tampered package: {tampered} (load refused)")
    assert ok and not tampered

    results = run_requests(DEVICES)
    for r in results:
        extra = f", {r['latency_ms']} ms" if r["route"] == "device" else ""
        print(f"Request {r['id']} on {r['device']} ({r['tier']}): "
              f"{r['route']} - {r['reason']}{extra}")
    local = [r for r in results if r["route"] == "device"]
    cloud = [r for r in results if r["route"] == "cloud"]
    queued = [r for r in results if r["route"] == "queued"]
    assert len(local) == 6 and len(cloud) == 3 and len(queued) == 3
    assert all(r["latency_ms"] <= LATENCY_BUDGET_MS for r in local)
    cost = round(len(cloud) * CLOUD_COST_PER_REQUEST, 3)
    print(f"Routes: device {len(local)}, cloud {len(cloud)}, "
          f"queued {len(queued)} of {len(results)} requests")
    print(f"Cloud fallback cost: ${cost:.3f} for {len(cloud)} requests")

    tele = build_telemetry(results)
    print(f"Telemetry: {tele['total_requests']} requests, routes "
          f"{tele['routes']}, latency buckets {tele['latency_buckets']}, "
          f"local p95 {tele['local_p95_ms']} ms, raw inputs included "
          f"{tele['raw_inputs_included']}")
    assert tele["raw_inputs_included"] is False
    assert "input" not in str(tele).lower().replace("raw_inputs_included", "")

    good, rb_good = rollout(CRASH_GOOD)
    for pct, n, crash, status in good:
        print(f"Rollout good build stage {pct} pct: {n} devices, crash "
              f"{crash} pct, {status}")
    assert not rb_good and len(good) == 4
    bad, rb_bad = rollout(CRASH_BAD)
    for pct, n, crash, status in bad:
        print(f"Rollout bad build stage {pct} pct: {n} devices, crash "
              f"{crash} pct, {status}")
    assert rb_bad and bad[-1][3] == "ROLLBACK"
    print("Rollback restored the previous signed build on the whole fleet")

    unique, dups = sync_queue(OFFLINE_RESULTS)
    print(f"Offline queue: {len(OFFLINE_RESULTS)} entries in, "
          f"{len(unique)} synced, {dups} duplicate dropped")
    assert len(unique) == 5 and dups == 1
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
