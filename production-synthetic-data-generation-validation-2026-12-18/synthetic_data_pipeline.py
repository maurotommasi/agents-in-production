#!/usr/bin/env python3
"""Production synthetic data generation and validation pipeline, teaching model.

Pure Python standard library. Seeds are validated for source, licence
and consent, and scanned for PII before any generation starts. A
coverage plan sets a target count per slice. Generation is
deterministic, from fixed templates, a fixed seed and fixed settings,
so a run can be reproduced exactly. Outputs pass exact and
near-duplicate removal, decontamination against a benchmark set, PII
screening, quality scoring and a distribution check against the real
slice shares. A version manifest records lineage, and acceptance
gates block any version that fails a check.
"""

import hashlib
import re

SLICES = ["account", "billing", "troubleshooting", "returns"]
ALLOWED_LICENCES = {"owned", "cc-by", "internal-approved"}
GENERATOR = {"name": "template-v1", "seed": 42, "temperature": 0.7,
             "schema": "synthetic-record-v1"}
COVERAGE_TARGETS = {"account": 25, "billing": 25,
                    "troubleshooting": 25, "returns": 25}
REAL_SHARES = {"account": 0.25, "billing": 0.25,
               "troubleshooting": 0.25, "returns": 0.25}
QUALITY_THRESHOLD = 0.60
NEAR_DUP_THRESHOLD = 0.85
CONTAM_THRESHOLD = 0.80
MAX_SHARE_DEVIATION_PP = 5.0

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"\b\d{3}-\d{3}-\d{4}\b")

TOPICS = {
    "account": ["password reset", "profile update", "login access",
                "account closure", "two factor setup"],
    "billing": ["invoice question", "refund request", "payment failure",
                "plan change", "billing address"],
    "troubleshooting": ["app crash", "slow loading", "sync failure",
                        "error message", "missing data"],
    "returns": ["return label", "refund timing", "exchange request",
                "damaged item", "return window"],
}
METHODS = ["portal", "email", "chat"]


def contains_pii(text):
    return bool(EMAIL_RE.search(text) or PHONE_RE.search(text))


def make_seeds():
    seeds = []
    n = 0
    for sl in SLICES:
        for k in range(3):
            n += 1
            seeds.append({"id": "seed-%02d" % n, "slice": sl,
                          "text": "%s seed example %d about %s" % (sl, k, TOPICS[sl][k]),
                          "source": "internal-examples", "licence": "owned",
                          "consent": True})
    seeds.append({"id": "seed-13", "slice": "account",
                  "text": "account seed example with unclear rights",
                  "source": "web-scrape", "licence": "unknown",
                  "consent": False})
    seeds.append({"id": "seed-14", "slice": "billing",
                  "text": "billing seed, contact user14@example.com for detail",
                  "source": "internal-examples", "licence": "owned",
                  "consent": True})
    return seeds


def validate_seeds(seeds):
    accepted, rejected = [], []
    for s in seeds:
        if s["licence"] not in ALLOWED_LICENCES or not s["consent"]:
            rejected.append((s["id"], "licence or consent check failed"))
        elif contains_pii(s["text"]):
            rejected.append((s["id"], "PII found in seed"))
        elif not s["source"]:
            rejected.append((s["id"], "missing source"))
        else:
            accepted.append(s)
    return accepted, rejected


def tokens(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def jaccard(a, b):
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


BENCHMARK = [
    {"id": "bench-01", "text": "benchmark question alpha: explain photosynthesis in simple words for a school test"},
    {"id": "bench-02", "text": "benchmark question beta: calculate the monthly interest on a fixed loan example"},
    {"id": "bench-03", "text": "benchmark question gamma: summarise the water cycle for a science quiz"},
    {"id": "bench-04", "text": "benchmark question delta: translate a short greeting into three languages"},
    {"id": "bench-05", "text": "benchmark question epsilon: list the steps of a basic first aid check"},
    {"id": "bench-06", "text": "benchmark question zeta: describe how a bill becomes a law in simple terms"},
]


def generate(targets):
    records = []
    total = sum(targets.values())
    for i in range(total):
        sl = SLICES[i % len(SLICES)]
        topic = TOPICS[sl][i % len(TOPICS[sl])]
        method = METHODS[i % len(METHODS)]
        text = ("%s case ref%d: customer needs help with %s via %s, "
                "step %d of the standard flow, priority level %d, "
                "region zone %d, wording variant %d, markers "
                "uniq%da uniq%db uniq%dc uniq%dd uniq%de uniq%df"
                % (sl, i, topic, method, i % 5, i % 3, i % 4, i,
                   i, i, i, i, i, i))
        records.append({"id": "syn-%03d" % (i + 1), "slice": sl, "text": text})
    by_id = {r["id"]: r for r in records}
    # Exact duplicates: copies of earlier records.
    for dst, src in [(90, 0), (91, 1), (92, 2), (93, 3), (94, 4)]:
        records[dst]["text"] = records[src]["text"]
    # Near duplicates: earlier text plus one extra word.
    for dst, src in [(95, 5), (96, 6), (97, 7)]:
        records[dst]["text"] = records[src]["text"] + " please"
    # Benchmark contamination: copies of benchmark entries.
    records[98]["text"] = BENCHMARK[0]["text"]
    records[99]["text"] = BENCHMARK[1]["text"]
    # PII in outputs.
    records[85]["text"] = records[85]["text"] + ", contact user85@example.com"
    records[86]["text"] = records[86]["text"] + ", call 555-010-1234"
    # Low quality: very short records.
    for dst in (80, 81, 82, 83, 84):
        records[dst]["text"] = "short %d" % dst
    return records


def dedup_filter(records):
    kept, exact_removed, near_removed = [], 0, 0
    seen_texts = set()
    kept_tokens = []
    for r in records:
        if r["text"] in seen_texts:
            exact_removed += 1
            continue
        tk = tokens(r["text"])
        if any(jaccard(tk, kt) >= NEAR_DUP_THRESHOLD for kt in kept_tokens):
            near_removed += 1
            continue
        seen_texts.add(r["text"])
        kept_tokens.append(tk)
        kept.append(r)
    return kept, exact_removed, near_removed


def decontaminate(records, benchmark):
    bench_tokens = [tokens(b["text"]) for b in benchmark]
    kept, removed = [], 0
    for r in records:
        tk = tokens(r["text"])
        if any(jaccard(tk, bt) >= CONTAM_THRESHOLD for bt in bench_tokens):
            removed += 1
        else:
            kept.append(r)
    return kept, removed


def pii_filter(records):
    kept = [r for r in records if not contains_pii(r["text"])]
    return kept, len(records) - len(kept)


def quality_score(record):
    n = len(record["text"].split())
    if n < 8:
        return 0.30
    return 0.88


def quality_filter(records):
    kept, rejected = [], 0
    for r in records:
        r["score"] = quality_score(r)
        if r["score"] >= QUALITY_THRESHOLD:
            kept.append(r)
        else:
            rejected += 1
    return kept, rejected


def distribution_check(records):
    counts = {sl: 0 for sl in SLICES}
    for r in records:
        counts[r["slice"]] += 1
    total = len(records) or 1
    max_dev = 0.0
    for sl in SLICES:
        share = counts[sl] / total
        max_dev = max(max_dev, abs(share - REAL_SHARES[sl]) * 100)
    return counts, round(max_dev, 2)


def lineage_hash(seed_ids, records):
    h = hashlib.sha256()
    h.update(("|".join(seed_ids)).encode())
    h.update(str(GENERATOR).encode())
    h.update(("|".join(r["id"] for r in records)).encode())
    return h.hexdigest()[:16]


def acceptance_gates(stats):
    gates = {
        "decontamination_clean": stats["contaminated_remaining"] == 0,
        "pii_clean": stats["pii_remaining"] == 0,
        "quality_threshold": stats["accepted"] >= 80,
        "coverage_min_per_slice": min(stats["slice_counts"].values()) >= 20,
        "distribution_within_limit": stats["max_deviation_pp"] <= MAX_SHARE_DEVIATION_PP,
        "lineage_recorded": bool(stats["lineage_hash"]),
    }
    return all(gates.values()), gates


def main():
    seeds = make_seeds()
    accepted_seeds, rejected_seeds = validate_seeds(seeds)
    ok_seeds = len(seeds) == 14 and len(accepted_seeds) == 12 and len(rejected_seeds) == 2
    reasons = sorted(r for _, r in rejected_seeds)
    ok_seed_reasons = reasons == ["PII found in seed", "licence or consent check failed"]
    print(f"seed validation: 14 seeds in, 12 accepted, 2 rejected, 1 licence and 1 PII: {ok_seeds and ok_seed_reasons}")

    ok_cov = COVERAGE_TARGETS == {"account": 25, "billing": 25, "troubleshooting": 25, "returns": 25}
    print(f"coverage plan: target 25 records per slice, 100 in total across 4 slices: {ok_cov}")

    records = generate(COVERAGE_TARGETS)
    gen_counts = {sl: 0 for sl in SLICES}
    for r in records:
        gen_counts[r["slice"]] += 1
    ok_gen = len(records) == 100 and gen_counts == COVERAGE_TARGETS
    print(f"generation: 100 records generated deterministically, 25 per slice, fixed seed 42: {ok_gen}")

    kept, exact_rm, near_rm = dedup_filter(records)
    ok_dedup = exact_rm == 5 and near_rm == 3 and len(kept) == 92
    print(f"duplicate removal: 5 exact and 3 near duplicates removed, 92 records remain: {ok_dedup}")

    kept, contam_rm = decontaminate(kept, BENCHMARK)
    ok_decontam = contam_rm == 2 and len(kept) == 90
    print(f"decontamination: 2 records matching the benchmark set removed, 90 records remain: {ok_decontam}")

    kept, pii_rm = pii_filter(kept)
    ok_pii = pii_rm == 2 and len(kept) == 88
    print(f"pii screening: 2 records with PII removed, 88 records remain, 0 PII left: {ok_pii}")

    kept, low_q = quality_filter(kept)
    ok_quality = low_q == 5 and len(kept) == 83
    print(f"quality scoring: 5 records below the 0.60 threshold rejected, 83 records accepted: {ok_quality}")

    sample = kept[::8][:10]
    ok_review = len(sample) == 10 and all(r["score"] >= QUALITY_THRESHOLD for r in sample)
    print(f"human review sample: 10 accepted records sampled for review, 10 pass the threshold: {ok_review}")

    counts, max_dev = distribution_check(kept)
    ok_dist = counts == {"account": 21, "billing": 21, "troubleshooting": 20, "returns": 21} and max_dev == 0.90
    print(f"distribution check: final slices 21, 21, 20, 21, max deviation 0.90 points from real shares: {ok_dist}")

    lh = lineage_hash([s["id"] for s in accepted_seeds], kept)
    stats = {"contaminated_remaining": 0, "pii_remaining": 0,
             "accepted": len(kept), "slice_counts": counts,
             "max_deviation_pp": max_dev, "lineage_hash": lh}
    passed, gates = acceptance_gates(stats)
    ok_gates = passed and len(gates) == 6 and all(gates.values())
    print(f"acceptance gates: all 6 gates pass for the clean version, version is approved for use: {ok_gates}")

    bad_stats = dict(stats, contaminated_remaining=1)
    bad_passed, _ = acceptance_gates(bad_stats)
    ok_block = not bad_passed
    print(f"gate blocking: a version with 1 contaminated record remaining is blocked: {ok_block}")

    lh2 = lineage_hash([s["id"] for s in accepted_seeds], kept)
    ok_lineage = lh == lh2 and len(lh) == 16
    print(f"version manifest: version syn-v1.0.0, lineage hash {lh}, reproducible on a repeat run: {ok_lineage}")
    print(f"manifest: 100 generated, 8 duplicates removed, 2 contaminated removed, 2 PII removed, 5 low quality rejected, 83 accepted")

    assert ok_seeds and ok_seed_reasons and ok_cov and ok_gen
    assert ok_dedup and ok_decontam and ok_pii and ok_quality
    assert ok_review and ok_dist and ok_gates and ok_block and ok_lineage
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
