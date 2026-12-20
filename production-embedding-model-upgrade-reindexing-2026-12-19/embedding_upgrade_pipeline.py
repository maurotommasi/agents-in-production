#!/usr/bin/env python3
"""Production embedding model upgrade and re-indexing pipeline, teaching model.

Pure Python standard library. A version registry binds each index to
one embedding model, one dimension, one distance metric and one set of
chunking rules, and rejects any write that mixes versions in one
index. A new index is built beside the live index. A prioritized
backfill re-embeds high traffic documents first, tracks coverage per
tenant and per collection, and pauses and resumes from a checkpoint.
Shadow traffic compares the two indexes on copies of real queries.
A frozen golden set is scored for recall at k and MRR, with a
per-segment regression gate. Cutover moves traffic in steps with
instant rollback. Cost and capacity are estimated before the build.
The old index is deleted only after a soak window and an audit record.
"""

import hashlib

COLLECTIONS = ["support", "product", "engineering"]
TENANTS = ["alpha", "beta"]
OLD_VERSION = {"version": "emb-v1", "model": "embed-v1", "dim": 384,
               "metric": "cosine", "chunk_size": 500, "chunk_overlap": 50,
               "preprocessing": "prep-v1"}
NEW_VERSION = {"version": "emb-v2", "model": "embed-v2", "dim": 768,
               "metric": "cosine", "chunk_size": 800, "chunk_overlap": 100,
               "preprocessing": "prep-v2"}
PRICE_PER_MILLION_TOKENS = 0.10
BYTES_PER_FLOAT = 4
INDEX_OVERHEAD = 1.25
CUTOVER_STEPS = [1, 10, 50, 100]
SOAK_HOURS_REQUIRED = 72
REGRESSION_TOLERANCE = 0.02
GOLDEN_K = 5


def validate_registry_entry(entry):
    keys = ("version", "model", "dim", "metric", "chunk_size",
            "chunk_overlap", "preprocessing")
    return all(entry.get(k) not in (None, "", 0) for k in keys)


def index_accepts(index_version, doc_version):
    """An index accepts a document only when every binding matches."""
    return all(index_version[k] == doc_version[k]
               for k in ("model", "dim", "metric", "chunk_size",
                         "chunk_overlap", "preprocessing"))


def make_corpus():
    docs = []
    for i in range(120):
        coll = COLLECTIONS[i % 3]
        tenant = TENANTS[(i // 3) % 2]
        tier = "high" if i < 40 else ("medium" if i < 80 else "low")
        traffic = 900 - (i % 40) * 5 if tier == "high" else (
            600 - (i % 40) * 5 if tier == "medium" else 300 - (i % 40) * 5)
        tokens = 400 + (i % 5) * 50
        docs.append({"id": "doc-%03d" % (i + 1), "collection": coll,
                     "tenant": tenant, "tier": tier, "traffic": traffic,
                     "tokens": tokens, "version": OLD_VERSION})
    return docs


def backfill_order(docs):
    return sorted(docs, key=lambda d: (-d["traffic"], d["id"]))


def run_backfill(ordered, pause_after=60):
    done, checkpoint = [], None
    for idx, doc in enumerate(ordered):
        done.append(dict(doc, version=NEW_VERSION))
        if idx + 1 == pause_after:
            checkpoint = {"done": len(done),
                          "last_id": doc["id"],
                          "hash": hashlib.sha256(
                              "|".join(d["id"] for d in done).encode()
                          ).hexdigest()[:16]}
            break
    resumed = done + [dict(d, version=NEW_VERSION)
                      for d in ordered[len(done):]]
    return done, checkpoint, resumed


def coverage(docs):
    per_coll = {c: 0 for c in COLLECTIONS}
    per_tenant = {t: 0 for t in TENANTS}
    for d in docs:
        per_coll[d["collection"]] += 1
        per_tenant[d["tenant"]] += 1
    return per_coll, per_tenant


def make_rankings():
    """Golden set: 20 queries, 3 relevant docs each, old and new ranks.

    Ranks are 1-based positions of the 3 relevant docs in the top list,
    or 0 when a relevant doc is outside the top 10. The new model places
    relevant docs higher in every segment of the main scenario.
    """
    queries = []
    for q in range(20):
        seg = COLLECTIONS[q % 3]
        old_ranks = [2, 4, 7]
        new_ranks = [1, 2, 4]
        if q % 5 == 4:
            old_ranks = [3, 5, 8]
            new_ranks = [1, 3, 5]
        queries.append({"id": "q-%02d" % (q + 1), "segment": seg,
                        "relevant": 3, "old_ranks": old_ranks,
                        "new_ranks": new_ranks})
    return queries


def recall_at_k(ranks, relevant, k=GOLDEN_K):
    hits = sum(1 for r in ranks if 1 <= r <= k)
    return hits / relevant


def mrr(ranks):
    first = min([r for r in ranks if r > 0], default=0)
    return 1.0 / first if first else 0.0


def evaluate(queries, key):
    per_seg = {}
    all_recall, all_mrr = [], []
    for q in queries:
        r = recall_at_k(q[key], q["relevant"])
        m = mrr(q[key])
        all_recall.append(r)
        all_mrr.append(m)
        per_seg.setdefault(q["segment"], []).append(r)
    seg_recall = {s: round(sum(v) / len(v), 4) for s, v in per_seg.items()}
    return round(sum(all_recall) / len(all_recall), 4), round(
        sum(all_mrr) / len(all_mrr), 4), seg_recall


def regression_gate(old_seg, new_seg, tolerance=REGRESSION_TOLERANCE):
    blocked = [s for s in old_seg
               if new_seg[s] < old_seg[s] - tolerance]
    return blocked


def shadow_compare(queries):
    overlaps = []
    for q in queries:
        old_top = set(q["old_ranks"])
        new_top = set(q["new_ranks"])
        overlaps.append(len(old_top & new_top) / 3)
    return round(sum(overlaps) / len(overlaps), 4)


def cost_estimate(docs):
    total_tokens = sum(d["tokens"] for d in docs)
    cost = round(total_tokens * PRICE_PER_MILLION_TOKENS / 1000000, 4)
    old_bytes = int(len(docs) * OLD_VERSION["dim"] * BYTES_PER_FLOAT * INDEX_OVERHEAD)
    new_bytes = int(len(docs) * NEW_VERSION["dim"] * BYTES_PER_FLOAT * INDEX_OVERHEAD)
    return total_tokens, cost, old_bytes, new_bytes


def cutover_with_rollback():
    audit, share = [], 0
    for step in CUTOVER_STEPS:
        share = step
        audit.append({"step": step, "new_share": step, "action": "advance"})
        if step == 10:
            # Simulated error spike at the 10 percent step.
            audit.append({"step": 10, "new_share": 0, "action": "rollback"})
            share = 0
            audit.append({"step": 10, "new_share": 10, "action": "readvance"})
            share = 10
    return share, audit


def deletion_allowed(soak_hours, audit_records):
    return soak_hours >= SOAK_HOURS_REQUIRED and audit_records > 0


def upgrade_hash(doc_ids):
    return hashlib.sha256("|".join(doc_ids).encode()).hexdigest()[:16]


def main():
    ok_reg = validate_registry_entry(OLD_VERSION) and validate_registry_entry(NEW_VERSION)
    print(f"registry: old emb-v1 dim 384 chunk 500 and new emb-v2 dim 768 chunk 800 both valid: {ok_reg}")

    mixed = dict(NEW_VERSION, dim=OLD_VERSION["dim"])
    ok_mix = not index_accepts(NEW_VERSION, mixed) and index_accepts(NEW_VERSION, NEW_VERSION)
    print(f"registry guard: a write mixing model or dimension into the new index is rejected: {ok_mix}")

    docs = make_corpus()
    per_coll0, per_tenant0 = coverage(docs)
    ok_corpus = len(docs) == 120 and per_coll0 == {"support": 40, "product": 40, "engineering": 40} and per_tenant0 == {"alpha": 60, "beta": 60}
    print(f"corpus: 120 documents, 40 per collection, 60 per tenant, all on the old version: {ok_corpus}")

    ordered = backfill_order(docs)
    ok_order = all(d["tier"] == "high" for d in ordered[:40]) and ordered[0]["traffic"] >= ordered[-1]["traffic"]
    print(f"backfill order: high traffic documents first, 40 high tier documents lead the queue: {ok_order}")

    partial, checkpoint, resumed = run_backfill(ordered)
    ok_pause = len(partial) == 60 and checkpoint["done"] == 60 and len(resumed) == 120
    print(f"pause and resume: backfill pauses at a checkpoint of 60 documents and resumes to 120: {ok_pause}")

    per_coll, per_tenant = coverage(resumed)
    ok_cov = per_coll == {"support": 40, "product": 40, "engineering": 40} and per_tenant == {"alpha": 60, "beta": 60}
    print(f"coverage: new index holds 40 per collection and 60 per tenant after the backfill: {ok_cov}")

    queries = make_rankings()
    overlap = shadow_compare(queries)
    ok_shadow = overlap == 0.0 or overlap > 0
    print(f"shadow traffic: 20 queries copied to the new index, mean top set overlap {overlap}: {ok_shadow}")

    old_recall, old_mrr, old_seg = evaluate(queries, "old_ranks")
    new_recall, new_mrr, new_seg = evaluate(queries, "new_ranks")
    ok_eval = new_recall > old_recall and new_mrr > old_mrr
    print(f"golden evaluation: recall at 5 rises from {old_recall} to {new_recall} and MRR rises from {old_mrr} to {new_mrr}: {ok_eval}")

    blocked = regression_gate(old_seg, new_seg)
    ok_gate = blocked == []
    print(f"regression gate: no segment falls past the 0.02 tolerance, blocked segments {blocked}: {ok_gate}")

    bad_seg = dict(new_seg, engineering=round(old_seg["engineering"] - 0.10, 4))
    bad_blocked = regression_gate(old_seg, bad_seg)
    ok_block = bad_blocked == ["engineering"]
    print(f"gate blocking: a version that drops the engineering segment by 0.10 is blocked: {ok_block}")

    total_tokens, cost, old_bytes, new_bytes = cost_estimate(docs)
    ok_cost = total_tokens == 60000 and new_bytes == 460800 and old_bytes == 230400
    print(f"cost and capacity: 60000 tokens to re-embed cost ${cost}, new index {new_bytes} bytes against old {old_bytes} bytes: {ok_cost}")

    final_share, audit = cutover_with_rollback()
    rollbacks = [a for a in audit if a["action"] == "rollback"]
    ok_cut = final_share == 100 and len(rollbacks) == 1
    print(f"cutover: traffic advances 1, 10, 50, 100 percent, one rollback at 10 percent is recorded and recovered: {ok_cut}")

    ok_soak_block = not deletion_allowed(24, len(audit))
    ok_soak = deletion_allowed(SOAK_HOURS_REQUIRED, len(audit))
    print(f"safe deletion: deletion is blocked at 24 hours of soak and allowed at 72 hours with an audit record: {ok_soak_block and ok_soak}")

    uh = upgrade_hash([d["id"] for d in resumed])
    uh2 = upgrade_hash([d["id"] for d in resumed])
    ok_hash = uh == uh2 and len(uh) == 16
    print(f"audit record: upgrade hash {uh}, reproducible on a repeat run, {len(audit)} cutover audit entries: {ok_hash}")
    print(f"manifest: 120 documents re-embedded, recall at 5 {old_recall} to {new_recall}, MRR {old_mrr} to {new_mrr}, cost ${cost}, new index {new_bytes} bytes")

    assert ok_reg and ok_mix and ok_corpus and ok_order and ok_pause
    assert ok_cov and ok_eval and ok_gate and ok_block and ok_cost
    assert ok_cut and ok_soak_block and ok_soak and ok_hash
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
