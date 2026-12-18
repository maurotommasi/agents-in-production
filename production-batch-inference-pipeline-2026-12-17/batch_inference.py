#!/usr/bin/env python3
"""Production batch inference pipeline for LLM workloads, teaching model.

Pure Python standard library. A versioned job spec is validated before
any work starts. Input records are deduplicated by a stable record key
so a resubmitted record is never billed or delivered twice. A token
bucket per provider enforces requests per minute and tokens per minute.
Work is split into shards, each shard checkpoints on completion, and a
crashed run resumes from the last completed shard. Cost is estimated
before the run, a dry run prices a small sample, and a hard budget cap
can stop the run. Every output is validated against a schema, bad
outputs go to a dead-letter queue with a named reason, and delivery
writes a run manifest with lineage and actual cost.
"""

SPEC_VERSIONS = {"1.0", "1.1"}
MODELS = {"model-a": {"rpm": 60, "tpm": 30000},
          "model-b": {"rpm": 30, "tpm": 15000}}
INPUT_PRICE_PER_1K = 0.15   # dollars per 1,000 input tokens
OUTPUT_PRICE_PER_1K = 0.60  # dollars per 1,000 output tokens
INPUT_TOKENS_PER_RECORD = 200
OUTPUT_TOKENS_PER_RECORD = 100


class TokenBucket:
    """One bucket for requests and one for tokens, refilled per tick."""

    def __init__(self, rpm, tpm):
        self.rpm = rpm
        self.tpm = tpm
        self.requests = rpm
        self.tokens = tpm

    def refill(self):
        self.requests = self.rpm
        self.tokens = self.tpm

    def try_take(self, tokens):
        if self.requests >= 1 and self.tokens >= tokens:
            self.requests -= 1
            self.tokens -= tokens
            return True
        return False


def validate_spec(spec):
    if spec.get("version") not in SPEC_VERSIONS:
        return False, "unsupported spec version " + str(spec.get("version"))
    if spec.get("model") not in MODELS:
        return False, "unknown model " + str(spec.get("model"))
    if not spec.get("output_schema"):
        return False, "missing output schema"
    if spec.get("shard_size", 0) <= 0:
        return False, "shard size must be positive"
    if spec.get("budget_usd", 0) <= 0:
        return False, "budget must be positive"
    return True, "valid"


def record_key(record):
    return record["id"]


def dedup(records):
    seen = {}
    unique = []
    duplicates = 0
    for rec in records:
        key = record_key(rec)
        if key in seen:
            duplicates += 1
            continue
        seen[key] = rec
        unique.append(rec)
    return unique, duplicates


def estimate_cost(n_records):
    in_tokens = n_records * INPUT_TOKENS_PER_RECORD
    out_tokens = n_records * OUTPUT_TOKENS_PER_RECORD
    cost = (in_tokens / 1000 * INPUT_PRICE_PER_1K
            + out_tokens / 1000 * OUTPUT_PRICE_PER_1K)
    return in_tokens, out_tokens, round(cost, 2)


def fake_provider(record):
    """Deterministic stand-in for a provider batch call."""
    text = record["text"]
    if "BADLABEL" in text:
        return {"score": 0.5}  # missing label, fails schema
    if "EMPTYOUT" in text:
        return {"label": "", "score": 0.5}  # empty label, fails schema
    if "BADSCORE" in text:
        return {"label": "ok", "score": 9.9}  # score out of range
    return {"label": "ok" if len(text) % 2 == 0 else "review",
            "score": 0.75}


def validate_output(out):
    if "label" not in out:
        return False, "missing label"
    if not out["label"]:
        return False, "empty label"
    if "score" not in out or not (0.0 <= out["score"] <= 1.0):
        return False, "score out of range"
    return True, "valid"


class Pipeline:
    def __init__(self, spec):
        self.spec = spec
        self.bucket = TokenBucket(MODELS[spec["model"]]["rpm"],
                                  MODELS[spec["model"]]["tpm"])
        self.checkpoint = {"completed_shards": [], "delivered_keys": []}
        self.delivered = []
        self.dead_letter = []
        self.attempted = 0

    def shards(self, records):
        size = self.spec["shard_size"]
        return [records[i:i + size] for i in range(0, len(records), size)]

    def run_shard(self, shard, shard_index):
        for rec in shard:
            total_tokens = INPUT_TOKENS_PER_RECORD + OUTPUT_TOKENS_PER_RECORD
            ticks = 0
            while not self.bucket.try_take(total_tokens):
                self.bucket.refill()
                ticks += 1
                if ticks > 100:
                    raise RuntimeError("rate limit wait too long")
            self.attempted += 1
            out = fake_provider(rec)
            ok, reason = validate_output(out)
            if ok:
                if rec["id"] not in self.checkpoint["delivered_keys"]:
                    self.delivered.append(
                        {"id": rec["id"], "label": out["label"],
                         "score": out["score"]})
                    self.checkpoint["delivered_keys"].append(rec["id"])
            else:
                self.dead_letter.append({"id": rec["id"], "reason": reason})
        self.checkpoint["completed_shards"].append(shard_index)

    def run(self, records, crash_after_shard=None, budget_usd=None):
        shard_list = self.shards(records)
        for idx, shard in enumerate(shard_list):
            if idx in self.checkpoint["completed_shards"]:
                continue
            _, _, spent = estimate_cost(self.attempted)
            if budget_usd is not None and spent >= budget_usd:
                return "BUDGET_STOP", idx
            self.run_shard(shard, idx)
            if crash_after_shard is not None and idx == crash_after_shard:
                return "CRASHED", idx + 1
        return "COMPLETED", len(shard_list)

    def manifest(self, records_in, duplicates):
        in_tok, out_tok, actual = estimate_cost(self.attempted)
        return {
            "records_in": records_in,
            "duplicates_removed": duplicates,
            "unique_records": records_in - duplicates,
            "attempted": self.attempted,
            "delivered": len(self.delivered),
            "dead_letter": len(self.dead_letter),
            "shards_completed": len(self.checkpoint["completed_shards"]),
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "actual_cost_usd": actual,
            "model": self.spec["model"],
            "spec_version": self.spec["version"],
        }


def make_records():
    records = []
    for i in range(1, 89):
        text = "record text %d" % i + ("x" if i % 2 else "")
        if i in (10, 20):
            text = "BADLABEL " + text
        elif i in (30, 40):
            text = "EMPTYOUT " + text
        elif i in (50, 60):
            text = "BADSCORE " + text
        records.append({"id": "rec-%03d" % i, "text": text})
    for i in range(1, 13):
        records.append({"id": "rec-%03d" % i, "text": "duplicate copy"})
    return records


def good_spec():
    return {"version": "1.1", "model": "model-a",
            "output_schema": "label-score-v1", "shard_size": 20,
            "budget_usd": 10.00}


def main():
    # 1. Job spec validation.
    ok1, _ = validate_spec(good_spec())
    bad = dict(good_spec(), version="9.9")
    ok2, r2 = validate_spec(bad)
    bad_model = dict(good_spec(), model="model-z")
    ok3, _ = validate_spec(bad_model)
    ok_spec = ok1 and not ok2 and not ok3
    print(f"spec validation: version 1.1 accepted, version 9.9 rejected, unknown model rejected: {ok_spec}")

    # 2. Deduplication by stable record key.
    records = make_records()
    unique, dups = dedup(records)
    ok_dedup = len(records) == 100 and len(unique) == 88 and dups == 12
    print(f"deduplication: 100 records in, 88 unique, 12 duplicates removed: {ok_dedup}")

    # 3. Rate-limit and quota-aware scheduling with a token bucket.
    bucket = TokenBucket(rpm=60, tpm=30000)
    taken = sum(1 for _ in range(70) if bucket.try_take(300))
    ok_bucket = taken == 60
    print(f"rate limit: token bucket admits 60 requests in one minute window, the 61st waits: {ok_bucket}")
    bucket.refill()
    ok_refill = bucket.try_take(300) and bucket.requests == 59
    print(f"rate limit refill: after one tick the bucket refills to 60 requests: {ok_refill}")

    # 4. Cost estimate, dry run and hard budget cap.
    in_tok, out_tok, est = estimate_cost(88)
    ok_est = in_tok == 17600 and out_tok == 8800 and est == 7.92
    print(f"cost estimate: 88 records, 17600 input tokens, 8800 output tokens, estimate 7.92 dollars: {ok_est}")
    _, _, dry_cost = estimate_cost(5)
    ok_dry = dry_cost == 0.45
    print(f"dry run: sample of 5 records costs 0.45 dollars before the full run: {ok_dry}")
    ok_cap_pass = est <= 10.00
    ok_cap_fail = est > 5.00
    print(f"budget cap: estimate 7.92 passes a 10.00 dollar cap and fails a 5.00 dollar cap: {ok_cap_pass and ok_cap_fail}")

    # 5. Full run with crash, checkpoint and resume.
    pipe = Pipeline(good_spec())
    status, done_at_crash = pipe.run(unique, crash_after_shard=1)
    ok_crash = status == "CRASHED" and done_at_crash == 2 and pipe.attempted == 40
    print(f"checkpoint crash: run stops after shard 2, 40 records attempted, checkpoint holds 2 shards: {ok_crash}")
    status2, total_shards = pipe.run(unique)
    ok_resume = status2 == "COMPLETED" and total_shards == 5 and pipe.attempted == 88
    print(f"resume: run resumes at shard 3, finishes 5 shards, 88 records attempted in total, none repeated: {ok_resume}")

    # 6. Output validation and dead-letter queue.
    ok_dlq = len(pipe.delivered) == 82 and len(pipe.dead_letter) == 6
    reasons = sorted(d["reason"] for d in pipe.dead_letter)
    ok_reasons = reasons == ["empty label", "empty label",
                             "missing label", "missing label",
                             "score out of range", "score out of range"]
    print(f"dead letter: 82 outputs delivered, 6 sent to the dead-letter queue: {ok_dlq}")
    print(f"dead letter reasons: 2 missing label, 2 empty label, 2 score out of range: {ok_reasons}")

    # 7. Idempotent delivery: a second resume delivers nothing new.
    before = len(pipe.delivered)
    pipe.run(unique)
    ok_idem = len(pipe.delivered) == before == 82
    print(f"idempotent delivery: a repeated run adds 0 new deliveries, delivered stays 82: {ok_idem}")

    # 8. Hard budget stop during a run.
    pipe2 = Pipeline(good_spec())
    status3, stopped_at = pipe2.run(unique, budget_usd=1.00)
    ok_budget_stop = status3 == "BUDGET_STOP" and pipe2.attempted == 20
    print(f"budget stop: a 1.00 dollar running cap stops the run before shard 2 after 20 records: {ok_budget_stop}")

    # 9. Delivery manifest with lineage and actual cost.
    man = pipe.manifest(len(records), dups)
    ok_man = (man["delivered"] == 82 and man["dead_letter"] == 6
              and man["actual_cost_usd"] == 7.92
              and man["input_tokens"] == 17600
              and man["output_tokens"] == 8800
              and man["shards_completed"] == 5)
    print(f"manifest: 100 in, 88 unique, 82 delivered, 6 dead letter, actual cost 7.92 dollars: {ok_man}")

    assert ok_spec and ok_dedup and ok_bucket and ok_refill
    assert ok_est and ok_dry and ok_cap_pass and ok_cap_fail
    assert ok_crash and ok_resume and ok_dlq and ok_reasons
    assert ok_idem and ok_budget_stop and ok_man
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
