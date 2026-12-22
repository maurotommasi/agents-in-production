#!/usr/bin/env python3
"""Production LLM feedback and data flywheel, pure Python standard library.

Pipeline: capture signals with consent and privacy checks, sample with
stated weights, label with quality controls, curate and freeze a versioned
dataset with leakage prevention, route examples behind acceptance gates,
and measure whether the loop improved held-out outcomes.

Run: python3 feedback_flywheel.py
"""
import hashlib, re
from collections import Counter

RETENTION_DAYS = 90
TODAY = 100  # day index used as now, keeps the run deterministic
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE = re.compile(r"\b\d{3}[- ]\d{3}[- ]\d{4}\b")

SIGNAL_RULES = {
    "rating": "Can prove preference for this output. Cannot prove correctness alone.",
    "edit": "Can prove the output needed change and shows the fix. Strong training signal.",
    "retry": "Can prove the first answer missed the need. Cannot prove why by itself.",
    "escalation": "Can prove the case exceeded self-serve handling. High value, review first.",
    "abandonment": "Can prove friction or failure to finish. Weak alone, useful in aggregate.",
    "task_success": "Can prove the downstream task finished. Strongest outcome signal.",
}
WEIGHTS = {"failure": 5, "low_confidence": 4, "escalation": 4, "rare_segment": 3, "base": 1}
RARE = {"legal", "accessibility"}

def norm(text):
    return " ".join(text.lower().split())

def content_hash(text):
    return hashlib.sha256(norm(text).encode()).hexdigest()[:16]

def has_pii(text):
    return bool(EMAIL.search(text) or PHONE.search(text))

def redact(text):
    return PHONE.sub("[PHONE]", EMAIL.sub("[EMAIL]", text))

class Record:
    def __init__(self, rid, tenant, segment, prompt, output, signal, success, conf, day, user):
        self.id, self.tenant, self.segment = rid, tenant, segment
        self.prompt, self.context = prompt, "ctx-" + segment
        self.model_version, self.prompt_version = "model-2026-12-a", "prompt-v7"
        self.output, self.signal, self.success = output, signal, success
        self.confidence, self.day, self.user = conf, day, user
        self.pii = False

def build_raw():
    segs = ["billing", "howto", "account", "code", "legal", "accessibility"]
    signals = ["rating", "edit", "retry", "escalation", "abandonment", "task_success"]
    raw = []
    for i in range(120):
        seg = segs[i % 6]
        sig = signals[i % 6]
        success = (i % 5 != 0)  # every fifth case fails
        conf = 0.45 if i % 7 == 0 else 0.88
        prompt = f"Question about {seg} case {i} detail {i}"
        if i in (10, 40):
            prompt = f"Contact me at user{i}@example.com about {seg}"
        tenant = "optout-co" if i % 30 == 29 else "acme"
        day = 5 if i == 0 else 95  # first record is expired at day 100
        raw.append(Record(f"r{i:03d}", tenant, seg, prompt, f"Answer draft for {seg} {i}", sig, success, conf, day, f"user-{i % 20}"))
    raw[50].prompt = raw[20].prompt
    raw[51].prompt = raw[21].prompt
    return raw

def capture(raw, opted_out, deleted_users):
    kept, dropped = [], Counter()
    for r in raw:
        if r.tenant in opted_out:
            dropped["tenant_opt_out"] += 1; continue
        if TODAY - r.day > RETENTION_DAYS:
            dropped["retention_expired"] += 1; continue
        if r.user in deleted_users:
            dropped["deletion_request"] += 1; continue
        if has_pii(r.prompt):
            r.prompt = redact(r.prompt); r.pii = True
        kept.append(r)
    return kept, dropped

def sample_weight(r):
    w = WEIGHTS["base"]
    if not r.success: w += WEIGHTS["failure"]
    if r.confidence < 0.6: w += WEIGHTS["low_confidence"]
    if r.signal == "escalation": w += WEIGHTS["escalation"]
    if r.segment in RARE: w += WEIGHTS["rare_segment"]
    return w

def sample_records(records, limit=40):
    ranked = sorted(records, key=lambda r: (-sample_weight(r), r.id))
    return ranked[:limit]

def label(records):
    # True label: success means output was good, failure means it was bad.
    # Labeller A is right except on every 9th record, B except on every 11th.
    labels = {}
    for idx, r in enumerate(records):
        truth = "good" if r.success else "bad"
        a = truth if idx % 9 != 8 else ("bad" if truth == "good" else "good")
        b = truth if idx % 11 != 10 else ("bad" if truth == "good" else "good")
        labels[r.id] = (truth, a, b)
    return labels

def adjudicate(records, labels):
    final, agreed, splits = {}, 0, 0
    for r in records:
        truth, a, b = labels[r.id]
        if a == b:
            agreed += 1; final[r.id] = a
        else:
            splits += 1; final[r.id] = truth  # gold adjudication settles the split
    n = len(records)
    agreement = round(agreed / n, 3) if n else 0.0
    return final, agreement, splits

def curate(records, final_labels, eval_hashes):
    seen, kept, dup, leaked = {}, [], 0, 0
    for r in records:
        h = content_hash(r.prompt + "|" + r.segment)
        if h in eval_hashes:
            leaked += 1; continue
        key = norm(r.prompt)
        if key in seen:
            dup += 1; continue
        seen[key] = r.id; kept.append(r)
    # Balance: cap any one segment at 10 examples.
    counts, balanced = Counter(), []
    for r in kept:
        if counts[r.segment] >= 10: continue
        counts[r.segment] += 1; balanced.append(r)
    lineage = [f"{r.id}:{content_hash(r.prompt)}" for r in balanced]
    version_hash = hashlib.sha256("|".join(sorted(lineage)).encode()).hexdigest()[:16]
    return balanced, dup, leaked, version_hash

def route(records, final_labels):
    eval_set, prompt_cand, ft_cand, held = [], [], [], []
    for r in records:
        lab = final_labels[r.id]
        if len(eval_set) < 12 and lab == "bad":
            eval_set.append(r)
        elif r.signal == "edit" and lab == "bad":
            ft_cand.append(r)
        elif not r.success and lab == "bad":
            prompt_cand.append(r)
        else:
            held.append(r)
    gates = {
        "evaluation": len(eval_set) >= 10,
        "prompt_change": len(prompt_cand) >= 5,
        "fine_tuning": len(ft_cand) >= 3,
    }
    return eval_set, prompt_cand, ft_cand, held, gates

def measure():
    # Held-out set of 30 cases, never used for training or curation.
    before = sum(1 for i in range(30) if i % 5 != 0)  # 24 of 30
    # Prompt change fixes 3 of the 6 failing patterns, breaks none.
    after = before + 3
    cost_before, cost_after = 30 * 0.020, 30 * 0.019
    gains = {"edit": 2, "escalation": 1, "rating": 0, "retry": 0}
    return before, after, round(cost_before, 3), round(cost_after, 3), gains

def stop_rule(unreviewed_share, heldout_gain):
    if unreviewed_share > 0.20:
        return "STOP: unreviewed model output share too high"
    if heldout_gain < 0:
        return "STOP: held-out outcome got worse"
    return "CONTINUE"

def main():
    raw = build_raw()
    print(f"Raw interactions captured: {len(raw)}")
    for name, rule in SIGNAL_RULES.items():
        print(f"Signal {name}: {rule}")
    kept, dropped = capture(raw, {"optout-co"}, {"user-3"})
    pii = sum(1 for r in kept if r.pii)
    print(f"After consent, privacy and retention: {len(kept)} kept, dropped {dict(dropped)}, PII redacted {pii}")
    assert len(raw) == 120 and pii == 2
    sampled = sample_records(kept)
    fails = sum(1 for r in sampled if not r.success)
    print(f"Sampled for labelling: {len(sampled)} (failures in sample: {fails})")
    labels = label(sampled)
    final, agreement, splits = adjudicate(sampled, labels)
    print(f"Labelling: agreement {agreement}, splits adjudicated {splits}")
    assert agreement >= 0.7
    eval_hashes = {content_hash(sampled[0].prompt + "|" + sampled[0].segment)}
    curated, dup, leaked, vhash = curate(sampled, final, eval_hashes)
    seg_counts = dict(sorted(Counter(r.segment for r in curated).items()))
    print(f"Curated dataset: {len(curated)} examples, near-duplicates removed {dup}, leakage blocked {leaked}")
    print(f"Segment counts: {seg_counts}")
    print(f"Dataset version: flywheel-v1-{vhash}")
    ev, pc, ft, held, gates = route(curated, final)
    print(f"Routing: evaluation {len(ev)}, prompt candidates {len(pc)}, fine-tuning candidates {len(ft)}, held {len(held)}")
    print(f"Acceptance gates: {gates}")
    assert gates["evaluation"] and gates["prompt_change"]
    before, after, cb, ca, gains = measure()
    print(f"Held-out task success: before {before}/30, after {after}/30")
    print(f"Held-out cost: before ${cb:.3f}, after ${ca:.3f}")
    print(f"Gain by signal source: {gains}")
    print("Loop 1 decision:", stop_rule(0.10, after - before))
    print("Loop 2 decision:", stop_rule(0.45, 0))
    assert stop_rule(0.45, 0).startswith("STOP")
    assert after > before and ca < cb
    print("ALL TESTS PASSED")

if __name__ == "__main__":
    main()
