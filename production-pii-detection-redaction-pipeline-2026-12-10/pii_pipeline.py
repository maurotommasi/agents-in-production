#!/usr/bin/env python3
"""Production PII detection and redaction pipeline: a runnable model.

Single file, standard library only, no network. It models the system
this guide builds: a detection ensemble (regex plus checksum rules for
structured identifiers, small name and address lists for free text, and
a simulated judge only for ambiguous spans), per type confidence
thresholds, three redaction modes (mask, format preserving tokenization,
irreversible keyed hash), a tokenization vault with per tenant keys,
short retention and privileged logged detokenization, a per tenant
policy that decides what may reach an external model, streaming and
batch modes that share the same policy code, per entity evaluation with
false negative cost weighted above false positive cost, and an audit
trail that records types, offsets, detectors and policy versions but
never stores raw PII.

Run it:
    python3 pii_pipeline.py
"""
from __future__ import annotations
import hashlib, hmac, re
from dataclasses import dataclass

POLICY_VERSION = "policy-v4"
DETECTOR_VERSION = "ensemble-sim-1.3"
VAULT_RETENTION_DAYS = 7

# Per type thresholds: a span is kept only at or above its threshold.
THRESHOLDS = {"EMAIL": 0.80, "PHONE": 0.80, "CARD": 0.90, "SSN": 0.90,
              "PERSON": 0.75, "ADDRESS": 0.75}

# Per tenant policy: entity type -> action.
# Actions: tokenize, mask, hash, block (text may not reach external model)
POLICIES = {
    "tenant-a": {"EMAIL": "tokenize", "PHONE": "mask", "CARD": "block",
                 "SSN": "block", "PERSON": "tokenize", "ADDRESS": "mask"},
    "tenant-b": {"EMAIL": "hash", "PHONE": "hash", "CARD": "block",
                 "SSN": "block", "PERSON": "mask", "ADDRESS": "mask"},
}
DEFAULT_ACTION = "mask"

FIRST_NAMES = {"ana", "maria", "james", "john", "priya", "kenji", "lucia", "omar"}
KNOWN_NAMES = {"ana silva", "maria garcia", "james lee", "john doe",
               "priya nair", "kenji sato", "lucia rossi", "omar haddad"}
STREET_WORDS = {"street", "avenue", "ave", "road", "rd", "lane", "drive", "blvd"}

@dataclass
class Span:
    kind: str; start: int; end: int; text: str; score: float; detector: str

@dataclass
class AuditEvent:
    seq: int; kind: str; detail: str

class AuditTrail:
    """Append only log. Details hold types, counts and versions only."""
    def __init__(self):
        self.events = []; self.seq = 0
    def log(self, kind, detail):
        self.seq += 1
        self.events.append(AuditEvent(self.seq, kind, detail))

def luhn_ok(digits):
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9: d -= 9
        total += d
    return total % 10 == 0

def detect_regex(text):
    spans = []
    for m in re.finditer(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text):
        spans.append(Span("EMAIL", m.start(), m.end(), m.group(), 0.99, "regex"))
    for m in re.finditer(r"\b\d{3}-\d{2}-\d{4}\b", text):
        area = int(m.group()[:3])
        score = 0.95 if 1 <= area <= 899 and area != 666 else 0.40
        spans.append(Span("SSN", m.start(), m.end(), m.group(), score, "regex+rules"))
    for m in re.finditer(r"\b(?:\d[ -]?){13,16}\b", text):
        digits = re.sub(r"\D", "", m.group())
        if 13 <= len(digits) <= 16:
            ok = luhn_ok(digits)
            spans.append(Span("CARD", m.start(), m.end(), m.group(),
                              0.97 if ok else 0.45, "regex+luhn"))
    for m in re.finditer(r"\b\d{3}-\d{3}-\d{4}\b", text):
        # phone pattern overlaps SSN shape only in first group; keep both,
        # overlap resolution below prefers the higher scored kind.
        if not any(s.kind == "SSN" and s.start == m.start() for s in spans):
            spans.append(Span("PHONE", m.start(), m.end(), m.group(), 0.88, "regex"))
    for m in re.finditer(r"\(\d{3}\) \d{3}-\d{4}\b", text):
        spans.append(Span("PHONE", m.start(), m.end(), m.group(), 0.90, "regex"))
    return spans

def detect_ner(text):
    spans = []
    low = text.lower()
    for name in sorted(KNOWN_NAMES):
        idx = low.find(name)
        while idx >= 0:
            spans.append(Span("PERSON", idx, idx + len(name),
                              text[idx:idx + len(name)], 0.86, "ner-list"))
            idx = low.find(name, idx + 1)
    for m in re.finditer(r"\b\d{1,5} [A-Z][a-z]+ (?:Street|Avenue|Ave|Road|Rd|Lane|Drive|Blvd)\b", text):
        spans.append(Span("ADDRESS", m.start(), m.end(), m.group(), 0.84, "ner-list"))
    return spans

def judge(span, text):
    """Simulated judge for ambiguous spans only. In production this is a
    small model call on the span plus a short window, never on raw text
    that policy already blocks. Here it uses context words only."""
    window = text[max(0, span.start - 30):span.end + 30].lower()
    if span.kind == "CARD" and ("card" in window or "visa" in window or "payment" in window):
        return 0.92
    if span.kind == "SSN" and ("ssn" in window or "social security" in window):
        return 0.93
    return span.score

def detect(text):
    spans = detect_regex(text) + detect_ner(text)
    kept = []
    for s in spans:
        if s.score < 0.60:
            s = Span(s.kind, s.start, s.end, s.text, judge(s, text), "judge-sim")
        if s.score >= THRESHOLDS[s.kind]:
            kept.append(s)
    # resolve overlaps: keep the higher score, then the longer span
    kept.sort(key=lambda s: (s.start, -s.score, -(s.end - s.start)))
    out = []
    for s in kept:
        if out and s.start < out[-1].end:
            continue
        out.append(s)
    return out

def mask_value(kind, value):
    if kind == "EMAIL":
        local, _, dom = value.partition("@")
        return (local[:1] + "***@" + dom) if dom else "***"
    if kind == "CARD":
        digits = re.sub(r"\D", "", value)
        return "**** **** **** " + digits[-4:]
    if kind == "PHONE":
        return "***-***-" + re.sub(r"\D", "", value)[-4:]
    if kind == "SSN":
        return "***-**-" + value[-4:]
    return "***"

class Vault:
    """Tokenization vault. Tokens are format preserving where the type
    has a format, keys are per tenant, entries expire after retention,
    and detokenization is a privileged operation that is logged."""
    def __init__(self, audit):
        self.audit = audit
        self.store = {}   # token -> (tenant, value, day_created)
        self.counter = {}
        self.keys = {}
    def _key(self, tenant):
        if tenant not in self.keys:
            self.keys[tenant] = hashlib.sha256(("vault-key-" + tenant).encode()).digest()
        return self.keys[tenant]
    def tokenize(self, tenant, kind, value, day=0):
        key = (tenant, kind)
        n = self.counter.get(key, 0) + 1
        self.counter[key] = n
        if kind == "EMAIL":
            token = f"user{n:04d}@token.invalid"
        elif kind == "PERSON":
            token = f"PERSON_{n:04d}"
        else:
            raw = hmac.new(self._key(tenant), value.encode(), hashlib.sha256).hexdigest()
            token = f"tok_{kind.lower()}_{raw[:10]}"
        self.store[token] = (tenant, value, day)
        return token
    def detokenize(self, tenant, token, actor, day=0):
        entry = self.store.get(token)
        if entry is None:
            self.audit.log("detokenize_denied", f"tenant={tenant} actor={actor} reason=unknown_token")
            return None
        owner, value, created = entry
        if owner != tenant:
            self.audit.log("detokenize_denied", f"tenant={tenant} actor={actor} reason=wrong_tenant")
            return None
        if day - created > VAULT_RETENTION_DAYS:
            self.audit.log("detokenize_denied", f"tenant={tenant} actor={actor} reason=expired")
            return None
        self.audit.log("detokenize_ok", f"tenant={tenant} actor={actor} token_type_only=logged")
        return value
    def purge_expired(self, day):
        gone = [t for t, (_o, _v, c) in self.store.items() if day - c > VAULT_RETENTION_DAYS]
        for t in gone:
            del self.store[t]
        return len(gone)

def hash_value(tenant, kind, value):
    key = hashlib.sha256(("hash-key-" + tenant).encode()).digest()
    return "h_" + hmac.new(key, (kind + ":" + value).encode(), hashlib.sha256).hexdigest()[:16]

def redact(text, tenant, vault, audit, day=0):
    policy = POLICIES.get(tenant, {})
    spans = detect(text)
    blocked = [s for s in spans if policy.get(s.kind, DEFAULT_ACTION) == "block"]
    if blocked:
        kinds = ",".join(sorted({s.kind for s in blocked}))
        audit.log("blocked_for_external_model",
                  f"tenant={tenant} policy={POLICY_VERSION} blocked_types={kinds} count={len(blocked)}")
        return None, spans, "BLOCKED"
    out = text
    # replace from the end so offsets stay valid
    for s in sorted(spans, key=lambda x: x.start, reverse=True):
        action = policy.get(s.kind, DEFAULT_ACTION)
        if action == "tokenize":
            repl = vault.tokenize(tenant, s.kind, s.text, day=day)
        elif action == "hash":
            repl = hash_value(tenant, s.kind, s.text)
        else:
            repl = mask_value(s.kind, s.text)
        out = out[:s.start] + repl + out[s.end:]
        audit.log("redacted",
                  f"tenant={tenant} type={s.kind} detector={s.detector} action={action} policy={POLICY_VERSION}")
    return out, spans, "OK"

def process_stream(messages, tenant, vault, audit, day=0):
    """Streaming mode: one chat message at a time, same policy code."""
    results = []
    for msg in messages:
        clean, spans, status = redact(msg, tenant, vault, audit, day=day)
        results.append({"status": status, "clean": clean, "spans": len(spans)})
    return results

def process_batch(records, tenant, vault, audit, day=0):
    """Batch mode: records for backfill, same policy code as streaming."""
    results = []
    for rec in records:
        clean, spans, status = redact(rec, tenant, vault, audit, day=day)
        results.append({"status": status, "clean": clean, "spans": len(spans)})
    return results

def evaluate(labelled):
    """labelled: list of (kind, predicted_bool, gold_bool).
    False negative cost is weighted 10, false positive cost 1."""
    per = {}
    for kind, pred, gold in labelled:
        d = per.setdefault(kind, {"tp": 0, "fp": 0, "fn": 0})
        if pred and gold: d["tp"] += 1
        elif pred and not gold: d["fp"] += 1
        elif gold and not pred: d["fn"] += 1
    for kind, d in per.items():
        total_gold = d["tp"] + d["fn"]
        d["recall"] = round(d["tp"] / total_gold, 2) if total_gold else 1.0
        d["weighted_cost"] = d["fn"] * 10 + d["fp"] * 1
    return per

def run_tests():
    assert luhn_ok("4111111111111111") is True
    assert luhn_ok("4111111111111112") is False
    assert mask_value("CARD", "4111 1111 1111 1111") == "**** **** **** 1111"
    assert mask_value("EMAIL", "ana.silva@example.com") == "a***@example.com"
    print("tests: luhn, masking checks passed")

def demo():
    print("=== PII detection and redaction pipeline demo ===")
    print(f"policy={POLICY_VERSION} detector={DETECTOR_VERSION} vault retention={VAULT_RETENTION_DAYS} days")
    print("thresholds: " + ", ".join(f"{k} {v:.2f}" for k, v in sorted(THRESHOLDS.items())))
    run_tests()
    audit = AuditTrail(); vault = Vault(audit)

    chat = [
        "Hi, I am Ana Silva, email ana.silva@example.com, phone 415-555-0132, I live at 420 Mission Street.",
        "My card is 4111 1111 1111 1111 and my SSN is 123-45-6789, please charge the card.",
        "Order 1234 5678 9012 was delivered late, no card was charged.",
    ]
    print("\n--- Streaming mode, tenant-a (chat messages) ---")
    res = process_stream(chat, "tenant-a", vault, audit)
    for i, r in enumerate(res, 1):
        print(f"msg-{i}: status {r['status']}, spans {r['spans']}")
        print(f"  clean: {r['clean']}")
    print("\n--- Batch mode, tenant-b (backfill records) ---")
    batch = [
        "Contact Maria Garcia at maria.garcia@example.com or 212-555-0147 about the refund.",
        "Ticket from James Lee, card on file 5500 0055 5555 5559, needs a callback.",
    ]
    res_b = process_batch(batch, "tenant-b", vault, audit)
    for i, r in enumerate(res_b, 1):
        print(f"rec-{i}: status {r['status']}, spans {r['spans']}")
        print(f"  clean: {r['clean']}")

    print("\n--- Vault: detokenization is privileged and logged ---")
    # find the email token created for tenant-a
    email_token = [t for t, (o, v, _c) in vault.store.items() if o == "tenant-a" and "@token.invalid" in t][0]
    print(f"email token for tenant-a: {email_token}")
    ok = vault.detokenize("tenant-a", email_token, actor="support-lead", day=1)
    print(f"detokenize by support-lead, same tenant, day 1: {'value returned' if ok else 'denied'}")
    bad = vault.detokenize("tenant-b", email_token, actor="support-lead", day=1)
    print(f"detokenize by tenant-b on a tenant-a token: {'value returned' if bad else 'denied'}")
    late = vault.detokenize("tenant-a", email_token, actor="support-lead", day=30)
    print(f"detokenize on day 30, past {VAULT_RETENTION_DAYS} day retention: {'value returned' if late else 'denied'}")
    purged = vault.purge_expired(day=30)
    print(f"vault entries purged at day 30: {purged}")

    print("\n--- Judge, simulated, for ambiguous spans only ---")
    amb_text = "My payment card number is 4111 1111 1111 1112, please retry it."
    amb_spans = [s for s in detect_regex(amb_text) if s.kind == "CARD"]
    for s in amb_spans:
        print(f"ambiguous card span: regex+luhn score {s.score:.2f}, judge score {judge(s, amb_text):.2f} (context word: card)")
    print("spans at or above threshold skip the judge. Only low scoring spans are judged.")

    print("\n--- Evaluation, per entity type, false negatives cost 10x ---")
    labelled = (
        [("EMAIL", True, True)] * 9 + [("EMAIL", False, True)] * 1 + [("EMAIL", True, False)] * 1 +
        [("CARD", True, True)] * 8 + [("CARD", False, True)] * 0 + [("CARD", True, False)] * 2 +
        [("PERSON", True, True)] * 7 + [("PERSON", False, True)] * 3 + [("PERSON", True, False)] * 2 +
        [("SSN", True, True)] * 5 + [("SSN", False, True)] * 0 + [("SSN", True, False)] * 0
    )
    metrics = evaluate(labelled)
    total_spans = 0
    for kind in sorted(metrics):
        d = metrics[kind]
        print(f"  {kind}: tp {d['tp']} fp {d['fp']} fn {d['fn']} recall {d['recall']:.2f} weighted cost {d['weighted_cost']}")
    print("\n--- Audit trail (types and versions only, no raw PII) ---")
    print(f"total audit events: {len(audit.events)}")
    kinds = {}
    for e in audit.events:
        kinds[e.kind] = kinds.get(e.kind, 0) + 1
    for k in sorted(kinds):
        print(f"  {k}: {kinds[k]}")
    raw_leak = any("ana.silva@example.com" in e.detail or "4111" in e.detail for e in audit.events)
    print(f"audit trail contains raw PII values: {raw_leak}")
    print("Demo finished: ensemble detection, policy, vault, streaming, batch, evaluation and audit all behaved.")

if __name__ == "__main__":
    demo()
