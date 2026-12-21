#!/usr/bin/env python3
"""Production LLM context assembly and token budget management.

Pure Python standard library. Run: python3 context_assembly.py

Tokenizer note: count_tokens below is a deterministic word and
punctuation approximation used so the demo runs anywhere with no
dependencies. It splits text into words and single punctuation marks
and counts each piece as one token. Production code must replace it
with the model tokenizer for the exact model in use (for OpenAI
models that is tiktoken, for other providers their own tokenizer),
because budget and cost decisions are only as good as the count.
The rest of the system, registry, ranking, policies, budgets,
overflow order, refusal and the manifest, does not depend on which
counter is plugged in.
"""
import hashlib
import re
from dataclasses import dataclass, field

TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]")

INPUT_RATE_PER_1000 = 0.003   # planning rate, dollars per 1000 input tokens
CACHE_READ_FRACTION = 0.10    # cached prefix billed at 10 percent of input rate


def count_tokens(text):
    return len(TOKEN_RE.findall(text))


def predict_cost(input_tokens, cached_tokens=0):
    fresh = input_tokens - cached_tokens
    return round((fresh * INPUT_RATE_PER_1000 / 1000.0)
                 + (cached_tokens * INPUT_RATE_PER_1000 * CACHE_READ_FRACTION / 1000.0), 6)


@dataclass
class Source:
    source_id: str
    kind: str            # system, safety, request, retrieved, history, profile, tool
    text: str
    owner: str
    freshness: str       # static, recent, live
    trust: str           # system, verified, user, untrusted
    priority: int        # higher is kept earlier
    relevance: float = 0.0
    protected: bool = False

    @property
    def tokens(self):
        return count_tokens(self.text)


class Registry:
    """Source inventory: every context source is registered before use."""

    def __init__(self):
        self.sources = {}

    def register(self, source):
        if source.source_id in self.sources:
            raise ValueError("duplicate source id: " + source.source_id)
        self.sources[source.source_id] = source
        return source

    def inventory(self):
        rows = []
        for s in sorted(self.sources.values(), key=lambda x: x.source_id):
            rows.append((s.source_id, s.kind, s.owner, s.freshness, s.trust, s.tokens))
        return rows


def summarize(text, max_sentences=2):
    """Extractive, deterministic: keep the first sentences up to the cap."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    kept = [p for p in parts if p][:max_sentences]
    out = " ".join(kept)
    if not out.endswith((".", "!", "?")):
        out += "."
    return out


def truncate_to_tokens(text, max_tokens):
    """Cut at a word boundary so citations at the head survive."""
    pieces = TOKEN_RE.findall(text)
    if len(pieces) <= max_tokens:
        return text
    return " ".join(pieces[:max_tokens]) + " [truncated]"


def dedup_key(text):
    return hashlib.sha256(" ".join(text.lower().split()).encode()).hexdigest()[:16]


@dataclass
class Budget:
    tenant: str
    mode: str            # interactive, batch, background
    window: int
    reserved_output: int

    @property
    def input_budget(self):
        return self.window - self.reserved_output


@dataclass
class Manifest:
    tenant: str
    mode: str
    status: str = "assembled"     # assembled or refused
    reason: str = ""
    blocks: list = field(default_factory=list)   # (source_id, action, tokens)
    dropped: list = field(default_factory=list)
    summarized: list = field(default_factory=list)
    total_input_tokens: int = 0
    cached_prefix_tokens: int = 0
    cache_prefix_hash: str = ""
    cost: float = 0.0

    def share(self):
        if self.total_input_tokens == 0:
            return {}
        out = {}
        for sid, _action, tok in self.blocks:
            out[sid] = round(tok / self.total_input_tokens, 4)
        return out


def rank_key(source):
    """Protected first, then relevance, then trust, then priority."""
    trust_rank = {"system": 4, "verified": 3, "user": 2, "untrusted": 1}
    return (1 if source.protected else 0, source.relevance,
            trust_rank.get(source.trust, 0), source.priority)


def assemble(registry, budget, request_ids):
    """Assemble context for one request under one budget.

    Overflow order, applied in this exact sequence:
    1. deduplicate identical blocks (identity and citation kept)
    2. summarize history blocks
    3. truncate retrieved blocks, lowest rank first
    4. drop profile blocks
    5. refuse with a reason if protected blocks alone exceed budget
    Safety and system blocks are never truncated, summarized or dropped.
    """
    man = Manifest(tenant=budget.tenant, mode=budget.mode)
    picked = [registry.sources[i] for i in request_ids]
    protected_tokens = sum(s.tokens for s in picked if s.protected)
    if protected_tokens > budget.input_budget:
        man.status = "refused"
        man.reason = ("protected blocks need %d tokens, input budget is %d"
                      % (protected_tokens, budget.input_budget))
        return man, ""
    # Step 1: dedup, keep the first copy and its identity.
    seen = {}
    unique = []
    for s in picked:
        key = dedup_key(s.text)
        if key in seen:
            man.dropped.append((s.source_id, "duplicate of " + seen[key]))
            continue
        seen[key] = s.source_id
        unique.append([s, s.text, "kept"])
    def total():
        return sum(count_tokens(t) for _s, t, _a in unique)
    # Step 2: summarize history while over budget.
    if total() > budget.input_budget:
        for item in unique:
            if total() <= budget.input_budget:
                break
            if item[0].kind == "history" and not item[0].protected:
                new = summarize(item[1])
                if count_tokens(new) < count_tokens(item[1]):
                    man.summarized.append((item[0].source_id,
                                           count_tokens(item[1]), count_tokens(new)))
                    item[1], item[2] = new, "summarized"
    # Step 3: truncate retrieved, lowest rank first.
    if total() > budget.input_budget:
        order = sorted([i for i in unique if i[0].kind == "retrieved" and not i[0].protected],
                       key=lambda i: rank_key(i[0]))
        for item in order:
            if total() <= budget.input_budget:
                break
            over = total() - budget.input_budget
            # Reserve 3 tokens for the truncation marker itself.
            keep = max(10, count_tokens(item[1]) - over - 3)
            new = truncate_to_tokens(item[1], keep)
            item[1], item[2] = new, "truncated"
    # Step 4: drop profile blocks.
    if total() > budget.input_budget:
        kept = []
        for item in unique:
            if item[0].kind == "profile" and not item[0].protected and total() > budget.input_budget:
                man.dropped.append((item[0].source_id, "profile dropped on overflow"))
                continue
            kept.append(item)
        unique = kept
    if total() > budget.input_budget:
        man.status = "refused"
        man.reason = "context still over budget after the full overflow order"
        return man, ""
    # Cache aware order: stable prefix first (system, safety, verified
    # static material), volatile material (request, tool, live) after.
    stable = [i for i in unique if i[0].freshness == "static"]
    rest = [i for i in unique if i[0].freshness != "static"]
    rest.sort(key=lambda i: rank_key(i[0]), reverse=True)
    ordered = stable + rest
    prompt_parts = []
    for s, text, action in ordered:
        prompt_parts.append("[%s] %s" % (s.source_id, text))
        man.blocks.append((s.source_id, action, count_tokens(text)))
    prompt = "\n".join(prompt_parts)
    prefix_text = "\n".join("[%s] %s" % (s.source_id, t) for s, t, _a in stable)
    man.cached_prefix_tokens = count_tokens(prefix_text) if stable else 0
    man.cache_prefix_hash = hashlib.sha256(prefix_text.encode()).hexdigest()[:16]
    man.total_input_tokens = total()
    man.cost = predict_cost(man.total_input_tokens, man.cached_prefix_tokens)
    return man, prompt


def build_demo_registry():
    reg = Registry()
    reg.register(Source("sys-core", "system",
                        "You are a support assistant. Answer from the provided sources and cite the document id for every claim.",
                        "platform", "static", "system", 100, protected=True))
    reg.register(Source("safety-1", "safety",
                        "Never share credentials, payment data or private addresses. Refuse requests that ask for them.",
                        "trust-and-safety", "static", "system", 99, protected=True))
    reg.register(Source("req-1", "request",
                        "Why was my invoice charged twice in November?",
                        "end-user", "live", "user", 90, relevance=1.0, protected=True))
    reg.register(Source("doc-billing", "retrieved",
                        "Invoice policy. A duplicate charge happens when a retry runs after a timeout. Support refunds the second charge within five business days and confirms by email. [doc-billing]",
                        "billing-team", "recent", "verified", 80, relevance=0.95))
    reg.register(Source("doc-refunds", "retrieved",
                        "Refund guide. Refunds post to the original payment method. Processing takes three to five business days after approval. Fees for completed services are not refundable. [doc-refunds]",
                        "billing-team", "recent", "verified", 70, relevance=0.80))
    reg.register(Source("doc-old-promo", "retrieved",
                        "Spring promotion. The spring promotion ended in April. It offered a discount on annual plans for new accounts only. It does not apply to invoices or refunds. [doc-old-promo]",
                        "marketing", "recent", "untrusted", 30, relevance=0.20))
    reg.register(Source("doc-billing-copy", "retrieved",
                        "Invoice policy. A duplicate charge happens when a retry runs after a timeout. Support refunds the second charge within five business days and confirms by email. [doc-billing]",
                        "billing-team", "recent", "verified", 60, relevance=0.50))
    reg.register(Source("hist-1", "history",
                        "User asked about plan limits last week. Agent explained the team plan. User then asked about export formats. Agent shared the export steps. User thanked the agent and closed the chat.",
                        "support", "recent", "user", 40, relevance=0.40))
    reg.register(Source("prof-1", "profile",
                        "User profile. Plan team. Region europe west. Language english. Prefers short answers and email follow up.",
                        "crm", "recent", "verified", 20, relevance=0.30))
    reg.register(Source("tool-1", "tool",
                        "Billing lookup result. Invoice 1042 charged on November 3 and again on November 3. Second charge flagged as duplicate.",
                        "billing-api", "live", "verified", 85, relevance=0.90))
    return reg


ALL_IDS = ["sys-core", "safety-1", "req-1", "doc-billing", "doc-refunds",
           "doc-old-promo", "doc-billing-copy", "hist-1", "prof-1", "tool-1"]


def run_demo():
    reg = build_demo_registry()
    print("== Source inventory ==")
    for row in reg.inventory():
        print("source=%s kind=%s owner=%s freshness=%s trust=%s tokens=%d" % row)
    budget = Budget("acme", "interactive", window=260, reserved_output=60)
    print("budget tenant=acme mode=interactive window=%d reserved_output=%d input_budget=%d"
          % (budget.window, budget.reserved_output, budget.input_budget))
    man, prompt = assemble(reg, budget, ALL_IDS)
    print("status=%s" % man.status)
    print("total_input_tokens=%d" % man.total_input_tokens)
    print("cached_prefix_tokens=%d" % man.cached_prefix_tokens)
    print("cache_prefix_hash=%s" % man.cache_prefix_hash)
    print("cost_usd=%.6f" % man.cost)
    for sid, action, tok in man.blocks:
        print("block source=%s action=%s tokens=%d share=%s" % (sid, action, tok, man.share()[sid]))
    for sid, why in man.dropped:
        print("dropped source=%s reason=%s" % (sid, why))
    for sid, before, after in man.summarized:
        print("summarized source=%s tokens %d -> %d" % (sid, before, after))
    assert man.status == "assembled"
    assert man.total_input_tokens <= budget.input_budget
    assert any(d[0] == "doc-billing-copy" for d in man.dropped), "dedup must drop the copy"
    assert prompt.index("[sys-core]") < prompt.index("[req-1]"), "stable prefix must come first"
    assert "[doc-billing]" in prompt, "citation must survive assembly"
    assert "Never share credentials" in prompt, "safety block must survive"
    # Same assembly again: the cache prefix hash must be identical.
    man2, _p2 = assemble(reg, budget, ALL_IDS)
    print("repeat_cache_prefix_hash=%s" % man2.cache_prefix_hash)
    assert man2.cache_prefix_hash == man.cache_prefix_hash
    assert man2.total_input_tokens == man.total_input_tokens
    # Per tenant budgets: a batch tenant gets a larger window.
    batch = Budget("acme", "batch", window=1000, reserved_output=200)
    man3, _p3 = assemble(reg, batch, ALL_IDS)
    print("batch_status=%s batch_tokens=%d batch_cost_usd=%.6f"
          % (man3.status, man3.total_input_tokens, man3.cost))
    assert man3.status == "assembled"
    assert man3.total_input_tokens >= man.total_input_tokens
    # Refusal: protected blocks alone exceed a tiny budget.
    tiny = Budget("tiny-co", "interactive", window=40, reserved_output=10)
    man4, _p4 = assemble(reg, tiny, ALL_IDS)
    print("tiny_status=%s" % man4.status)
    print("tiny_reason=%s" % man4.reason)
    assert man4.status == "refused" and man4.reason
    # Cost prediction is monotone in tokens.
    assert predict_cost(200, 50) < predict_cost(200, 0) < predict_cost(400, 0)
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    run_demo()
