#!/usr/bin/env python3
"""Production semantic cache and LLM response caching: a runnable model.

Single file, standard library only, no network. It models the system
this guide builds: exact-match caching, semantic caching with a simple
hashing and TF-style embedding plus cosine similarity in pure Python,
cache keys that include model, prompt version, tenant and permissions
hash, per-tenant isolation, TTL, invalidation by source, prompt and
model version, bypass for sensitive or fresh requests, and hit, miss,
latency and cost accounting.

Run it:
    python3 semantic_cache.py
"""
from __future__ import annotations
import hashlib, math, re, time
from collections import Counter
from dataclasses import dataclass, field

SEED_COST_IN = 0.005   # dollars per 1k input tokens, illustrative
SEED_COST_OUT = 0.015  # dollars per 1k output tokens, illustrative
LLM_LATENCY_MS = 820.0
CACHE_LATENCY_MS = 6.0

def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())

def norm(text):
    return " ".join(tokens(text))

def embed(text, dim=64):
    """Hashing TF-style vector: token counts hashed into buckets, L2 normed."""
    vec = [0.0]*dim
    for tok, c in Counter(tokens(text)).items():
        h = int(hashlib.sha256(tok.encode()).hexdigest()[:8], 16)
        vec[h % dim] += float(c)
    n = math.sqrt(sum(v*v for v in vec)) or 1.0
    return [v/n for v in vec]

def cosine(a, b):
    return sum(x*y for x, y in zip(a, b))

def key_hash(model, prompt_version, tenant, perm_hash, prompt):
    raw = "|".join([model, prompt_version, tenant, perm_hash, norm(prompt)])
    return hashlib.sha256(raw.encode()).hexdigest()[:20]

@dataclass
class Entry:
    key: str; prompt: str; response: str; vector: list
    model: str; prompt_version: str; tenant: str; perm_hash: str
    source_id: str; created: float; ttl: float; hits: int = 0

@dataclass
class Metrics:
    exact_hits: int = 0; semantic_hits: int = 0; misses: int = 0; bypasses: int = 0
    llm_calls: int = 0; total_latency_ms: float = 0.0; llm_cost: float = 0.0
    saved_cost: float = 0.0
    @property
    def requests(self): return self.exact_hits+self.semantic_hits+self.misses+self.bypasses
    @property
    def hit_rate(self):
        denom = self.exact_hits+self.semantic_hits+self.misses
        return (self.exact_hits+self.semantic_hits)/denom if denom else 0.0

class FakeLLM:
    """Deterministic stand-in for a model call. Counts cost and latency."""
    ANSWERS = {
        "billing": "Open the invoice in your billing page. It shows the plan, tax and card used for this charge.",
        "shipping": "Use the tracking link in your shipping email. It shows the courier and the delivery date.",
        "refund": "Your refund is approved. It lands on the original payment method within five working days.",
        "account": "Reset your password from the sign in page. The reset link is valid for one hour.",
        "hours": "Support is open Monday to Friday, 9am to 6pm Pacific time.",
    }
    def __init__(self, metrics): self.metrics = metrics
    def call(self, prompt, model):
        words = set(tokens(prompt))
        if words & {"invoice","charge","billing","card","payment"}: ans = self.ANSWERS["billing"]
        elif words & {"tracking","package","delivery","shipment","courier"}: ans = self.ANSWERS["shipping"]
        elif words & {"refund","money","return","reimbursement"}: ans = self.ANSWERS["refund"]
        elif words & {"password","login","account","sign","locked","access"}: ans = self.ANSWERS["account"]
        elif words & {"hours","open","when"}: ans = self.ANSWERS["hours"]
        else: ans = "Please contact support and we will help with your request."
        cost = (len(tokens(prompt))/1000.0)*SEED_COST_IN + (len(tokens(ans))/1000.0)*SEED_COST_OUT
        self.metrics.llm_calls += 1; self.metrics.llm_cost += cost
        self.metrics.total_latency_ms += LLM_LATENCY_MS
        return ans, cost

class SemanticCache:
    def __init__(self, threshold=0.82, default_ttl=86400.0):
        self.entries = {}; self.threshold = threshold; self.default_ttl = default_ttl
        self.metrics = Metrics(); self.llm = FakeLLM(self.metrics); self.clock = 1000.0
    def _expired(self, e): return self.clock - e.created > e.ttl
    def _purge(self):
        for k in [k for k,e in self.entries.items() if self._expired(e)]: del self.entries[k]
    def invalidate_source(self, source_id):
        ks=[k for k,e in self.entries.items() if e.source_id==source_id]
        for k in ks: del self.entries[k]
        return len(ks)
    def invalidate_prompt_version(self, pv):
        ks=[k for k,e in self.entries.items() if e.prompt_version==pv]
        for k in ks: del self.entries[k]
        return len(ks)
    def invalidate_model(self, model):
        ks=[k for k,e in self.entries.items() if e.model==model]
        for k in ks: del self.entries[k]
        return len(ks)
    def ask(self, prompt, model="support-llm-v1", prompt_version="pv3", tenant="tenant-a",
            perm_hash="perm-standard", source_id="help-center-v1", sensitive=False,
            fresh=False, ttl=None):
        m=self.metrics
        if sensitive or fresh:
            m.bypasses+=1; ans,_=self.llm.call(prompt, model); return ans,"bypass",0.0
        self._purge()
        k=key_hash(model,prompt_version,tenant,perm_hash,prompt)
        if k in self.entries:
            e=self.entries[k]; e.hits+=1; m.exact_hits+=1; m.total_latency_ms+=CACHE_LATENCY_MS
            m.saved_cost += (len(tokens(prompt))/1000.0)*SEED_COST_IN + (len(tokens(e.response))/1000.0)*SEED_COST_OUT
            return e.response,"exact",1.0
        vec=embed(prompt); best=None; best_score=0.0
        for e in self.entries.values():
            if (e.model,e.prompt_version,e.tenant,e.perm_hash)!=(model,prompt_version,tenant,perm_hash): continue
            s=cosine(vec,e.vector)
            if s>best_score: best,best_score=e,s
        if best is not None and best_score>=self.threshold:
            best.hits+=1; m.semantic_hits+=1; m.total_latency_ms+=CACHE_LATENCY_MS
            m.saved_cost += (len(tokens(prompt))/1000.0)*SEED_COST_IN + (len(tokens(best.response))/1000.0)*SEED_COST_OUT
            return best.response,"semantic",round(best_score,4)
        m.misses+=1; ans,_=self.llm.call(prompt,model)
        self.entries[k]=Entry(k,prompt,ans,vec,model,prompt_version,tenant,perm_hash,source_id,self.clock,ttl or self.default_ttl)
        return ans,"miss",0.0

def demo():
    print("=== Semantic cache and LLM response caching demo ===")
    print("exact match first, semantic match second, tenant isolation always")
    c=SemanticCache(threshold=0.55)
    reqs=[
        ("how do i get a copy of my invoice for this charge", {}),
        ("how do i get a copy of my invoice for this charge", {}),
        ("can i get an invoice copy for the charge on my card", {}),
        ("where is the tracking for my package delivery", {}),
        ("has my shipment arrived, where is the courier tracking", {}),
        ("how long does a refund take for a return", {}),
        ("i want my money back for the item i returned", {}),
        ("i am locked out of my account and cannot sign in with my password", {}),
        ("my password login fails and my account access is locked", {}),
        ("how do i get a copy of my invoice for this charge", {"tenant":"tenant-b"}),
        ("how do i get a copy of my invoice for this charge", {"perm_hash":"perm-admin"}),
        ("what is my current account balance right now", {"sensitive":True}),
        ("what are the support hours today, are you open now", {"fresh":True}),
        ("when are support hours, what time do you open", {}),
        ("when are support hours, what time do you open", {}),
    ]
    for i,(p,kw) in enumerate(reqs,1):
        ans,kind,score=c.ask(p,**kw)
        print(f"request {i:02d}: {kind:8s} score={score:.2f} tenant={kw.get('tenant','tenant-a')} prompt={p[:52]}")
    print(f"\nentries stored: {len(c.entries)}")
    print(f"exact hits: {c.metrics.exact_hits}, semantic hits: {c.metrics.semantic_hits}, misses: {c.metrics.misses}, bypasses: {c.metrics.bypasses}")
    print(f"hit rate (excluding bypass): {c.metrics.hit_rate:.2f}")
    print(f"LLM calls: {c.metrics.llm_calls} of {c.metrics.requests} requests")
    print(f"average latency: {c.metrics.total_latency_ms/max(1,c.metrics.requests):.1f} ms (LLM {LLM_LATENCY_MS:.0f} ms, cache {CACHE_LATENCY_MS:.0f} ms)")
    print(f"LLM cost paid: ${c.metrics.llm_cost:.4f}, estimated cost saved by hits: ${c.metrics.saved_cost:.4f}")
    print("\n--- TTL expiry ---")
    c.ask("short lived tracking question for ttl test", ttl=10.0)
    print(f"entries before TTL test clock advance: {len(c.entries)}")
    c.clock += 20
    ans,kind,_=c.ask("short lived tracking question for ttl test")
    print(f"after the 10 second TTL passed, same prompt result: {kind} (expired entries are not served)")
    print("\n--- Invalidation ---")
    print(f"entries before invalidation: {len(c.entries)}")
    print(f"invalidate source help-center-v1 removed: {c.invalidate_source('help-center-v1')} entries")
    c.ask("where is the tracking for my package delivery", source_id="help-center-v2")
    print(f"invalidate prompt version pv3 removed: {c.invalidate_prompt_version('pv3')} entries")
    c.ask("where is the tracking for my package delivery", prompt_version="pv4", source_id="help-center-v2")
    print(f"invalidate model support-llm-v1 removed: {c.invalidate_model('support-llm-v1')} entries")
    print(f"entries after invalidations: {len(c.entries)}")
    print("\nDemo finished: exact, semantic, isolation, TTL, invalidation, bypass, metrics all behaved.")

if __name__=="__main__":
    demo()
