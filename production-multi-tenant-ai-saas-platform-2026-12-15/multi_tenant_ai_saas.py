#!/usr/bin/env python3
"""Production multi-tenant AI SaaS platform, teaching model.

Pure Python standard library. One tenant template provisions a namespace,
an index, keys and a quota. Every read checks the tenant id. Config is
versioned per tenant. Metering counts each event once by idempotency key.
Quota blocks only the spiking tenant. Offboarding exports, then deletes,
and keeps a deletion record.
"""
import copy


class TenantBlocked(Exception):
    pass


class Platform:
    def __init__(self):
        self.tenants = {}
        self.data = {}
        self.indexes = {}
        self.configs = {}
        self.usage = {}
        self.seen_events = set()
        self.deletion_records = []

    def onboard(self, tenant_id, plan, quota):
        if tenant_id in self.tenants:
            raise ValueError("tenant exists")
        record = {
            "tenant_id": tenant_id,
            "plan": plan,
            "namespace": "ns-" + tenant_id,
            "index": "idx-" + tenant_id,
            "api_key_id": "key-" + tenant_id,
            "quota": quota,
            "used": 0,
            "status": "active",
        }
        self.tenants[tenant_id] = record
        self.data[tenant_id] = {}
        self.indexes[tenant_id] = []
        self.configs[tenant_id] = []
        self.usage[tenant_id] = {"requests": 0, "tokens": 0, "cost_cents": 0}
        self.set_config(tenant_id, "model-a", "prompt-v1", 100)
        return copy.deepcopy(record)

    def put(self, tenant_id, doc_id, text):
        self._active(tenant_id)
        self.data[tenant_id][doc_id] = text
        if doc_id not in self.indexes[tenant_id]:
            self.indexes[tenant_id].append(doc_id)
        return True

    def get(self, requester, owner, doc_id):
        if requester != owner:
            raise TenantBlocked("cross tenant read blocked")
        self._active(owner)
        return self.data[owner].get(doc_id)

    def search(self, requester, owner):
        if requester != owner:
            raise TenantBlocked("cross tenant search blocked")
        self._active(owner)
        return sorted(self.indexes[owner])

    def set_config(self, tenant_id, model, prompt, limit):
        self._active(tenant_id)
        version = len(self.configs[tenant_id]) + 1
        cfg = {"version": version, "model": model, "prompt": prompt, "limit": limit}
        self.configs[tenant_id].append(cfg)
        return copy.deepcopy(cfg)

    def get_config(self, tenant_id):
        self._active(tenant_id)
        return copy.deepcopy(self.configs[tenant_id][-1])

    def meter(self, tenant_id, event_id, tokens, cost_cents):
        self._active(tenant_id)
        if event_id in self.seen_events:
            return False
        self.seen_events.add(event_id)
        u = self.usage[tenant_id]
        u["requests"] += 1
        u["tokens"] += tokens
        u["cost_cents"] += cost_cents
        return True

    def run_request(self, tenant_id, tokens):
        self._active(tenant_id)
        t = self.tenants[tenant_id]
        if t["used"] + tokens > t["quota"]:
            raise TenantBlocked("quota exceeded for " + tenant_id)
        t["used"] += tokens
        return t["used"]

    def offboard(self, tenant_id):
        self._active(tenant_id)
        export = {
            "tenant_id": tenant_id,
            "documents": copy.deepcopy(self.data[tenant_id]),
            "index": sorted(self.indexes[tenant_id]),
            "config_versions": len(self.configs[tenant_id]),
            "usage": copy.deepcopy(self.usage[tenant_id]),
        }
        docs = len(self.data[tenant_id])
        self.data[tenant_id] = {}
        self.indexes[tenant_id] = []
        self.configs[tenant_id] = []
        self.tenants[tenant_id]["status"] = "deleted"
        record = {"tenant_id": tenant_id, "documents_deleted": docs, "exported": True}
        self.deletion_records.append(record)
        return export, record

    def _active(self, tenant_id):
        if tenant_id not in self.tenants or self.tenants[tenant_id]["status"] != "active":
            raise TenantBlocked("tenant not active: " + tenant_id)


def main():
    p = Platform()
    a = p.onboard("acme", "pro", 1000)
    b = p.onboard("beta", "starter", 1000)
    ok_prov = a["namespace"] == "ns-acme" and a["index"] == "idx-acme" and b["index"] == "idx-beta" and a["quota"] == 1000
    print(f"onboarding: acme ns-acme idx-acme, beta ns-beta idx-beta, provisioned: {ok_prov}")

    p.put("acme", "doc-1", "Acme handbook")
    p.put("beta", "doc-9", "Beta handbook")
    blocked = False
    try:
        p.get("beta", "acme", "doc-1")
    except TenantBlocked:
        blocked = True
    own = p.get("acme", "acme", "doc-1")
    print(f"isolation: cross tenant read blocked: {blocked}, own read ok: {own == 'Acme handbook'}")

    p.set_config("acme", "model-b", "prompt-v2", 200)
    ca = p.get_config("acme")
    cb = p.get_config("beta")
    ok_cfg = ca["version"] == 2 and ca["model"] == "model-b" and cb["version"] == 1 and cb["model"] == "model-a"
    print(f"config: acme version 2 model-b, beta still version 1 model-a: {ok_cfg}")

    first = p.meter("acme", "evt-1", 100, 25)
    retry = p.meter("acme", "evt-1", 100, 25)
    p.meter("acme", "evt-2", 50, 10)
    u = p.usage["acme"]
    ok_meter = first and not retry and u["requests"] == 2 and u["tokens"] == 150 and u["cost_cents"] == 35
    print(f"metering: retry counted once, requests=2 tokens=150 cost_cents=35: {ok_meter}")

    p.run_request("acme", 900)
    spike_blocked = False
    try:
        p.run_request("acme", 200)
    except TenantBlocked:
        spike_blocked = True
    beta_used = p.run_request("beta", 200)
    ok_quota = spike_blocked and beta_used == 200
    print(f"quota: spiking acme blocked at quota 1000, beta still runs used=200: {ok_quota}")

    export, record = p.offboard("beta")
    gone = False
    try:
        p.get("beta", "beta", "doc-9")
    except TenantBlocked:
        gone = True
    ok_off = export["documents"] == {"doc-9": "Beta handbook"} and record["documents_deleted"] == 1 and gone
    print(f"offboarding: export has 1 document, deletion record kept, data gone: {ok_off}")

    assert ok_prov and blocked and ok_cfg and ok_meter and ok_quota and ok_off
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
