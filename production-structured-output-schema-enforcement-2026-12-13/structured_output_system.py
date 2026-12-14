#!/usr/bin/env python3
"""Production structured output and schema enforcement system.

Pure Python standard library. No network, no randomness, no clock.
Run: python3 structured_output_system.py
"""
import copy
import datetime
import re
from collections import Counter

# ---------- Schema registry with backward compatibility checks ----------

def field(type_, required=True, minimum=None, maximum=None, enum=None, min_len=None):
    return {"type": type_, "required": required, "minimum": minimum,
            "maximum": maximum, "enum": enum, "min_len": min_len}

INVOICE_V1 = {
    "name": "invoice_extract", "version": "1.0",
    "fields": {
        "invoice_id": field("string", min_len=3),
        "vendor": field("string", min_len=1),
        "issue_date": field("string"),
        "due_date": field("string"),
        "currency": field("string", enum=["USD", "EUR", "GBP"]),
        "total": field("number", minimum=0),
        "tax": field("number", minimum=0),
        "status": field("string", enum=["open", "paid", "void"]),
    },
}
INVOICE_V2 = copy.deepcopy(INVOICE_V1)
INVOICE_V2["version"] = "2.0"
INVOICE_V2["fields"]["purchase_order"] = field("string", required=False)
INVOICE_V2["fields"]["status"]["enum"] = ["open", "paid", "void", "disputed"]
# A breaking proposal: drop vendor, narrow currency, change total type.
INVOICE_BAD = copy.deepcopy(INVOICE_V1)
INVOICE_BAD["version"] = "3.0"
del INVOICE_BAD["fields"]["vendor"]
INVOICE_BAD["fields"]["currency"]["enum"] = ["USD"]
INVOICE_BAD["fields"]["total"] = field("string")

class Registry:
    def __init__(self):
        self.schemas = {}
    def register(self, schema):
        key = (schema["name"], schema["version"])
        self.schemas[key] = schema
        return key
    def get(self, name, version):
        return self.schemas[(name, version)]
    def compatibility(self, old, new):
        """Return (compatible, list of breaking changes). Adding an optional
        field or widening an enum is compatible. Removing a field, making an
        optional field required, narrowing an enum or changing a type is not."""
        breaking = []
        for name, f in old["fields"].items():
            if name not in new["fields"]:
                breaking.append(f"field removed: {name}")
                continue
            nf = new["fields"][name]
            if f["type"] != nf["type"]:
                breaking.append(f"type changed: {name} {f['type']}->{nf['type']}")
            if not f["required"] and nf["required"]:
                breaking.append(f"optional became required: {name}")
            if f["enum"] and nf["enum"] and not set(f["enum"]) <= set(nf["enum"]):
                breaking.append(f"enum narrowed: {name}")
        return (len(breaking) == 0, breaking)

# ---------- Validator: types, required, ranges, enums, cross-field rules ----------

def _type_ok(value, type_):
    if type_ == "string":
        return isinstance(value, str)
    if type_ == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if type_ == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if type_ == "boolean":
        return isinstance(value, bool)
    return False

def validate(instance, schema):
    errors = []
    if not isinstance(instance, dict):
        return ["root: expected object"]
    for name, f in schema["fields"].items():
        if name not in instance:
            if f["required"]:
                errors.append(f"{name}: missing required field")
            continue
        v = instance[name]
        if not _type_ok(v, f["type"]):
            errors.append(f"{name}: expected {f['type']}, got {type(v).__name__}")
            continue
        if f["enum"] is not None and v not in f["enum"]:
            errors.append(f"{name}: value {v!r} not in enum {f['enum']}")
        if f["minimum"] is not None and isinstance(v, (int, float)) and v < f["minimum"]:
            errors.append(f"{name}: value {v} below minimum {f['minimum']}")
        if f["maximum"] is not None and isinstance(v, (int, float)) and v > f["maximum"]:
            errors.append(f"{name}: value {v} above maximum {f['maximum']}")
        if f["min_len"] is not None and isinstance(v, str) and len(v.strip()) < f["min_len"]:
            errors.append(f"{name}: shorter than min_len {f['min_len']}")
    for name in instance:
        if name not in schema["fields"]:
            errors.append(f"{name}: unknown field")
    # Cross-field rules for the invoice schema.
    if schema["name"] == "invoice_extract" and not errors:
        try:
            issue = datetime.date.fromisoformat(instance["issue_date"])
            due = datetime.date.fromisoformat(instance["due_date"])
            if due < issue:
                errors.append("due_date: before issue_date")
        except (ValueError, KeyError):
            errors.append("issue_date/due_date: not an ISO date")
        if instance.get("tax", 0) > instance.get("total", 0):
            errors.append("tax: greater than total")
    return errors

# ---------- Deterministic normalization (never invents a value) ----------

def normalize(instance):
    out = dict(instance)
    for key in ("invoice_id",):
        if isinstance(out.get(key), str):
            out[key] = out[key].strip().upper()
    if isinstance(out.get("vendor"), str):
        out["vendor"] = " ".join(out["vendor"].split())
    if isinstance(out.get("currency"), str):
        out["currency"] = out["currency"].strip().upper()
    if isinstance(out.get("status"), str):
        out["status"] = out["status"].strip().lower()
    for key in ("issue_date", "due_date"):
        if isinstance(out.get(key), str):
            out[key] = _to_iso_date(out[key])
    if isinstance(out.get("total"), str):
        try:
            out["total"] = float(out["total"].replace(",", "").replace("$", ""))
        except ValueError:
            pass
    if isinstance(out.get("tax"), str):
        try:
            out["tax"] = float(out["tax"].replace(",", "").replace("$", ""))
        except ValueError:
            pass
    return out

def _to_iso_date(text):
    text = text.strip()
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%d %b %Y", "%B %d, %Y", "%m/%d/%Y"):
        try:
            return datetime.datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            continue
    return text

# ---------- Constrained generation simulation and fallback ----------

class FakeModel:
    """A scripted stand-in for an LLM. Each record id maps to a list of
    candidate outputs: the first is the first generation, the rest are the
    candidates the model returns when the repair prompt feeds errors back.
    With constrained=True the first candidate is the constrained one."""
    def __init__(self, script, constrained=True):
        self.script = script
        self.constrained = constrained
    def generate(self, record_id, attempt, errors=None):
        candidates = self.script[record_id]
        idx = attempt if attempt < len(candidates) else len(candidates) - 1
        return copy.deepcopy(candidates[idx])

# ---------- Pipeline: generate, validate, repair, normalize, DLQ ----------

class Pipeline:
    def __init__(self, registry, schema_name, schema_version, max_repairs=2):
        self.schema = registry.get(schema_name, schema_version)
        self.max_repairs = max_repairs
        self.dlq = []
        self.review = []
        self.counters = Counter()
    def _count(self, model, tenant, outcome):
        self.counters[(self.schema["name"], model, tenant, outcome)] += 1
    def process(self, record_id, model_obj, model_name, tenant, source_text=""):
        attempts = 0
        errors = []
        while attempts <= self.max_repairs:
            raw = model_obj.generate(record_id, attempts, errors or None)
            candidate = normalize(raw)
            errors = validate(candidate, self.schema)
            if not errors:
                outcome = "accepted" if attempts == 0 else "repaired"
                self._count(model_name, tenant, outcome)
                return {"record": record_id, "outcome": outcome,
                        "attempts": attempts, "data": candidate}
            attempts += 1
        # Repair budget spent. Never guess a value: park it for a human.
        entry = {"record": record_id, "errors": errors, "source": source_text,
                 "schema": f"{self.schema['name']}@{self.schema['version']}"}
        self.dlq.append(entry)
        self.review.append(entry)
        self._count(model_name, tenant, "dlq")
        return {"record": record_id, "outcome": "dlq", "attempts": attempts - 1,
                "data": None}

# ---------- Golden / contract tests ----------

GOLDEN = [
    ("g1", True), ("g2", True), ("g3", False), ("g4", True), ("g5", False),
]

def base_invoice(**over):
    doc = {"invoice_id": "inv-100", "vendor": "Acme Office Supply",
           "issue_date": "2026-12-01", "due_date": "2026-12-31",
           "currency": "USD", "total": 120.0, "tax": 12.0, "status": "open"}
    doc.update(over)
    return doc

SCRIPT = {
    "r1": [base_invoice()],
    "r2": [base_invoice(currency="usd", total="250.00", issue_date="December 1, 2026")],
    "r3": [base_invoice(status="pending"),
           base_invoice(status="open")],
    "r4": [base_invoice(due_date="2026-11-01"),
           base_invoice(due_date="2026-11-01"),
           base_invoice(due_date="2026-11-01")],
    "r5": [base_invoice(total=-5),
           base_invoice(total=50.0, tax=60.0),
           base_invoice(total=50.0, tax=5.0)],
    "g1": [base_invoice()],
    "g2": [base_invoice(currency="eur")],
    "g3": [base_invoice(status="unknown")],
    "g4": [base_invoice(total="99.50")],
    "g5": [base_invoice(tax=999.0)],
}

def main():
    registry = Registry()
    registry.register(INVOICE_V1)
    registry.register(INVOICE_V2)
    ok2, _ = registry.compatibility(INVOICE_V1, INVOICE_V2)
    ok_bad, breaking = registry.compatibility(INVOICE_V1, INVOICE_BAD)
    print(f"registry versions: 2 compatible v1->v2: {ok2} breaking v1->bad: {not ok_bad}")
    print(f"breaking changes detected: {len(breaking)}")
    for b in breaking:
        print(f"  breaking: {b}")
    pipe = Pipeline(registry, "invoice_extract", "1.0", max_repairs=2)
    model = FakeModel(SCRIPT, constrained=True)
    results = {}
    for rid in ("r1", "r2", "r3", "r4", "r5"):
        results[rid] = pipe.process(rid, model, "model-a", "tenant-1",
                                     source_text=f"source text for {rid}")
    for rid in ("r1", "r2", "r3", "r4", "r5"):
        r = results[rid]
        print(f"{rid}: outcome={r['outcome']} attempts={r['attempts']}")
    print(f"r1 normalized id: {results['r1']['data']['invoice_id']} currency: {results['r1']['data']['currency']}")
    print(f"r2 normalized total: {results['r2']['data']['total']} issue_date: {results['r2']['data']['issue_date']}")
    print(f"dlq size: {len(pipe.dlq)} review queue: {len(pipe.review)}")
    print(f"dlq record: {pipe.dlq[0]['record']} errors: {pipe.dlq[0]['errors']}")
    # Golden set on a fresh pipeline so counters stay clean to read.
    gold_pipe = Pipeline(registry, "invoice_extract", "1.0", max_repairs=0)
    passed = 0
    for rid, expect_valid in GOLDEN:
        doc = normalize(model.generate(rid, 0))
        valid = validate(doc, gold_pipe.schema) == []
        status = "PASS" if valid == expect_valid else "FAIL"
        if status == "PASS":
            passed += 1
        print(f"golden {rid}: expected_valid={expect_valid} got_valid={valid} {status}")
    print(f"golden tests: {passed}/{len(GOLDEN)} passed")
    total_accepted = sum(v for k, v in pipe.counters.items() if k[3] in ("accepted", "repaired"))
    print(f"pipeline counters: accepted+repaired={total_accepted} dlq={pipe.counters[('invoice_extract', 'model-a', 'tenant-1', 'dlq')]}")
    for key in sorted(pipe.counters):
        print(f"counter schema={key[0]} model={key[1]} tenant={key[2]} outcome={key[3]}: {pipe.counters[key]}")
    assert ok2 and not ok_bad and len(breaking) == 3
    assert results["r1"]["outcome"] == "accepted"
    assert results["r3"]["outcome"] == "repaired"
    assert results["r4"]["outcome"] == "dlq"
    assert results["r5"]["outcome"] == "repaired"
    assert passed == len(GOLDEN)
    print("ALL TESTS PASSED")

if __name__ == "__main__":
    main()
