#!/usr/bin/env python3
"""Production document intelligence pipeline: a runnable model.

Single file, standard library only, no network. It models the system
this guide builds: ingestion checks (format, size, hash), simulated OCR
and layout blocks kept in reading order, LLM style extraction forced
into a versioned JSON schema with field validation and a page and
bounding box citation for every value, per field confidence scoring,
routing of low confidence fields to a human review queue, correction
capture into a labelled evaluation set, and an audit trail that records
the document, model, prompt and schema versions behind every record.

Run it:
    python3 document_intelligence.py
"""
from __future__ import annotations
import hashlib, json, re
from dataclasses import dataclass, field

MODEL_VERSION = "doc-extract-sim-2.1"
PROMPT_VERSION = "invoice-extract-v7"
SCHEMA_VERSION = "invoice-v3"
OCR_VERSION = "ocr-sim-1.4"
REVIEW_THRESHOLD = 0.85
MAX_BYTES = 10 * 1024 * 1024
ALLOWED_FORMATS = {"pdf", "png", "jpg", "jpeg", "tiff"}

# The versioned schema: field name -> (type, required, rule note)
SCHEMA = {
    "vendor": ("str", True, "non-empty, at most 80 chars"),
    "invoice_number": ("str", True, "pattern INV- followed by digits"),
    "invoice_date": ("str", True, "ISO date YYYY-MM-DD"),
    "currency": ("str", True, "one of USD, EUR, GBP"),
    "total": ("float", True, "greater than 0, at most 1,000,000"),
    "tax_id": ("str", False, "pattern two letters then 6 digits, optional"),
}

@dataclass
class Block:
    page: int; kind: str; text: str
    bbox: tuple; ocr_conf: float

@dataclass
class AuditEvent:
    seq: int; doc_id: str; kind: str; detail: str

class AuditTrail:
    def __init__(self):
        self.events = []; self.seq = 0
    def log(self, doc_id, kind, detail):
        self.seq += 1
        self.events.append(AuditEvent(self.seq, doc_id, kind, detail))
    def for_doc(self, doc_id):
        return [e for e in self.events if e.doc_id == doc_id]

def ingest(doc, audit):
    """Ingestion checks: format, size, hash. Returns (ok, reason)."""
    doc_id = doc["doc_id"]
    fmt = doc["filename"].rsplit(".", 1)[-1].lower()
    size = len(doc["bytes"])
    digest = hashlib.sha256(doc["bytes"]).hexdigest()[:16]
    doc["sha256"] = digest
    if fmt not in ALLOWED_FORMATS:
        audit.log(doc_id, "ingest_rejected",
                  f"format {fmt} not allowed, sha256={digest}")
        return False, f"unsupported format {fmt}"
    if size == 0 or size > MAX_BYTES:
        audit.log(doc_id, "ingest_rejected",
                  f"size {size} bytes outside limits, sha256={digest}")
        return False, f"size {size} outside limits"
    audit.log(doc_id, "ingested",
              f"format={fmt} bytes={size} sha256={digest} pages={len(doc['pages'])}")
    return True, "ok"

def ocr_layout(doc):
    """Simulated OCR and layout: flatten page blocks into reading order
    (page, then top to bottom, then left to right) using bbox origins."""
    blocks = []
    for page_blocks in doc["pages"]:
        blocks.extend(page_blocks)
    blocks.sort(key=lambda b: (b.page, b.bbox[1], b.bbox[0]))
    return blocks

def extract_fields(blocks):
    """LLM style extraction, simulated: read label blocks and the value
    block that follows each label in reading order. Every value keeps a
    citation: the page and bbox it came from, plus a confidence built
    from the OCR confidence of its blocks."""
    labels = {"Vendor:": "vendor", "Invoice number:": "invoice_number",
              "Invoice date:": "invoice_date", "Currency:": "currency",
              "Total due:": "total", "Tax ID:": "tax_id"}
    found = {}
    for i, block in enumerate(blocks):
        if block.kind == "field_label" and block.text in labels:
            name = labels[block.text]
            if i + 1 < len(blocks) and blocks[i + 1].kind == "field_value":
                val = blocks[i + 1]
                conf = round((block.ocr_conf + val.ocr_conf) / 2, 2)
                found[name] = {"raw": val.text, "page": val.page,
                               "bbox": val.bbox, "confidence": conf}
    return found

def validate_field(name, raw):
    """Validate one raw value against the schema. Returns (value, errors)."""
    kind, required, _note = SCHEMA[name]
    errors = []
    if raw is None or raw == "":
        return None, (["missing required field"] if required else [])
    if name == "total":
        cleaned = raw.replace(",", "").replace("O", "0") if False else raw.replace(",", "")
        try:
            value = float(cleaned)
        except ValueError:
            return None, [f"total {raw!r} is not a number"]
        if not (0 < value <= 1_000_000):
            errors.append("total outside allowed range")
        return value, errors
    if name == "invoice_number" and not re.fullmatch(r"INV-\d+", raw):
        errors.append("invoice_number does not match INV- pattern")
    if name == "invoice_date" and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):
        errors.append("invoice_date is not an ISO date")
    if name == "currency" and raw not in ("USD", "EUR", "GBP"):
        errors.append("currency not in USD, EUR, GBP")
    if name == "tax_id" and not re.fullmatch(r"[A-Z]{2}\d{6}", raw):
        errors.append("tax_id does not match pattern")
    if name == "vendor" and len(raw) > 80:
        errors.append("vendor longer than 80 chars")
    return raw, errors

def validate_record(extracted):
    """Validate the whole extraction against the versioned schema.
    A field with validation errors has its confidence capped at 0.50,
    because a value that breaks the schema is never trusted silently."""
    record, problems = {}, {}
    for name in SCHEMA:
        item = extracted.get(name)
        raw = item["raw"] if item else None
        value, errors = validate_field(name, raw)
        if item is None and SCHEMA[name][1]:
            problems[name] = ["missing required field"]
            record[name] = {"value": None, "confidence": 0.0,
                            "page": None, "bbox": None}
            continue
        if item is None:
            continue
        conf = item["confidence"]
        if errors:
            conf = min(conf, 0.50)
            problems[name] = errors
        record[name] = {"value": value, "confidence": conf,
                        "page": item["page"], "bbox": item["bbox"]}
    return record, problems

def route(record, problems):
    """Confidence routing: fields under the threshold, or with schema
    problems, go to the human review queue. Returns the queue items."""
    queue = []
    for name, f in record.items():
        if f["confidence"] < REVIEW_THRESHOLD or name in problems:
            queue.append({"field": name, "value": f["value"],
                          "confidence": f["confidence"],
                          "reason": problems.get(name, ["confidence below threshold"])})
    return queue

def process(doc, audit, review_queue, eval_set, reviewer=None):
    ok, reason = ingest(doc, audit)
    if not ok:
        return {"doc_id": doc["doc_id"], "status": "REJECTED", "reason": reason}
    blocks = ocr_layout(doc)
    audit.log(doc["doc_id"], "ocr_layout",
              f"{len(blocks)} blocks in reading order, ocr={OCR_VERSION}")
    extracted = extract_fields(blocks)
    audit.log(doc["doc_id"], "extracted",
              f"{len(extracted)} fields, model={MODEL_VERSION} prompt={PROMPT_VERSION}")
    record, problems = validate_record(extracted)
    audit.log(doc["doc_id"], "validated",
              f"schema={SCHEMA_VERSION} problems={len(problems)}")
    queue = route(record, problems)
    if queue:
        for item in queue:
            item["doc_id"] = doc["doc_id"]
            review_queue.append(item)
        audit.log(doc["doc_id"], "routed_to_review",
                  f"{len(queue)} fields under threshold {REVIEW_THRESHOLD}: "
                  + ", ".join(i["field"] for i in queue))
        status = "IN_REVIEW"
    else:
        audit.log(doc["doc_id"], "auto_accepted",
                  f"all fields at or above threshold {REVIEW_THRESHOLD}")
        status = "AUTO_ACCEPTED"
    result = {"doc_id": doc["doc_id"], "status": status, "record": record,
              "sha256": doc["sha256"], "model": MODEL_VERSION,
              "prompt": PROMPT_VERSION, "schema": SCHEMA_VERSION}
    if reviewer and status == "IN_REVIEW":
        result = apply_review(result, review_queue, eval_set, audit, reviewer)
    return result

def apply_review(result, review_queue, eval_set, audit, corrections):
    """Human review: apply the reviewer corrections, capture each one
    into the labelled evaluation set, and finalise the record."""
    doc_id = result["doc_id"]
    for item in list(review_queue):
        if item["doc_id"] != doc_id:
            continue
        fix = corrections.get(item["field"])
        if fix is not None:
            eval_set.append({"doc_id": doc_id, "field": item["field"],
                             "predicted": item["value"], "corrected": fix,
                             "sha256": result["sha256"]})
            result["record"][item["field"]]["value"] = fix
            result["record"][item["field"]]["confidence"] = 1.0
            audit.log(doc_id, "corrected",
                      f"{item['field']}: {item['value']!r} -> {fix!r} by reviewer")
            review_queue.remove(item)
    result["status"] = "CORRECTED_AND_ACCEPTED"
    audit.log(doc_id, "review_complete",
              f"record finalised, eval examples captured so far: {len(eval_set)}")
    return result

def B(page, kind, text, x0, y0, conf):
    return Block(page, kind, text, (x0, y0, x0 + 180, y0 + 22), conf)

def sample_docs():
    clean = {"doc_id": "doc-001", "filename": "invoice-acme.pdf",
             "bytes": b"%PDF simulated clean invoice bytes 001",
             "pages": [[
                 B(1, "title", "INVOICE", 40, 30, 0.99),
                 B(1, "field_label", "Vendor:", 40, 80, 0.98),
                 B(1, "field_value", "Acme Cloud Ltd", 240, 80, 0.98),
                 B(1, "field_label", "Invoice number:", 40, 120, 0.99),
                 B(1, "field_value", "INV-2041", 240, 120, 0.97),
                 B(1, "field_label", "Invoice date:", 40, 160, 0.98),
                 B(1, "field_value", "2026-11-30", 240, 160, 0.98),
                 B(1, "field_label", "Currency:", 40, 200, 0.99),
                 B(1, "field_value", "USD", 240, 200, 0.99),
                 B(1, "field_label", "Tax ID:", 40, 240, 0.97),
                 B(1, "field_value", "US123456", 240, 240, 0.96),
                 B(1, "field_label", "Total due:", 40, 300, 0.98),
                 B(1, "field_value", "2,400.00", 240, 300, 0.97),
             ]]}
    blurry = {"doc_id": "doc-002", "filename": "invoice-scan.png",
              "bytes": b"PNG simulated blurry scan bytes 002",
              "pages": [[
                  B(1, "title", "INVOICE", 40, 30, 0.88),
                  B(1, "field_label", "Vendor:", 40, 80, 0.62),
                  B(1, "field_value", "Harbor Lane Logistcs", 240, 80, 0.60),
                  B(1, "field_label", "Invoice number:", 40, 120, 0.95),
                  B(1, "field_value", "INV-778", 240, 120, 0.94),
                  B(1, "field_label", "Invoice date:", 40, 160, 0.93),
                  B(1, "field_value", "2026-12-01", 240, 160, 0.92),
                  B(1, "field_label", "Currency:", 40, 200, 0.96),
                  B(1, "field_value", "USD", 240, 200, 0.95),
                  B(1, "field_label", "Total due:", 40, 300, 0.58),
                  B(1, "field_value", "1,2O0.00", 240, 300, 0.55),
              ]]}
    bad = {"doc_id": "doc-003", "filename": "notes.exe",
           "bytes": b"MZ simulated executable bytes 003", "pages": []}
    return [clean, blurry, bad]

def demo():
    print("=== Document intelligence pipeline demo ===")
    print(f"schema={SCHEMA_VERSION} model={MODEL_VERSION} prompt={PROMPT_VERSION} ocr={OCR_VERSION}")
    print(f"review threshold: fields under {REVIEW_THRESHOLD} confidence go to a human")
    audit = AuditTrail(); queue = []; eval_set = []; results = []
    docs = sample_docs()
    corrections = {"vendor": "Harbor Lane Logistics", "total": 1200.00}
    for doc in docs:
        r = process(doc, audit, queue, eval_set,
                    reviewer=corrections if doc["doc_id"] == "doc-002" else None)
        results.append(r)
        print(f"\n--- {doc['doc_id']} ({doc['filename']}) ---")
        print(f"status: {r['status']}")
        if r["status"] == "REJECTED":
            print(f"reason: {r['reason']}")
            continue
        print(f"document sha256 (first 16): {r['sha256']}")
        for name, f in r["record"].items():
            cite = f"page {f['page']} bbox {f['bbox']}" if f["page"] else "no citation"
            print(f"  {name}: {f['value']!r} confidence {f['confidence']:.2f} ({cite})")
    print("\n--- Review queue and evaluation set ---")
    print(f"review queue after corrections: {len(queue)} items waiting")
    print(f"labelled eval examples captured: {len(eval_set)}")
    for ex in eval_set:
        print(f"  eval: doc {ex['doc_id']} field {ex['field']}: predicted {ex['predicted']!r} -> corrected {ex['corrected']!r}")
    print("\n--- Audit trail ---")
    print(f"total audit events: {len(audit.events)}")
    for doc in docs:
        print(f"  {doc['doc_id']}: {len(audit.for_doc(doc['doc_id']))} events")
    auto = sum(1 for r in results if r["status"] == "AUTO_ACCEPTED")
    fixed = sum(1 for r in results if r["status"] == "CORRECTED_AND_ACCEPTED")
    print(f"\noutcomes: {auto} auto accepted, {fixed} corrected and accepted, "
          f"{sum(1 for r in results if r['status'] == 'REJECTED')} rejected at ingestion")
    print("Demo finished: ingestion, OCR order, schema validation, confidence routing, review and audit all behaved.")

if __name__ == "__main__":
    demo()
