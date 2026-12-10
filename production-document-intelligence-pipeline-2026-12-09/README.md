# How to Build a Production Document Intelligence Pipeline (2026-12-09)

Ingestion, OCR and layout extraction, LLM extraction with schema validation, confidence routing, human review queues and audit trails: the pipeline that turns messy scans into records you can trace, field by field.

The guide: ingestion checks for format, size and content hash, OCR and layout blocks kept in reading order with page and bounding box citations, extraction forced into a versioned JSON schema with per field validation, confidence scoring that routes low confidence fields to a human review queue instead of writing bad data downstream, correction capture that turns reviewer fixes into a labelled evaluation set, and an audit trail recording the document, model, prompt and schema versions behind every extracted record.

## Contents

- `how-to-document-intelligence-pipeline-2026-12-09.pdf`: the extended guide. Six phase architecture with a colour per phase, a step-by-step walkthrough, the code explained twice, a data section, a vocabulary, an illustrative case study with its own numbers and costs, pitfalls and a production checklist.
- `document_intelligence.py`: the complete runnable program. Standard library only, no network needed. It processes a clean invoice, a blurry scan routed to review and corrected, and a file rejected at ingestion.
- `expected_output.txt`: the real output of the demo run.

## Run the code

```bash
python3 document_intelligence.py
```

The demo processes three documents: doc-001 is auto accepted (6 fields, all at 0.96 confidence or above, each with a page and box citation), doc-002 is a blurry scan whose vendor field (0.61) and total (schema invalid, capped at 0.50) are routed to a reviewer and corrected, producing 2 labelled eval examples, and doc-003 is rejected at ingestion for an unsupported format. The audit trail holds 14 events across the three documents.

## Sources

- Amazon Textract, AnalyzeDocument API: https://docs.aws.amazon.com/textract/latest/dg/API_AnalyzeDocument.html
- Microsoft, Azure Document Intelligence overview: https://learn.microsoft.com/en-us/azure/ai-services/document-intelligence/overview?view=doc-intel-3.1.0
- Google Cloud, Document AI processor list: https://cloud.google.com/document-ai/docs/processors-list
- Pydantic, JSON Schema documentation: https://pydantic.dev/docs/validation/dev/concepts/json_schema/

By Mauro Tommasi, Senior AI and Cloud Engineer. Follow along on LinkedIn: linkedin.com/in/maurotommasi
