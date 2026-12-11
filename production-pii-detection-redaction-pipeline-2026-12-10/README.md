# Production PII Detection and Redaction Pipeline

Companion code for the How-to guide "Build a Production PII Detection and Redaction Pipeline for LLM Applications" by Mauro Tommasi (December 10, 2026).

`pii_pipeline.py` is a complete, runnable model of the pipeline in pure Python standard library, no network: a detection ensemble (regex plus Luhn and SSN rules, name and address lists, a simulated judge for ambiguous spans only), per type thresholds, mask / tokenize / keyed hash redaction, a tokenization vault with per tenant keys, 7 day retention and privileged logged detokenization, per tenant policy with a block action, streaming and batch modes sharing one policy path, per entity evaluation with false negatives weighted 10x, and an audit trail that never stores raw PII.

Run it:

    python3 pii_pipeline.py

Expected output is in `expected_output.txt`. The full guide PDF is in this folder: `how-to-pii-detection-redaction-pipeline-2026-12-10.pdf`.
