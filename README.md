# Production LLM Feedback and Data Flywheel

Complete runnable code for the How-to guide "Build a Production LLM Feedback
and Data Flywheel System" (December 21, 2026).

## What it does

- Captures six signal types (rating, edit, retry, escalation, abandonment,
  task success), each with a stated rule for what it can and cannot prove.
- Keeps prompt, context, model version, prompt version, output and signal
  together on one capture record.
- Applies consent, privacy and retention at capture: PII screening and
  redaction, per-tenant opt-out, retention expiry, and deletion that removes
  an example from future datasets.
- Samples with stated weights that oversample failures, low-confidence
  cases, escalations and rare segments.
- Labels with a guide, double labelling, adjudication of splits, and
  inter-rater agreement tracking.
- Curates a frozen, versioned dataset: near-duplicate removal, segment
  balancing, lineage hashes, and leakage prevention against a frozen
  evaluation set.
- Routes examples evaluation first, then fine-tuning candidates from edits,
  then prompt change candidates, each behind an acceptance gate.
- Measures the loop on held-out data and stops a loop that would train on
  unreviewed model output.

## Run

    python3 feedback_flywheel.py

Pure Python standard library. Deterministic. Expected output is in
expected_output.txt and ends with ALL TESTS PASSED.

## Real run numbers

120 raw interactions, 109 kept after consent, privacy and retention
(4 tenant opt-out, 6 deletion, 1 retention expired, 2 PII redacted),
40 sampled with 23 failures, labelling agreement 0.825 with 7 splits
adjudicated, 35 curated examples (3 near-duplicates removed, 1 leakage
blocked), routing 12 evaluation, 5 prompt candidates, 3 fine-tuning
candidates, 15 held, held-out task success 24 of 30 before and 27 of 30
after, held-out cost $0.600 before and $0.570 after.
