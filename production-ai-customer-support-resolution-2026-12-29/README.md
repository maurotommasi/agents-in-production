# Production AI Customer Support Resolution System

Runnable demo for the How-to guide of 29 December 2026 by Mauro Tommasi.

## What it does

Ingestion and normalisation from email, chat and voice into one ticket record, intent, sentiment and risk classification, retrieval over verified help content with source dates and stale rejection, draft and autonomous resolution tiers, tool actions with customer confirmation, idempotency keys and undo, human handoff with full context, resolution verification and reopen handling, abuse, privacy and account safety routing, evaluation by intent, language and customer segment, and cost per verified resolved ticket.

## Run

```bash
python3 support_resolution.py
```

Python 3.10 or newer, standard library only. Output should match `expected_output.txt` and end with `ALL TESTS PASSED`.

## Key results from the demo run

- 18 raw tickets, 2 duplicates removed, 16 normalised tickets.
- Tiers: autonomous 7, tool action 5, human safety 4, draft 0 in this small batch.
- Retrieval matched 13 tickets to a verified article; 3 stale matches were rejected. Article HC-105, verified 941 days before the run date, was rejected and HC-103 was used for refunds.
- Tool actions: 5 done, a duplicate replay was blocked by its idempotency key, an unconfirmed action was blocked, and the first action was undone, leaving 4 standing.
- Human handoff: 4 packets for account safety, privacy, abuse and safety reports.
- Verified resolved: 10 tickets, with 1 reopened ticket not counted as verified.
- Cost: total $19.94, cost per verified resolved ticket $1.99.
