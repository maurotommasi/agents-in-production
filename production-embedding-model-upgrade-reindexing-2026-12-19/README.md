# How to Build a Production Embedding Model Upgrade and Re-Indexing Pipeline

Model and chunking version registry, dual index build and shadow traffic, prioritized backfill, relevance and regression evaluation, gradual cutover with rollback, cost and capacity planning, and safe deletion of the old index.

- `embedding_upgrade_pipeline.py` - complete runnable model, pure Python standard library, self-tests, ends with ALL TESTS PASSED.
- `expected_output.txt` - deterministic expected output.
- `how-to-production-embedding-model-upgrade-reindexing-2026-12-19.pdf` - the extended guide (added via web upload).

Run: `python3 embedding_upgrade_pipeline.py`

By Mauro Tommasi, Senior AI and Cloud Engineer. Follow along on LinkedIn: linkedin.com/in/maurotommasi
