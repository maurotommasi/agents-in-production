# How to Build Your Own RAG Pipeline (2026-11-16)

Mini ebook (31 pages) rebuilt 2026-12-05 to the mini ebook standard from the original 8 page guide. The original post linked an expiring muse.ai URL; this folder is the piece's permanent GitHub home.

- `how-to-rag-pipeline-test.pdf` — the guide.
- `rag_pipeline.py` — the complete runnable pipeline from Chapter 14, standard library only. Run: `python3 rag_pipeline.py`.
- `expected_output.txt` — captured output of a real run: 6 documents indexed as 6 chunks, SSO question answered with a citation (top score 0.438), out-of-scope question refused, evaluation set 6/6 hit rate and 2/2 refusals, EVAL VERDICT: PASS.

Note: the original guide printed LangChain fragments that needed OpenAI keys and Postgres and never checked the retrieval score before answering. The reconstruction keeps the guide's settings (chunk 800, overlap 120, top k 4, grounded prompt rules) with local stand-ins of the same contracts, and adds the score check (threshold 0.15) that makes the honest refusal real.
