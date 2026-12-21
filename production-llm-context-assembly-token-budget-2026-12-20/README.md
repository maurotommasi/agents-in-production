# Production LLM Context Assembly and Token Budget Management

Companion code for the How-to guide by Eng. Mauro Tommasi, December 20, 2026.

`context_assembly.py` is a complete, runnable implementation in pure
Python standard library. It builds:

- a source inventory registry (owner, freshness, trust, priority, token cost)
- pre-assembly token counting and cost prediction (the demo counter is a
  documented word and punctuation approximation; production swaps in the
  model tokenizer, for example tiktoken for OpenAI models)
- prioritization with protected system, safety and current request blocks
- deduplication, extractive summarization and truncation policies that
  preserve document identity and citations and never drop safety blocks
- cache-aware prompt construction (stable prefix first, prefix hash recorded)
- per-tenant and per-request budgets with reserved output
- overflow degradation in a stated order, plus refusal with a reason
- an assembly manifest with token shares, drops, summarizations and cost

## Run

```bash
python3 context_assembly.py
```

Expected output is in `expected_output.txt`. The run is deterministic
and ends with `ALL TESTS PASSED`.

Full guide (PDF):
https://github.com/maurotommasi/agents-in-production/blob/main/production-llm-context-assembly-token-budget-2026-12-20/how-to-production-llm-context-assembly-token-budget-2026-12-20.pdf
