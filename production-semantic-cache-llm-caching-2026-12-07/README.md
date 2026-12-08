# How to Build a Production Semantic Cache and LLM Response Caching System (2026-12-07)

Exact and semantic matching, invalidation, tenant isolation and cost controls: the full cache layer around an LLM call, built as an extended guide with complete runnable code.

The guide: design a cache key that includes model, prompt version, tenant and permissions hash, serve exact matches first and semantic matches above a per-topic threshold, scope every comparison to one tenant, expire entries on a TTL, invalidate by source, prompt version or model version, bypass the cache for sensitive and fresh requests, and account for every hit, miss, latency and cost figure.

## Contents

- `how-to-semantic-cache-llm-caching-2026-12-07.pdf`: the extended guide. Six phase architecture with a colour per phase, a step-by-step walkthrough, the code explained twice, a data section, a vocabulary, an illustrative case study with its own numbers and costs, pitfalls and a production checklist.
- `semantic_cache.py`: the complete runnable program. Standard library only, no network needed. It models exact-match caching, semantic caching with a hashing TF-style embedding and cosine similarity in pure Python, per-tenant isolation, TTL, invalidation, bypass and metrics, with a deterministic stand-in standing in for the LLM.

## Run the code

```bash
python3 semantic_cache.py
```

The demo runs 15 requests: 2 exact hits, 3 semantic hits, 8 misses (including the tenant and permissions isolation misses that must be there) and 2 bypasses, then tests TTL expiry and all three invalidation paths.

## Sources

- Redis, Cache LLM Responses with RedisVL SemanticCache: https://redis.io/docs/latest/develop/ai/redisvl/0.15.0/user_guide/how_to_guides/llmcache/
- Fu and Feng, GPTCache: An Open-Source Semantic Cache for LLM Applications, ACL NLP-OSS 2023: https://aclanthology.org/2023.nlposs-1.24.pdf
- GPTCache, open source semantic cache repository: https://github.com/zilliztech/GPTCache
- LangChain, Embedding models and CacheBackedEmbeddings documentation: https://docs.langchain.com/oss/python/integrations/embeddings

By Mauro Tommasi, Senior AI and Cloud Engineer. Follow along on LinkedIn: linkedin.com/in/maurotommasi
