# Production LLM Streaming System

Companion code for the How-to guide by Mauro Tommasi (2026-12-14): SSE event framing with sequence numbers (token, metadata, heartbeat, done, error), bounded buffer backpressure, client cancellation that frees a concurrency slot, a replay buffer for resume by sequence and Last-Event-ID with fallback to regeneration when expired, partial output separation (text kept apart from tool-call fragments, never committed as complete), latency budgets for time to first token, inter-token gap and total time, and per-tenant fairness with weighted round robin so one tenant cannot starve others.

Run: python3 llm_streaming_system.py (Python 3.10+, standard library only). Expected output is in expected_output.txt and ends with ALL TESTS PASSED.
