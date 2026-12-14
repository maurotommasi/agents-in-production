# Production Structured Output and Schema Enforcement System

Companion code for the How-to guide by Mauro Tommasi (2026-12-13): a versioned schema registry with backward compatibility checks, a JSON-Schema-like validator (types, required, ranges, enums, cross-field rules), constrained generation simulation with a fallback path, a bounded repair loop that feeds exact validation errors back and never invents values, deterministic normalization, a dead letter queue with human review, golden contract tests, and observability counters per schema, model and tenant.

Run: python3 structured_output_system.py (Python 3.10+, standard library only). Expected output is in expected_output.txt and ends with ALL TESTS PASSED.
