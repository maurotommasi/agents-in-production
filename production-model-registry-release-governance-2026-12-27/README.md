# Production Model Registry and Release Governance System

Complete runnable code for the How-to guide "Production Model Registry and Release Governance" (2026-12-27), from the agents-in-production series by Mauro Tommasi.

`model_registry.py` is pure Python standard library. It implements:

- A registry record that binds each model version to its artifact hash, training data and code versions, base model, licence and intended use: 4 governed versions registered, plus 1 broken record used to prove the schema check.
- Artifact signing and verification with HMAC and SHA-256 before load: the signed 2.4.0 artifact loads, a tampered copy fails verification and is blocked.
- A metadata schema (owner, risk tier, inputs, outputs, runtime, hardware, dependencies) checked against the target environment: 2.4.0 passes with 0 problems, the broken record fails with 2.
- Compatibility checks for tokenizer, schema, feature and prompt contracts: 2.4.0 passes 4 of 4, 2.5.0 passes 3 of 4 and fails on the tokenizer.
- Evaluation and safety gates on a frozen set of 120 cases, sliced by language and compared with current production: 2.4.0 scores 110 of 120 (accuracy 0.917, 1 safety violation) and passes; 2.5.0 scores 102 of 120 (0.850, 4 safety violations, Spanish slice 0.733) and is blocked.
- Human approval scaled by risk tier: medium risk takes 1 independent approval, high risk takes 2, and a self approval attempt by the high risk author is rejected.
- Staged rollout by tenant, region and traffic share: 26,000 requests across 3 stages, all guardrails passing, then promotion to production.
- A guardrail halt and rollback: a canary reaches 3.4 pct errors against a 2.0 pct guardrail, the rollout halts, and rollback restores the previous signed artifact and its config.
- Deprecation with a dated notice (2026-12-20), a migration target and a final disable date (2027-01-31), retention rules per risk tier (365, 1095 and 2555 days), and a full audit trail of 26 events that answers which version produced answer ans-1042 and what let it in.

## Run

```bash
python3 model_registry.py
```

Python 3.10 or newer, no packages to install. The run is deterministic and ends with `ALL TESTS PASSED`. Compare the output with `expected_output.txt`.

Key numbers from the run: evaluation 110 of 120 for the promoted version and 102 of 120 for the blocked one; rollout 26,000 requests; canary halted at 3.4 pct errors; total governance cost $22.20 (evaluation $9.60, serving $12.60); audit trail 26 events.
