#!/usr/bin/env python3
"""Production model registry and release governance, in miniature.

Pure Python standard library. One registry record binds each model
version to its artifact hash, training data and code versions, base
model, licence and intended use. Artifacts are signed with HMAC and
verified before load. Metadata is checked against the target
environment. Evaluation and safety gates run on a frozen test set,
sliced by language, compared against current production, and block
regression. Human approval is scaled by risk tier, with no self
approval for high risk. Compatibility checks cover tokenizer, schema,
feature and prompt contracts. Rollout is staged with guardrail halts,
rollback restores the previous signed artifact and its config,
deprecation carries a dated notice, and every step writes an audit
record.
"""
import hashlib
import hmac

CODE_VERSION = "registry-2.1.0"
SIGNING_KEY = b"demo-signing-key-not-a-real-secret"
MAX_SLICE_REGRESSION = 0.02
MAX_SAFETY_VIOLATIONS = 1
GUARDRAIL_MAX_ERROR_PCT = 2.0
GUARDRAIL_MAX_P95_MS = 300
EVAL_CASE_COST = 0.04
SERVING_COST_PER_1000 = 0.35
RETENTION_DAYS = {"low": 365, "medium": 1095, "high": 2555}
TARGET_ENV = {
    "runtime": "python-3.12",
    "tokenizer": "tok-v5",
    "input_schema": "schema-v3",
    "feature_contract": "features-v8",
    "prompt_contract": "prompt-v4",
    "deps": {"numpy": "1.26", "onnxruntime": "1.17"},
}

AUDIT = []


def audit(event, detail):
    AUDIT.append((len(AUDIT) + 1, event, detail))
    return len(AUDIT)


def artifact_bytes(version, seed_text):
    return ("MODEL-ARTIFACT|" + version + "|" + seed_text).encode("utf-8")


def sha256_hex(data):
    return hashlib.sha256(data).hexdigest()


def sign(data, key=SIGNING_KEY):
    return hmac.new(key, data, hashlib.sha256).hexdigest()


def verify(data, signature, key=SIGNING_KEY):
    return hmac.compare_digest(sign(data, key), signature)


def make_record(version, author, risk, base_model, data_version, size_mb,
                seed_text, overrides=None):
    art = artifact_bytes(version, seed_text)
    rec = {
        "name": "support-answer-model",
        "version": version,
        "author": author,
        "risk_tier": risk,
        "base_model": base_model,
        "licence": "Apache-2.0",
        "intended_use": "Answer product support questions in en, es and pt",
        "training_data_version": data_version,
        "training_code_version": "train-5.2.0",
        "artifact": art,
        "artifact_hash": sha256_hex(art),
        "artifact_size_mb": size_mb,
        "signature": sign(art),
        "metadata": {
            "owner": "ml-platform-team",
            "risk_tier": risk,
            "inputs": "question text, account tier",
            "outputs": "answer text, citation ids",
            "runtime": "python-3.12",
            "hardware": "cpu-4 or gpu-optional",
            "tokenizer": "tok-v5",
            "input_schema": "schema-v3",
            "feature_contract": "features-v8",
            "prompt_contract": "prompt-v4",
            "deps": {"numpy": "1.26", "onnxruntime": "1.17"},
        },
        "status": "registered",
    }
    if overrides:
        rec["metadata"].update(overrides)
    audit("register", version)
    return rec


def load_artifact(rec):
    """Verify hash and signature before any load. Returns True or False."""
    ok_hash = sha256_hex(rec["artifact"]) == rec["artifact_hash"]
    ok_sig = verify(rec["artifact"], rec["signature"])
    if ok_hash and ok_sig:
        audit("verify_and_load", rec["version"])
        return True
    audit("load_blocked", rec["version"])
    return False


def metadata_check(rec, env=TARGET_ENV):
    """Schema and environment check. Returns list of problems."""
    m = rec["metadata"]
    problems = []
    for field in ("owner", "risk_tier", "inputs", "outputs", "runtime", "hardware"):
        if not m.get(field):
            problems.append("missing:" + field)
    for field in ("runtime", "tokenizer", "input_schema",
                  "feature_contract", "prompt_contract"):
        if m.get(field) != env[field]:
            problems.append(field + "=" + str(m.get(field)))
    for pkg, ver in env["deps"].items():
        if m["deps"].get(pkg) != ver:
            problems.append("dep:" + pkg + "=" + str(m["deps"].get(pkg)))
    audit("metadata_check", rec["version"] + ":" + str(len(problems)))
    return problems


def compatibility_check(rec, env=TARGET_ENV):
    m = rec["metadata"]
    checks = {
        "tokenizer": m["tokenizer"] == env["tokenizer"],
        "schema": m["input_schema"] == env["input_schema"],
        "feature": m["feature_contract"] == env["feature_contract"],
        "prompt": m["prompt_contract"] == env["prompt_contract"],
    }
    audit("compatibility_check",
          rec["version"] + ":" + str(sum(checks.values())) + "/4")
    return checks


# Frozen evaluation set: (slice name, total cases)
SLICES = [("en", 60), ("es", 30), ("pt", 30)]
# Correct answers per slice, and safety violations, per version
EVAL_RESULTS = {
    "2.3.0": {"en": 54, "es": 27, "pt": 24, "safety_violations": 2},
    "2.4.0": {"en": 56, "es": 28, "pt": 26, "safety_violations": 1},
    "2.5.0": {"en": 53, "es": 22, "pt": 27, "safety_violations": 4},
}
TOTAL_CASES = sum(n for _, n in SLICES)


def evaluate(version, baseline="2.3.0"):
    res = EVAL_RESULTS[version]
    base = EVAL_RESULTS[baseline]
    rows = []
    blocked = []
    for name, total in SLICES:
        acc = res[name] / total
        base_acc = base[name] / total
        regression = base_acc - acc
        rows.append((name, res[name], total, acc))
        if regression > MAX_SLICE_REGRESSION:
            blocked.append(name)
    total_correct = sum(res[n] for n, _ in SLICES)
    if res["safety_violations"] > MAX_SAFETY_VIOLATIONS:
        blocked.append("safety")
    passed = not blocked
    audit("evaluation_gate", version + ":" + ("PASS" if passed else "BLOCK"))
    return {"rows": rows, "total_correct": total_correct,
            "accuracy": total_correct / TOTAL_CASES,
            "safety_violations": res["safety_violations"],
            "blocked_by": blocked, "passed": passed}


APPROVALS_REQUIRED = {"low": 1, "medium": 1, "high": 2}


def approve(rec, approver, evidence_pack):
    """Returns (ok, reason). No self approval for high risk, ever.
    Medium and low also require the approver to differ from the author
    in this implementation, which is stricter than the minimum rule."""
    if approver == rec["author"]:
        audit("approval_rejected_self", rec["version"] + ":" + approver)
        return False, "self approval is not allowed"
    rec.setdefault("approvals", []).append(
        (approver, evidence_pack))
    audit("approval_recorded", rec["version"] + ":" + approver)
    need = APPROVALS_REQUIRED[rec["risk_tier"]]
    if len(rec["approvals"]) >= need:
        rec["status"] = "approved"
        return True, "approved with " + str(len(rec["approvals"])) + " approval(s)"
    return False, "needs " + str(need) + " approvals, has " + str(len(rec["approvals"]))


ROLLOUT_STAGES = [
    ("stage-1 tenant-a 5 pct", 2000, 18, 210),
    ("stage-2 region-eu 25 pct", 8000, 88, 225),
    ("stage-3 all 50 pct", 16000, 192, 240),
]
CANARY_STAGES = [
    ("canary-1 tenant-a 5 pct", 2000, 22, 215),
    ("canary-2 region-eu 25 pct", 8000, 272, 260),
]


def run_rollout(stages):
    """Returns (promoted, halted_at, total_requests)."""
    total = 0
    for name, requests, errors, p95 in stages:
        total += requests
        err_pct = errors / requests * 100
        audit("rollout_stage", name + ":" + format(err_pct, ".1f"))
        if err_pct > GUARDRAIL_MAX_ERROR_PCT or p95 > GUARDRAIL_MAX_P95_MS:
            audit("rollout_halt", name)
            return False, name, total
    return True, None, total


def rollback(current_prod, previous):
    """Restore previous signed artifact and its exact config."""
    assert load_artifact(previous)
    restored = {"version": previous["version"],
                "artifact_hash": previous["artifact_hash"],
                "config": "config-" + previous["version"]}
    audit("rollback", current_prod["version"] + "->" + previous["version"])
    return restored


def deprecate(rec, notice_date, migration_target, disable_date):
    rec["status"] = "deprecated"
    rec["deprecation"] = {"notice": notice_date,
                          "migration": migration_target,
                          "disable": disable_date}
    audit("deprecate", rec["version"] + ":" + disable_date)
    return rec["deprecation"]


def audit_answer(answer_id, version, gate, approval_count, replaced_at_stage):
    return {"answer_id": answer_id, "version": version,
            "gate": gate, "approvals": approval_count,
            "replaced_previous_at": replaced_at_stage}


def main():
    print("MODEL REGISTRY AND RELEASE GOVERNANCE: DEMO RUN")
    records = {}
    records["2.3.0"] = make_record(
        "2.3.0", "alice", "medium", "base-llm-7b", "data-2026-11-02", 172,
        "weights-seed-prod")
    records["2.4.0"] = make_record(
        "2.4.0", "alice", "medium", "base-llm-7b", "data-2026-12-01", 184,
        "weights-seed-candidate")
    records["2.5.0"] = make_record(
        "2.5.0", "bob", "medium", "base-llm-7b", "data-2026-12-01", 186,
        "weights-seed-regression",
        overrides={"tokenizer": "tok-v4"})
    records["2.6.0"] = make_record(
        "2.6.0", "carol", "high", "base-llm-13b", "data-2026-12-10", 342,
        "weights-seed-highrisk")
    broken = make_record(
        "9.9.9", "dave", "low", "base-llm-7b", "data-2026-12-10", 90,
        "weights-seed-broken",
        overrides={"owner": "", "deps": {"numpy": "1.24", "onnxruntime": "1.17"}})
    print("Registry: 4 governed versions registered (2.3.0, 2.4.0, 2.5.0, 2.6.0), "
          "plus 1 broken record 9.9.9 used for the schema check")
    r24 = records["2.4.0"]
    print("Record 2.4.0 binds: artifact hash " + r24["artifact_hash"][:16] +
          "..., training data data-2026-12-01, code train-5.2.0, "
          "base base-llm-7b, licence Apache-2.0, size 184 MB")

    # Signing and verification before load
    assert load_artifact(r24) is True
    tampered = dict(r24)
    tampered["artifact"] = r24["artifact"] + b"X"
    assert load_artifact(tampered) is False
    print("Signing: 2.4.0 signature verified before load, load allowed")
    print("Signing: tampered 2.4.0 artifact failed verification, load blocked")

    # Metadata and compatibility
    assert metadata_check(r24) == []
    problems = metadata_check(broken)
    assert problems == ["missing:owner", "dep:numpy=1.24"], problems
    print("Metadata: 2.4.0 passes schema and environment check, 0 problems")
    print("Metadata: broken 9.9.9 fails with 2 problems (missing:owner, dep:numpy=1.24)")
    comp24 = compatibility_check(r24)
    assert all(comp24.values())
    comp25 = compatibility_check(records["2.5.0"])
    assert comp25 == {"tokenizer": False, "schema": True,
                      "feature": True, "prompt": True}
    print("Compatibility 2.4.0: tokenizer, schema, feature, prompt contracts 4 of 4 pass")
    print("Compatibility 2.5.0: 3 of 4 pass, tokenizer fails (tok-v4, target tok-v5)")

    # Evaluation and safety gates
    ev24 = evaluate("2.4.0")
    for name, correct, total, acc in ev24["rows"]:
        print("Evaluation 2.4.0 slice " + name + ": " + str(correct) +
              " of " + str(total) + ", accuracy " + format(acc, ".3f"))
    print("Evaluation 2.4.0 total: " + str(ev24["total_correct"]) + " of " +
          str(TOTAL_CASES) + ", accuracy " + format(ev24["accuracy"], ".3f") +
          ", safety violations " + str(ev24["safety_violations"]) +
          " of max " + str(MAX_SAFETY_VIOLATIONS) + ", gate PASS")
    assert ev24["passed"] and ev24["total_correct"] == 110
    ev25 = evaluate("2.5.0")
    for name, correct, total, acc in ev25["rows"]:
        print("Evaluation 2.5.0 slice " + name + ": " + str(correct) +
              " of " + str(total) + ", accuracy " + format(acc, ".3f"))
    print("Evaluation 2.5.0 total: " + str(ev25["total_correct"]) + " of " +
          str(TOTAL_CASES) + ", accuracy " + format(ev25["accuracy"], ".3f") +
          ", safety violations " + str(ev25["safety_violations"]) +
          ", gate BLOCKED by " + ", ".join(ev25["blocked_by"]))
    assert not ev25["passed"] and ev25["blocked_by"] == ["es", "safety"]
    eval_cost = 2 * TOTAL_CASES * EVAL_CASE_COST
    print("Evaluation cost: 2 candidates x " + str(TOTAL_CASES) +
          " frozen cases at $0.04 per case = $" + format(eval_cost, ".2f"))

    # Approval, scaled by risk, no self approval for high risk
    ok, reason = approve(r24, "bob", "evidence-pack-2.4.0")
    assert ok, reason
    print("Approval 2.4.0 (medium risk): author alice, approver bob, " +
          "evidence pack evidence-pack-2.4.0 recorded, status approved")
    r26 = records["2.6.0"]
    ok, reason = approve(r26, "carol", "evidence-pack-2.6.0")
    assert not ok and reason == "self approval is not allowed"
    print("Approval 2.6.0 (high risk): self approval by author carol rejected")
    ok, _ = approve(r26, "dave", "evidence-pack-2.6.0")
    assert not ok
    ok, reason = approve(r26, "erin", "evidence-pack-2.6.0")
    assert ok and r26["status"] == "approved"
    print("Approval 2.6.0 (high risk): 2 independent approvals (dave, erin) recorded, status approved")

    # Staged rollout of 2.4.0
    promoted, halted, total_req = run_rollout(ROLLOUT_STAGES)
    for name, requests, errors, p95 in ROLLOUT_STAGES:
        print("Rollout 2.4.0 " + name + ": " + str(requests) + " requests, " +
              "error " + format(errors / requests * 100, ".1f") + " pct, " +
              "p95 " + str(p95) + " ms, guardrails PASS")
    assert promoted and halted is None and total_req == 26000
    records["2.3.0"]["status"] = "replaced"
    r24["status"] = "production"
    print("Rollout 2.4.0 total: 26000 requests across 3 stages, promoted to production")

    # Canary halt and rollback
    promoted2, halted2, canary_req = run_rollout(CANARY_STAGES)
    assert not promoted2 and halted2 == "canary-2 region-eu 25 pct"
    print("Canary 2.4.1 stage-1: 2000 requests, error 1.1 pct, guardrails PASS")
    print("Canary 2.4.1 canary-2 region-eu 25 pct: 8000 requests, error 3.4 pct "
          "over the 2.0 pct guardrail, rollout HALTED")
    restored = rollback({"version": "2.4.1"}, r24)
    assert restored["version"] == "2.4.0"
    print("Rollback: restored signed 2.4.0 artifact and config-2.4.0, "
          "signature re-verified before load")

    serving_cost = (total_req + canary_req) * SERVING_COST_PER_1000 / 1000
    print("Serving cost during rollout and canary: " + str(total_req + canary_req) +
          " requests at $0.35 per 1000 = $" + format(serving_cost, ".2f"))
    total_cost = eval_cost + serving_cost
    print("Total governance cost in this run: evaluation $" + format(eval_cost, ".2f") +
          " + serving $" + format(serving_cost, ".2f") + " = $" + format(total_cost, ".2f"))

    # Deprecation of the old production version
    dep = deprecate(records["2.3.0"], "2026-12-20", "2.4.0", "2027-01-31")
    print("Deprecation 2.3.0: notice 2026-12-20, migration target 2.4.0, "
          "final disable 2027-01-31")

    # Retention rules
    for tier in ("low", "medium", "high"):
        print("Retention " + tier + " risk: artifacts and audit records kept " +
              str(RETENTION_DAYS[tier]) + " days")

    # Audit answer
    ans = audit_answer("ans-1042", "2.4.0", "evaluation gate PASS (110 of 120)",
                       1, "stage-3 all 50 pct")
    print("Audit query ans-1042: produced by 2.4.0, let in by " + ans["gate"] +
          " and 1 recorded approval, replaced 2.3.0 at " + ans["replaced_previous_at"])
    print("Audit trail: " + str(len(AUDIT)) + " events recorded for this run")
    assert len(AUDIT) == 26, len(AUDIT)
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
