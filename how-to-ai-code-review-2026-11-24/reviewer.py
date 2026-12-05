"""Production AI code review pipeline.

Parses a unified diff, runs deterministic checks, scores findings with a
model stub, applies the team approval policy, and writes an audit record
for every decision. Standard library only. Replace model_review() with
your model gateway call in production.

Second edition fixes, each covered by a self-check in run_demo.py:
1. An unparseable diff is routed to a human. The first edition approved
   it, because an empty parse produced zero findings and zero findings
   passed the approval limit. That contradicted the guide table, which
   always said an unparseable diff goes to a human.
2. Sensitive areas now match whole path tokens, not raw substrings.
   The first edition routed any path containing the letters "auth" to
   a human, so a harmless author notes file was treated as an
   authentication change. Tokens are the words a path is made of, split
   on slashes, dots, underscores and dashes.
3. The policy now carries a diff size limit. The guide always said
   auto approval is for small diffs only, but the first edition Policy
   had no size field, so a huge clean diff was approved on its own.
   A diff over the limit goes to a human.
4. The blocked audit reason names the blocking severities found,
   instead of always saying a critical finding was present when the
   blocker could be a high finding alone.
"""
import hashlib
import re
import time
from dataclasses import dataclass, field

SECRET_PATTERNS = [
    (re.compile(r"(api_key|secret|password)\s*=\s*['\"][^'\"]+['\"]"), "hardcoded secret"),
    (re.compile(r"AKIA[0-9A-Z]{16}"), "AWS access key in code"),
]
RISK_PATTERNS = [
    (re.compile(r"eval\(|exec\("), "dynamic code execution"),
    (re.compile(r"shell=True"), "shell call with string input"),
    (re.compile(r"pickle\.loads"), "unsafe deserialisation"),
]


@dataclass
class Finding:
    file: str
    line: int
    severity: str
    rule: str
    detail: str


@dataclass
class Policy:
    block_on: tuple = ("critical", "high")
    max_findings_to_approve: int = 3
    max_added_lines_to_approve: int = 200
    require_human_for: tuple = ("auth", "payments", "migrations")


@dataclass
class Review:
    pr_id: str
    decision: str = "pending"
    findings: list = field(default_factory=list)
    audit: list = field(default_factory=list)


def parse_diff(diff_text):
    """Return a list of (file, line_number, added_line) from a unified diff."""
    added = []
    current_file = ""
    new_line = 0
    for raw in diff_text.splitlines():
        if raw.startswith("+++ b/"):
            current_file = raw[6:]
        elif raw.startswith("@@"):
            m = re.search(r"\+(\d+)", raw)
            new_line = int(m.group(1)) if m else 0
        elif raw.startswith("+") and not raw.startswith("+++"):
            added.append((current_file, new_line, raw[1:]))
            new_line += 1
        elif not raw.startswith("-"):
            new_line += 1
    return added


def is_parseable(diff_text):
    """A usable diff has at least one file header and one hunk header."""
    return "+++ " in diff_text and "@@" in diff_text


def path_tokens(file_name):
    """Split a file path into the whole words it is made of."""
    return set(re.split(r"[^a-z]+", file_name.lower())) - {""}


def static_checks(added):
    findings = []
    for fname, lineno, line in added:
        for pattern, label in SECRET_PATTERNS:
            if pattern.search(line):
                findings.append(Finding(fname, lineno, "critical", "secret", label))
        for pattern, label in RISK_PATTERNS:
            if pattern.search(line):
                findings.append(Finding(fname, lineno, "high", "risk", label))
        if "TODO" in line or "FIXME" in line:
            findings.append(Finding(fname, lineno, "low", "todo", "unfinished marker left in code"))
    return findings


def model_review(added):
    """Model stub. In production this calls your model gateway with the
    diff hunks and returns structured findings in the same shape."""
    findings = []
    for fname, lineno, line in added:
        if "except:" in line or "except Exception: pass" in line:
            findings.append(Finding(fname, lineno, "medium", "model",
                                    "broad exception handler may hide failures"))
        if len(line) > 140:
            findings.append(Finding(fname, lineno, "low", "model",
                                    "very long line hurts review readability"))
    return findings


def review_pr(pr_id, diff_text, policy=None, author="dev"):
    policy = policy or Policy()
    review = Review(pr_id=pr_id)
    added = parse_diff(diff_text)
    review.findings = static_checks(added) + model_review(added)
    digest = hashlib.sha256(diff_text.encode()).hexdigest()[:12]
    review.audit.append({"ts": time.time(), "kind": "reviewed", "pr": pr_id,
                         "diff_hash": digest, "findings": len(review.findings)})
    severities = {f.severity for f in review.findings}
    blocking = sorted(severities.intersection(policy.block_on))
    touched_tokens = set()
    for fname in [f.file for f in review.findings] + [a[0] for a in added]:
        touched_tokens.update(path_tokens(fname))
    if not is_parseable(diff_text):
        review.decision = "needs_human"
        review.audit.append({"ts": time.time(), "kind": "needs_human",
                             "reason": "unparseable diff, no file header or hunk found"})
    elif blocking:
        review.decision = "blocked"
        review.audit.append({"ts": time.time(), "kind": "blocked",
                             "reason": "blocking severity present: " + ", ".join(blocking)})
    elif touched_tokens.intersection(policy.require_human_for):
        review.decision = "needs_human"
        review.audit.append({"ts": time.time(), "kind": "needs_human",
                             "reason": "sensitive area touched"})
    elif len(added) > policy.max_added_lines_to_approve:
        review.decision = "needs_human"
        review.audit.append({"ts": time.time(), "kind": "needs_human",
                             "reason": "diff too large for auto approval"})
    elif len(review.findings) <= policy.max_findings_to_approve:
        review.decision = "approved"
        review.audit.append({"ts": time.time(), "kind": "approved",
                             "reason": "findings within policy limit"})
    else:
        review.decision = "changes_requested"
        review.audit.append({"ts": time.time(), "kind": "changes_requested",
                             "reason": "too many findings"})
    return review
