"""Demo for the AI code review pipeline. Run: python3 run_demo.py

Seven pull requests: the original four, plus three that prove the
second edition fixes. An unparseable diff goes to a human, an author
notes file is not treated as an authentication change, and a diff
over the size limit goes to a human even when it is clean.
"""
from reviewer import Policy, review_pr

CLEAN = """--- a/app.py
+++ b/app.py
@@ -1,2 +1,3 @@
 def total(items):
     return sum(items)
+    # returns the sum of all items
"""

SECRET = """--- a/config.py
+++ b/config.py
@@ -1,1 +1,2 @@
 DEBUG = False
+api_key = "<redacted>"
"""

AUTH = """--- a/auth/login.py
+++ b/auth/login.py
@@ -1,1 +1,2 @@
 def login(user):
     return check(user)
+    # new session handling
"""

RISKY = """--- a/jobs.py
+++ b/jobs.py
@@ -1,1 +1,3 @@
 import subprocess
+result = eval(user_input)
+out = subprocess.run(cmd, shell=True)
"""

BROKEN = """This pull request was exported by a broken tool.
No file header, no hunk header, nothing the parser can use.
"""

AUTHOR = """--- a/src/author_notes.py
+++ b/src/author_notes.py
@@ -1,1 +1,2 @@
 # notes about the docs author
+    # updated the onboarding note
"""

LARGE = """--- a/app.py
+++ b/app.py
@@ -1,1 +1,4 @@
 def total(items):
+    # first added line
+    # second added line
+    # third added line
"""

CASES = [
    ("pr-101", CLEAN, None, "approved"),
    ("pr-102", SECRET, None, "blocked"),
    ("pr-103", AUTH, None, "needs_human"),
    ("pr-104", RISKY, None, "blocked"),
    ("pr-105", BROKEN, None, "needs_human"),
    ("pr-106", AUTHOR, None, "approved"),
    ("pr-107", LARGE, Policy(max_added_lines_to_approve=2), "needs_human"),
]

results = {}
for pr_id, diff, policy, expected in CASES:
    r = review_pr(pr_id, diff, policy=policy)
    results[pr_id] = r
    print(pr_id, "decision:", r.decision, "| findings:", len(r.findings))
    for f in r.findings:
        print("  ", f.severity, f.rule, f.file, "line", f.line, f.detail)
    print("   audit events:", len(r.audit))
    assert r.decision == expected, (pr_id, r.decision, expected)
    assert len(r.audit) == 2, (pr_id, len(r.audit))

assert results["pr-102"].findings[0].file == "config.py"
assert results["pr-102"].findings[0].line == 2
assert results["pr-102"].findings[0].severity == "critical"
assert len(results["pr-104"].findings) == 2
assert results["pr-105"].findings == []
assert results["pr-106"].findings == []
print("All checks passed.")
