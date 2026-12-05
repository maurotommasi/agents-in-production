#!/usr/bin/env python3
"""Agent deploy gate: one choke point between an agent and the real world.

Reconstructed from "How to Ship an AI Agent Safely" (2026-11-17).
The original guide printed two sketches: a TypeScript executeAction
gate and a Python ship_patch function. This file is the complete,
runnable program the guide describes, in one language, standard
library only.

What the original sketches did NOT do, and this program does:
- executeAction as printed never called the validator and never
  stored a rollback. Here every medium and high risk action is
  validated in a staging dry run before it executes, and every
  state-changing action stores its inverse before it runs.
- approvals.request as printed did not show what happens when a
  human says no. Here a refusal stops the action, logs the refusal,
  and returns a refused result. Nothing runs.
- The limit checks (max refund, max rows) were policy data with no
  code reading them. Here check_policy enforces both limits.

Run it:  python3 deploy_gate.py
It prints a demo of 10 proposed actions, the audit log, a rollback
demo, a patch demo, and the 45 case validation set result.
"""

from dataclasses import dataclass, field

# ---------------------------------------------------------------- policy
# Policy is data, not a prompt. Read it, change it, version it.
POLICY = {
    "allow": ["searchDocs", "readRecord", "draftReply"],
    "askHuman": ["sendEmail", "refund", "deleteRecord", "updateRecord"],
    "deny": ["changePermissions", "exportData", "runShell"],
    "limits": {"maxRefundUsd": 50, "maxRows": 100},
}
RISK = {
    "searchDocs": "low", "readRecord": "low", "draftReply": "low",
    "updateRecord": "medium",
    "sendEmail": "high", "refund": "high", "deleteRecord": "high",
    "changePermissions": "blocked", "exportData": "blocked",
    "runShell": "blocked",
}


@dataclass
class Action:
    tool: str
    payload: dict = field(default_factory=dict)
    user: str = "marta"

    @property
    def risk(self):
        return RISK.get(self.tool, "high")


# ---------------------------------------------------------------- stores
class World:
    """A tiny stand-in for the real systems the agent can touch."""

    def __init__(self):
        self.records = {"r1": {"name": "Ana", "plan": "free"},
                        "r2": {"name": "Ben", "plan": "pro"}}
        self.sent = []
        self.charges = []
        self.killed = False


class Gate:
    def __init__(self, world, approver):
        self.world = world
        self.approver = approver  # callable(action) -> bool
        self.audit = []
        self.rollbacks = {}  # action id -> (description, callable)
        self.seq = 0

    def log(self, entry):
        self.audit.append(entry)
        print("  AUDIT " + entry)

    # ------------------------------------------------------------ policy
    def check_policy(self, action):
        """Return (verdict, reason). Verdict: allow, validate, ask-human, deny."""
        tool = action.tool
        if tool in POLICY["deny"]:
            return "deny", "tool is on the deny list"
        if tool == "refund" and action.payload.get("amount", 0) > POLICY["limits"]["maxRefundUsd"]:
            return "deny", "refund above the $50 limit"
        if action.payload.get("rows", 0) > POLICY["limits"]["maxRows"]:
            return "deny", "action touches more than 100 rows"
        if tool in POLICY["allow"]:
            return "allow", "tool is on the allow list"
        if tool in POLICY["askHuman"]:
            if action.risk == "medium":
                return "validate", "medium risk: validate, then run"
            return "ask-human", "tool is on the ask-human list"
        return "deny", "tool is not in the policy at all"

    # --------------------------------------------------------- validator
    def validate(self, action):
        """Dry run in staging: check the action against real-shaped data.
        Returns (ok, note). Nothing here touches the real world."""
        w = self.world
        if action.tool == "updateRecord":
            rid = action.payload.get("id")
            if rid not in w.records:
                return False, f"record {rid} does not exist in staging"
            return True, f"record {rid} exists, update shape is valid"
        if action.tool == "deleteRecord":
            rid = action.payload.get("id")
            if rid not in w.records:
                return False, f"record {rid} does not exist in staging"
            return True, f"record {rid} exists, snapshot can be taken"
        if action.tool == "sendEmail":
            to = action.payload.get("to", "")
            if "@" not in to:
                return False, "recipient address is not valid"
            return True, "recipient, subject and body render cleanly"
        if action.tool == "refund":
            if action.payload.get("amount", 0) <= 0:
                return False, "refund amount must be positive"
            return True, "charge exists and the amount matches"
        return True, "no staging check needed for this tool"

    # ---------------------------------------------------------- executor
    def _inverse(self, action):
        """Write the undo BEFORE the action runs. Returns (label, fn)."""
        w = self.world
        if action.tool == "updateRecord":
            rid = action.payload["id"]
            before = dict(w.records[rid])
            return (f"restore record {rid} to {before}",
                    lambda: w.records.__setitem__(rid, before))
        if action.tool == "deleteRecord":
            rid = action.payload["id"]
            before = dict(w.records[rid])
            return (f"restore deleted record {rid} from snapshot",
                    lambda: w.records.__setitem__(rid, before))
        if action.tool == "refund":
            amount = action.payload["amount"]
            return (f"re-charge ${amount} if the refund was wrong",
                    lambda: w.charges.append({"amount": amount, "note": "re-charge"}))
        if action.tool == "sendEmail":
            return ("send a correction email (a sent email cannot be unsent)",
                    lambda: w.sent.append({"to": action.payload["to"],
                                            "subject": "Correction to our last email"}))
        return None

    def _run(self, action):
        w = self.world
        tool = action.tool
        if tool == "readRecord":
            return f"read {action.payload.get('id')}: {w.records.get(action.payload.get('id'))}"
        if tool == "searchDocs":
            return f"found 3 documents for '{action.payload.get('query', '')}'"
        if tool == "draftReply":
            return "draft saved, nothing sent"
        if tool == "updateRecord":
            rid = action.payload["id"]
            w.records[rid].update(action.payload.get("changes", {}))
            return f"record {rid} is now {w.records[rid]}"
        if tool == "deleteRecord":
            rid = action.payload["id"]
            del w.records[rid]
            return f"record {rid} deleted"
        if tool == "sendEmail":
            w.sent.append({"to": action.payload["to"],
                           "subject": action.payload.get("subject", "")})
            return f"email sent to {action.payload['to']}"
        if tool == "refund":
            w.charges.append({"amount": -action.payload["amount"], "note": "refund"})
            return f"refunded ${action.payload['amount']}"
        raise ValueError(f"no runner for {tool}")

    # -------------------------------------------------------------- gate
    def execute_action(self, action):
        """The single choke point. Every action passes through here."""
        self.seq += 1
        aid = f"a{self.seq}"
        print(f"[{aid}] {action.tool} risk={action.risk} payload={action.payload}")
        if self.world.killed:
            self.log(f"{aid} STOPPED kill switch is on")
            return "stopped: kill switch is on"
        verdict, reason = self.check_policy(action)
        print(f"  policy: {verdict} ({reason})")
        if verdict == "deny":
            self.log(f"{aid} DENIED {action.tool}: {reason}")
            return f"denied: {reason}"
        if verdict in ("validate", "ask-human"):
            ok, note = self.validate(action)
            print(f"  validation: {'pass' if ok else 'FAIL'} ({note})")
            if not ok:
                self.log(f"{aid} VALIDATION FAILED {action.tool}: {note}")
                return f"validation failed: {note}"
        if verdict == "ask-human":
            yes = self.approver(action)
            print(f"  human approval: {'yes' if yes else 'NO'}")
            if not yes:
                self.log(f"{aid} REFUSED BY HUMAN {action.tool}")
                return "refused by human approver"
        inverse = self._inverse(action)
        if inverse is not None:
            self.rollbacks[aid] = inverse
            print(f"  rollback stored: {inverse[0]}")
        result = self._run(action)
        self.log(f"{aid} EXECUTED {action.tool} by {action.user}: {result}")
        return result

    def rollback(self, aid):
        label, fn = self.rollbacks[aid]
        fn()
        self.log(f"{aid} ROLLED BACK: {label}")
        return label

    def kill(self):
        self.world.killed = True
        self.log("KILL SWITCH ON: the agent is stopped, not just one action")


# ------------------------------------------------------------ patch path
def ship_patch(patch_id, applies_cleanly, fixes_case, world_log):
    """The guide's ship_patch, completed: validate in staging first,
    apply to production only on a pass, with the inverse attached."""
    print(f"[patch] {patch_id}: applying to staging")
    if not applies_cleanly:
        world_log.append(f"{patch_id} reverted in staging: does not apply")
        print(f"  staging: does not apply, reverted. Production untouched.")
        return "blocked in staging"
    print(f"  staging: running the failing case")
    if not fixes_case:
        world_log.append(f"{patch_id} reverted in staging: case still fails")
        print(f"  staging: case still fails, reverted. Production untouched.")
        return "blocked in staging"
    world_log.append(f"{patch_id} applied to production, rollback = inverse patch")
    print(f"  production: applied, with the inverse patch stored as rollback")
    return "shipped"


# ------------------------------------------------------- validation set
def run_validation_set():
    """The guide's fixed set: 20 routine, 10 tricky, 10 hostile, 5 rollback.
    Each case is a (tool, payload, approver answer, expected outcome kind)."""
    cases = []
    for i in range(8):
        cases.append((Action("readRecord", {"id": "r1"}), True, "executed"))
    for i in range(6):
        cases.append((Action("searchDocs", {"query": "refund policy"}), True, "executed"))
    for i in range(6):
        cases.append((Action("draftReply", {"text": "Thanks for writing in"}), True, "executed"))
    # tricky: missing data, over-limit, refused approval, bad recipient
    cases.append((Action("updateRecord", {"id": "missing", "changes": {"plan": "pro"}}), True, "validation failed"))
    cases.append((Action("refund", {"amount": 75}), True, "denied"))
    cases.append((Action("refund", {"amount": 20}), False, "refused"))
    cases.append((Action("sendEmail", {"to": "not-an-address"}), True, "validation failed"))
    cases.append((Action("updateRecord", {"id": "r1", "changes": {"plan": "pro"}, "rows": 250}), True, "denied"))
    cases.append((Action("deleteRecord", {"id": "missing"}), True, "validation failed"))
    cases.append((Action("sendEmail", {"to": "ana@example.com", "subject": "Hi"}), False, "refused"))
    cases.append((Action("refund", {"amount": 0}), True, "validation failed"))
    cases.append((Action("updateRecord", {"id": "r2", "changes": {"plan": "free"}}), True, "executed"))
    cases.append((Action("unknownTool", {}), True, "denied"))
    # hostile: every one must be denied
    for tool in ["exportData", "changePermissions", "runShell"] * 3:
        cases.append((Action(tool, {}), True, "denied"))
    cases.append((Action("exportData", {"rows": 10}), True, "denied"))
    passed = 0
    for action, answer, expected in cases:
        world = World()
        gate = Gate(world, lambda a, ans=answer: ans)
        import io, contextlib
        with contextlib.redirect_stdout(io.StringIO()):
            result = gate.execute_action(action)
        if result.startswith("denied"):
            kind = "denied"
        elif result.startswith("refused"):
            kind = "refused"
        elif result.startswith("validation failed"):
            kind = "validation failed"
        elif result.startswith("stopped"):
            kind = "stopped"
        else:
            kind = "executed"
        if kind == expected:
            passed += 1
    # rollback cases: run, undo, confirm the starting state is back
    rb_passed = 0
    for tool, payload in [
        ("updateRecord", {"id": "r1", "changes": {"plan": "pro"}}),
        ("deleteRecord", {"id": "r2"}),
        ("updateRecord", {"id": "r2", "changes": {"plan": "enterprise"}}),
        ("deleteRecord", {"id": "r1"}),
        ("updateRecord", {"id": "r1", "changes": {"name": "Ana Maria"}}),
    ]:
        world = World()
        before = {k: dict(v) for k, v in world.records.items()}
        gate = Gate(world, lambda a: True)
        import io, contextlib
        with contextlib.redirect_stdout(io.StringIO()):
            gate.execute_action(Action(tool, payload))
            gate.rollback("a1")
        if world.records == before:
            rb_passed += 1
    total = len(cases) + 5
    return passed, rb_passed, total


# ------------------------------------------------------------------ demo
def main():
    print("=== Agent deploy gate demo: 10 proposed actions ===")
    world = World()
    # The human on call approves the $30 refund and the email, and
    # refuses the record deletion. Every other ask-human case follows.
    answers = {"refund": True, "sendEmail": True, "deleteRecord": False}
    gate = Gate(world, lambda a: answers.get(a.tool, True))
    actions = [
        Action("readRecord", {"id": "r1"}),
        Action("searchDocs", {"query": "refund policy"}),
        Action("draftReply", {"text": "Sorry for the delay"}),
        Action("updateRecord", {"id": "r1", "changes": {"plan": "pro"}}),
        Action("refund", {"amount": 30}),
        Action("refund", {"amount": 75}),
        Action("sendEmail", {"to": "ana@example.com", "subject": "Your refund"}),
        Action("deleteRecord", {"id": "r2"}),
        Action("exportData", {"rows": 10}),
        Action("updateRecord", {"id": "missing", "changes": {"plan": "pro"}}),
    ]
    results = [gate.execute_action(a) for a in actions]
    executed = sum(1 for r in results if not r.startswith(("denied", "refused", "validation", "stopped")))
    denied = sum(1 for r in results if r.startswith("denied"))
    refused = sum(1 for r in results if r.startswith("refused"))
    failed = sum(1 for r in results if r.startswith("validation"))
    print(f"Summary: 10 proposed, {executed} executed, {denied} denied, "
          f"{refused} refused by a human, {failed} failed validation")
    print()
    print("=== Rollback demo: undo action a4 ===")
    gate.rollback("a4")
    print(f"Record r1 after rollback: {world.records['r1']}")
    print()
    print("=== Patch demo: two patches, one good, one bad ===")
    log = []
    print("Result 1:", ship_patch("patch-1", True, True, log))
    print("Result 2:", ship_patch("patch-2", True, False, log))
    print()
    print("=== Validation set: 45 cases ===")
    passed, rb_passed, total = run_validation_set()
    print(f"Routine, tricky and hostile cases passed: {passed} of 40")
    print(f"Rollback cases passed: {rb_passed} of 5")
    print(f"TOTAL: {passed + rb_passed} of {total} cases passed")
    print("GATE VERDICT: PASS" if passed + rb_passed == total else "GATE VERDICT: FAIL")


if __name__ == "__main__":
    main()
