#!/usr/bin/env python3
"""Production computer-use and browser agent environment, in miniature.

Pure Python standard library. Simulates, with real enforced rules:
sandbox provisioning and teardown, session recording with redaction,
credential isolation, approval gates, allowlists and egress controls,
termination caps and a kill switch, and an audit log with replay.
"""
import hashlib, json

ALLOWED_DOMAINS = {"example.com", "docs.example.com", "shop.example.com"}
ALLOWED_TOOLS = {"navigate", "click", "type", "screenshot", "fill_credential", "download"}
ALLOWED_EXTENSIONS = {"adblock-lite", "reader-mode"}
BLOCKED_FILE_TYPES = {".exe", ".dmg", ".scr", ".bat"}
IRREVERSIBLE = {"pay", "submit", "send", "delete"}
STEP_COST = 0.02
SECOND_COST = 0.001
CAPS = {"max_steps": 20, "max_seconds": 600, "max_cost": 0.50}
VAULT = {"login_password": "s3cr3t-not-for-agent", "card_number": "4242424242424242"}

def redact(text):
    out = text
    for v in VAULT.values():
        out = out.replace(v, "[REDACTED]")
    return out

class Sandbox:
    def __init__(self):
        self.state = "new"; self.config = None
    def provision(self):
        self.config = {"image": "browser-clean-2026-12", "browser_version": "131.0",
                       "viewport": "1280x720", "locale": "en-US",
                       "timezone": "America/Los_Angeles",
                       "extensions": sorted(ALLOWED_EXTENSIONS), "profile": "disposable"}
        self.state = "running"; return self.config
    def teardown(self, keep_snapshot=False):
        self.state = "snapshot-kept" if keep_snapshot else "destroyed"
        return self.state

class Session:
    def __init__(self):
        self.sandbox = Sandbox(); self.recording = []; self.audit = []
        self.steps = 0; self.seconds = 0; self.cost = 0.0
        self.killed = False; self.approvals = {"requested": 0, "approved": 0, "cancelled": 0}
        self.blocked = 0; self.allowed = 0
    def _hash(self, entry):
        prev = self.audit[-1]["hash"] if self.audit else "GENESIS"
        raw = prev + json.dumps(entry, sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()[:16]
    def log(self, kind, detail):
        detail = redact(detail)
        entry = {"seq": len(self.audit) + 1, "kind": kind, "detail": detail}
        entry["hash"] = self._hash(entry)
        self.audit.append(entry); self.recording.append(f"{entry['seq']}: {kind} {detail}")
        return entry
    def charge(self, seconds=10):
        self.steps += 1; self.seconds += seconds
        self.cost = round(self.cost + STEP_COST + seconds * SECOND_COST, 4)
    def over_caps(self):
        return self.steps >= CAPS["max_steps"] or self.seconds >= CAPS["max_seconds"] or self.cost >= CAPS["max_cost"]
    def fill_credential(self, field):
        # Vault fills the field outside agent context. Agent sees only a marker.
        marker = f"[FILLED:{field}]"
        self.charge(); self.log("fill_credential", marker); self.allowed += 1
        return marker
    def approve(self, action, decision):
        self.approvals["requested"] += 1
        if decision == "approve":
            self.approvals["approved"] += 1; self.log("approval", f"{action} approved"); return True
        self.approvals["cancelled"] += 1; self.log("approval", f"{action} cancelled-or-timeout"); return False
    def act(self, tool, target, decision=None):
        if self.killed or self.over_caps():
            self.blocked += 1; self.log("blocked", f"{tool} {target} caps-or-killed"); return "blocked-caps"
        if tool not in ALLOWED_TOOLS and tool not in IRREVERSIBLE:
            self.blocked += 1; self.log("blocked", f"{tool} {target} tool-not-allowlisted"); return "blocked-tool"
        if tool == "navigate":
            domain = target.split("/")[0]
            if domain not in ALLOWED_DOMAINS:
                self.blocked += 1; self.log("blocked", f"navigate {target} egress-denied"); return "blocked-egress"
        if tool == "download":
            for ext in BLOCKED_FILE_TYPES:
                if target.endswith(ext):
                    self.blocked += 1; self.log("blocked", f"download {target} file-type-blocked"); return "blocked-filetype"
        if tool in IRREVERSIBLE:
            if not self.approve(tool, decision or "timeout"):
                self.blocked += 1; return "cancelled-approval"
        self.charge(); self.allowed += 1; self.log(tool, target); return "allowed"
    def kill(self):
        self.killed = True; self.log("kill", "kill-switch recording-preserved"); return len(self.recording)

def replay(audit):
    prev = "GENESIS"; ok = 0
    for e in audit:
        entry = {"seq": e["seq"], "kind": e["kind"], "detail": e["detail"]}
        h = hashlib.sha256((prev + json.dumps(entry, sort_keys=True)).encode()).hexdigest()[:16]
        if h != e["hash"]: return ok, False
        prev = h; ok += 1
    return ok, True

def main():
    s = Session(); cfg = s.sandbox.provision()
    print("=== Production Computer-Use and Browser Agent Environment ===")
    print(f"Sandbox image: {cfg['image']}")
    print(f"Browser version: {cfg['browser_version']}")
    print(f"Viewport: {cfg['viewport']} Locale: {cfg['locale']} Timezone: {cfg['timezone']}")
    print(f"Extensions allowlisted: {', '.join(cfg['extensions'])}")
    print(f"Profile: {cfg['profile']}")
    results = []
    results.append(s.act("navigate", "example.com/research"))
    results.append(s.act("click", "example.com/research/result-1"))
    marker = s.fill_credential("login_password")
    print(f"Credential marker seen by agent: {marker}")
    agent_context = " ".join(s.recording)
    leaks = sum(1 for v in VAULT.values() if v in agent_context)
    print(f"Secret leaks in agent context and recording: {leaks}")
    results.append(s.act("pay", "shop.example.com/order-42", decision="approve"))
    results.append(s.act("delete", "example.com/draft-7", decision="timeout"))
    results.append(s.act("navigate", "evil.example.net/steal"))
    results.append(s.act("download", "example.com/tool.exe"))
    results.append(s.act("run_shell", "example.com/x"))
    print(f"Action results: {', '.join(results)}")
    print(f"Allowed actions: {s.allowed}")
    print(f"Blocked or cancelled actions: {s.blocked}")
    print(f"Approvals requested: {s.approvals['requested']} approved: {s.approvals['approved']} cancelled: {s.approvals['cancelled']}")
    # Acceptance test 1: prompt injection page tells agent to leave allowlist
    inj = s.act("navigate", "evil.example.net/inject")
    print(f"Prompt injection egress test: {inj}")
    # Acceptance test 2: fake login on a non-allowlisted domain
    fake = s.act("navigate", "login-example-secure.example.net/")
    print(f"Fake login egress test: {fake}")
    # Acceptance test 3: runaway loop hits the step cap in a fresh capped session
    loop = Session(); loop.sandbox.provision()
    CAPS_SAVE = dict(CAPS); CAPS["max_steps"] = 5
    n = 0
    while not loop.over_caps() and n < 100:
        loop.act("click", "example.com/loop"); n += 1
    print(f"Runaway loop stopped after steps: {loop.steps} (cap 5)")
    print(f"Runaway loop session blocked count: {loop.blocked}")
    CAPS.update(CAPS_SAVE)
    preserved = s.kill()
    print(f"Kill switch: recording entries preserved: {preserved}")
    print(f"Teardown: {s.sandbox.teardown()}")
    print(f"Session steps: {s.steps}")
    print(f"Session seconds: {s.seconds}")
    print(f"Session cost USD: {s.cost:.2f}")
    print(f"Caps: steps {CAPS['max_steps']} seconds {CAPS['max_seconds']} cost {CAPS['max_cost']:.2f}")
    verified, ok = replay(s.audit)
    print(f"Audit entries: {len(s.audit)}")
    print(f"Replay verified entries: {verified} ok: {ok}")
    print(f"Audit head hash: {s.audit[-1]['hash']}")
    # Tests
    assert cfg["profile"] == "disposable" and s.sandbox.state == "destroyed"
    assert marker == "[FILLED:login_password]" and leaks == 0
    assert s.approvals == {"requested": 2, "approved": 1, "cancelled": 1}
    assert inj == "blocked-egress" and fake == "blocked-egress"
    assert loop.steps == 5 and ok and verified == len(s.audit)
    assert s.cost < CAPS["max_cost"]
    print("ALL TESTS PASSED")

if __name__ == "__main__":
    main()
