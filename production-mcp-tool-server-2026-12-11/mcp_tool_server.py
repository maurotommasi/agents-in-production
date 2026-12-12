#!/usr/bin/env python3
"""Production MCP tool server, teaching model. Pure Python standard library.

Models the server side of a Model Context Protocol (MCP) style tool host:
  - a tool registry with versioned JSON Schemas (tools/list, tools/call shape)
  - scoped, short lived tokens and an authorization check on every call
  - argument validation against the registered schema before any code runs
  - sandboxed execution with a step budget, a time budget and an output cap
  - per caller rate limiting and quotas, plus idempotency key dedup
  - an audit trail that records names, versions and outcomes, never secrets
  - versioning with a canary rollout and a kill switch per tool

No network, no vendor account. Time is a fake integer clock in seconds so
every run prints the same output. Run it:  python3 mcp_tool_server.py
"""
import ast
import hashlib
import hmac
import json

SERVER_NAME = "mcp-tool-server"
SERVER_VERSION = "1.4.0"
SIGNING_KEY = "demo-signing-key-not-a-real-secret"
NOW = [1000]  # fake clock, seconds; tests move it forward on purpose


def now():
    return NOW[0]


# --------------------------------------------------------------------------
# Audit trail: names, versions, outcomes. Never token values, never secrets.
# --------------------------------------------------------------------------
class AuditTrail:
    def __init__(self):
        self.events = []

    def log(self, kind, detail):
        self.events.append({"seq": len(self.events) + 1, "kind": kind,
                            "detail": detail})

    def dump(self):
        return json.dumps(self.events)


# --------------------------------------------------------------------------
# Scoped, short lived tokens. A token names a subject, a set of scopes,
# the audience (this server) and an expiry. It is signed, so a caller
# cannot edit its own scopes.
# --------------------------------------------------------------------------
class TokenStore:
    def __init__(self, audit):
        self.audit = audit
        self.counter = 0

    def issue(self, subject, scopes, ttl_seconds):
        self.counter += 1
        payload = {"sub": subject, "scopes": sorted(scopes),
                   "aud": SERVER_NAME, "exp": now() + ttl_seconds,
                   "jti": f"tok-{self.counter}"}
        body = json.dumps(payload, sort_keys=True).encode()
        sig = hmac.new(SIGNING_KEY.encode(), body, hashlib.sha256).hexdigest()
        token = body.decode() + "." + sig[:16]
        self.audit.log("token_issued", {"sub": subject,
                                        "scopes": sorted(scopes),
                                        "ttl": ttl_seconds})
        return token

    def verify(self, token):
        try:
            body, sig = token.rsplit(".", 1)
            good = hmac.new(SIGNING_KEY.encode(), body.encode(),
                            hashlib.sha256).hexdigest()[:16]
            if not hmac.compare_digest(sig, good):
                return None, "bad_signature"
            payload = json.loads(body)
        except Exception:
            return None, "malformed"
        if payload["aud"] != SERVER_NAME:
            return None, "wrong_audience"
        if now() > payload["exp"]:
            return None, "expired"
        return payload, "ok"


# --------------------------------------------------------------------------
# A tiny JSON Schema checker: the subset a tool registry needs in practice.
# Types, required fields, string length, numeric range, enum, no extras.
# --------------------------------------------------------------------------
def validate(schema, args):
    if not isinstance(args, dict):
        return "arguments must be an object"
    props = schema.get("properties", {})
    for field in schema.get("required", []):
        if field not in args:
            return f"missing required field: {field}"
    if schema.get("additionalProperties") is False:
        for field in args:
            if field not in props:
                return f"unknown field: {field}"
    for field, value in args.items():
        spec = props.get(field, {})
        kind = spec.get("type")
        if kind == "string" and not isinstance(value, str):
            return f"{field} must be a string"
        if kind == "integer" and (not isinstance(value, int)
                                  or isinstance(value, bool)):
            return f"{field} must be an integer"
        if kind == "number" and not isinstance(value, (int, float)):
            return f"{field} must be a number"
        if "maxLength" in spec and len(str(value)) > spec["maxLength"]:
            return f"{field} is longer than {spec['maxLength']} characters"
        if "minimum" in spec and value < spec["minimum"]:
            return f"{field} is below minimum {spec['minimum']}"
        if "maximum" in spec and value > spec["maximum"]:
            return f"{field} is above maximum {spec['maximum']}"
        if "enum" in spec and value not in spec["enum"]:
            return f"{field} must be one of {spec['enum']}"
    return None


# --------------------------------------------------------------------------
# Sandbox: handlers run with a step budget (work units they must report),
# a wall clock budget on the fake clock, and an output size cap. A handler
# that asks for more steps than its budget is stopped before it finishes.
# In production this layer is a container or micro VM with CPU, memory and
# network limits; the contract, budget in and verdict out, is the same.
# --------------------------------------------------------------------------
class Sandbox:
    def __init__(self, max_output_chars=280):
        self.max_output_chars = max_output_chars

    def run(self, tool, handler, args):
        steps_needed = handler.steps(args) if hasattr(handler, "steps") else 1
        if steps_needed > tool["step_budget"]:
            return None, (f"sandbox_stop: needs {steps_needed} steps, "
                          f"budget is {tool['step_budget']}")
        started = now()
        result = handler(args)
        if now() - started > tool["timeout_s"]:
            return None, "sandbox_stop: time budget exceeded"
        text = json.dumps(result, sort_keys=True)
        if len(text) > self.max_output_chars:
            return None, (f"sandbox_stop: output {len(text)} chars over "
                          f"cap {self.max_output_chars}")
        return result, None


# --------------------------------------------------------------------------
# Rate limiting and quotas: a fixed window per subject and tool.
# --------------------------------------------------------------------------
class RateLimiter:
    def __init__(self, limit, window_s):
        self.limit = limit
        self.window_s = window_s
        self.counts = {}

    def allow(self, subject, tool_name):
        window = now() // self.window_s
        key = (subject, tool_name, window)
        self.counts[key] = self.counts.get(key, 0) + 1
        return self.counts[key] <= self.limit


# --------------------------------------------------------------------------
# The registry and the server. One call path for every tool:
# authenticate, check kill switch, authorize scope, validate arguments,
# check quota, dedup on idempotency key, run in sandbox, audit, return.
# --------------------------------------------------------------------------
class ToolServer:
    def __init__(self):
        self.audit = AuditTrail()
        self.tokens = TokenStore(self.audit)
        self.sandbox = Sandbox()
        self.limiter = RateLimiter(limit=4, window_s=60)
        self.tools = {}          # (name, version) -> tool record
        self.active = {}         # name -> version served to everyone
        self.canary = {}         # name -> (version, set of subjects)
        self.disabled = set()    # kill switch, by tool name
        self.idempotency = {}    # (subject, key) -> stored result
        self.executions = {}     # (name, version) -> real execution count

    def register(self, name, version, description, schema, scope, handler,
                 step_budget=100, timeout_s=5):
        self.tools[(name, version)] = {
            "name": name, "version": version, "description": description,
            "inputSchema": schema, "scope": scope, "handler": handler,
            "step_budget": step_budget, "timeout_s": timeout_s}
        if name not in self.active:
            self.active[name] = version

    def set_canary(self, name, version, subjects):
        self.canary[name] = (version, set(subjects))

    def promote(self, name, version):
        self.active[name] = version
        self.canary.pop(name, None)
        self.audit.log("version_promoted", {"tool": name, "version": version})

    def kill(self, name):
        self.disabled.add(name)
        self.audit.log("kill_switch_on", {"tool": name})

    def list_tools(self, subject):
        out = []
        for name in sorted(self.active):
            if name in self.disabled:
                continue
            version = self._version_for(name, subject)
            tool = self.tools[(name, version)]
            out.append({"name": name, "version": version,
                        "description": tool["description"],
                        "inputSchema": tool["inputSchema"]})
        return out

    def _version_for(self, name, subject):
        if name in self.canary:
            version, subjects = self.canary[name]
            if subject in subjects:
                return version
        return self.active[name]

    def call(self, token, name, args, idempotency_key=None):
        payload, why = self.tokens.verify(token)
        if payload is None:
            self.audit.log("call_denied", {"tool": name, "reason": why})
            return {"ok": False, "error": f"unauthorized: {why}"}
        subject = payload["sub"]
        if name in self.disabled:
            self.audit.log("call_denied", {"tool": name, "sub": subject,
                                           "reason": "tool_disabled"})
            return {"ok": False, "error": "tool_disabled: kill switch is on"}
        if name not in self.active:
            return {"ok": False, "error": f"unknown_tool: {name}"}
        version = self._version_for(name, subject)
        tool = self.tools[(name, version)]
        if tool["scope"] not in payload["scopes"]:
            self.audit.log("call_denied", {"tool": name, "sub": subject,
                                           "reason": "missing_scope",
                                           "needed": tool["scope"]})
            return {"ok": False,
                    "error": f"forbidden: needs scope {tool['scope']}"}
        problem = validate(tool["inputSchema"], args)
        if problem:
            self.audit.log("call_denied", {"tool": name, "sub": subject,
                                           "reason": "bad_arguments",
                                           "detail": problem})
            return {"ok": False, "error": f"invalid_arguments: {problem}"}
        if idempotency_key:
            key = (subject, idempotency_key)
            if key in self.idempotency:
                self.audit.log("call_deduped", {"tool": name, "sub": subject,
                                                "version": version})
                return {"ok": True, "deduped": True,
                        "result": self.idempotency[key]}
        if not self.limiter.allow(subject, name):
            self.audit.log("call_denied", {"tool": name, "sub": subject,
                                           "reason": "rate_limited"})
            return {"ok": False, "error": "rate_limited: quota for this "
                                          "window is used up"}
        result, stop = self.sandbox.run(tool, tool["handler"], args)
        if stop:
            self.audit.log("call_denied", {"tool": name, "sub": subject,
                                           "reason": stop})
            return {"ok": False, "error": stop}
        self.executions[(name, version)] = \
            self.executions.get((name, version), 0) + 1
        if idempotency_key:
            self.idempotency[(subject, idempotency_key)] = result
        self.audit.log("call_ok", {"tool": name, "sub": subject,
                                   "version": version,
                                   "scope": tool["scope"]})
        return {"ok": True, "result": result}


# --------------------------------------------------------------------------
# The tools themselves. Small, narrow, one job each.
# --------------------------------------------------------------------------
NOTES = {"n1": {"title": "Deploy checklist", "tags": ["ops", "release"]},
         "n2": {"title": "Customer call notes", "tags": ["sales"]},
         "n3": {"title": "Incident review", "tags": ["ops", "postmortem"]}}
CREATED = {}


def notes_search_v1(args):
    hits = [n["title"] for n in NOTES.values()
            if args["query"].lower() in n["title"].lower()]
    return {"matches": hits, "count": len(hits)}


def notes_search_v2(args):
    hits = [{"id": k, "title": n["title"]} for k, n in NOTES.items()
            if args["query"].lower() in n["title"].lower()
            or args["query"].lower() in " ".join(n["tags"])]
    return {"matches": hits, "count": len(hits)}


def notes_create(args):
    note_id = "n" + str(len(CREATED) + 101)
    CREATED[note_id] = {"title": args["title"]}
    return {"id": note_id, "title": args["title"]}


class MathEval:
    """Safe arithmetic only: numbers, + - * / and brackets, step counted."""
    OPS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
           ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b}

    def steps(self, args):
        return len(ast.parse(args["expression"], mode="eval").body
                   .__dict__.get("values", [])) + args.get("claimed_steps", 3)

    def __call__(self, args):
        tree = ast.parse(args["expression"], mode="eval")

        def walk(node):
            if isinstance(node, ast.Expression):
                return walk(node.body)
            if isinstance(node, ast.Constant) and isinstance(node.value,
                                                             (int, float)):
                return node.value
            if isinstance(node, ast.BinOp) and type(node.op) in self.OPS:
                return self.OPS[type(node.op)](walk(node.left),
                                               walk(node.right))
            raise ValueError("only arithmetic is allowed")

        return {"value": walk(tree)}


def work_spin(args):
    total = sum(range(args["units"]))
    return {"checksum": total % 997}


work_spin.steps = lambda args: args["units"]


def build_server():
    srv = ToolServer()
    str_q = {"type": "object", "additionalProperties": False,
             "required": ["query"],
             "properties": {"query": {"type": "string", "maxLength": 60}}}
    srv.register("notes.search", "1.0", "Search note titles by substring",
                 str_q, "notes:read", notes_search_v1)
    srv.register("notes.search", "1.1", "Search titles and tags, with ids",
                 str_q, "notes:read", notes_search_v2)
    srv.register("notes.create", "1.0", "Create one note",
                 {"type": "object", "additionalProperties": False,
                  "required": ["title"],
                  "properties": {"title": {"type": "string",
                                           "maxLength": 80}}},
                 "notes:write", notes_create)
    srv.register("math.evaluate", "2.0", "Evaluate a safe arithmetic string",
                 {"type": "object", "additionalProperties": False,
                  "required": ["expression"],
                  "properties": {"expression": {"type": "string",
                                                "maxLength": 80},
                                 "claimed_steps": {"type": "integer",
                                                   "minimum": 0,
                                                   "maximum": 500}}},
                 "compute:run", MathEval(), step_budget=120)
    srv.register("work.spin", "0.9", "Simulated heavy job, step counted",
                 {"type": "object", "additionalProperties": False,
                  "required": ["units"],
                  "properties": {"units": {"type": "integer", "minimum": 1,
                                           "maximum": 100000}}},
                 "compute:run", work_spin, step_budget=1000)
    return srv


def show(label, response):
    print(f"{label}: {json.dumps(response, sort_keys=True)}")


def main():
    srv = build_server()
    agent = srv.tokens.issue("agent-support", ["notes:read", "compute:run"],
                             ttl_seconds=300)
    writer = srv.tokens.issue("agent-writer", ["notes:read", "notes:write"],
                              ttl_seconds=300)

    print("== tools/list for agent-support ==")
    for tool in srv.list_tools("agent-support"):
        print(f"  {tool['name']} v{tool['version']}: {tool['description']}")

    print("== calls ==")
    show("search ok", srv.call(agent, "notes.search", {"query": "incident"}))
    show("create denied, no write scope",
         srv.call(agent, "notes.create", {"title": "Hello"}))
    show("bad args denied",
         srv.call(agent, "notes.search", {"query": "x", "extra": 1}))
    show("math ok", srv.call(agent, "math.evaluate",
                             {"expression": "(12 + 8) * 3"}))
    show("spin stopped by sandbox",
         srv.call(agent, "work.spin", {"units": 5000}))

    print("== idempotency: a retry must not create twice ==")
    first = srv.call(writer, "notes.create", {"title": "Release plan"},
                     idempotency_key="req-42")
    retry = srv.call(writer, "notes.create", {"title": "Release plan"},
                     idempotency_key="req-42")
    show("create first", first)
    show("create retry", retry)
    print(f"  notes.create real executions: "
          f"{srv.executions.get(('notes.create', '1.0'), 0)}")

    print("== rate limit: 4 calls per window for one caller and tool ==")
    batch = srv.tokens.issue("agent-batch", ["notes:read"], ttl_seconds=300)
    for i in range(5):
        r = srv.call(batch, "notes.search", {"query": "notes"})
        print(f"  call {i + 1}: ok={r['ok']}"
              + ("" if r["ok"] else f" error={r['error']}"))

    print("== versioning: canary, promotion, kill switch ==")
    srv.set_canary("notes.search", "1.1", {"agent-writer"})
    show("canary user gets v1.1 (tags match)",
         srv.call(writer, "notes.search", {"query": "ops"}))
    show("other user stays on v1.0 (titles only)",
         srv.call(agent, "notes.search", {"query": "ops"}))
    srv.promote("notes.search", "1.1")
    srv.kill("work.spin")
    show("killed tool call", srv.call(agent, "work.spin", {"units": 10}))

    print("== expired token ==")
    NOW[0] += 400
    show("call after expiry", srv.call(agent, "notes.search",
                                       {"query": "incident"}))

    print("== audit trail ==")
    kinds = {}
    for event in srv.audit.events:
        kinds[event["kind"]] = kinds.get(event["kind"], 0) + 1
    print(f"  events: {len(srv.audit.events)} total, by kind: "
          f"{json.dumps(kinds, sort_keys=True)}")
    dump = srv.audit.dump()
    leaked = [s for s in (agent, writer, SIGNING_KEY) if s in dump]
    print(f"  audit contains token values or signing key: {bool(leaked)}")
    print(f"  executions by tool version: "
          f"{json.dumps({f'{k[0]} v{k[1]}': v for k, v in sorted(srv.executions.items())}, sort_keys=True)}")


if __name__ == "__main__":
    main()
