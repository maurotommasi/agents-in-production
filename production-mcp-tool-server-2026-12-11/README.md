# Production MCP Tool Server for AI Agents

Companion code for the How-To guide "Build a Production MCP Tool Server for AI Agents" (Mauro Tommasi, December 11, 2026).

`mcp_tool_server.py` is a teaching model of a production Model Context Protocol (MCP) style tool server, written in pure Python standard library. No network, no dependencies, no vendor account.

It demonstrates:

- A tool registry with versioned JSON Schemas (the tools/list and tools/call shape)
- Scoped, short lived, signed tokens, with an authorization check on every call (a call without the write scope is denied before any tool code runs)
- Argument validation against the registered schema before execution
- Sandboxed execution with a step budget, a time budget and an output cap (a job asking for 5,000 steps against a budget of 1,000 is stopped)
- Rate limiting and quotas per caller and tool (4 calls per window in the demo)
- Idempotency keys: a retry returns the stored result and does not execute twice
- An audit trail with tool names, versions and outcomes, verified to hold no token values or secrets
- Versioning with a canary rollout, promotion, and a kill switch per tool

## Run it

```sh
python3 mcp_tool_server.py
```

Expected output is saved in `expected_output.txt`: 16 calls attempted, 9 executed, 6 denied at six different controls, 1 retry deduped, 21 audit events.

The full guide (PDF) lives in this same folder on GitHub: `how-to-production-mcp-tool-server-2026-12-11.pdf`.
