# Production Text-to-SQL Analytics Agent

Companion code for the How-To guide "Build a Production Text-to-SQL Analytics Agent" (Mauro Tommasi, December 12, 2026).

`text_to_sql_agent.py` is a teaching model of a production text-to-SQL agent, written in pure Python standard library (sqlite3). No network, no dependencies, no vendor account.

It demonstrates:

- A versioned schema catalog (v1.2) plus a semantic layer with 4 certified metrics
- Retrieval of the relevant tables for each question
- Constrained SQL generation from certified metric definitions and approved templates, with the tenant filter always bound as a parameter
- Static validation by parsing: one SELECT only, no writes, approved tables and columns only, tenant filter required, cost estimate from catalog statistics
- Human approval for high cost queries (estimate over 8,000 scanned rows), a cost cap, and a per caller quota
- Read-only sandboxed execution: read-only connection, a write denying authorizer, a step budget, and a row limit of 100
- Result verification: shape, null rates, totals against the certified metric computed directly, and a wrong join (fanout) check
- A full audit trail and a golden question set run like CI checks (5 of 5 pass)

## Run it

```sh
python3 text_to_sql_agent.py
```

Expected output is saved in `expected_output.txt`: revenue for tenant acme is 800.0, average order value 200.0, items sold 11, 12 questions answered and 6 rejected on the main agent, with 2 approval decisions.

The full guide (PDF) lives in this same folder on GitHub: `how-to-production-text-to-sql-analytics-agent-2026-12-12.pdf`.
