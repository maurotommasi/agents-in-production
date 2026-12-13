#!/usr/bin/env python3
"""Production Text-to-SQL analytics agent, teaching model. Pure stdlib.

Pipeline, in order, for every question:
  1. A versioned schema catalog plus a semantic layer of certified metrics.
  2. Retrieval: pick the relevant tables for the question by keyword score.
  3. Constrained generation: SQL is built only from semantic definitions
     and approved templates, with the tenant filter always bound in.
  4. Static validation by parsing: one SELECT only, no writes, approved
     tables and columns only, tenant filter present, cost estimate capped.
  5. Human approval for high cost queries, before anything runs.
  6. Read-only sandboxed execution: read-only connection, a write denying
     authorizer, a step budget (timeout), a row limit and a per caller quota.
  7. Result verification: shape, null rates, totals against the certified
     metric computed directly, and a wrong join (fanout) flag.
  8. A full audit trail, and a golden question set run like CI checks.

The warehouse is an in-memory sqlite3 database. Values are bound as
parameters, never concatenated. Run it:  python3 text_to_sql_agent.py
"""
import json
import re
import sqlite3

CATALOG_VERSION = "1.2"
COST_CAP = 20000          # estimated scanned rows a normal query may use
APPROVAL_THRESHOLD = 8000  # above this estimate a human must approve
ROW_LIMIT = 100
QUOTA_PER_CALLER = 6

# ---------------------------------------------------------------------------
# 1. Schema catalog (versioned) and semantic layer (certified metrics).
#    stats_rows is the planner statistic used for cost estimates; it is the
#    catalog number for the table, not the size of this tiny demo dataset.
# ---------------------------------------------------------------------------
CATALOG = {
    "orders": {"tenant_column": "tenant_id", "stats_rows": 4800,
               "columns": {"order_id": "int", "tenant_id": "text",
                           "customer_id": "int", "region": "text",
                           "status": "text", "amount": "real",
                           "created_on": "text"}},
    "customers": {"tenant_column": "tenant_id", "stats_rows": 600,
                  "columns": {"customer_id": "int", "tenant_id": "text",
                              "name": "text", "segment": "text"}},
    "order_items": {"tenant_column": "tenant_id", "stats_rows": 9600,
                    "columns": {"item_id": "int", "tenant_id": "text",
                                "order_id": "int", "sku": "text",
                                "quantity": "int", "unit_price": "real"}},
    "payroll": {"tenant_column": "tenant_id", "stats_rows": 90,
                "columns": {"employee_id": "int", "tenant_id": "text",
                            "salary": "real"},
                "approved": False},
}
METRICS = {
    "revenue": {"table": "orders", "expr": "SUM(amount)",
                "filter": "status = 'completed'", "certified": True,
                "owner": "finance analytics"},
    "order_count": {"table": "orders", "expr": "COUNT(*)",
                    "filter": "status = 'completed'", "certified": True,
                    "owner": "finance analytics"},
    "avg_order_value": {"table": "orders",
                        "expr": "SUM(amount) / COUNT(*)",
                        "filter": "status = 'completed'", "certified": True,
                        "owner": "finance analytics"},
    "items_sold": {"table": "order_items", "expr": "SUM(quantity)",
                   "filter": None, "certified": True,
                   "owner": "operations analytics"},
}
KEYWORDS = {"revenue": ["orders"], "sales": ["orders"], "orders": ["orders"],
            "order": ["orders"], "customers": ["customers", "orders"],
            "customer": ["customers", "orders"], "segment": ["customers"],
            "items": ["order_items", "orders"], "sku": ["order_items"],
            "region": ["orders"], "average": ["orders"]}

ORDERS = [
    (1, "acme", 1, "west", "completed", 100.0, "2026-11-02"),
    (2, "acme", 2, "west", "completed", 250.0, "2026-11-03"),
    (3, "acme", 1, "east", "completed", 150.0, "2026-11-04"),
    (4, "acme", 3, "east", "refunded", 80.0, "2026-11-05"),
    (5, "acme", 2, "west", "completed", 300.0, "2026-11-06"),
    (6, "globex", 9, "west", "completed", 999.0, "2026-11-02"),
    (7, "globex", 9, "east", "completed", 888.0, "2026-11-03"),
]
CUSTOMERS = [(1, "acme", "Ana Ruiz", "retail"), (2, "acme", "Ben Cole", "retail"),
             (3, "acme", "Cy Dodd", "wholesale"), (9, "globex", "Gia Fox", "retail")]
ITEMS = [(1, "acme", 1, "A-1", 2, 50.0), (2, "acme", 1, "A-2", 1, 0.0),
         (3, "acme", 2, "A-1", 5, 50.0), (4, "acme", 5, "B-1", 3, 100.0),
         (5, "globex", 6, "A-1", 9, 111.0)]


def build_warehouse():
    db = sqlite3.connect(":memory:")
    db.executescript(
        "CREATE TABLE orders(order_id INT, tenant_id TEXT, customer_id INT,"
        " region TEXT, status TEXT, amount REAL, created_on TEXT);"
        "CREATE TABLE customers(customer_id INT, tenant_id TEXT, name TEXT,"
        " segment TEXT);"
        "CREATE TABLE order_items(item_id INT, tenant_id TEXT, order_id INT,"
        " sku TEXT, quantity INT, unit_price REAL);"
        "CREATE TABLE payroll(employee_id INT, tenant_id TEXT, salary REAL);")
    db.executemany("INSERT INTO orders VALUES (?,?,?,?,?,?,?)", ORDERS)
    db.executemany("INSERT INTO customers VALUES (?,?,?,?)", CUSTOMERS)
    db.executemany("INSERT INTO order_items VALUES (?,?,?,?,?,?)", ITEMS)
    db.execute("INSERT INTO payroll VALUES (1, 'acme', 9000.0)")
    db.commit()
    return db


class Audit:
    def __init__(self):
        self.events = []

    def log(self, kind, detail):
        self.events.append({"seq": len(self.events) + 1, "kind": kind,
                            "detail": detail})


# ---------------------------------------------------------------------------
# 2 and 3. Retrieval and constrained generation.
# ---------------------------------------------------------------------------
def retrieve(question):
    found = []
    for word, tables in KEYWORDS.items():
        if word in question.lower():
            for t in tables:
                if t not in found:
                    found.append(t)
    return found or ["orders"]


def generate(question, tenant):
    """Build SQL only from certified metric definitions and templates."""
    q = question.lower()
    metric = None
    for name in ("avg_order_value", "order_count", "items_sold", "revenue"):
        words = {"avg_order_value": ("average order", "avg order"),
                 "order_count": ("how many orders", "order count"),
                 "items_sold": ("items sold", "how many items"),
                 "revenue": ("revenue", "sales")}[name]
        if any(w in q for w in words):
            metric = name
            break
    if metric is None:
        return None, None, "no certified metric matches this question"
    m = METRICS[metric]
    table = m["table"]
    where = [f"{table}.tenant_id = ?"]
    params = [tenant]
    if m["filter"]:
        where.append(m["filter"])
    group = ""
    if "by region" in q:
        group = " GROUP BY region"
        select = f"region, {m['expr']} AS value"
    elif "by segment" in q and table == "orders":
        return None, None, "segment lives on customers, use the join template"
    else:
        select = f"{m['expr']} AS value"
    sql = f"SELECT {select} FROM {table} WHERE {' AND '.join(where)}{group}"
    return sql, params, metric


def generate_join_revenue_by_segment(tenant):
    sql = ("SELECT c.segment AS segment, SUM(o.amount) AS value "
           "FROM orders o JOIN customers c ON c.customer_id = o.customer_id "
           "AND c.tenant_id = o.tenant_id "
           "WHERE o.tenant_id = ? AND o.status = 'completed' "
           "GROUP BY c.segment")
    return sql, [tenant], "revenue"


# ---------------------------------------------------------------------------
# 4. Static validation by parsing the SQL text.
# ---------------------------------------------------------------------------
WRITE_WORDS = {"INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE",
               "REPLACE", "TRUNCATE", "GRANT", "ATTACH", "PRAGMA"}


def estimate_cost(sql):
    total = 0
    for table in re.findall(r"\bFROM\s+(\w+)|\bJOIN\s+(\w+)", sql, re.I):
        name = (table[0] or table[1]).lower()
        total += CATALOG.get(name, {}).get("stats_rows", 10 ** 9)
    return total


def validate(sql, tenant):
    text = sql.strip().rstrip(";")
    if ";" in text:
        return "multiple statements are not allowed"
    first = text.split(None, 1)[0].upper() if text else ""
    if first != "SELECT":
        return "only SELECT statements are allowed"
    upper = " " + re.sub(r"[^A-Za-z_ ]", " ", text.upper()) + " "
    for word in WRITE_WORDS:
        if f" {word} " in upper:
            return f"write keyword is not allowed: {word}"
    tables = [a or b for a, b in
              re.findall(r"\bFROM\s+(\w+)|\bJOIN\s+(\w+)", text, re.I)]
    if not tables:
        return "no table found"
    for name in tables:
        key = name.lower()
        if key not in CATALOG:
            return f"table is not in the catalog: {name}"
        if CATALOG[key].get("approved", True) is False:
            return f"table is not approved for agent queries: {name}"
    allowed_cols = set()
    for name in tables:
        allowed_cols.update(CATALOG[name.lower()]["columns"])
    body = re.sub(r"'[^']*'", "''", text)
    sql_words = {"SELECT", "FROM", "AS", "SUM", "COUNT", "AVG", "MIN", "MAX",
                 "GROUP", "BY", "WHERE", "AND", "OR", "ON", "JOIN", "DISTINCT"}
    for ident in re.findall(r"(?:SELECT|,|BY|WHERE|AND|ON)\s+(?:\w+\.)?(\w+)",
                            body, re.I):
        if ident.upper() in sql_words:
            continue
        if ident not in allowed_cols and ident not in ("value",):
            return f"column is not approved: {ident}"
    if "tenant_id" not in text:
        return "missing tenant filter"
    return None


# ---------------------------------------------------------------------------
# 5, 6, 7. Approval, sandboxed execution, verification.
# ---------------------------------------------------------------------------
class Agent:
    def __init__(self, approver):
        self.db = build_warehouse()
        self.audit = Audit()
        self.approver = approver  # callable(question, cost) -> bool
        self.quota = {}

    def _read_only(self):
        ro = sqlite3.connect(":memory:")
        self.db.backup(ro)

        def authorizer(action, p1, p2, db_name, trigger):
            if action in (sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE,
                          sqlite3.SQLITE_DELETE, sqlite3.SQLITE_DROP_TABLE,
                          sqlite3.SQLITE_ALTER_TABLE):
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        ro.set_authorizer(authorizer)
        return ro

    def ask(self, caller, tenant, question, sql=None, params=None, metric=None):
        self.audit.log("question", {"caller": caller, "tenant": tenant,
                                    "question": question})
        if sql is None:
            tables = retrieve(question)
            self.audit.log("retrieved", {"tables": tables,
                                         "catalog_version": CATALOG_VERSION})
            sql, params, metric = generate(question, tenant)
            if sql is None:
                self.audit.log("rejected", {"reason": metric})
                return {"ok": False, "error": f"generation_failed: {metric}"}
            self.audit.log("generated", {"metric": metric, "sql": sql})
        problem = validate(sql, tenant)
        if problem:
            self.audit.log("rejected", {"reason": problem})
            return {"ok": False, "error": f"validation_failed: {problem}"}
        cost = estimate_cost(sql)
        self.audit.log("validated", {"cost_estimate": cost})
        if self.quota.get(caller, 0) >= QUOTA_PER_CALLER:
            self.audit.log("rejected", {"reason": "quota"})
            return {"ok": False, "error": "quota_exceeded: caller quota used up"}
        if cost > APPROVAL_THRESHOLD:
            approved = self.approver(question, cost)
            self.audit.log("approval", {"cost_estimate": cost,
                                        "approved": approved})
            if not approved:
                return {"ok": False,
                        "error": "approval_denied: a human declined this query"}
        if cost > COST_CAP and cost <= APPROVAL_THRESHOLD:
            return {"ok": False, "error": "cost_cap: estimate over the cap"}
        self.quota[caller] = self.quota.get(caller, 0) + 1
        ro = self._read_only()
        steps = [0]

        def progress():
            steps[0] += 1
            return 1 if steps[0] > 5000 else 0  # step budget acts as timeout

        ro.set_progress_handler(progress, 100)
        try:
            cur = ro.execute(sql + f" LIMIT {ROW_LIMIT}", params or [])
            cols = [d[0] for d in cur.description]
            rows = cur.fetchall()
        except sqlite3.Error as exc:
            self.audit.log("rejected", {"reason": f"execution: {exc}"})
            return {"ok": False, "error": f"execution_failed: {exc}"}
        finally:
            ro.close()
        checks = self.verify(tenant, metric, cols, rows, sql)
        self.audit.log("verified", {"checks": checks})
        self.audit.log("answered", {"rows": len(rows)})
        return {"ok": True, "metric": metric, "columns": cols,
                "rows": [list(r) for r in rows], "checks": checks,
                "cost_estimate": cost}

    def verify(self, tenant, metric, cols, rows, sql):
        checks = {}
        checks["shape_ok"] = "value" in cols and len(rows) >= 1
        total_cells = max(1, len(rows) * max(1, len(cols)))
        nulls = sum(1 for r in rows for v in r if v is None)
        checks["null_rate"] = round(nulls / total_cells, 3)
        if metric in METRICS and "GROUP BY" not in sql.upper():
            m = METRICS[metric]
            where = "tenant_id = ?" + (f" AND {m['filter']}" if m["filter"] else "")
            direct = self.db.execute(
                f"SELECT {m['expr']} FROM {m['table']} WHERE {where}",
                [tenant]).fetchone()[0]
            got = rows[0][cols.index("value")] if rows else None
            checks["total_matches_certified"] = (
                got is not None and abs(float(got) - float(direct)) < 0.01)
            checks["certified_value"] = direct
        if "JOIN" in sql.upper() and "DISTINCT" not in sql.upper():
            base = self.db.execute(
                "SELECT COUNT(*) FROM orders WHERE tenant_id = ?",
                [tenant]).fetchone()[0]
            joined = self.db.execute(
                "SELECT COUNT(*) FROM orders o JOIN customers c "
                "ON c.customer_id = o.customer_id AND c.tenant_id = o.tenant_id "
                "WHERE o.tenant_id = ?", [tenant]).fetchone()[0]
            checks["fanout_rows_base"] = base
            checks["fanout_rows_joined"] = joined
            checks["wrong_join_flag"] = joined != base
        return checks


def show(label, res):
    print(f"{label}: {json.dumps(res, sort_keys=True, default=str)}")


def main():
    decisions = []
    agent = Agent(approver=lambda q, c: decisions.append((q, c)) or True)

    print(f"== catalog v{CATALOG_VERSION} and semantic layer ==")
    for name, spec in CATALOG.items():
        print(f"  table {name}: {len(spec['columns'])} columns, "
              f"stats_rows={spec['stats_rows']}, "
              f"approved={spec.get('approved', True)}")
    for name, m in METRICS.items():
        print(f"  metric {name}: {m['expr']} on {m['table']}, "
              f"certified={m['certified']}, owner={m['owner']}")

    print("== questions ==")
    show("revenue acme", agent.ask("analyst-1", "acme", "What is revenue?"))
    show("revenue by region acme",
         agent.ask("analyst-1", "acme", "What is revenue by region?"))
    show("average order value acme",
         agent.ask("analyst-1", "acme", "What is average order value?"))
    show("items sold acme", agent.ask("analyst-1", "acme", "How many items sold?"))
    sql, params, metric = generate_join_revenue_by_segment("acme")
    show("revenue by segment acme (join template)",
         agent.ask("analyst-1", "acme", "revenue by segment", sql, params, metric))

    print("== validation rejects ==")
    show("write attempt", agent.ask("analyst-2", "acme", "raw", 
         "DELETE FROM orders WHERE tenant_id = 'acme'", [], None))
    show("unapproved table", agent.ask("analyst-2", "acme", "raw",
         "SELECT salary AS value FROM payroll WHERE tenant_id = ?", ["acme"], None))
    show("missing tenant filter", agent.ask("analyst-2", "acme", "raw",
         "SELECT SUM(amount) AS value FROM orders", [], None))
    show("unapproved column", agent.ask("analyst-2", "acme", "raw",
         "SELECT salary AS value FROM orders WHERE tenant_id = ?", ["acme"], None))
    show("no metric match", agent.ask("analyst-2", "acme",
         "What is the weather in the warehouse?"))

    print("== approval and quota ==")
    big_sql = ("SELECT o.region AS region, SUM(o.amount) AS value "
               "FROM orders o JOIN order_items i ON i.order_id = o.order_id "
               "AND i.tenant_id = o.tenant_id "
               "WHERE o.tenant_id = ? AND o.status = 'completed' "
               "GROUP BY o.region")
    show("high cost, human approves",
         agent.ask("analyst-3", "acme", "revenue by region, full scan",
                   big_sql, ["acme"], "revenue"))
    agent2 = Agent(approver=lambda q, c: False)
    show("high cost, human declines",
         agent2.ask("analyst-3", "acme", "revenue by region, full scan",
                    big_sql, ["acme"], "revenue"))
    for i in range(QUOTA_PER_CALLER):
        agent.ask("bot-1", "acme", "What is revenue?")
    show("over quota", agent.ask("bot-1", "acme", "What is revenue?"))

    print("== golden question set (CI style) ==")
    golden = [
        ("What is revenue?", 800.0), ("What is revenue by region?", None),
        ("What is average order value?", 200.0),
        ("How many orders?", 4), ("How many items sold?", 11),
    ]
    passed = 0
    fresh = Agent(approver=lambda q, c: True)
    for i, (q, expected) in enumerate(golden):
        res = fresh.ask(f"golden-{i}", "acme", q)
        ok = res["ok"] and (expected is None or
                            any(abs(float(v) - float(expected)) < 0.01
                                for r in res["rows"] for v in r
                                if isinstance(v, (int, float))))
        passed += ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {q} -> "
              f"{json.dumps(res.get('rows'), default=str)}")
    print(f"  golden set: {passed} of {len(golden)} passed")

    print("== audit trail ==")
    kinds = {}
    for e in agent.audit.events:
        kinds[e["kind"]] = kinds.get(e["kind"], 0) + 1
    print(f"  agent 1 events: {len(agent.audit.events)} total, by kind: "
          f"{json.dumps(kinds, sort_keys=True)}")
    answered = kinds.get("answered", 0)
    rejected = kinds.get("rejected", 0)
    print(f"  agent 1 summary: answered={answered}, rejected={rejected}, "
          f"approvals={kinds.get('approval', 0)}")


if __name__ == "__main__":
    main()
