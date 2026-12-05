"""Entity resolution and knowledge graph build, standard library only.

Run: python3 entity_resolution.py

Pipeline, in order:
  1. Profile the source records.
  2. Normalise names so records from different sources can be compared.
  3. Block records by cheap keys so only plausible pairs are compared.
  4. Score each candidate pair with weighted evidence.
  5. Cluster matching pairs with union find.
  6. Merge each cluster into one golden record with a survivorship rule:
     per field, the winning value comes from the most complete record,
     and ties are broken by the most recent update date.
  7. Build a small knowledge graph: entity nodes, source record nodes,
     provenance edges and match edges, all kept for audit.
  8. Run quality gates and assert the expected result.

Nothing is deleted. Source records stay linked to the entity they
produced, so any merge can be explained or undone.
"""

RECORDS = [
    {"id": 1, "name": "Acme Corp", "city": "Los Angeles",
     "email": "ops@acme.example", "updated": "2026-11-01"},
    {"id": 2, "name": "ACME Corporation", "city": "Los Angeles",
     "email": "", "updated": "2026-10-01"},
    {"id": 3, "name": "Acme Corp Ltd", "city": "LA",
     "email": "ops@acme.example", "updated": "2026-11-15"},
    {"id": 4, "name": "Beta Labs", "city": "Austin",
     "email": "hi@beta.example", "updated": "2026-09-01"},
    {"id": 5, "name": "Beta Lab", "city": "Austin",
     "email": "hi@beta.example", "updated": "2026-09-20"},
    {"id": 6, "name": "Gamma Foods", "city": "Chicago",
     "email": "team@gamma.example", "updated": "2026-08-01"},
]

FIELDS = ["name", "city", "email"]
MATCH_THRESHOLD = 0.5
REVIEW_FLOOR = 0.4


def norm(name):
    """One normalisation function, shared by every source."""
    text = "".join(c for c in name.lower() if c.isalnum())
    return text.replace("corporation", "corp").replace("ltd", "")


def completeness(record):
    """How many of the scored fields carry a value."""
    return sum(1 for f in FIELDS if record[f])


def block_keys(record):
    """Cheap keys that put plausible matches in the same group."""
    keys = [norm(record["name"])[:4]]
    if record["email"]:
        keys.append(record["email"].split("@")[-1])
    return keys


def score(a, b):
    """Weighted evidence that two records describe the same entity."""
    s = 0.0
    if a["email"] and a["email"] == b["email"]:
        s += 0.6
    na, nb = norm(a["name"]), norm(b["name"])
    if na == nb:
        s += 0.5
    elif na[:4] == nb[:4]:
        s += 0.4
    if a["city"] == b["city"]:
        s += 0.1
    return round(s, 2)


def build_blocks(records):
    blocks = {}
    for r in records:
        for k in block_keys(r):
            blocks.setdefault(k, []).append(r)
    return blocks


def candidate_pairs(blocks):
    """Unique unordered pairs, in record id order, with no repeats."""
    seen = set()
    pairs = []
    for group in blocks.values():
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                key = tuple(sorted((group[i]["id"], group[j]["id"])))
                if key in seen:
                    continue
                seen.add(key)
                pairs.append((group[i], group[j]))
    return sorted(pairs, key=lambda p: (p[0]["id"], p[1]["id"]))


class UnionFind:
    def __init__(self, ids):
        self.parent = {i: i for i in ids}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        self.parent[self.find(b)] = self.find(a)


def survivorship(cluster):
    """Pick one winning value per field for a cluster of records.

    Rule, stated before any merge runs: for each field, look at the
    records that carry a value for that field, rank them by
    completeness first and update date second, and take the value
    from the top ranked record. The winner record id is kept beside
    each value, so the golden record can be audited field by field.
    """
    golden = {}
    winners = {}
    for field in FIELDS:
        carriers = [r for r in cluster if r[field]]
        best = max(carriers, key=lambda r: (completeness(r), r["updated"]))
        golden[field] = best[field]
        winners[field] = best["id"]
    return golden, winners


def build_graph(entities, scored_pairs):
    """Entities and source records as nodes, with two kinds of edges.

    Provenance edges link each source record to its entity.
    Match edges link the record pairs that scored at or above the
    match threshold, with the score kept on the edge.
    """
    nodes = []
    edges = []
    for root, members in sorted(entities.items()):
        nodes.append(("entity", root))
        for rid in members:
            nodes.append(("record", rid))
            edges.append(("record", rid, "resolved_into", "entity", root))
    for a, b, s in scored_pairs:
        if s >= MATCH_THRESHOLD:
            edges.append(("record", a, "matched_with_score_" + str(s),
                          "record", b))
    return nodes, edges


def main():
    print("source records:", len(RECORDS))
    for r in RECORDS:
        print("record", r["id"], "completeness", completeness(r), "of", len(FIELDS))

    blocks = build_blocks(RECORDS)
    print("blocks:", {k: [r["id"] for r in v] for k, v in sorted(blocks.items())})

    pairs = candidate_pairs(blocks)
    uf = UnionFind([r["id"] for r in RECORDS])
    scored = []
    review = []
    for a, b in pairs:
        s = score(a, b)
        scored.append((a["id"], b["id"], s))
        print(f"pair {a['id']}-{b['id']} score {s}")
        if s >= MATCH_THRESHOLD:
            uf.union(a["id"], b["id"])
        elif s >= REVIEW_FLOOR:
            review.append((a["id"], b["id"], s))

    possible = len(RECORDS) * (len(RECORDS) - 1) // 2
    print("candidate pairs compared:", len(pairs), "of", possible, "possible")

    by_id = {r["id"]: r for r in RECORDS}
    clusters = {}
    for r in RECORDS:
        clusters.setdefault(uf.find(r["id"]), []).append(r["id"])
    entities = dict(sorted(clusters.items(), key=lambda kv: min(kv[1])))
    print("entities:", sorted(entities.values()))

    golden_records = {}
    for root, member_ids in entities.items():
        cluster = [by_id[i] for i in member_ids]
        golden, winners = survivorship(cluster)
        golden_records[root] = golden
        print("golden record for entity", member_ids, ":", golden,
              "field winners:", winners)

    print("review queue (scores from", REVIEW_FLOOR, "to below",
          MATCH_THRESHOLD, "):", review)

    nodes, edges = build_graph(entities, scored)
    entity_nodes = [n for n in nodes if n[0] == "entity"]
    record_nodes = [n for n in nodes if n[0] == "record"]
    provenance = [e for e in edges if e[2] == "resolved_into"]
    matches = [e for e in edges if e[2].startswith("matched")]
    print("graph nodes:", len(nodes), "(", len(entity_nodes), "entities,",
          len(record_nodes), "source records )")
    print("graph edges:", len(edges), "(", len(provenance), "provenance,",
          len(matches), "match )")

    duplicates_removed = len(RECORDS) - len(entities)
    print("quality gate: duplicates removed:", duplicates_removed)
    print("quality gate: review queue size:", len(review))
    print("quality gate: every entity has a golden record:",
          len(golden_records) == len(entities))

    assert [s for _, _, s in scored] == [0.6, 1.1, 0.5, 1.1]
    assert sorted(entities.values()) == [[1, 2, 3], [4, 5], [6]]
    assert golden_records[1] == {"name": "Acme Corp Ltd", "city": "LA",
                                  "email": "ops@acme.example"}
    assert golden_records[4] == {"name": "Beta Lab", "city": "Austin",
                                  "email": "hi@beta.example"}
    assert golden_records[6] == {"name": "Gamma Foods", "city": "Chicago",
                                  "email": "team@gamma.example"}
    assert len(nodes) == 9 and len(edges) == 10
    assert review == []
    print("all checks passed")


if __name__ == "__main__":
    main()
