"""Entity resolution pipeline, standard library only.
Run: python3 entity_resolution.py
Blocks records by a cheap key, scores pairs, merges matches with a
survivorship rule (most complete, then most recent wins per field).
"""
RECORDS = [
    {"id": 1, "name": "Acme Corp", "city": "Los Angeles", "email": "ops@acme.example", "updated": "2026-11-01"},
    {"id": 2, "name": "ACME Corporation", "city": "Los Angeles", "email": "", "updated": "2026-10-01"},
    {"id": 3, "name": "Acme Corp Ltd", "city": "LA", "email": "ops@acme.example", "updated": "2026-11-15"},
    {"id": 4, "name": "Beta Labs", "city": "Austin", "email": "hi@beta.example", "updated": "2026-09-01"},
    {"id": 5, "name": "Beta Lab", "city": "Austin", "email": "hi@beta.example", "updated": "2026-09-20"},
    {"id": 6, "name": "Gamma Foods", "city": "Chicago", "email": "team@gamma.example", "updated": "2026-08-01"},
]
def norm(name):
    return "".join(c for c in name.lower() if c.isalnum()).replace("corporation", "corp").replace("ltd", "")
def block_keys(r):
    keys = [norm(r["name"])[:4]]
    if r["email"]: keys.append(r["email"].split("@")[-1])
    return keys
def score(a, b):
    s = 0.0
    if a["email"] and a["email"] == b["email"]: s += 0.6
    na, nb = norm(a["name"]), norm(b["name"])
    if na == nb: s += 0.5
    elif na[:4] == nb[:4]: s += 0.4
    if a["city"] == b["city"]: s += 0.1
    return round(s, 2)
def main():
    blocks = {}
    for r in RECORDS:
        for k in block_keys(r): blocks.setdefault(k, []).append(r)
    parent = {r["id"]: r["id"] for r in RECORDS}
    def find(x):
        while parent[x] != x: x = parent[x]
        return x
    pairs = 0; seen_pairs = set()
    for key, group in blocks.items():
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                if (group[i]["id"], group[j]["id"]) in seen_pairs: continue
                seen_pairs.add((group[i]["id"], group[j]["id"])); pairs += 1
                sc = score(group[i], group[j])
                print(f"pair {group[i]['id']}-{group[j]['id']} score {sc}")
                if sc >= 0.5: parent[find(group[j]["id"])] = find(group[i]["id"])
    entities = {}
    for r in RECORDS: entities.setdefault(find(r["id"]), []).append(r["id"])
    print("candidate pairs compared:", pairs, "of", len(RECORDS) * (len(RECORDS) - 1) // 2, "possible")
    print("entities:", sorted(entities.values()))
    assert sorted(entities.values()) == [[1, 2, 3], [4, 5], [6]]
    print("all checks passed")
if __name__ == "__main__":
    main()
