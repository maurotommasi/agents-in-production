"""Production AI data pipeline with quality gates and lineage.
Run: python3 data_pipeline.py  (standard library only, asserts its results)
"""
import hashlib, json
from dataclasses import dataclass, field

@dataclass
class Record:
    id: str; text: str; source: str; label: str = ""

@dataclass
class Lineage:
    run_id: str; steps: list = field(default_factory=list)
    def add(self, step, detail): self.steps.append({"step": step, "detail": detail})

def fingerprint(records):
    h = hashlib.sha256()
    for r in sorted(records, key=lambda x: x.id):
        h.update(f"{r.id}|{r.text}|{r.source}|{r.label}".encode())
    return h.hexdigest()[:16]

def quality_gate(records, min_text=20, max_dup_rate=0.05):
    issues = []
    seen = {}
    for r in records:
        if len(r.text.strip()) < min_text: issues.append((r.id, "too_short"))
        if not r.source: issues.append((r.id, "missing_source"))
        if r.text in seen: issues.append((r.id, "duplicate"))
        seen[r.text] = seen.get(r.text, 0) + 1
    dups = sum(c - 1 for c in seen.values() if c > 1)
    dup_rate = dups / max(1, len(records))
    if dup_rate > max_dup_rate: issues.append(("dataset", f"dup_rate {dup_rate:.2f} over {max_dup_rate}"))
    return issues, dup_rate

def run_pipeline(records, run_id="run-2026-11-29"):
    lin = Lineage(run_id)
    lin.add("ingest", f"{len(records)} records")
    issues, dup_rate = quality_gate(records)
    lin.add("quality_gate", f"{len(issues)} issues, dup_rate {dup_rate:.2f}")
    bad = {i[0] for i in issues}
    clean = [r for r in records if r.id not in bad]
    lin.add("publish", f"{len(clean)} clean records, fingerprint {fingerprint(clean)}")
    return clean, issues, lin

if __name__ == "__main__":
    data = [
        Record("1", "The grid operator balanced solar output across the region today.", "utility-feed", "energy"),
        Record("2", "Battery storage discharged during the evening peak demand window.", "utility-feed", "energy"),
        Record("3", "short", "utility-feed", "energy"),
        Record("4", "The grid operator balanced solar output across the region today.", "utility-feed", "energy"),
        Record("5", "Wind output rose overnight and reduced gas generation by morning.", "", "energy"),
    ]
    clean, issues, lin = run_pipeline(data)
    print(json.dumps([s for s in lin.steps], indent=1))
    print("issues:", issues)
    print("clean:", [r.id for r in clean])
    assert [r.id for r in clean] == ["1", "2"]
    print("All checks passed.")
