"""Production AI data pipeline with quality gates, lineage and fingerprints.

Run: python3 data_pipeline.py  (standard library only, asserts its results)

What this program does, in one paragraph: it takes a small batch of text
records, checks every record against a quality gate (minimum length, source
required, no duplicates), keeps the rejected records with the reason for
each rejection, logs every step as lineage, and publishes only the clean
records together with a content fingerprint that identifies that exact
dataset. Any later change to the data produces a different fingerprint.

Fixes against the first published version (2026-11-29):
1. The dataset level duplicate rate flag no longer enters the set of
   rejected record ids. In the first version the flag was stored as an
   issue with the pseudo id "dataset", so a real record whose id happened
   to be "dataset" would have been rejected even when it was clean, and
   the lineage line counted 4 issues when only 3 records had failed.
   Record issues and dataset flags are now two separate lists.
2. Duplicate detection now compares normalised text (letter case and
   repeated spaces ignored), not the raw string, so a copy that differs
   only in spacing or capitalisation is still caught.
3. The fingerprint now hashes one JSON object per record with named
   fields, instead of joining fields with a "|" character, so two
   different records can no longer produce the same fingerprint input
   when a field happens to contain the separator.
4. A record id is now required at construction time. The source field is
   still allowed to be empty on the record itself, on purpose: the gate,
   not the schema, rejects it, so the rejection is logged with a reason
   the team can act on. The first version of the guide text claimed the
   schema refused a missing source. It did not. The gate does.
"""
import hashlib
import json
from dataclasses import dataclass, field


@dataclass
class Record:
    """One unit of training or evaluation data.

    id:     stable identifier, never reused for different content.
    text:   the content itself.
    source: where the record came from. May be empty on arrival; the
            quality gate rejects empty sources and logs the reason.
    label:  optional category used by training or evaluation.
    """

    id: str
    text: str
    source: str
    label: str = ""

    def __post_init__(self):
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("record id is required and must be non-empty")
        if not isinstance(self.text, str):
            raise TypeError("record text must be a string")


@dataclass
class Lineage:
    """The ordered log of one pipeline run: one entry per step."""

    run_id: str
    steps: list = field(default_factory=list)

    def add(self, step, detail):
        self.steps.append({"step": step, "detail": detail})


@dataclass
class PipelineResult:
    clean: list        # records that passed the gate, in input order
    rejected: list     # records the gate stopped, in input order
    issues: list       # (record_id, reason) pairs, record level only
    flags: list        # dataset level warnings, never record ids
    dup_rate: float    # share of input records that were extra copies
    fingerprint: str   # short hash identifying the clean dataset exactly
    lineage: Lineage


def normalize_text(text):
    """Normal form used only for duplicate comparison."""
    return " ".join(text.strip().casefold().split())


def fingerprint(records):
    """Short hash of the clean records, in id order.

    Same data gives the same fingerprint. Any change to any field of any
    record gives a different one. Each record is hashed as a JSON object
    with named fields, so field boundaries can never blur together.
    """
    h = hashlib.sha256()
    for r in sorted(records, key=lambda x: x.id):
        payload = json.dumps(
            {"id": r.id, "text": r.text, "source": r.source, "label": r.label},
            sort_keys=True,
        )
        h.update(payload.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:16]


def quality_gate(records, min_text=20, max_dup_rate=0.05):
    """Check every record. Returns (issues, flags, dup_rate).

    issues: one (record_id, reason) pair per failed check, record level.
    flags:  dataset level warnings. A flag never rejects a record by
            itself; it tells the team the batch as a whole needs a look.
    """
    issues = []
    seen = {}
    for r in records:
        if len(r.text.strip()) < min_text:
            issues.append((r.id, "too_short"))
        if not r.source or not r.source.strip():
            issues.append((r.id, "missing_source"))
        key = normalize_text(r.text)
        if key in seen:
            issues.append((r.id, "duplicate"))
        seen[key] = seen.get(key, 0) + 1
    dups = sum(c - 1 for c in seen.values() if c > 1)
    dup_rate = dups / max(1, len(records))
    flags = []
    if dup_rate > max_dup_rate:
        flags.append(f"dup_rate {dup_rate:.2f} over limit {max_dup_rate}")
    return issues, flags, dup_rate


def run_pipeline(records, run_id="run-2026-11-29"):
    lin = Lineage(run_id)
    lin.add("ingest", f"{len(records)} records")
    issues, flags, dup_rate = quality_gate(records)
    reasons = {}
    for _rid, reason in issues:
        reasons[reason] = reasons.get(reason, 0) + 1
    reason_text = ", ".join(f"{k} {v}" for k, v in sorted(reasons.items())) or "none"
    lin.add(
        "quality_gate",
        f"{len(issues)} record issues ({reason_text}), dup_rate {dup_rate:.2f}, "
        f"dataset flags: {len(flags)}",
    )
    bad = {record_id for record_id, _reason in issues}
    clean = [r for r in records if r.id not in bad]
    rejected = [r for r in records if r.id in bad]
    fp = fingerprint(clean)
    lin.add("publish", f"{len(clean)} clean records, fingerprint {fp}")
    return PipelineResult(clean, rejected, issues, flags, dup_rate, fp, lin)


def sample_data():
    return [
        Record("1", "The grid operator balanced solar output across the region today.", "utility-feed", "energy"),
        Record("2", "Battery storage discharged during the evening peak demand window.", "utility-feed", "energy"),
        Record("3", "short", "utility-feed", "energy"),
        Record("4", "The grid operator balanced solar output across the region today.", "utility-feed", "energy"),
        Record("5", "Wind output rose overnight and reduced gas generation by morning.", "", "energy"),
    ]


if __name__ == "__main__":
    result = run_pipeline(sample_data())
    print(json.dumps(result.lineage.steps, indent=1))
    print("issues:", result.issues)
    print("flags:", result.flags)
    print("clean:", [r.id for r in result.clean])
    print("rejected:", [r.id for r in result.rejected])
    print("fingerprint:", result.fingerprint)

    # Self-checks: the numbers the guide prints must be the numbers here.
    assert [r.id for r in result.clean] == ["1", "2"]
    assert [r.id for r in result.rejected] == ["3", "4", "5"]
    assert result.issues == [
        ("3", "too_short"),
        ("4", "duplicate"),
        ("5", "missing_source"),
    ]
    assert result.dup_rate == 0.20
    assert len(result.flags) == 1

    # Regression check for fix 1: a clean record with the id "dataset"
    # must publish even when the batch carries a dataset level flag.
    tricky = sample_data() + [
        Record("dataset", "Hydro output held steady through the night shift change.", "utility-feed", "energy")
    ]
    tricky_result = run_pipeline(tricky)
    assert "dataset" in [r.id for r in tricky_result.clean]

    # Regression check for fix 2: a copy that differs only in case and
    # spacing is still a duplicate.
    spaced = [
        Record("a", "Solar output rose across the whole region at noon.", "utility-feed", "energy"),
        Record("b", "  solar   output rose across the whole region at noon. ", "utility-feed", "energy"),
    ]
    spaced_result = run_pipeline(spaced)
    assert [r.id for r in spaced_result.clean] == ["a"]
    assert ("b", "duplicate") in spaced_result.issues

    # Fingerprint behaviour: stable for the same data, different after
    # any change, and an empty source is caught by the gate, not hidden.
    assert fingerprint(result.clean) == result.fingerprint
    changed = [Record("1", "The grid operator balanced wind output across the region today.", "utility-feed", "energy"),
               Record("2", "Battery storage discharged during the evening peak demand window.", "utility-feed", "energy")]
    assert fingerprint(changed) != result.fingerprint

    print("All checks passed.")
