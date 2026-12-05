#!/usr/bin/env python3
"""Production feature store, minimal but complete reference service.

One feature end to end: play events arrive, a streaming job maintains a
rolling 7 day watch count per user, the value is registered with a
version, an owner and a data contract, written to an online store for
low latency serving and to an offline log for training, with point in
time correct joins so training never sees the future.

Events carry a unique event id, and the streaming job counts each id
once, so a redelivered event never double counts. A delete event
removes the play it names. Serving enforces the freshness contract
from the registry, and only that contract.

Standard library only. Setup: no install step.
Run: python3 feature_store.py
"""
from dataclasses import dataclass
from datetime import datetime, timedelta

WINDOW = timedelta(days=7)
FRESH_LIMIT = timedelta(minutes=15)
FEATURE = "watch_sec_7d"


@dataclass(frozen=True)
class PlayEvent:
    event_id: str        # unique per event, the deduplication key
    user_id: str
    content_id: str
    ts: datetime         # event time, when the play happened
    watch_sec: int
    deleted: bool = False  # True means: remove the play for content_id


@dataclass
class FeatureDef:
    name: str
    version: int
    entity: str          # the key the feature is about, here user_id
    dtype: str
    description: str
    owner: str           # a named person, never a team alias
    max_age: timedelta   # freshness contract, serving flags older data


class Registry:
    """Versioned feature definitions. Old versions stay readable."""

    def __init__(self):
        self._defs = {}

    def register(self, d):
        key = (d.name, d.version)
        if key in self._defs:
            raise ValueError(f"feature {key} already registered")
        self._defs[key] = d
        return d

    def get(self, name, version):
        return self._defs[(name, version)]


class OnlineStore:
    """Latest value per entity, with the event time it came from."""

    def __init__(self):
        self._rows = {}  # (feature, entity) -> (value, event_ts)

    def put(self, feature, entity, value, event_ts):
        key = (feature, entity)
        if key not in self._rows or event_ts >= self._rows[key][1]:
            self._rows[key] = (value, event_ts)

    def get(self, feature, entity):
        return self._rows.get((feature, entity))


class OfflineLog:
    """Append only history for training and point in time joins."""

    def __init__(self):
        self.rows = []  # (feature, entity, value, event_ts)

    def append(self, feature, entity, value, event_ts):
        self.rows.append((feature, entity, value, event_ts))

    def point_in_time(self, feature, entity, as_of):
        """Latest value at or before as_of. Never the future."""
        best = None
        for f, e, v, ts in self.rows:
            if f == feature and e == entity and ts <= as_of:
                if best is None or ts >= best[1]:
                    best = (v, ts)
        return best


class StreamingJob:
    """Maintains the rolling window feature from the event stream.

    One definition, two outputs: every accepted event recomputes the
    value once and writes the identical value to the online store and
    the offline log. Duplicate event ids are ignored, so a redelivery
    from the event log changes nothing.
    """

    def __init__(self, online, offline):
        self.online = online
        self.offline = offline
        self._events = {}  # entity -> list of (ts, watch_sec, content_id)
        self._seen = set()  # event ids already counted

    def _value_as_of(self, user_id, ts):
        cutoff = ts - WINDOW
        return sum(w for (t, w, _c) in self._events.get(user_id, [])
                   if cutoff < t <= ts)

    def on_event(self, ev):
        if ev.event_id in self._seen:
            return self._value_as_of(ev.user_id, ev.ts)
        self._seen.add(ev.event_id)
        hist = self._events.setdefault(ev.user_id, [])
        if ev.deleted:
            hist[:] = [(t, w, c) for (t, w, c) in hist
                       if c != ev.content_id]
        else:
            hist.append((ev.ts, ev.watch_sec, ev.content_id))
        value = self._value_as_of(ev.user_id, ev.ts)
        self.online.put(FEATURE, ev.user_id, value, ev.ts)
        self.offline.append(FEATURE, ev.user_id, value, ev.ts)
        return value


def serve(registry, online, user_id, now):
    """Serve one feature, enforcing the registry freshness contract."""
    d = registry.get(FEATURE, 1)
    row = online.get(FEATURE, user_id)
    if row is None:
        return {"value": 0, "fresh": False,
                "note": "no history, default 0, treat as missing"}
    value, ts = row
    fresh = (now - ts) <= d.max_age
    return {"value": value, "fresh": bool(fresh),
            "status": "ok" if fresh else "stale",
            "event_ts": ts.isoformat()}


def skew_audit(online, offline, entity, as_of):
    """Compare the served value with the training value for one moment.

    Returns True when both stores agree for this entity at as_of, which
    is the weekly audit the production checklist asks for, in miniature.
    """
    row = online.get(FEATURE, entity)
    pit = offline.point_in_time(FEATURE, entity, as_of)
    if row is None or pit is None:
        return row is None and pit is None
    return row[0] == pit[0]


def main():
    reg = Registry()
    reg.register(FeatureDef(
        name=FEATURE, version=1, entity="user_id", dtype="int",
        description="Seconds watched in the last 7 days, rolling window.",
        owner="Marta Keller, recommendations platform",
        max_age=FRESH_LIMIT))
    online, offline = OnlineStore(), OfflineLog()
    job = StreamingJob(online, offline)
    t0 = datetime(2026, 11, 20, 12, 0, 0)
    job.on_event(PlayEvent("e1", "u1", "filmA", t0, 1200))
    job.on_event(PlayEvent("e2", "u1", "filmB", t0 + timedelta(days=2), 1800))
    # The event log redelivers e2. The duplicate must change nothing.
    job.on_event(PlayEvent("e2", "u1", "filmB", t0 + timedelta(days=2), 1800))
    job.on_event(PlayEvent("e3", "u1", "filmC", t0 + timedelta(days=8), 600))
    # After day 8, the day 0 event falls out of the 7 day window.
    got = serve(reg, online, "u1", t0 + timedelta(days=8, minutes=5))
    print("served:", got)
    assert got["value"] == 2400, got  # 1800 + 600, day 0 expired
    assert got["fresh"] is True and got["status"] == "ok", got
    # Twenty minutes after the last event, the same value is stale.
    stale = serve(reg, online, "u1", t0 + timedelta(days=8, minutes=20))
    print("served 20 minutes later:", stale)
    assert stale["value"] == 2400 and stale["fresh"] is False, stale
    assert stale["status"] == "stale", stale
    # Point in time: as of day 3, training must see 3000, not 2400.
    pit = offline.point_in_time(FEATURE, "u1", t0 + timedelta(days=3))
    print("point in time at day 3:", pit)
    assert pit[0] == 3000, pit
    # A deleted play leaves the feature: u2 watches 900, then deletes it.
    job.on_event(PlayEvent("e4", "u2", "filmA", t0, 900))
    job.on_event(PlayEvent("e5", "u2", "filmA", t0 + timedelta(hours=1),
                           0, deleted=True))
    got_u2 = serve(reg, online, "u2", t0 + timedelta(hours=1, minutes=5))
    print("served u2 after delete:", got_u2)
    assert got_u2["value"] == 0, got_u2
    # The two stores agree for u1 at the day 8 moment: no skew.
    assert skew_audit(online, offline, "u1", t0 + timedelta(days=8))
    print("offline rows:", len(offline.rows))  # 3 for u1, 2 for u2
    assert len(offline.rows) == 5
    print("OK: window, dedup, delete, freshness, point in time and "
          "skew audit all correct")


if __name__ == "__main__":
    main()
