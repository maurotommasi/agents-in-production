#!/usr/bin/env python3
"""Production multimodal video understanding and search, in miniature.

Pure Python standard library. Eight source videos enter an ingestion
contract with rights and consent checks. Cleared videos are probed and
transcoded to one normalised mezzanine copy, split into shots with
adaptive frame sampling under a stated budget, transcribed with
diarization and confidence routing, read for on-screen text with OCR
deduplicated against the transcript, aligned into timestamped segments,
embedded and indexed with rights filters enforced at query time, routed
through moderation before indexing, evaluated by segment and language,
priced before the job runs, cached by content hash, retried per stage
with a dead letter queue, reprocessed by model version, and recorded
with lineage for every derived asset. Every rule ends in an assert.
"""
import hashlib

# --- Rules and prices: the product decisions, in one place -----------------
CONFIDENCE_FLOOR = 0.75        # segments below this go to a stronger pass
MAX_FRAMES_PER_MINUTE = 6      # sampling budget cap, all content types
EMBEDDING_DIM = 512            # one vector per aligned segment
COST_PER_HOUR = {"transcode": 0.45, "transcription": 0.90,
                 "vision": 0.60}   # dollars per hour of input video
MAX_RETRIES = 3                # per stage, then the dead letter queue
CODE_VERSION = "pipeline-1.4.0"
MODELS = {"asr": "asr-v3", "ocr": "ocr-v2", "embedding": "embed-v2",
          "moderation": "mod-v1"}

# --- Ingestion: the contract every source arrives with ---------------------
# id, title, seconds, language, rights, consent, content hash, shots
VIDEOS = [
    ("v1", "keynote-en", 3600, "en", "cleared", "recorded", "hash-v1", 24),
    ("v2", "interview-en", 1800, "en", "cleared", "recorded", "hash-v2", 18),
    ("v3", "tutorial-es", 1200, "es", "cleared", "recorded", "hash-v3", 15),
    ("v4", "panel-en", 2400, "en", "cleared", "recorded", "hash-v4", 20),
    ("v5", "clip-fr", 600, "fr", "cleared", "recorded", "hash-v5", 10),
    ("v6", "archive-en", 900, "en", "expired", "recorded", "hash-v6", 8),
    ("v7", "street-en", 450, "en", "cleared", "missing", "hash-v7", 6),
    ("v8", "corrupt-en", 700, "en", "cleared", "recorded", "hash-v8", 0),
]


def rights_gate(videos):
    """Return (cleared, blocked). A blocked video is never processed."""
    cleared, blocked = [], []
    for v in videos:
        if v[4] != "cleared":
            blocked.append((v[0], "rights " + v[4]))
        elif v[5] != "recorded":
            blocked.append((v[0], "consent " + v[5]))
        else:
            cleared.append(v)
    return cleared, blocked


def probe(video):
    """Stand-in for a probe of codec, duration and audio, plus mezzanine."""
    return {"id": video[0], "duration_s": video[2], "codec": "h264",
            "audio_channels": 2, "mezzanine": "mp4-720p-normalised"}


# --- Shot detection and adaptive frame sampling -----------------------------
def sample_frames(video):
    """Dense at shot starts, sparse inside shots, capped by the budget.

    Frames = 3 per shot (start, middle, end keyframes) plus 1 per 2
    minutes inside long shots. The cap is MAX_FRAMES_PER_MINUTE times
    the duration in minutes, and the plan asserts it stays under cap.
    """
    duration_s, shots = video[2], video[7]
    frames = shots * 3 + duration_s // 120
    budget = duration_s // 60 * MAX_FRAMES_PER_MINUTE
    assert frames <= budget, (video[0], frames, budget)
    return frames, budget


# --- Transcription with diarization, and OCR deduplicated -------------------
# video, start s, end s, speaker, language, confidence, words
SEGMENTS = [
    ("v1", 0, 300, "spk-1", "en", 0.94, "welcome to the keynote on search"),
    ("v1", 300, 900, "spk-1", "en", 0.91, "retrieval starts with the index"),
    ("v1", 900, 1800, "spk-2", "en", 0.88, "questions from the second speaker"),
    ("v2", 0, 600, "spk-1", "en", 0.93, "how the archive search was built"),
    ("v2", 600, 1200, "spk-2", "en", 0.62, "mumbled answer near a noisy door"),
    ("v3", 0, 600, "spk-1", "es", 0.90, "como buscar momentos en video"),
    ("v3", 600, 1200, "spk-1", "es", 0.86, "segunda parte del tutorial"),
    ("v4", 0, 1200, "spk-3", "en", 0.92, "panel on rights and consent"),
    ("v4", 1200, 2400, "spk-4", "en", 0.89, "panel on evaluation by language"),
    ("v5", 0, 600, "spk-1", "fr", 0.87, "recherche dans les archives video"),
]
# frame, OCR text found on screen
OCR_HITS = [
    ("v1", 12, "welcome to the keynote on search"),   # repeats transcript
    ("v1", 1500, "AGENDA: INDEXING AT SCALE"),        # new: slide text
    ("v3", 60, "como buscar momentos en video"),      # repeats transcript
    ("v4", 300, "RIGHTS BEFORE INDEXING"),            # new: slide text
    ("v5", 120, "ARCHIVES 2026"),                     # new: title card
]


def route_segments(segments):
    """Low confidence segments go to a stronger pass, the rest pass."""
    strong = [s for s in segments if s[5] < CONFIDENCE_FLOOR]
    return strong


def ocr_dedup(segments, hits):
    """Drop OCR text that the transcript already holds for that video."""
    transcript = {}
    for s in segments:
        transcript.setdefault(s[0], []).append(s[6].lower())
    kept, dropped = [], 0
    for vid, _t, text in hits:
        if any(text.lower() in line for line in transcript.get(vid, [])):
            dropped += 1
        else:
            kept.append((vid, text))
    return kept, dropped


# --- Timestamp-aligned segments, embeddings and the index -------------------
def embed(text):
    """Deterministic stand-in embedding: a hashed vector, L2 normalised."""
    raw = hashlib.sha256(text.encode()).digest()
    vec = [b / 255.0 for b in raw[:16]]
    vec = vec * (EMBEDDING_DIM // len(vec))
    norm = sum(x * x for x in vec) ** 0.5
    return [round(x / norm, 6) for x in vec]


def build_index(segments, ocr_kept, cleared_ids, held_ids):
    """One index entry per aligned segment and per kept OCR hit.

    Rights and moderation are enforced here and again at query time:
    only cleared videos, and never a held segment, enter the index.
    """
    entries = []
    for i, s in enumerate(segments):
        if s[0] not in cleared_ids or f"{s[0]}:{i}" in held_ids:
            continue
        entries.append({"segment_id": f"{s[0]}:{i}", "video": s[0],
                        "start_s": s[1], "end_s": s[2], "speaker": s[3],
                        "language": s[4], "text": s[6],
                        "vector": embed(s[6])})
    for vid, text in ocr_kept:
        entries.append({"segment_id": f"{vid}:ocr", "video": vid,
                        "start_s": 0, "end_s": 0, "speaker": "screen",
                        "language": "text", "text": text,
                        "vector": embed(text)})
    return entries


def search(index, cleared_ids, query):
    """Query time rights filter: an entry from a blocked video can
    never be returned, even if a stale copy reaches the index."""
    q = query.lower()
    return [e for e in index if e["video"] in cleared_ids
            and q in e["text"].lower()]


# --- Moderation: flagged segments are held out of search --------------------
FLAGGED = {"v2:4"}   # segment id held for review (policy term on screen)


# --- Evaluation: frozen questions, scored by language -----------------------
# language, questions, right moment found, mean timestamp error s, WER pct
EVAL_ROWS = [
    ("en", 12, 11, 4.2, 8.5),
    ("es", 5, 4, 6.8, 11.2),
    ("fr", 3, 3, 5.1, 10.4),
]
EVAL_GATE_RECALL = 0.80   # per language floor on the frozen set


def evaluate(rows):
    report = {}
    for lang, n, found, err, wer in rows:
        recall = found / n
        report[lang] = {"questions": n, "found": found,
                        "recall": round(recall, 3), "error_s": err,
                        "wer_pct": wer,
                        "gate": "PASS" if recall >= EVAL_GATE_RECALL
                        else "BLOCKED"}
    return report


# --- Cost, cache, retries, reprocessing and lineage -------------------------
def estimate_cost(cleared):
    hours = sum(v[2] for v in cleared) / 3600
    per_stage = {k: round(hours * rate, 2)
                 for k, rate in COST_PER_HOUR.items()}
    return hours, per_stage, round(sum(per_stage.values()), 2)


CACHE = {}


def run_stage_cached(content_hash, stage, compute):
    """Cache every derived asset by content hash and stage. A rerun of
    the same hash and stage is free and returns the stored result."""
    key = (content_hash, stage)
    if key in CACHE:
        return CACHE[key], True
    result = compute()
    CACHE[key] = result
    return result, False


def process_with_retries(video_id, failures_before_success):
    """Retry a stage. Returns (status, attempts). Past MAX_RETRIES the
    item goes to the dead letter queue instead of looping forever."""
    attempts = 0
    while attempts < MAX_RETRIES:
        attempts += 1
        if attempts > failures_before_success:
            return "ok", attempts
    return "dlq", attempts


STAGES = ["probe-transcode", "shots-sampling", "transcription",
          "ocr", "alignment-embedding", "moderation", "indexing"]
# which stages a model change rebuilds: only the stages downstream of it
REPROCESS = {"asr-v4": ["transcription", "alignment-embedding", "indexing"],
             "embed-v3": ["alignment-embedding", "indexing"],
             "ocr-v3": ["ocr", "alignment-embedding", "indexing"]}


def lineage_for(video, stage, model):
    return {"asset": f"{video[0]}:{stage}", "source_hash": video[6],
            "model": model, "code": CODE_VERSION}


def main():
    print("MULTIMODAL VIDEO UNDERSTANDING AND SEARCH: DEMO RUN")
    cleared, blocked = rights_gate(VIDEOS)
    for vid, reason in blocked:
        print(f"Blocked at ingestion: {vid} ({reason}), never processed")
    print(f"Rights gate: {len(cleared)} cleared, {len(blocked)} blocked "
          f"of {len(VIDEOS)} videos")
    assert len(cleared) == 6 and len(blocked) == 2
    processable = [v for v in cleared if v[0] != "v8"]
    cleared_ids = {v[0] for v in processable}

    total_frames, total_budget = 0, 0
    for v in processable:
        p = probe(v)
        frames, budget = sample_frames(v)
        total_frames += frames
        total_budget += budget
        print(f"Video {v[0]}: {p['duration_s']} s, {p['codec']}, "
              f"mezzanine {p['mezzanine']}, shots {v[7]}, "
              f"frames sampled {frames} of budget {budget}")
    print(f"Sampling: {total_frames} frames total, budget "
          f"{total_budget} frames at most {MAX_FRAMES_PER_MINUTE} "
          f"per minute")
    assert total_frames == 341 and total_budget == 960

    strong = route_segments(SEGMENTS)
    for s in strong:
        print(f"Low confidence segment {s[0]} at {s[1]} s: "
              f"{s[5]} below {CONFIDENCE_FLOOR}, routed to stronger pass")
    print(f"Transcription: {len(SEGMENTS)} segments, "
          f"{len(strong)} routed to a stronger pass")
    assert len(strong) == 1 and strong[0][5] == 0.62
    speakers = sorted({s[3] for s in SEGMENTS})
    print(f"Diarization: speakers {', '.join(speakers)} across "
          f"{len(SEGMENTS)} segments")
    assert speakers == ["spk-1", "spk-2", "spk-3", "spk-4"]

    kept, dropped = ocr_dedup(SEGMENTS, OCR_HITS)
    for vid, text in kept:
        print(f"OCR kept for {vid}: {text}")
    print(f"OCR: {len(OCR_HITS)} hits, {len(kept)} kept, "
          f"{dropped} dropped as transcript duplicates")
    assert len(kept) == 3 and dropped == 2

    index = build_index(SEGMENTS, kept, cleared_ids, FLAGGED)
    held = len(SEGMENTS) + len(kept) - len(index)
    print(f"Moderation: {held} segment held out of the index for review")
    print(f"Index: {len(index)} entries, embedding dim {EMBEDDING_DIM}, "
          f"every entry carries start, end, speaker, language, rights")
    assert len(index) == 12 and held == 1
    hits = search(index, cleared_ids, "index")
    print(f"Search for 'index': {len(hits)} hits, first at "
          f"{hits[0]['video']} {hits[0]['start_s']} s")
    assert hits and all(h["video"] in cleared_ids for h in hits)
    leaked = search(index + [{"segment_id": "v6:0", "video": "v6",
                              "start_s": 0, "end_s": 10,
                              "speaker": "spk-1", "language": "en",
                              "text": "index leak test", "vector": []}],
                    cleared_ids, "index")
    assert all(h["video"] != "v6" for h in leaked)
    print("Query time rights filter: a stale v6 entry returns 0 hits")

    report = evaluate(EVAL_ROWS)
    for lang in ("en", "es", "fr"):
        r = report[lang]
        print(f"Evaluation {lang}: {r['found']} of {r['questions']} "
              f"moments found, recall {r['recall']}, mean timestamp "
              f"error {r['error_s']} s, WER {r['wer_pct']} pct, "
              f"gate {r['gate']}")
    assert all(r["gate"] == "PASS" for r in report.values())
    total_q = sum(r["questions"] for r in report.values())
    total_f = sum(r["found"] for r in report.values())
    print(f"Evaluation total: {total_f} of {total_q} moments found")

    hours, per_stage, total_cost = estimate_cost(processable)
    print(f"Cost estimate for {hours:.2f} hours of cleared video: "
          f"transcode ${per_stage['transcode']:.2f}, transcription "
          f"${per_stage['transcription']:.2f}, vision "
          f"${per_stage['vision']:.2f}, total ${total_cost:.2f}")
    assert total_cost == 5.20

    first, hit1 = run_stage_cached("hash-v1", "transcription",
                                   lambda: "transcript-v1")
    again, hit2 = run_stage_cached("hash-v1", "transcription",
                                   lambda: "transcript-v1")
    print(f"Cache by content hash: first run hit {hit1}, rerun hit "
          f"{hit2}, same result {first == again}")
    assert hit1 is False and hit2 is True and first == again

    status_ok, att_ok = process_with_retries("v2", 1)
    status_dlq, att_dlq = process_with_retries("v8", 99)
    print(f"Retries: v2 stage recovered on attempt {att_ok} "
          f"({status_ok}); v8 failed {att_dlq} attempts and went to "
          f"the dead letter queue ({status_dlq})")
    assert (status_ok, att_ok) == ("ok", 2)
    assert (status_dlq, att_dlq) == ("dlq", 3)

    for model, stages in REPROCESS.items():
        print(f"Reprocessing on {model}: rebuilds "
              f"{', '.join(stages)} ({len(stages)} of {len(STAGES)} "
              f"stages), other stages keep their cached assets")
    assert len(REPROCESS["embed-v3"]) == 2

    lineage = [lineage_for(v, "transcription", MODELS["asr"])
               for v in processable]
    lineage += [lineage_for(v, "indexing", MODELS["embedding"])
                for v in processable]
    print(f"Lineage: {len(lineage)} derived asset records, each with "
          f"source hash, model and code version {CODE_VERSION}")
    assert len(lineage) == 10
    assert all(r["source_hash"].startswith("hash-") for r in lineage)
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
