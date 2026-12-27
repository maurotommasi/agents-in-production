# Production Multimodal Video Understanding and Search Pipeline

Complete runnable code for the How-to guide "Production Multimodal Video Understanding and Search" (2026-12-26), from the agents-in-production series by Mauro Tommasi.

`video_pipeline.py` is pure Python standard library. It implements:

- Ingestion with rights and consent checks: of 8 source videos, 6 are cleared and 2 are blocked (rights expired, consent missing) and never processed.
- Probing and transcoding to one normalised mezzanine copy, shot detection and adaptive frame sampling under a budget of at most 6 frames per minute: 341 frames sampled against a 960 frame budget across 5 processed videos (9,600 seconds).
- Speech transcription with diarization: 10 timestamped segments across 4 speakers, with 1 segment at 0.62 confidence, below the 0.75 floor, routed to a stronger pass.
- On-screen text and OCR: 5 hits, 3 kept, 2 dropped as duplicates of the transcript.
- Timestamp-aligned multimodal embeddings and indexing: 12 index entries at 512 dimensions, 1 flagged segment held out by moderation, and rights filters enforced again at query time (a stale entry from a blocked video returns 0 hits).
- Evaluation by segment and language on a frozen set of 20 questions: 18 moments found, English recall 0.917, Spanish 0.8, French 1.0, against a per language gate floor of 0.80.
- Cost controls: $5.20 estimated for 2.67 hours of cleared video, with derived assets cached by content hash so a rerun is a cache hit.
- Failure handling: per stage retries (one stage recovers on attempt 2), a dead letter queue after 3 attempts for the corrupt file, reprocessing by model version (an embedding change rebuilds 2 of 7 stages), and lineage records for 10 derived assets.

## Run

```bash
python3 video_pipeline.py
```

Python 3.10 or newer, no packages to install. The run is deterministic and ends with `ALL TESTS PASSED`. Compare the output with `expected_output.txt`.

Key numbers from the run: rights gate 6 cleared and 2 blocked of 8; frames 341 of a 960 budget; index 12 entries; evaluation 18 of 20 moments found; total cost $5.20 for 2.67 hours of video.
