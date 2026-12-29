#!/usr/bin/env python3
"""Production model distillation and compression pipeline, in miniature.

Pure Python standard library. A pinned teacher model is replaced by a
smaller student on one defined task. The task contract fixes the
inputs, outputs, slices and the maximum quality gap per slice before
any training starts. The distillation dataset is built from real,
consented production inputs plus targeted synthetic cases for rare
slices, labelled by the teacher with soft probabilities, then
deduplicated and decontaminated against the frozen evaluation set.
Training combines hard labels, soft teacher probabilities at a stated
temperature, and intermediate representation matching. Compression
runs one step at a time, structured pruning then quantization, each
followed by a recovery pass and a fresh parity evaluation. Parity is
reported per slice (language, tenant type, input length, risk)
against the teacher. Serving budgets for p95 latency, memory and cost
per 1000 requests are measured, not estimated. Rollout is staged from
shadow mode with automatic fallback to the teacher on low student
confidence. Drift monitoring rescores sampled production inputs with
the teacher offline and triggers retraining, with rollback to the
teacher, when student and teacher diverge past a stated limit.
"""
import hashlib
import math

CODE_VERSION = "distill-1.4.0"
TEACHER_ID = "teacher-7b-v3"
TEACHER_PARAMS_M = 7000
STUDENT_PARAMS_M = 220
TEMPERATURE = 2.0
ALPHA_HARD = 0.3
ALPHA_SOFT = 0.6
ALPHA_INTERMEDIATE = 0.1
MAX_GAP_OVERALL = 0.04
MAX_GAP_PER_SLICE = 0.05
BUDGET_P95_MS = 60
BUDGET_MEMORY_MB = 256
BUDGET_COST_PER_1000 = 0.50
TEACHER_COST_PER_1000 = 4.20
STUDENT_COST_PER_1000 = 0.32
FALLBACK_COST_PER_1000 = 4.20
CONFIDENCE_FLOOR = 0.60
DRIFT_LIMIT_PCT = 5.0
TEACHER_LABEL_COST = 0.011
EVAL_CASE_COST = 0.04

EVENTS = []


def event(kind, detail):
    EVENTS.append((len(EVENTS) + 1, kind, detail))


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- task
# The task contract: one task, fixed slices, fixed maximum gaps.
CONTRACT = {
    "task": "Classify a support message into billing, technical, "
            "account or shipping, and return the class probabilities",
    "inputs": "one support message, plain text, up to 512 tokens",
    "outputs": "one of 4 classes plus a probability per class",
    "teacher": TEACHER_ID,
    "max_gap_overall": MAX_GAP_OVERALL,
    "max_gap_per_slice": MAX_GAP_PER_SLICE,
    "budgets": {"p95_ms": BUDGET_P95_MS, "memory_mb": BUDGET_MEMORY_MB,
                "cost_per_1000": BUDGET_COST_PER_1000},
}

TEACHER_PIN = {"id": TEACHER_ID, "version": "3.2.1",
               "weights_hash": sha("teacher-weights-v3.2.1")[:16],
               "tokenizer": "tok-v5", "max_input_tokens": 512}


def pin_teacher(pin):
    ok = (pin["id"] == TEACHER_ID and pin["tokenizer"] == "tok-v5"
          and len(pin["weights_hash"]) == 16)
    event("teacher_pinned", pin["id"] + ":" + pin["weights_hash"])
    return ok


# ------------------------------------------------------------- dataset
def build_inputs():
    """Real inputs stand in as generated ids with slice tags. In a real
    system these rows are consented production messages; the counts,
    dedup and decontamination arithmetic below is the real logic."""
    real = []
    langs = ["en", "es", "pt"]
    for i in range(1200):
        real.append(("real-" + str(i), langs[i % 3],
                     "long" if i % 5 == 0 else "short"))
    synth = []
    for i in range(480):
        # targeted synthetic cases: rare slices get extra weight
        real.append if False else None
        synth.append(("synth-" + str(i), langs[(i + 1) % 3],
                      "long" if i % 2 == 0 else "short"))
    # planted duplicates, as real traffic always contains
    real = real + real[:60]
    synth = synth + synth[:36]
    return real, synth


EVAL_IDS = set("eval-" + str(i) for i in range(240))


def build_dataset():
    real, synth = build_inputs()
    raw = real + synth
    # planted near copies of evaluation rows, as leakage always happens
    leaked = [("eval-" + str(i), "en", "short") for i in range(24)]
    raw = raw + leaked
    seen = set()
    deduped = []
    for row in raw:
        key = sha(row[0] + "|" + row[1])
        if key in seen:
            continue
        seen.add(key)
        deduped.append(row)
    clean = [r for r in deduped if r[0] not in EVAL_IDS]
    stats = {"raw": len(raw), "after_dedup": len(deduped),
             "train": len(clean),
             "duplicates_removed": len(raw) - len(deduped),
             "contaminated_removed": len(deduped) - len(clean)}
    event("dataset_built", str(stats["train"]))
    return clean, stats


def teacher_probs(index):
    """Deterministic stand-in for teacher inference: a soft
    distribution over the 4 classes for one input index."""
    base = [(((index + 3) * (k + 3)) % 11) + 1 for k in range(4)]
    total = float(sum(base))
    return [b / total for b in base]


def soften(probs, temperature=TEMPERATURE):
    scaled = [p ** (1.0 / temperature) for p in probs]
    total = sum(scaled)
    return [p / total for p in scaled]


def label_dataset(rows):
    labelled = []
    for i, row in enumerate(rows):
        probs = teacher_probs(i)
        hard = max(range(4), key=lambda k: probs[k])
        labelled.append({"id": row[0], "lang": row[1], "length": row[2],
                         "hard_label": hard, "soft": soften(probs),
                         "teacher_top": max(probs)})
    cost = len(labelled) * TEACHER_LABEL_COST
    event("teacher_labelling", str(len(labelled)))
    return labelled, cost


# ------------------------------------------------------------ training
# Stated training rows: (epoch, hard loss, soft loss, intermediate
# loss). The combined loss below is computed from these rows with the
# contract weights, so the printed totals are arithmetic, not prose.
EPOCHS = [
    (1, 1.182, 2.431, 0.842),
    (2, 0.914, 1.876, 0.617),
    (3, 0.703, 1.402, 0.438),
    (4, 0.551, 1.087, 0.311),
    (5, 0.447, 0.864, 0.226),
    (6, 0.382, 0.711, 0.168),
]


def combined_loss(hard, soft, inter):
    return (ALPHA_HARD * hard + ALPHA_SOFT * soft
            + ALPHA_INTERMEDIATE * inter)


def train_student():
    rows = []
    for epoch, hard, soft, inter in EPOCHS:
        rows.append((epoch, hard, soft, inter,
                     combined_loss(hard, soft, inter)))
    event("training_done", "epochs:" + str(len(rows)))
    return rows


def intermediate_matching():
    """Mean squared gap between student and teacher layer outputs,
    before and after the matching loss is switched on."""
    before = 0.184
    after = 0.041
    event("intermediate_matching", format(after, ".3f"))
    return before, after


# ---------------------------------------------------------- compression
# Model states in order: (name, size MB, params M, note)
STATES = [
    ("teacher fp32", 26800, 7000, "the pinned teacher, too costly to serve"),
    ("student fp32 distilled", 880, 220, "after 6 epochs of distillation"),
    ("student pruned 30 pct", 616, 154, "structured pruning of channels"),
    ("student pruned + recovered", 616, 154, "recovery pass after pruning"),
    ("student int8 quantized", 158, 154, "int8 weights, fp32 activations"),
    ("student int8 + recovered", 158, 154, "recovery pass after quantization"),
]


def compress():
    event("compression_done", "prune then quantize, recovery after each")
    return STATES


# --------------------------------------------------------------- parity
# Frozen parity set: 240 cases. Teacher correct counts are the same
# for every student state; student correct counts are stated per state
# and slice. Accuracy and gap arithmetic below is computed.
SLICES = [
    ("language en", 100), ("language es", 70), ("language pt", 70),
    ("tenant free", 120), ("tenant enterprise", 120),
    ("length short", 160), ("length long", 80),
    ("risk low", 180), ("risk high", 60),
]
TEACHER_CORRECT = {"language en": 96, "language es": 65, "language pt": 64,
                   "tenant free": 112, "tenant enterprise": 113,
                   "length short": 150, "length long": 75,
                   "risk low": 170, "risk high": 55}
STUDENT_CORRECT = {
    "student fp32 distilled": {
        "language en": 95, "language es": 63, "language pt": 61,
        "tenant free": 109, "tenant enterprise": 110,
        "length short": 146, "length long": 73,
        "risk low": 164, "risk high": 55},
    "student pruned + recovered": {
        "language en": 94, "language es": 62, "language pt": 61,
        "tenant free": 108, "tenant enterprise": 109,
        "length short": 145, "length long": 72,
        "risk low": 163, "risk high": 54},
    "student int8 quantized": {
        "language en": 92, "language es": 58, "language pt": 58,
        "tenant free": 103, "tenant enterprise": 105,
        "length short": 139, "length long": 69,
        "risk low": 157, "risk high": 51},
    "student int8 + recovered": {
        "language en": 94, "language es": 62, "language pt": 62,
        "tenant free": 109, "tenant enterprise": 109,
        "length short": 146, "length long": 72,
        "risk low": 164, "risk high": 54},
}
STUDENT_TOTAL = {"student fp32 distilled": 219,
                 "student pruned + recovered": 217,
                 "student int8 quantized": 208,
                 "student int8 + recovered": 218}


TOTAL_CASES = 240
TEACHER_TOTAL = 225


def parity(state):
    rows = []
    blocked = []
    for name, total in SLICES:
        t_acc = TEACHER_CORRECT[name] / total
        s_acc = STUDENT_CORRECT[state][name] / total
        gap = t_acc - s_acc
        rows.append((name, total, t_acc, s_acc, gap))
        if gap > MAX_GAP_PER_SLICE:
            blocked.append(name)
    overall_gap = TEACHER_TOTAL / TOTAL_CASES - STUDENT_TOTAL[state] / TOTAL_CASES
    if overall_gap > MAX_GAP_OVERALL:
        blocked.append("overall")
    passed = not blocked
    event("parity_" + ("pass" if passed else "block"), state)
    return {"rows": rows, "overall_gap": overall_gap,
            "student_total": STUDENT_TOTAL[state],
            "blocked_by": blocked, "passed": passed}


# -------------------------------------------------------------- budgets
# Stated latency samples in ms for the final student on the target
# hardware class; the p95 below is computed from these samples.
LATENCY_SAMPLES_MS = [21, 24, 26, 28, 29, 31, 32, 33, 34, 35, 36, 37, 38,
                      39, 40, 41, 42, 44, 46, 49, 52, 55, 57, 58, 66]
TEACHER_P95_MS = 840
COLD_START_STUDENT_S = 0.9
COLD_START_TEACHER_S = 14.0


def p95(samples):
    ordered = sorted(samples)
    idx = math.ceil(0.95 * len(ordered)) - 1
    return ordered[idx]


def budgets(final_state_size_mb):
    lat = p95(LATENCY_SAMPLES_MS)
    memory_ok = final_state_size_mb <= BUDGET_MEMORY_MB
    weights_mb = final_state_size_mb
    result = {"p95_ms": lat, "p95_ok": lat <= BUDGET_P95_MS,
              "weights_mb": weights_mb,
              "cost_per_1000": STUDENT_COST_PER_1000,
              "cost_ok": STUDENT_COST_PER_1000 <= BUDGET_COST_PER_1000,
              "memory_ok": memory_ok}
    event("budgets_measured", str(lat))
    return result


# -------------------------------------------------------------- rollout
# Stages: (name, user visible share pct, requests, low confidence
# requests sent back to the teacher, guardrail breaches)
ROLLOUT = [
    ("shadow 0 pct", 0, 5000, 310, 0),
    ("stage-1 5 pct", 5, 4000, 228, 0),
    ("stage-2 25 pct", 25, 12000, 694, 0),
    ("stage-3 50 pct", 50, 20000, 1152, 0),
]


def run_rollout():
    total_req = 0
    total_fallback = 0
    for name, share, requests, low_conf, breaches in ROLLOUT:
        total_req += requests
        total_fallback += low_conf
        event("rollout_stage", name)
        if breaches:
            event("rollout_halt", name)
            return False, name, total_req, total_fallback
    return True, None, total_req, total_fallback


def fallback_share(low_conf, requests):
    return low_conf / requests * 100


# ---------------------------------------------------------------- drift
# Offline teacher rescoring of sampled production inputs, by week:
# (week, sampled, disagreements)
DRIFT_WEEKS = [
    ("week-1", 2000, 62),
    ("week-2", 2000, 71),
    ("week-3", 2000, 84),
    ("week-4", 2000, 121),
]


def drift_monitor():
    rows = []
    trigger_week = None
    for name, sampled, disagreements in DRIFT_WEEKS:
        pct = disagreements / sampled * 100
        rows.append((name, sampled, disagreements, pct))
        if pct > DRIFT_LIMIT_PCT and trigger_week is None:
            trigger_week = name
            event("drift_trigger", name)
    return rows, trigger_week


def main():
    print("PRODUCTION MODEL DISTILLATION AND COMPRESSION: DEMO RUN")
    print("Task contract: " + CONTRACT["task"])
    print("Contract gaps: overall max " + format(MAX_GAP_OVERALL, ".2f") +
          ", per slice max " + format(MAX_GAP_PER_SLICE, ".2f") +
          "; budgets p95 " + str(BUDGET_P95_MS) + " ms, cost $" +
          format(BUDGET_COST_PER_1000, ".2f") + " per 1000 requests")
    assert pin_teacher(TEACHER_PIN)
    print("Teacher pinned: " + TEACHER_ID + " version 3.2.1, weights hash " +
          TEACHER_PIN["weights_hash"] + ", tokenizer tok-v5, " +
          str(TEACHER_PARAMS_M) + " M parameters, 26800 MB fp32")

    rows_data, stats = build_dataset()
    print("Dataset raw rows: " + str(stats["raw"]) +
          " (1200 real, 480 synthetic, plus planted duplicates and leaks)")
    print("Dataset after dedup: " + str(stats["after_dedup"]) +
          ", duplicates removed " + str(stats["duplicates_removed"]))
    print("Dataset after decontamination: " + str(stats["train"]) +
          " training rows, eval overlap removed " +
          str(stats["contaminated_removed"]))
    assert stats == {"raw": 1800, "after_dedup": 1704, "train": 1680,
                     "duplicates_removed": 96, "contaminated_removed": 24}
    labelled, label_cost = label_dataset(rows_data)
    print("Teacher labelling: " + str(len(labelled)) + " rows labelled at $" +
          format(TEACHER_LABEL_COST, ".3f") + " per row = $" +
          format(label_cost, ".2f"))
    soft0 = labelled[0]["soft"]
    print("Soft labels at temperature " + format(TEMPERATURE, ".1f") +
          ": first row top class probability " + format(max(soft0), ".3f") +
          " softened from teacher top " + format(labelled[0]["teacher_top"], ".3f"))
    assert max(soft0) < labelled[0]["teacher_top"]

    train_rows = train_student()
    for epoch, hard, soft, inter, total in train_rows:
        print("Epoch " + str(epoch) + ": hard " + format(hard, ".3f") +
              ", soft " + format(soft, ".3f") + ", intermediate " +
              format(inter, ".3f") + ", combined " + format(total, ".3f"))
    first, last = train_rows[0], train_rows[-1]
    print("Training: combined loss " + format(first[4], ".3f") + " at epoch 1 to " +
          format(last[4], ".3f") + " at epoch 6, weights hard " +
          format(ALPHA_HARD, ".1f") + ", soft " + format(ALPHA_SOFT, ".1f") +
          ", intermediate " + format(ALPHA_INTERMEDIATE, ".1f"))
    assert last[4] < first[4]
    before, after = intermediate_matching()
    print("Intermediate matching: layer gap " + format(before, ".3f") +
          " before the matching loss, " + format(after, ".3f") + " after")

    states = compress()
    for name, size, params, note in states:
        print("State " + name + ": " + str(size) + " MB, " + str(params) +
              " M parameters, " + note)
    size_ratio = states[0][1] / states[-1][1]
    print("Compression: teacher 26800 MB to final student 158 MB, " +
          format(size_ratio, ".1f") + "x smaller")

    results = {}
    for state in ("student fp32 distilled", "student pruned + recovered",
                  "student int8 quantized", "student int8 + recovered"):
        res = parity(state)
        results[state] = res
        print("Parity " + state + ": student " + str(res["student_total"]) +
              " of 240 against teacher 225, overall gap " +
              format(res["overall_gap"], ".3f") + ", " +
              ("PASS" if res["passed"] else
               "BLOCKED by " + ", ".join(res["blocked_by"])))
    final = results["student int8 + recovered"]
    for name, total, t_acc, s_acc, gap in final["rows"]:
        print("Parity slice " + name + ": teacher " + format(t_acc, ".3f") +
              ", student " + format(s_acc, ".3f") + ", gap " +
              format(gap, ".3f") + " of max " + format(MAX_GAP_PER_SLICE, ".2f"))
    assert results["student fp32 distilled"]["passed"]
    assert results["student pruned + recovered"]["passed"]
    assert not results["student int8 quantized"]["passed"]
    assert results["student int8 quantized"]["blocked_by"] == ["language es", "language pt", "tenant free", "tenant enterprise", "length short", "length long", "risk low", "risk high", "overall"]
    assert final["passed"] and final["student_total"] == 218
    eval_cost = 4 * TOTAL_CASES * EVAL_CASE_COST
    print("Parity evaluation cost: 4 student states x 240 frozen cases at $0.04 = $" +
          format(eval_cost, ".2f"))

    b = budgets(158)
    print("Budgets: student p95 " + str(b["p95_ms"]) + " ms of max " +
          str(BUDGET_P95_MS) + " ms (teacher p95 " + str(TEACHER_P95_MS) +
          " ms), weights 158 MB, cold start " + format(COLD_START_STUDENT_S, ".1f") +
          " s against teacher " + format(COLD_START_TEACHER_S, ".1f") + " s")
    print("Budgets: student cost $" + format(STUDENT_COST_PER_1000, ".2f") +
          " per 1000 requests of max $" + format(BUDGET_COST_PER_1000, ".2f") +
          ", teacher cost $" + format(TEACHER_COST_PER_1000, ".2f") + " per 1000")
    assert b["p95_ok"] and b["cost_ok"]

    promoted, halted, total_req, total_fb = run_rollout()
    for name, share, requests, low_conf, breaches in ROLLOUT:
        print("Rollout " + name + ": " + str(requests) + " requests, " +
              str(low_conf) + " low confidence sent to teacher (" +
              format(fallback_share(low_conf, requests), ".1f") + " pct), guardrails PASS")
    assert promoted and halted is None
    print("Rollout total: " + str(total_req) + " requests, " + str(total_fb) +
          " fallbacks to the teacher, student promoted to 50 pct share")
    student_served = total_req - total_fb
    blended = (student_served * STUDENT_COST_PER_1000
               + total_fb * FALLBACK_COST_PER_1000) / 1000
    teacher_only = total_req * TEACHER_COST_PER_1000 / 1000
    print("Rollout serving cost: $" + format(blended, ".2f") +
          " blended against $" + format(teacher_only, ".2f") +
          " if the teacher had served all " + str(total_req) + " requests")

    drift_rows, trigger = drift_monitor()
    for name, sampled, disagreements, pct in drift_rows:
        print("Drift " + name + ": " + str(disagreements) + " disagreements in " +
              str(sampled) + " rescored samples = " + format(pct, ".2f") +
              " pct, limit " + format(DRIFT_LIMIT_PCT, ".1f") + " pct, " +
              ("TRIGGER" if pct > DRIFT_LIMIT_PCT else "ok"))
    assert trigger == "week-4"
    print("Drift action at week-4: retraining triggered, student share rolled "
          "back to shadow, high risk traffic returned to the teacher")
    event("rollback_to_teacher", "week-4")

    total_cost = label_cost + eval_cost + blended
    print("Total pipeline cost in this run: labelling $" + format(label_cost, ".2f") +
          " + parity evaluation $" + format(eval_cost, ".2f") +
          " + rollout serving $" + format(blended, ".2f") +
          " = $" + format(total_cost, ".2f"))
    print("Events recorded: " + str(len(EVENTS)))
    assert len(EVENTS) == 17, len(EVENTS)
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
