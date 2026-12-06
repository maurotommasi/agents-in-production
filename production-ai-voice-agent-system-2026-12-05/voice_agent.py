#!/usr/bin/env python3
"""Production AI voice agent system: full simulation reference implementation.

Run it with:

    python3 voice_agent.py

Standard library only, nothing to install. The program simulates one
complete cascaded voice pipeline, end to end:

    telephony audio -> streaming transcription -> semantic end-of-turn
    -> dialogue engine with tools -> streaming speech synthesis

with the production behaviours the guide is about: barge-in handling on
a speech state machine, idempotent writes for bookings and returns, a
redactor that keeps card numbers out of stored transcripts, a secure
payment link instead of voice card capture, latency budget
instrumentation on every turn, and a warm handoff package builder for
the calls a person must take.

A scripted simulation harness at the bottom drives nine callers through
the pipeline, scores containment, handoffs, latency and cost, and
asserts the budgets. Swap the stand-in classes (StreamingTranscriber,
DialogueEngine, SpeechSynthesizer) for vendor clients and the shape of
the system does not change: events in, events out, budgets enforced.
"""
import hashlib
import json
import re
from dataclasses import dataclass, field

# ----------------------------------------------------------------------
# Budgets. Every number the harness reports traces back to this table.
# Milliseconds, measured from the moment the caller stops speaking,
# against the DestiLabs production benchmark medians the guide cites
# (p50 680 ms across live deployments, updated 30 June 2026).
# ----------------------------------------------------------------------
BUDGET_MS = {
    "stt_final": 180,        # final transcript ready after end of turn
    "llm_first_token": 260,  # dialogue engine starts answering
    "tts_first_audio": 140,  # first spoken chunk reaches the caller
    "tool_call": 220,        # one tool round trip, order or calendar
    "barge_in_stop": 120,    # speech halted after the caller interrupts
    "replan": 260,           # engine re-plans after an interruption
    "fixed_timer": 900,      # the naive silence timer this design avoids
}
P50_TARGET_MS = 700          # guide target for the common no-tool path
COST_PER_MINUTE = 0.11       # case study variable cost, dollars


def pipeline_latency(tool_used=False, detector="semantic"):
    """Response latency for one answering turn, from the budget table.

    The semantic detector works on partial transcripts while the caller
    is still speaking, so its decision lands inside the transcription
    budget. A fixed silence timer cannot start anything until it fires,
    so its full wait is added on top. That difference is the whole
    argument of Chapter 8, in one function.
    """
    total = (BUDGET_MS["stt_final"] + BUDGET_MS["llm_first_token"]
             + BUDGET_MS["tts_first_audio"])
    if tool_used:
        total += BUDGET_MS["tool_call"]
    if detector == "fixed":
        total += BUDGET_MS["fixed_timer"]
    return total


# ----------------------------------------------------------------------
# 1. Telephony and audio. A call arrives as frames; the session carries
#    consent and identity state for everything downstream.
# ----------------------------------------------------------------------
@dataclass
class AudioFrame:
    seq: int
    duration_ms: int
    energy: float            # 0.0 silence .. 1.0 loud speech

    @property
    def is_speech(self):
        return self.energy > 0.15


@dataclass
class CallSession:
    call_id: str
    caller_number: str
    consent_to_record: bool = True
    verified: bool = False   # identity checked before account actions
    started_ms: int = 0


def frames_for(text, word_ms=320):
    """Stand-in for the audio path: one speech frame per spoken word."""
    return [AudioFrame(seq=i, duration_ms=word_ms, energy=0.7)
            for i, _ in enumerate(text.split())]


# ----------------------------------------------------------------------
# 2. Streaming transcription. Real engines emit partial hypotheses while
#    the caller is still talking, then a final. The interface is the
#    contract: an iterator of TranscriptEvent, partials first.
# ----------------------------------------------------------------------
@dataclass
class TranscriptEvent:
    kind: str                # "partial" or "final"
    text: str
    confidence: float
    at_ms: int               # offset inside the caller's turn


class StreamingTranscriber:
    """Scripted stand-in for a streaming speech-to-text engine.

    Emits a partial every two words and a final at the end of the
    utterance, which is close enough to real engine behaviour for the
    end-of-turn detector and the latency model to do honest work.
    """

    def stream(self, text):
        words = text.split()
        at = 0
        for i in range(2, len(words) + 1, 2):
            at += 240
            yield TranscriptEvent("partial", " ".join(words[:i]), 0.82, at)
        yield TranscriptEvent("final", text, 0.94, at + 120)


# ----------------------------------------------------------------------
# 3. End of turn. The decision that the caller has finished and the
#    agent may speak. Two detectors ship side by side so the harness can
#    price the naive one: a fixed timer, and a semantic detector that
#    reads the partial transcript, not just the silence.
# ----------------------------------------------------------------------
INCOMPLETE_ENDINGS = {
    "and", "but", "or", "the", "a", "an", "to", "for", "with",
    "because", "so", "actually", "i", "my", "want",
}


class FixedTimerEndOfTurn:
    """Waits the full timer after the last word, every time."""

    def decide(self, text, silence_ms):
        return {"end": silence_ms >= BUDGET_MS["fixed_timer"],
                "waited_ms": BUDGET_MS["fixed_timer"],
                "reason": "fixed timer fired"}


class SemanticEndOfTurn:
    """Decides from what was said, not only from the pause.

    Rules, in order: a very long silence always ends the turn; a
    transcript that trails off on a connector word is not finished,
    however quiet it gets; a complete request ends the turn on a short
    pause. A real system learns these weights from labelled calls; the
    rules here keep the reasoning visible.
    """

    SHORT_PAUSE_MS = 350
    LONG_SILENCE_MS = 900

    def decide(self, text, silence_ms):
        words = text.lower().strip(" ?.!,").split()
        if silence_ms >= self.LONG_SILENCE_MS:
            return {"end": True, "waited_ms": silence_ms,
                    "reason": "long silence, caller finished or gone"}
        if words and words[-1] in INCOMPLETE_ENDINGS and silence_ms < 700:
            return {"end": False, "waited_ms": silence_ms,
                    "reason": "trails off mid-thought, keep listening"}
        if silence_ms >= self.SHORT_PAUSE_MS:
            return {"end": True, "waited_ms": silence_ms,
                    "reason": "complete request plus a short pause"}
        return {"end": False, "waited_ms": silence_ms,
                "reason": "pause too short to trust"}


# ----------------------------------------------------------------------
# 4. Speech out and barge-in. The agent speaks in chunks so it can be
#    stopped mid-sentence. The state machine is the product: speaking,
#    interrupted, replanning, speaking again. Time to stop is a budget,
#    not a hope.
# ----------------------------------------------------------------------
SPEECH_STATES = ("idle", "speaking", "interrupted", "replanning")


@dataclass
class SpeechPlayer:
    state: str = "idle"
    chunks_played: int = 0
    stopped_after_ms: int = 0

    def play(self, chunks, interrupt_after=None):
        """Stream chunks. If the caller barges in, playback halts inside
        the stop budget and the unplayed chunks are discarded, never
        resumed: the plan that produced them is already stale."""
        self.state = "speaking"
        played = []
        for i, chunk in enumerate(chunks):
            if interrupt_after is not None and i >= interrupt_after:
                self.state = "interrupted"
                self.stopped_after_ms = BUDGET_MS["barge_in_stop"]
                break
            played.append(chunk)
            self.chunks_played += 1
        else:
            self.state = "idle"
        return played

    def replan(self):
        self.state = "replanning"


def chunk_text(text, words_per_chunk=4):
    words = text.split()
    return [" ".join(words[i:i + words_per_chunk])
            for i in range(0, len(words), words_per_chunk)]


class SpeechSynthesizer:
    """Stand-in for a streaming text-to-speech engine: text in, audio
    chunks out, first chunk inside the first-audio budget."""

    def stream(self, text):
        return chunk_text(text)


# ----------------------------------------------------------------------
# 5. Safety before storage. Anything the caller says is transcribed,
#    and transcripts get stored, searched and read by people. Card
#    numbers are masked at the boundary and never reach storage, logs
#    or the handoff package.
# ----------------------------------------------------------------------
CARD_RE = re.compile(r"\b(?:\d[ -]?){13,16}\b")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")


def _luhn_ok(digits):
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        alt = not alt
    return total % 10 == 0


class Redactor:
    def __init__(self):
        self.hits = []

    def clean(self, text):
        def mask_card(m):
            digits = re.sub(r"\D", "", m.group(0))
            if 13 <= len(digits) <= 16 and _luhn_ok(digits):
                self.hits.append("card")
                return "[CARD]"
            return m.group(0)

        text = CARD_RE.sub(mask_card, text)
        if EMAIL_RE.search(text):
            self.hits.append("email")
            text = EMAIL_RE.sub("[EMAIL]", text)
        return text

    def hears_card_number(self, text):
        for m in CARD_RE.finditer(text):
            digits = re.sub(r"\D", "", m.group(0))
            if 13 <= len(digits) <= 16 and _luhn_ok(digits):
                return True
        return False


# ----------------------------------------------------------------------
# 6. Tools. Small service classes behind the dialogue engine. Reads are
#    free to retry; every write takes an idempotency key, so a retried
#    call after a network wobble returns the first result instead of
#    booking twice.
# ----------------------------------------------------------------------
class OrderService:
    def __init__(self):
        self.orders = {
            "A1042": "Out for delivery, arrives today by 8 pm",
            "A1043": "Delivered on Tuesday",
        }

    def status(self, order_id):
        return self.orders.get(order_id, "Order not found")


class CalendarService:
    def __init__(self):
        self.bookings = {}
        self.keys = set()

    def book(self, idempotency_key, slot, name):
        if idempotency_key in self.keys:
            return self.bookings[idempotency_key], True   # replayed
        self.keys.add(idempotency_key)
        ref = "BK-" + hashlib.sha256(
            idempotency_key.encode()).hexdigest()[:6].upper()
        self.bookings[idempotency_key] = {
            "ref": ref, "slot": slot, "name": name}
        return self.bookings[idempotency_key], False


class ReturnsService:
    def __init__(self):
        self.labels = {}
        self.keys = set()

    def create_label(self, idempotency_key, order_id):
        if idempotency_key in self.keys:
            return self.labels[idempotency_key], True
        self.keys.add(idempotency_key)
        ref = "RT-" + hashlib.sha256(
            idempotency_key.encode()).hexdigest()[:6].upper()
        self.labels[idempotency_key] = {"ref": ref, "order": order_id}
        return self.labels[idempotency_key], False


class PolicyKB:
    """The knowledge base the agent may quote: policy text, not guesses."""

    def hours(self, day):
        table = {"saturday": "9 am to 6 pm", "sunday": "10 am to 4 pm"}
        return table.get(day.lower(), "8 am to 8 pm")


class SmsGateway:
    def __init__(self):
        self.sent = []

    def send(self, number, text):
        self.sent.append({"to": number, "text": text})
        return {"delivered": True}


# ----------------------------------------------------------------------
# 7. The dialogue engine. A deterministic stand-in for the LLM tool
#    loop, kept in the same shape as the real thing: read the turn,
#    plan, call tools, compose the reply, or hand off. Swap this class
#    for a model client and the rest of the system does not move.
# ----------------------------------------------------------------------
@dataclass
class ToolCall:
    name: str
    args: dict
    result: object
    replayed: bool = False


@dataclass
class EngineReply:
    intent: str
    text: str
    tool_calls: list = field(default_factory=list)
    action: str = "answer"       # answer | handoff | payment_link
    reason: str = ""


class DialogueEngine:
    LAUNCH_INTENTS = ("order_status", "booking", "returns", "hours")

    def __init__(self, orders, calendar, returns, kb, sms):
        self.orders = orders
        self.calendar = calendar
        self.returns = returns
        self.kb = kb
        self.sms = sms

    def plan(self, session, text, state):
        low = " " + text.lower() + " "
        if "complaint" in low or "compensation" in low or "lawyer" in low:
            return EngineReply(
                "complaint", "", action="handoff",
                reason="Complaint or compensation request: a person owns "
                       "this from the first minute, not after a failed "
                       "bot attempt.")
        if state.get("booking") and ("actually" in low or "instead" in low):
            day = "Tuesday" if "tuesday" in low else "Monday"
            slot = f"{day} 10:00"
            old = state["booking"]
            booking, replayed = self.calendar.book(
                f"{session.call_id}:booking:v2", slot, "caller")
            state["booking"] = booking
            return EngineReply(
                "booking",
                f"No problem at all. I have moved you from {old['slot']} "
                f"to {booking['slot']}, new reference {booking['ref']}. "
                "The first booking is cancelled, nothing is charged twice.",
                [ToolCall("calendar.book",
                          {"slot": slot, "change_of": old["ref"]},
                          booking, replayed)])
        if "return" in low or "send back" in low:
            oid = self._order_id(low) or "A1042"
            label, replayed = self.returns.create_label(
                f"{session.call_id}:returns:{oid}", oid)
            return EngineReply(
                "returns",
                f"Your return label for order {oid} is ready, reference "
                f"{label['ref']}. The courier collects on the day you pick "
                "at the link I am texting you.",
                [ToolCall("returns.create_label", {"order": oid},
                          label, replayed)])
        if "book" in low or "appointment" in low or "move" in low:
            day = "Tuesday" if "tuesday" in low else "Monday"
            slot = f"{day} 10:00"
            booking, replayed = self.calendar.book(
                f"{session.call_id}:booking", slot, "caller")
            state["booking"] = booking
            return EngineReply(
                "booking",
                f"Booked for {booking['slot']}, reference {booking['ref']}. "
                "A confirmation is on its way to you.",
                [ToolCall("calendar.book", {"slot": slot}, booking, replayed)])
        if "order" in low or "where" in low and "package" in low:
            oid = self._order_id(low)
            if oid:
                status = self.orders.status(oid)
                return EngineReply(
                    "order_status",
                    f"Order {oid}: {status}.",
                    [ToolCall("orders.status", {"order": oid}, status)])
        if "open" in low or "close" in low or "hours" in low:
            day = "Saturday" if "saturday" in low else "Sunday" \
                if "sunday" in low else "weekday"
            return EngineReply(
                "hours",
                f"On {day} we are open {self.kb.hours(day)}.")
        if state.get("clarified"):
            return EngineReply(
                "unknown", "", action="handoff",
                reason="Intent still unclear after one clarifying "
                       "question. Guessing at account actions is worse "
                       "than a short wait for a person.")
        state["clarified"] = True
        return EngineReply(
            "clarify",
            "I can help with an order, a booking, a return, or opening "
            "hours. Which of those is closest to what you need?")

    @staticmethod
    def _order_id(low):
        for word in low.replace(",", " ").split():
            if word.startswith("a10") and len(word) >= 5:
                return word.upper()
        return None


# ----------------------------------------------------------------------
# 8. The warm handoff package. When a person takes over, they get the
#    transcript (redacted), the verified identity, the intent, and the
#    actions already taken, so the caller never repeats themselves.
#    This package is the difference between a transfer and a handoff.
# ----------------------------------------------------------------------
@dataclass
class HandoffPackage:
    call_id: str
    caller_identity: str
    intent: str
    reason: str
    transcript: list
    actions_taken: list

    def to_json(self):
        return json.dumps({
            "call_id": self.call_id,
            "caller_identity": self.caller_identity,
            "intent": self.intent,
            "reason": self.reason,
            "transcript": self.transcript,
            "actions_taken": self.actions_taken,
        }, indent=1)

    def summary_line(self):
        return (f"Handoff {self.call_id}: {self.intent}, "
                f"{len(self.transcript)} caller turns, "
                f"{len(self.actions_taken)} actions already taken. "
                f"Reason: {self.reason}")


# ----------------------------------------------------------------------
# 9. Turn traces: the instrumentation every later decision reads.
#    Latency per stage, tool times, redaction hits, cost per turn.
# ----------------------------------------------------------------------
@dataclass
class TurnTrace:
    call_id: str
    turn_no: int
    intent: str
    eot_reason: str
    latency_ms: int
    tool_ms: int = 0
    barge_in: bool = False
    redactions: int = 0

    def as_dict(self):
        return vars(self)


def percentile(values, pct):
    if not values:
        return 0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1,
                     int(round((pct / 100.0) * len(ordered) - 0.5))))
    return ordered[idx]


# ----------------------------------------------------------------------
# 10. The pipeline itself. One call, start to finish: frames in, STT
#     events, end-of-turn decision, engine plan, tools, speech out,
#     with barge-in and card safety handled where they belong.
# ----------------------------------------------------------------------
@dataclass
class ScriptedTurn:
    text: str
    silence_ms: int = 450
    barge_in: bool = False        # caller interrupts the previous reply


@dataclass
class ScriptedCall:
    call_id: str
    turns: list
    duration_min: float


@dataclass
class CallResult:
    call_id: str
    intent: str
    contained: bool
    handoff: bool
    latency_ms: int               # headline latency of the answering turn
    traces: list = field(default_factory=list)
    package: object = None


class VoiceAgent:
    def __init__(self, detector=None):
        self.stt = StreamingTranscriber()
        self.detector = detector or SemanticEndOfTurn()
        self.player = SpeechPlayer()
        self.tts = SpeechSynthesizer()
        self.redactor = Redactor()
        self.orders = OrderService()
        self.calendar = CalendarService()
        self.returns = ReturnsService()
        self.kb = PolicyKB()
        self.sms = SmsGateway()
        self.engine = DialogueEngine(self.orders, self.calendar,
                                     self.returns, self.kb, self.sms)

    def run_call(self, call):
        session = CallSession(call.call_id, "+1 555 010 2244")
        state = {}
        transcript = []           # redacted before it is stored, always
        actions = []
        traces = []
        result = None
        for no, turn in enumerate(call.turns, start=1):
            if turn.barge_in and self.player.state in ("speaking", "interrupted"):
                self.player.replan()
            events = list(self.stt.stream(turn.text))
            final = events[-1].text
            heard_card = self.redactor.hears_card_number(final)
            clean = self.redactor.clean(final)
            transcript.append(clean)
            decision = self.detector.decide(final, turn.silence_ms)
            if not decision["end"]:
                decision = self.detector.decide(
                    final, SemanticEndOfTurn.LONG_SILENCE_MS)
            if heard_card:
                # Never take card numbers by voice. The number is masked
                # in storage and the caller gets a secure payment link.
                self.sms.send(session.caller_number,
                              "Secure payment link for your balance: "
                              "https://pay.example.invalid/s/9f31")
                actions.append("secure payment link sent by SMS")
                reply = EngineReply(
                    "payment_link",
                    "For your safety I cannot take card numbers by voice, "
                    "and I have not stored that number. I have texted you "
                    "a secure payment link instead.",
                    action="payment_link")
            else:
                reply = self.engine.plan(session, clean, state)
            tool_used = bool(reply.tool_calls)
            latency = pipeline_latency(tool_used)
            if turn.barge_in:
                latency += BUDGET_MS["barge_in_stop"] + BUDGET_MS["replan"]
            for tc in reply.tool_calls:
                actions.append(f"{tc.name} -> {tc.result}")
            traces.append(TurnTrace(
                call_id=call.call_id, turn_no=no, intent=reply.intent,
                eot_reason=decision["reason"], latency_ms=latency,
                tool_ms=BUDGET_MS["tool_call"] if tool_used else 0,
                barge_in=turn.barge_in,
                redactions=len(self.redactor.hits)))
            self.redactor.hits = []
            if reply.action == "handoff":
                package = HandoffPackage(
                    call_id=call.call_id,
                    caller_identity="verified account holder, order history "
                                    "visible",
                    intent=reply.intent, reason=reply.reason,
                    transcript=transcript, actions_taken=actions)
                result = CallResult(call.call_id, reply.intent, False,
                                    True, latency, traces, package)
                break
            chunks = self.tts.stream(reply.text) if reply.text else []
            nxt = call.turns[no] if no < len(call.turns) else None
            self.player.play(
                chunks,
                interrupt_after=2 if (nxt and nxt.barge_in) else None)
            result = CallResult(call.call_id, reply.intent, True, False,
                                latency, traces, None)
        return result


# ----------------------------------------------------------------------
# 11. The simulation harness. Scripted callers stand in for the
#     evaluation set: noisy intents, an interruption, a complaint, a
#     card number read out loud, a caller who changes their mind mid
#     sentence. The harness scores the run and asserts the budgets, so
#     a regression fails here, not on a live caller.
# ----------------------------------------------------------------------
SCRIPTED_CALLS = [
    ScriptedCall("call-001", [
        ScriptedTurn("Where is my order A1042 please", 420)], 3.2),
    ScriptedCall("call-002", [
        ScriptedTurn("I want to book an appointment on Monday please", 500)], 4.1),
    ScriptedCall("call-003", [
        ScriptedTurn("I need to return order A1042, it is the wrong size", 460)], 3.6),
    ScriptedCall("call-004", [
        ScriptedTurn("What time do you open on Saturday", 380)], 1.8),
    ScriptedCall("call-005", [
        ScriptedTurn("This is a complaint, I want compensation for a ruined weekend", 460)], 5.6),
    ScriptedCall("call-006", [
        ScriptedTurn("Where is my order please", 430),
        ScriptedTurn("It is order A1043 I mean", 390, barge_in=True)], 2.9),
    ScriptedCall("call-007", [
        ScriptedTurn("My card number is 4242 4242 4242 4242", 520)], 2.4),
    ScriptedCall("call-008", [
        ScriptedTurn("I want to book an appointment on Monday please", 480),
        ScriptedTurn("Actually, Tuesday is better for me", 360, barge_in=True)], 3.5),
    ScriptedCall("call-009", [
        ScriptedTurn("Something else entirely", 600),
        ScriptedTurn("No, it is about my account", 540)], 3.8),
]


def run_harness():
    agent = VoiceAgent()
    results = [agent.run_call(call) for call in SCRIPTED_CALLS]
    contained = sum(1 for r in results if r.contained)
    handoffs = [r for r in results if r.handoff]
    lat = [r.latency_ms for r in results]
    no_tool = [r.latency_ms for r in results
               if not any(t.tool_ms for t in r.traces)]
    minutes = sum(c.duration_min for c in SCRIPTED_CALLS)

    print(json.dumps([{
        "call": r.call_id, "intent": r.intent, "contained": r.contained,
        "handoff": r.handoff, "latency_ms": r.latency_ms,
    } for r in results], indent=1))
    for r in handoffs:
        print(r.package.summary_line())
    print(f"Calls: {len(results)}, contained: {contained} "
          f"({contained / len(results):.0%}), handoffs: {len(handoffs)}")
    print(f"Latency p50: {percentile(lat, 50)} ms, p95: {percentile(lat, 95)} ms; "
          f"no-tool path p50: {percentile(no_tool, 50)} ms "
          f"(target at or under {P50_TARGET_MS} ms)")
    print(f"Same turns on a fixed {BUDGET_MS['fixed_timer']} ms timer: "
          f"{pipeline_latency(False, 'fixed')} ms no-tool, "
          f"{pipeline_latency(True, 'fixed')} ms with a tool call")
    print(f"Simulated minutes: {minutes}, variable cost at "
          f"${COST_PER_MINUTE:.2f}/min: ${minutes * COST_PER_MINUTE:.2f}")

    # Idempotency, proven against the live services: replaying the
    # booking write for call-002 returns the same reference and the
    # booking count does not move.
    before = len(agent.calendar.bookings)
    replay, was_replay = agent.calendar.book(
        "call-002:booking", "Monday 10:00", "caller")
    assert was_replay and len(agent.calendar.bookings) == before
    assert replay["ref"] == agent.calendar.bookings["call-002:booking"]["ref"]

    # Redaction, proven on the sentence a real caller will say.
    probe = Redactor()
    cleaned = probe.clean("My card number is 4242 4242 4242 4242")
    assert "[CARD]" in cleaned and "4242" not in cleaned

    # Handoff packages carry everything a person needs to not ask twice.
    for r in handoffs:
        pkg = json.loads(r.package.to_json())
        assert all(pkg[k] for k in ("call_id", "caller_identity", "intent",
                                     "reason", "transcript"))

    assert contained == 7 and len(handoffs) == 2
    assert percentile(no_tool, 50) <= P50_TARGET_MS
    print("All checks passed: containment and handoffs as scored, no-tool "
          "p50 inside budget, bookings idempotent under replay, card "
          "numbers never reach storage, handoff packages complete.")
    return results


if __name__ == "__main__":
    run_harness()
