#!/usr/bin/env python3
"""Production durable workflow system for long-running AI agents: a runnable model.

Single file, standard library only, no network. It models the system
this guide builds: a state store that checkpoints after every step,
step retries with backoff that retry only the failed step, idempotency
keys so a retried charge or email step never applies twice, a
human-in-the-loop approval step that pauses a run and resumes on a
decision, a timer and signal wait, and a replay and audit log that
shows exactly what ran, in what order, with what inputs.

Run it:
    python3 durable_workflow.py
"""
from __future__ import annotations
import copy, hashlib, json
from dataclasses import dataclass, field

# Simulated clock: backoff and timers advance this clock, never real sleep,
# so the demo is fast and deterministic.
class Clock:
    def __init__(self): self.now = 1000.0
    def advance(self, seconds): self.now += seconds

@dataclass
class AuditEvent:
    seq: int; workflow_id: str; kind: str; step: str; detail: str

@dataclass
class SideEffects:
    """The outside world. Counters prove idempotency: applied must stay 1."""
    charges_applied: int = 0
    charge_attempts: int = 0
    emails_sent: int = 0
    email_attempts: int = 0
    plans_drafted: int = 0
    validations: int = 0

class StateStore:
    """Durable store: current state, one checkpoint per step, audit log."""
    def __init__(self):
        self.states = {}        # workflow_id -> state dict
        self.checkpoints = {}   # workflow_id -> list of state snapshots
        self.audit = []         # list of AuditEvent, in order
        self.seq = 0
    def log(self, wf, kind, step, detail):
        self.seq += 1
        self.audit.append(AuditEvent(self.seq, wf, kind, step, detail))
    def save(self, state):
        wf = state["workflow_id"]
        self.states[wf] = copy.deepcopy(state)
        snap = copy.deepcopy(state)
        self.checkpoints.setdefault(wf, []).append(snap)
        self.log(wf, "checkpoint", state.get("last_step", "start"),
                 f"checkpoint {len(self.checkpoints[wf])} status={state['status']}")
    def load(self, wf):
        return copy.deepcopy(self.states[wf])
    def checkpoint_count(self, wf):
        return len(self.checkpoints.get(wf, []))

def idem_key(workflow_id, step, business_key):
    raw = f"{workflow_id}|{step}|{business_key}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]

class TransientError(Exception):
    pass

class DurableWorkflow:
    """One workflow definition: an agent expense task with money in it.

    Steps: validate, draft_plan, charge_card (idempotent, flaky),
    await_approval (human), send_email (idempotent), wait_timer, finish.
    """
    STEPS = ["validate", "draft_plan", "charge_card", "await_approval",
             "send_email", "wait_timer", "finish"]
    def __init__(self, store, effects, clock):
        self.store = store; self.fx = effects; self.clock = clock
        self.charge_failures_left = 2  # charge step fails twice, then works

    # --- step implementations (the side-effecting work) ---
    def _validate(self, state):
        self.fx.validations += 1
        if state["amount"] <= 0: raise ValueError("amount must be positive")
        return {"validated": True, "amount": state["amount"]}
    def _draft_plan(self, state):
        self.fx.plans_drafted += 1
        return {"plan": f"Pay vendor {state['vendor']} amount {state['amount']} for {state['item']}"}
    def _charge_card(self, state):
        self.fx.charge_attempts += 1
        if self.charge_failures_left > 0:
            self.charge_failures_left -= 1
            raise TransientError("payment gateway timeout (simulated)")
        self.fx.charges_applied += 1
        return {"receipt": "rcpt-001", "charged": state["amount"]}
    def _send_email(self, state):
        self.fx.email_attempts += 1
        self.fx.emails_sent += 1
        return {"emailed_to": state["requester"], "receipt": state["outputs"]["charge_card"]["receipt"]}

    # --- engine: run one step with checkpoint, retries, idempotency ---
    def run_step(self, state, step, fn, business_key, max_attempts=3):
        wf = state["workflow_id"]
        key = idem_key(wf, step, business_key)
        if key in state["completed_keys"]:
            self.store.log(wf, "idempotent_skip", step,
                           f"key {key} already applied, result reused, no side effect")
            return state["outputs"][step]
        delay = 1.0
        attempt = 0
        while True:
            attempt += 1
            try:
                result = fn(state)
                break
            except TransientError as exc:
                self.store.log(wf, "step_failed", step, f"attempt {attempt}: {exc}")
                if attempt >= max_attempts:
                    state["status"] = "FAILED"
                    state["last_step"] = step
                    self.store.save(state)
                    raise
                self.store.log(wf, "retry_backoff", step,
                               f"backing off {delay:.0f}s before attempt {attempt + 1}, only this step retries")
                self.clock.advance(delay)
                delay *= 2
        state["completed_keys"][key] = step
        state["outputs"][step] = result
        state["last_step"] = step
        state["step_attempts"][step] = attempt
        self.store.log(wf, "step_done", step, f"attempts={attempt} key={key}")
        self.store.save(state)  # checkpoint after every step
        return result

    def start(self, workflow_id, requester, vendor, amount, item):
        if workflow_id in self.store.states:
            existing = self.store.states[workflow_id]
            self.store.log(workflow_id, "duplicate_start", "start",
                           f"workflow id already exists, status={existing['status']}, no new run, no new charge")
            return existing
        state = {"workflow_id": workflow_id, "requester": requester, "vendor": vendor,
                 "amount": amount, "item": item, "status": "RUNNING", "last_step": "start",
                 "outputs": {}, "completed_keys": {}, "step_attempts": {},
                 "approval": None, "signal": None, "timer_waited": 0.0}
        self.store.log(workflow_id, "started", "start", f"requester={requester} amount={amount}")
        self.store.save(state)
        return self._advance(state)

    def _advance(self, state):
        # validate and draft run every time; charge and later steps are
        # skipped by idempotency / completion checks when resuming.
        if "validate" not in state["outputs"]:
            self.run_step(state, "validate", self._validate, "validate-v1")
        if "draft_plan" not in state["outputs"]:
            self.run_step(state, "draft_plan", self._draft_plan, "plan-v1")
        if "charge_card" not in state["outputs"]:
            self.run_step(state, "charge_card", self._charge_card, f"charge-{state['vendor']}-{state['amount']}")
        if state["approval"] is None:
            state["status"] = "WAITING_APPROVAL"
            state["last_step"] = "await_approval"
            self.store.log(state["workflow_id"], "paused", "await_approval",
                           "waiting for a human decision, state checkpointed, process can stop here")
            self.store.save(state)
            return state
        return self._after_approval(state)

    def resume_with_decision(self, workflow_id, decision):
        state = self.store.load(workflow_id)
        if state["status"] != "WAITING_APPROVAL":
            self.store.log(workflow_id, "resume_ignored", "await_approval",
                           f"status is {state['status']}, decision not applied twice")
            return state
        state["approval"] = decision
        state["last_step"] = "await_approval"
        self.store.log(workflow_id, "approval_received", "await_approval", f"decision={decision}")
        if decision != "approved":
            state["status"] = "CANCELLED"
            self.store.save(state)
            return state
        state["status"] = "RUNNING"
        self.store.save(state)
        return self._after_approval(state)

    def _after_approval(self, state):
        if "send_email" not in state["outputs"]:
            self.run_step(state, "send_email", self._send_email, f"email-{state['requester']}-rcpt")
        # Duplicate delivery of the same email step, as a retry or a replay
        # of the caller would cause: the idempotency key blocks it.
        self.run_step(state, "send_email", self._send_email, f"email-{state['requester']}-rcpt")
        if "wait_timer" not in state["outputs"]:
            waited = self.wait_for_signal(state, timeout=30.0, signal_in=12.0)
            state["outputs"]["wait_timer"] = {"waited_seconds": waited, "signal": "vendor_confirmed"}
            state["timer_waited"] = waited
            state["last_step"] = "wait_timer"
            self.store.log(state["workflow_id"], "step_done", "wait_timer",
                           f"signal arrived after {waited:.0f}s of a 30s timer")
            self.store.save(state)
        state["status"] = "COMPLETED"
        state["last_step"] = "finish"
        self.store.log(state["workflow_id"], "completed", "finish",
                       f"receipt={state['outputs']['charge_card']['receipt']}")
        self.store.save(state)
        return state

    def wait_for_signal(self, state, timeout, signal_in):
        """Timer wait: advance the simulated clock to the earlier of the
        signal arrival and the timeout. Durable in a real system: the
        timer itself is checkpointed, so a crash does not lose the wait."""
        waited = min(timeout, signal_in)
        self.clock.advance(waited)
        state["signal"] = "vendor_confirmed"
        return waited

    def simulate_crash_and_resume(self, workflow_id):
        """Drop in-memory state, reload the last checkpoint, and continue.
        Completed steps are not re-run: their outputs are in the checkpoint."""
        state = self.store.load(workflow_id)
        done = sorted(state["outputs"].keys())
        self.store.log(workflow_id, "crash_recovered", state["last_step"],
                       f"reloaded checkpoint {self.store.checkpoint_count(workflow_id)}, completed steps kept: {', '.join(done)}")
        return state

def replay(store, workflow_id):
    """Replay the audit log for one workflow: rebuild the step order and
    the final outputs from checkpoints, without running any side effect."""
    events = [e for e in store.audit if e.workflow_id == workflow_id]
    steps_done = [e.step for e in events if e.kind == "step_done"]
    final = store.checkpoints[workflow_id][-1]
    return {"events": len(events), "steps_done": steps_done,
            "final_status": final["status"], "outputs": sorted(final["outputs"].keys())}

def demo():
    print("=== Durable workflow system for long-running AI agents demo ===")
    print("checkpoint after every step, retry only the failed step, idempotency keys on money and email")
    store = StateStore(); fx = SideEffects(); clock = Clock()
    wf = DurableWorkflow(store, fx, clock)

    print("\n--- Workflow wf-001: run, pause for approval, resume ---")
    st = wf.start("wf-001", "ana@example.com", "CloudHost", 240, "gpu hours")
    print(f"after start: status={st['status']} (paused for a human, checkpointed)")
    print(f"checkpoints so far: {store.checkpoint_count('wf-001')}, charge attempts: {fx.charge_attempts}, charges applied: {fx.charges_applied}")
    st = wf.simulate_crash_and_resume("wf-001")
    print(f"crash simulated while waiting: recovered from checkpoint, status={st['status']}, completed steps kept, no step re-ran")
    st = wf.resume_with_decision("wf-001", "approved")
    print(f"after approval: status={st['status']}")
    print(f"charge step attempts: {st['step_attempts'].get('charge_card')} (2 failures, backoff 1s then 2s, only that step retried)")
    print(f"charges applied: {fx.charges_applied}, charge attempts: {fx.charge_attempts}")
    print(f"emails sent: {fx.emails_sent}, email attempts: {fx.email_attempts} (duplicate email step blocked by its idempotency key)")
    print(f"timer wait: signal arrived after {st['timer_waited']:.0f}s of a 30s timer")
    print(f"checkpoints for wf-001: {store.checkpoint_count('wf-001')}")

    print("\n--- Duplicate start with the same workflow id ---")
    before = fx.charges_applied
    wf.start("wf-001", "ana@example.com", "CloudHost", 240, "gpu hours")
    print(f"charges applied before duplicate start: {before}, after: {fx.charges_applied} (no double charge)")

    print("\n--- Workflow wf-002: approval rejected ---")
    wf2 = DurableWorkflow(store, fx, clock); wf2.charge_failures_left = 0
    st2 = wf2.start("wf-002", "ben@example.com", "DataCo", 90, "dataset licence")
    print(f"after start: status={st2['status']}")
    st2 = wf2.resume_with_decision("wf-002", "rejected")
    print(f"after rejection: status={st2['status']} (no email sent for a rejected run, emails sent total stays {fx.emails_sent})")

    print("\n--- Replay and audit ---")
    rep = replay(store, "wf-001")
    print(f"wf-001 audit events: {rep['events']}")
    print(f"steps completed in order: {', '.join(rep['steps_done'])}")
    print(f"replay final status: {rep['final_status']}, outputs: {', '.join(rep['outputs'])}")
    print(f"replay ran no side effects: charges applied still {fx.charges_applied}, emails sent still {fx.emails_sent}")
    print(f"total audit events across both workflows: {len(store.audit)}")
    print(f"total checkpoints: wf-001 {store.checkpoint_count('wf-001')}, wf-002 {store.checkpoint_count('wf-002')}")
    print(f"simulated clock at end: {clock.now:.0f} (started 1000, backoff and timer waits advanced it)")
    print("\nDemo finished: checkpointing, retries, idempotency, approval pause and resume, timer wait, replay all behaved.")

if __name__ == "__main__":
    demo()
