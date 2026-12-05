"""Production multi-agent orchestration system.

A supervisor plans work, a priority queue holds tasks, specialist agent
workers claim tasks, results are validated, failed tasks retry with
backoff, and every step writes an audit event. Standard library only.
Replace the worker functions with your model gateway calls in production.

What changed in this edition (the first edition claimed two things the
code did not do, and one thing it could not do):

1. Validation is real now. The first edition docstring and guide said
   results are validated, but no validation code existed. validate()
   now checks every result before it is accepted: the result must be
   a non-empty string, it must carry the prefix its worker kind
   promises, and it must stay under a length cap. A result that fails
   validation is rejected and follows the same retry path as a crash.
2. Backoff is real now. The first edition said failed tasks retry
   with backoff, but nothing waited and nothing recorded a wait.
   backoff_delay() computes the wait, execute() logs it in the retry
   event and sleeps for it. The base is small (0.1 seconds) so the
   demo stays fast; raise BACKOFF_BASE in production.
3. The priority queue uses heapq, as a priority queue should. The
   first edition imported heapq and never used it, picking tasks by
   sorting a list on every pass.
4. Plans can branch. The first edition plan() only built linear
   chains, so no two tasks were ever ready at once and the priority
   order could never change anything, although the guide claimed
   independent tasks run in priority order. A step may now carry an
   explicit depends_on list of earlier step numbers, so independent
   branches are ready together and the queue order decides.
"""
import hashlib
import heapq
import time
from dataclasses import dataclass, field

MAX_RETRIES = 2          # retries after the first attempt, so 3 attempts max
BUDGET_CAP = 1.00        # dollars per run, checked before each task runs
BACKOFF_BASE = 0.1       # seconds; delay doubles after each failed attempt
MAX_RESULT_CHARS = 200   # validation cap on one worker result


@dataclass
class Task:
    task_id: str
    kind: str
    payload: str
    priority: int = 5
    attempts: int = 0
    depends_on: tuple = ()
    status: str = "queued"
    result: str = ""


@dataclass
class Run:
    run_id: str
    tasks: dict = field(default_factory=dict)
    events: list = field(default_factory=list)
    spent: float = 0.0
    completed: list = field(default_factory=list)


def log(run, kind, detail):
    run.events.append({"ts": round(time.time(), 3), "run": run.run_id,
                       "kind": kind, "detail": detail})


def research_worker(task):
    return "evidence: " + task.payload.strip().lower()[:60]


def writer_worker(task):
    return "draft about " + task.payload.strip()[:60]


def critic_worker(task):
    if "flaky" in task.payload and task.attempts <= 1:
        raise RuntimeError("simulated transient model timeout")
    return "approved: " + task.payload.strip()[:60]


def coder_worker(task):
    digest = hashlib.sha256(task.payload.encode()).hexdigest()[:8]
    return "artifact " + digest + " for " + task.payload.strip()[:40]


WORKERS = {
    "research": (research_worker, 0.08),
    "write": (writer_worker, 0.12),
    "critique": (critic_worker, 0.05),
    "code": (coder_worker, 0.15),
}

# The shape each worker kind promises. Validation checks the promise,
# so a worker that returns the wrong shape is caught at the gate,
# not by the next task downstream.
EXPECTED_PREFIX = {
    "research": "evidence:",
    "write": "draft about",
    "critique": "approved:",
    "code": "artifact ",
}


def validate(kind, result):
    """Return (ok, reason). A result is accepted only if it is a
    non-empty string, carries the prefix its kind promises and stays
    under the length cap."""
    if not isinstance(result, str) or not result.strip():
        return False, "empty result"
    prefix = EXPECTED_PREFIX.get(kind)
    if prefix and not result.startswith(prefix):
        return False, "wrong shape, expected prefix " + prefix
    if len(result) > MAX_RESULT_CHARS:
        return False, "result too long"
    return True, "ok"


def backoff_delay(attempts):
    """Seconds to wait before the next attempt. Doubles each time:
    after attempt 1 wait BACKOFF_BASE, after attempt 2 wait double."""
    return BACKOFF_BASE * (2 ** (attempts - 1))


def plan(run_id, goal, steps):
    """Build a Run from steps. Each step is (kind, payload, priority)
    or (kind, payload, priority, depends_on), where depends_on lists
    the step numbers (1-based) that must finish first. Without an
    explicit depends_on, a step depends on the previous step, which
    keeps the first edition pipelines working unchanged."""
    run = Run(run_id=run_id)
    prev = None
    for i, step in enumerate(steps, 1):
        kind, payload, priority = step[0], step[1], step[2]
        tid = run_id + "-t" + str(i)
        if len(step) > 3:
            deps = tuple(run_id + "-t" + str(n) for n in step[3])
        else:
            deps = (prev,) if prev else ()
        run.tasks[tid] = Task(tid, kind, payload, priority, depends_on=deps)
        prev = tid
    log(run, "planned", str(len(steps)) + " tasks for goal: " + goal[:60])
    return run


def ready_tasks(run):
    done = set(run.completed)
    return [t for t in run.tasks.values()
            if t.status == "queued" and set(t.depends_on).issubset(done)]


def next_task(run):
    """Pick the next task with a heap: lowest priority number first,
    task id as the tie break so the order is deterministic."""
    ready = ready_tasks(run)
    if not ready:
        return None
    heap = [(t.priority, t.task_id, t) for t in ready]
    heapq.heapify(heap)
    return heapq.heappop(heap)[2]


def _fail_or_retry(run, task, why):
    """Shared failure path for crashes and rejected results.
    Returns True when the run should stop."""
    log(run, "failed", task.task_id + " " + why)
    if task.attempts <= MAX_RETRIES:
        task.status = "queued"
        delay = backoff_delay(task.attempts)
        log(run, "retry", task.task_id + " attempt " + str(task.attempts + 1)
            + " after backoff " + str(delay) + "s")
        time.sleep(delay)
        return False
    task.status = "failed"
    log(run, "gave_up", task.task_id)
    return True


def execute(run):
    """Run tasks in priority order until none remain or budget stops.
    The budget is checked before each task runs, never after. A failed
    attempt costs nothing in this demo, because the stand-in workers
    are local functions; a real gateway may charge for failed calls,
    so reconcile spent from the gateway bill in production."""
    while True:
        task = next_task(run)
        if task is None:
            break
        worker, cost = WORKERS[task.kind]
        if run.spent + cost > BUDGET_CAP:
            task.status = "budget_blocked"
            log(run, "budget_block", task.task_id + " would exceed cap")
            break
        task.status = "running"
        task.attempts += 1
        log(run, "claimed", task.task_id + " by " + task.kind + " worker")
        try:
            result = worker(task)
        except Exception as exc:
            if _fail_or_retry(run, task, str(exc)):
                break
            continue
        ok, reason = validate(task.kind, result)
        if not ok:
            log(run, "rejected", task.task_id + " " + reason)
            if _fail_or_retry(run, task, "invalid result: " + reason):
                break
            continue
        task.result = result
        run.spent = round(run.spent + cost, 4)
        task.status = "done"
        run.completed.append(task.task_id)
        log(run, "done", task.task_id + " cost " + str(cost))
    return run


def summary(run):
    states = {}
    for t in run.tasks.values():
        states[t.status] = states.get(t.status, 0) + 1
    return {"run": run.run_id, "states": states, "spent": run.spent,
            "events": len(run.events), "completed": list(run.completed)}
