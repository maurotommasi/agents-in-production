"""Demo for the multi-agent orchestrator. Run: python3 run_demo.py

Four runs, each proving one claim the guide makes:
run-1 a four step pipeline completes in order.
run-2 a flaky step fails once, waits, retries and succeeds.
run-3 two independent branches become ready together and the
      priority queue runs the lower priority number first.
run-4 a run that would cross the budget cap stops cleanly.
Then self-checks prove the give-up path and the validation gate.
"""
from orchestrator import (WORKERS, execute, plan, summary, validate)


def show(run):
    print(run.run_id + " summary:", summary(run))
    for tid in run.completed:
        print("  ", tid, run.tasks[tid].result)
    for e in run.events:
        print("  event", e["kind"], e["detail"])


# Workflow 1: a four step content pipeline, research, write, critique, code.
run = plan("run-1", "Produce a launch brief with a sample artifact", [
    ("research", "Market evidence for agent orchestration", 1),
    ("write", "Launch brief from the research evidence", 2),
    ("critique", "Check the brief for unsupported claims", 3),
    ("code", "Sample artifact that shows the workflow output", 4),
])
execute(run)
show(run)

# Workflow 2: a flaky critique step retries once and then succeeds.
run2 = plan("run-2", "Review a flaky supplier note", [
    ("research", "Supplier note evidence, flaky source", 1),
    ("critique", "flaky review of the supplier note", 2),
])
execute(run2)
print("run-2 summary:", summary(run2))
print(" run-2 critique attempts:", run2.tasks["run-2-t2"].attempts,
      "status:", run2.tasks["run-2-t2"].status)

# Workflow 3: branching plan. Step 1 feeds steps 2 and 3, which are
# independent of each other. Step 3 has the lower priority number,
# so it runs before step 2 even though it was planned after it.
# Step 4 joins both branches.
run3 = plan("run-3", "Brief plus a checked summary, in parallel branches", [
    ("research", "Evidence pack for the quarterly review", 1),
    ("write", "Long brief from the evidence pack", 5, (1,)),
    ("critique", "Fast check of the evidence pack", 2, (1,)),
    ("code", "Artifact joining brief and check", 3, (2, 3)),
])
execute(run3)
print("run-3 summary:", summary(run3))
print(" run-3 completion order:", run3.completed)

# Workflow 4: eight code tasks at 0.15 dollars each against the 1.00
# dollar cap. Six fit (0.90 dollars), the seventh would cross the cap,
# so the run stops with that task budget_blocked.
steps4 = [("code", "Artifact number " + str(i), i) for i in range(1, 9)]
run4 = plan("run-4", "Eight artifacts on a one dollar cap", steps4)
execute(run4)
print("run-4 summary:", summary(run4))

# Self-checks: every claim above, asserted.
assert summary(run)["spent"] == 0.4 and len(run.events) == 9
assert run.completed == ["run-1-t1", "run-1-t2", "run-1-t3", "run-1-t4"]
assert summary(run2)["spent"] == 0.13 and len(run2.events) == 8
assert run2.tasks["run-2-t2"].attempts == 2
assert run3.completed == ["run-3-t1", "run-3-t3", "run-3-t2", "run-3-t4"]
assert summary(run3)["spent"] == 0.4
assert summary(run4)["spent"] == 0.9
assert run4.tasks["run-4-t7"].status == "budget_blocked"

# Give-up path: a worker that always fails is retried up to the limit
# (1 first attempt plus 2 retries, 3 attempts in total) and then the
# run stops and hands the trail to a human.
def boom(task):
    raise RuntimeError("permanent failure for the self-check")


WORKERS["boom"] = (boom, 0.01)
run5 = plan("run-5", "Self-check the give-up path", [("boom", "x", 1)])
execute(run5)
assert run5.tasks["run-5-t1"].attempts == 3
assert run5.tasks["run-5-t1"].status == "failed"
assert run5.events[-1]["kind"] == "gave_up"

# Validation gate: good shapes pass, broken shapes are rejected.
assert validate("research", "evidence: real notes") == (True, "ok")
assert validate("research", "a draft in the wrong shape")[0] is False
assert validate("write", "")[0] is False
assert validate("code", "artifact " + "x" * 300)[0] is False
print("all self-checks passed")
