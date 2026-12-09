# How to Build a Production Durable Workflow System for Long-Running AI Agents (2026-12-08)

Checkpointing, human-in-the-loop approvals, retries, idempotency and replay: the durable layer under a long-running agent, built as an extended guide with complete runnable code.

The guide: a state store that checkpoints after every step so a crashed run resumes instead of restarting, step retries with backoff that retry only the failed step, idempotency keys so a retried charge or email never applies twice, an approval step that pauses a run and resumes on one decision, timer and signal waits recorded in the state, and a replay and audit log that shows exactly what a run did, in what order.

## Contents

- `how-to-durable-workflow-ai-agents-2026-12-08.pdf`: the extended guide. Six phase architecture with a colour per phase, a step-by-step walkthrough, the code explained twice, a data section, a vocabulary, an illustrative case study with its own numbers and costs, pitfalls and a production checklist.
- `durable_workflow.py`: the complete runnable program. Standard library only, no network needed. It models the state store, checkpointing, retries, idempotency, approval pause and resume, timer wait and replay, with counters that prove a retried charge and a duplicated email step never apply twice.

## Run the code

```bash
python3 durable_workflow.py
```

The demo runs two workflows: wf-001 is approved and completes (5 steps, 9 checkpoints, charge attempted 3 times and applied once, email sent once despite a duplicated step call, signal at 12s of a 30s timer, 25 audit events), and wf-002 is rejected and cancelled with no email sent. A crash during the approval wait and a duplicate start are both simulated and recovered.

## Sources

- Temporal, What is Durable Execution: https://docs.temporal.io/durable-execution
- Temporal, Workflow Execution overview: https://docs.temporal.io/workflow-execution
- LangChain, LangGraph Interrupts: https://docs.langchain.com/oss/javascript/langgraph/interrupts
- DBOS, Workflows tutorial: https://docs.dbos.dev/java/tutorials/workflow-tutorial

By Mauro Tommasi, Senior AI and Cloud Engineer. Follow along on LinkedIn: linkedin.com/in/maurotommasi
