# How to Build a Production Multi-Agent Orchestration System, code, 2026-11-25

Complete runnable code, Python standard library only. Supervisor planner, priority queue on heapq with dependencies (chains and branches), specialist workers, validation gate on every result, budget cap checked before work, retry with backoff and a limit, and an audit event for every decision.

Run: python3 run_demo.py

Verified runs: run-1 completes all 4 tasks (research, write, critique, code), spends $0.40 against the $1.00 cap, writes 9 audit events. Run-2 flaky critique step fails once, waits with backoff, retries, succeeds on attempt 2, spends $0.13, writes 8 audit events. Run-3 branching plan completes in priority order t1, t3, t2, t4 and spends $0.40. Run-4 stops at $0.90 with the seventh of eight code tasks budget_blocked. Self-checks then prove the give-up path (3 attempts, gave_up) and the validation gate. All self-checks pass.
