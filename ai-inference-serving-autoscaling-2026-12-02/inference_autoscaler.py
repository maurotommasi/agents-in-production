"""Production style autoscaling decision engine for LLM inference.

Scales on queue depth (waiting requests per pod) and p95 latency, not CPU,
because a GPU pod running continuous batching can be saturated while CPU
stays low. Includes a warm minimum, a scale up cooldown step and a slower
scale down, matching the pattern in the Amazon EKS HPA and KEDA guide.

Run: python3 inference_autoscaler.py
"""
from dataclasses import dataclass

@dataclass
class Config:
    min_replicas: int = 2          # warm floor for interactive traffic
    max_replicas: int = 20
    queue_target: float = 25.0     # example target from the EKS walkthrough
    latency_slo_s: float = 5.0     # example p95 guardrail from the same guide
    max_step_up: int = 4           # pods added per decision at most
    scale_down_hold: int = 3       # quiet decisions before scaling down

@dataclass
class State:
    replicas: int = 2
    quiet: int = 0

def decide(cfg, state, queue_per_pod, p95_s):
    """Return (new_replicas, reason). Pure function, easy to unit test."""
    desired = state.replicas
    reason = "hold"
    if queue_per_pod > cfg.queue_target or p95_s > cfg.latency_slo_s:
        need = int(queue_per_pod // cfg.queue_target) + 1 if queue_per_pod > 0 else state.replicas + 1
        desired = max(state.replicas + 1, min(need, state.replicas + cfg.max_step_up))
        reason = "scale up on queue or latency"
        state.quiet = 0
    elif queue_per_pod < cfg.queue_target * 0.3 and p95_s < cfg.latency_slo_s * 0.6:
        state.quiet += 1
        if state.quiet >= cfg.scale_down_hold and state.replicas > cfg.min_replicas:
            desired = state.replicas - 1
            reason = "scale down after quiet period"
            state.quiet = 0
    else:
        state.quiet = 0
    desired = max(cfg.min_replicas, min(cfg.max_replicas, desired))
    state.replicas = desired
    return desired, reason

# Illustrative case study load: minutes of (queue per pod, p95 seconds).
LOAD = [(4, 1.2), (9, 1.8), (31, 4.9), (58, 6.4), (74, 7.1), (49, 5.6),
        (22, 3.4), (11, 2.1), (5, 1.4), (3, 1.1), (2, 1.0), (2, 0.9),
        (2, 0.9), (2, 0.8), (1, 0.8), (1, 0.8), (1, 0.7), (1, 0.7),
        (1, 0.7), (1, 0.6), (1, 0.6)]

def main():
    cfg, state = Config(), State()
    peak = 0
    for minute, (q, p95) in enumerate(LOAD, 1):
        n, reason = decide(cfg, state, q, p95)
        peak = max(peak, n)
        print(f"minute {minute:02d} queue/pod {q:5.1f} p95 {p95:4.1f}s replicas {n:2d} {reason}")
    print(f"Peak replicas {peak}, final replicas {state.replicas}")
    assert peak >= 4, peak
    assert state.replicas == cfg.min_replicas, state.replicas
    print("All checks passed.")

if __name__ == "__main__":
    main()
