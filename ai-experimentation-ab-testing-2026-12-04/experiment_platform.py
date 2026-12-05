"""LLM experimentation platform core: assignment, logging, guardrails, readout.

Pure standard library. Run: python3 experiment_platform.py
Simulates a two variant prompt experiment for a support copilot, assigns
users by stable hash, logs outcomes, checks guardrail metrics and prints
a readout with a two proportion z test. Deterministic, no network.
"""
from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass, field

TREATMENT_SHARE = 0.5
GUARDRAIL_MAX_ERROR_RATE = 0.02  # stop if either arm errors above 2 percent
MIN_SAMPLE = 400  # per arm before any readout is trusted


def bucket(user_id: str, experiment: str) -> float:
    digest = hashlib.sha256(f"{experiment}:{user_id}".encode()).hexdigest()
    return int(digest[:8], 16) / 0xFFFFFFFF


def assign(user_id: str, experiment: str) -> str:
    return "treatment" if bucket(user_id, experiment) < TREATMENT_SHARE else "control"


@dataclass
class Arm:
    users: int = 0
    resolved: int = 0
    errors: int = 0
    cost_cents: float = 0.0
    latency_ms: list[float] = field(default_factory=list)

    @property
    def resolution_rate(self) -> float:
        return self.resolved / self.users if self.users else 0.0

    @property
    def error_rate(self) -> float:
        return self.errors / self.users if self.users else 0.0


def z_test(a: Arm, b: Arm) -> float:
    """Two proportion z statistic for resolution rate, treatment vs control."""
    if not a.users or not b.users:
        return 0.0
    pooled = (a.resolved + b.resolved) / (a.users + b.users)
    se = math.sqrt(pooled * (1 - pooled) * (1 / a.users + 1 / b.users))
    return (a.resolution_rate - b.resolution_rate) / se if se else 0.0


def run_simulation(n_users: int = 2000, seed: int = 7) -> dict[str, Arm]:
    rng = random.Random(seed)
    arms = {"control": Arm(), "treatment": Arm()}
    for i in range(n_users):
        arm_name = assign(f"user-{i}", "copilot-prompt-v3")
        arm = arms[arm_name]
        arm.users += 1
        # Treatment prompt resolves more, costs a little more per answer.
        p_resolve = 0.46 if arm_name == "treatment" else 0.41
        if rng.random() < p_resolve:
            arm.resolved += 1
        if rng.random() < 0.008:
            arm.errors += 1
        arm.cost_cents += 1.9 if arm_name == "treatment" else 1.6
        arm.latency_ms.append(rng.gauss(820 if arm_name == "treatment" else 760, 90))
    return arms


def readout(arms: dict[str, Arm]) -> dict:
    c, t = arms["control"], arms["treatment"]
    guardrail_ok = all(a.error_rate <= GUARDRAIL_MAX_ERROR_RATE for a in arms.values())
    enough = all(a.users >= MIN_SAMPLE for a in arms.values())
    z = z_test(t, c)
    decision = "ship" if guardrail_ok and enough and z > 1.96 else "keep running"
    return {
        "control_rate": round(c.resolution_rate, 4),
        "treatment_rate": round(t.resolution_rate, 4),
        "lift_points": round((t.resolution_rate - c.resolution_rate) * 100, 2),
        "z": round(z, 2),
        "guardrail_ok": guardrail_ok,
        "enough_sample": enough,
        "cost_per_resolution_control_cents": round(c.cost_cents / max(c.resolved, 1), 2),
        "cost_per_resolution_treatment_cents": round(t.cost_cents / max(t.resolved, 1), 2),
        "decision": decision,
    }


def main() -> None:
    arms = run_simulation()
    result = readout(arms)
    for key, value in result.items():
        print(f"{key}: {value}")
    assert result["guardrail_ok"] is True
    assert result["enough_sample"] is True
    assert result["treatment_rate"] > result["control_rate"]
    assert assign("user-1", "exp-a") == assign("user-1", "exp-a"), "assignment must be stable"
    print("all checks passed")


if __name__ == "__main__":
    main()
