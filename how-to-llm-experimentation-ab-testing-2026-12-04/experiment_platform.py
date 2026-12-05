"""LLM experimentation platform core: config, assignment, logging,
guardrails, readout and the ship decision.

Pure standard library. Run: python3 experiment_platform.py
Simulates a two variant prompt experiment for a support copilot. Users
are assigned by a stable hash, every interaction is appended to an
event log, a guardrail checker can stop an arm on its own, and the
readout reports rates, a two proportion z test, cost per resolution
and the sample size still needed. Deterministic, no network.
"""
from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ExperimentConfig:
    """Everything about an experiment, written down before launch."""

    name: str = "copilot-prompt-v3"
    treatment_share: float = 0.5
    primary_metric: str = "resolution_rate"
    guardrail_max_error_rate: float = 0.02  # stop an arm above 2 percent errors
    min_sample: int = 400  # per arm before any readout is trusted
    owner: str = "support platform team"


CONFIG = ExperimentConfig()


def bucket(user_id: str, experiment: str) -> float:
    """Stable bucket in [0, 1) from the hash of experiment and user id."""
    digest = hashlib.sha256(f"{experiment}:{user_id}".encode()).hexdigest()
    return int(digest[:8], 16) / 0xFFFFFFFF


def assign(user_id: str, experiment: str, share: float = CONFIG.treatment_share) -> str:
    """The same user always lands in the same arm for one experiment."""
    return "treatment" if bucket(user_id, experiment) < share else "control"


@dataclass
class Event:
    """One logged interaction. The log is the only source of truth."""

    user_id: str
    arm: str
    resolved: bool
    error: bool
    cost_cents: float
    latency_ms: float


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

    @property
    def p95_latency_ms(self) -> float:
        if not self.latency_ms:
            return 0.0
        ordered = sorted(self.latency_ms)
        return ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]


def summarise(events: list[Event]) -> dict[str, Arm]:
    """Fold the event log into per arm counters. Nothing else counts."""
    arms = {"control": Arm(), "treatment": Arm()}
    for ev in events:
        arm = arms[ev.arm]
        arm.users += 1
        arm.resolved += 1 if ev.resolved else 0
        arm.errors += 1 if ev.error else 0
        arm.cost_cents += ev.cost_cents
        arm.latency_ms.append(ev.latency_ms)
    return arms


def check_guardrails(arms: dict[str, Arm], config: ExperimentConfig = CONFIG) -> dict[str, bool]:
    """One entry per arm: True while the arm may keep receiving traffic.

    In production the serving layer reads this map on every check cycle
    and routes a stopped arm's share back to control. The log is kept
    either way, so a stopped arm can still be analysed afterwards.
    """
    return {
        name: arm.error_rate <= config.guardrail_max_error_rate
        for name, arm in arms.items()
    }


def z_test(a: Arm, b: Arm) -> float:
    """Two proportion z statistic for resolution rate, treatment vs control."""
    if not a.users or not b.users:
        return 0.0
    pooled = (a.resolved + b.resolved) / (a.users + b.users)
    se = math.sqrt(pooled * (1 - pooled) * (1 / a.users + 1 / b.users))
    return (a.resolution_rate - b.resolution_rate) / se if se else 0.0


def required_sample_per_arm(p_control: float, p_treatment: float) -> int:
    """Users per arm for 80 percent power at the 5 percent level.

    Standard two proportion formula with z values 1.96 (significance)
    and 0.84 (power). Planning tool only: it sizes a run before launch
    and, fed with the observed rates, estimates how far a run still
    has to go before its readout can settle the question.
    """
    diff = abs(p_treatment - p_control)
    if diff == 0:
        return 0
    var = p_control * (1 - p_control) + p_treatment * (1 - p_treatment)
    return math.ceil(((1.96 + 0.84) ** 2) * var / (diff * diff))


def run_simulation(n_users: int = 2000, seed: int = 7,
                   config: ExperimentConfig = CONFIG) -> list[Event]:
    """Simulate traffic and return the event log, one event per user."""
    rng = random.Random(seed)
    events: list[Event] = []
    for i in range(n_users):
        user_id = f"user-{i}"
        arm_name = assign(user_id, config.name, config.treatment_share)
        # Treatment prompt resolves more, costs a little more per answer.
        p_resolve = 0.46 if arm_name == "treatment" else 0.41
        resolved = rng.random() < p_resolve
        error = rng.random() < 0.008
        cost = 1.9 if arm_name == "treatment" else 1.6
        latency = rng.gauss(820 if arm_name == "treatment" else 760, 90)
        events.append(Event(user_id, arm_name, resolved, error, cost, latency))
    return events


def readout(arms: dict[str, Arm], config: ExperimentConfig = CONFIG) -> dict:
    c, t = arms["control"], arms["treatment"]
    guardrails = check_guardrails(arms, config)
    guardrail_ok = all(guardrails.values())
    enough = all(a.users >= config.min_sample for a in arms.values())
    z = z_test(t, c)
    decision = "ship" if guardrail_ok and enough and z > 1.96 else "keep running"
    return {
        "users_control": c.users,
        "users_treatment": t.users,
        "events_logged": c.users + t.users,
        "control_rate": round(c.resolution_rate, 4),
        "treatment_rate": round(t.resolution_rate, 4),
        "lift_points": round((t.resolution_rate - c.resolution_rate) * 100, 2),
        "z": round(z, 2),
        "control_error_rate": round(c.error_rate, 4),
        "treatment_error_rate": round(t.error_rate, 4),
        "guardrail_ok": guardrail_ok,
        "enough_sample": enough,
        "cost_per_resolution_control_cents": round(c.cost_cents / max(c.resolved, 1), 2),
        "cost_per_resolution_treatment_cents": round(t.cost_cents / max(t.resolved, 1), 2),
        "p95_latency_control_ms": round(c.p95_latency_ms),
        "p95_latency_treatment_ms": round(t.p95_latency_ms),
        "required_per_arm_at_observed_rates": required_sample_per_arm(
            c.resolution_rate, t.resolution_rate),
        "decision": decision,
    }


def main() -> None:
    events = run_simulation()
    arms = summarise(events)
    result = readout(arms)
    for key, value in result.items():
        print(f"{key}: {value}")
    assert result["guardrail_ok"] is True
    assert result["enough_sample"] is True
    assert result["events_logged"] == 2000
    assert result["treatment_rate"] > result["control_rate"]
    assert result["decision"] == "keep running", "z of 1.58 must not ship"
    assert assign("user-1", "exp-a") == assign("user-1", "exp-a"), "assignment must be stable"
    # Guardrail checker must stop a bad arm on its own.
    bad = {"control": Arm(users=100, resolved=40, errors=0), "treatment": Arm(users=100, resolved=50, errors=9)}
    assert check_guardrails(bad) == {"control": True, "treatment": False}
    print("all checks passed")


if __name__ == "__main__":
    main()
