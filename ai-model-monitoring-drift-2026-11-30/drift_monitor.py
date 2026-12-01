"""Production model monitoring: PSI drift, prediction drift and data quality.
Run: python3 drift_monitor.py  (standard library only, asserts its results)

Reads a reference window (what the model was validated on) and a current
window (live traffic), then reports per feature Population Stability Index
(PSI), prediction distribution shift, missing rate change, and an alert
level per feature. Thresholds: PSI under 0.10 stable, 0.10 to 0.25 watch,
over 0.25 alert. These are the bands documented by Evidently and widely
used in monitoring practice.
"""
import math
from collections import Counter

STABLE, WATCH, ALERT = 0.10, 0.25, 0.25


def psi(reference, current, bins=5):
    """Population Stability Index between two numeric samples."""
    lo = min(min(reference), min(current))
    hi = max(max(reference), max(current))
    if hi == lo:
        return 0.0
    width = (hi - lo) / bins

    def shares(sample):
        counts = [0] * bins
        for v in sample:
            idx = min(bins - 1, int((v - lo) / width))
            counts[idx] += 1
        return [max(c / len(sample), 1e-4) for c in counts]

    ref_s, cur_s = shares(reference), shares(current)
    return sum((c - r) * math.log(c / r) for r, c in zip(ref_s, cur_s))


def level(value):
    if value < STABLE:
        return "stable"
    if value < WATCH:
        return "watch"
    return "ALERT"


def missing_rate(sample):
    return sum(1 for v in sample if v is None) / max(1, len(sample))


def report(name, reference, current):
    clean_ref = [v for v in reference if v is not None]
    clean_cur = [v for v in current if v is not None]
    value = psi(clean_ref, clean_cur)
    miss_delta = missing_rate(current) - missing_rate(reference)
    print(f"{name}: PSI {value:.3f} -> {level(value)}, "
          f"missing rate change {miss_delta:+.2f}")
    return value, level(value)


if __name__ == "__main__":
    # Reference: a stable week. Current: income shifted up, age stable,
    # session length drifted after a product change.
    reference_income = [30, 35, 40, 45, 50, 55, 60, 65, 70, 75] * 10
    current_income = [38, 43, 48, 53, 58, 63, 68, 73, 78, 83] * 10
    reference_age = [22, 28, 34, 40, 46, 52, 58, 64] * 12
    current_age = [23, 29, 35, 41, 47, 53, 59, 65] * 12
    reference_session = [2, 3, 4, 5, 6, 7, 8] * 14
    current_session = [3, 4, 5, 6, 7, 8, 9] * 14

    inc_v, inc_l = report("income_k", reference_income, current_income)
    age_v, age_l = report("age", reference_age, current_age)
    ses_v, ses_l = report("session_min", reference_session, current_session)

    assert age_l == "stable", (age_v, age_l)
    assert ses_l == "watch", (ses_v, ses_l)
    assert inc_v > age_v  # the shifted feature must score higher drift

    preds_ref = Counter({"buy": 20, "browse": 80})
    preds_cur = Counter({"buy": 34, "browse": 66})
    shift = abs(preds_cur["buy"] / 100 - preds_ref["buy"] / 100)
    print(f"prediction drift: buy share 0.20 -> 0.34, shift {shift:.2f} -> "
          f"{'ALERT' if shift > 0.10 else 'stable'}")
    assert shift > 0.10
    print("All checks passed.")
