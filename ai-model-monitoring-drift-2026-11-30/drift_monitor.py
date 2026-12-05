"""Production model monitoring: PSI drift, prediction drift and data quality.
Run: python3 drift_monitor.py  (standard library only, asserts its results)

Reads a reference window (what the model was validated on) and a current
window (live traffic), then reports per feature Population Stability Index
(PSI), prediction distribution shift, missing rate change, and an alert
level per feature.

The bin edges are frozen from the REFERENCE window only. That is the whole
point of a reference: live values are scored against the bins the model was
validated with, and values outside the reference range fall into the end
bins. (An earlier version of this program built its bins from the combined
reference plus live range, which let the live data move the goalposts and
understated the drift. The numbers changed when that was fixed: income PSI
is 0.277 with frozen bins, not 0.439.)

Thresholds: PSI under 0.10 stable, 0.10 to 0.25 watch, 0.25 and over alert.
These are the bands documented by Evidently and widely used in monitoring
practice. They are conventions from credit scoring, not laws of nature:
calibrate them on your own history.
"""
import math
from collections import Counter

STABLE_LIMIT = 0.10
WATCH_LIMIT = 0.25
PREDICTION_SHIFT_LIMIT = 0.10


def psi(reference, current, bins=5):
    """Population Stability Index between two numeric samples.

    Bin edges come from the reference sample only and are frozen for the
    comparison. Live values below the reference minimum or above the
    reference maximum are clamped into the first or last bin.
    """
    lo = min(reference)
    hi = max(reference)
    if hi == lo:
        return 0.0
    width = (hi - lo) / bins

    def shares(sample):
        counts = [0] * bins
        for v in sample:
            idx = int((v - lo) / width)
            idx = max(0, min(bins - 1, idx))
            counts[idx] += 1
        return [max(c / len(sample), 1e-4) for c in counts]

    ref_s, cur_s = shares(reference), shares(current)
    return sum((c - r) * math.log(c / r) for r, c in zip(ref_s, cur_s))


def level(value):
    if value < STABLE_LIMIT:
        return "stable"
    if value < WATCH_LIMIT:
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


def prediction_shift(reference_counts, current_counts, label):
    """Absolute change in one class share, using each window's own total."""
    ref_total = sum(reference_counts.values())
    cur_total = sum(current_counts.values())
    ref_share = reference_counts[label] / ref_total
    cur_share = current_counts[label] / cur_total
    return ref_share, cur_share, abs(cur_share - ref_share)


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
    assert inc_l == "ALERT", (inc_v, inc_l)
    assert inc_v > age_v  # the shifted feature must score higher drift
    assert abs(inc_v - 0.277) < 0.001, inc_v
    assert abs(ses_v - 0.157) < 0.001, ses_v
    assert age_v == 0.0, age_v

    preds_ref = Counter({"buy": 20, "browse": 80})
    preds_cur = Counter({"buy": 34, "browse": 66})
    ref_share, cur_share, shift = prediction_shift(preds_ref, preds_cur, "buy")
    print(f"prediction drift: buy share {ref_share:.2f} -> {cur_share:.2f}, "
          f"shift {shift:.2f} -> "
          f"{'ALERT' if shift > PREDICTION_SHIFT_LIMIT else 'stable'}")
    assert shift > PREDICTION_SHIFT_LIMIT
    print("All checks passed.")
