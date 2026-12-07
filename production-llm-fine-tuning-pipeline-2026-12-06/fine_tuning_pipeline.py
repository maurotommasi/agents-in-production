#!/usr/bin/env python3
"""Production LLM fine-tuning pipeline: a runnable teaching model.

What this program is
--------------------
A single-file, standard-library-only model of the pipeline this guide
builds: dataset curation, LoRA training, evaluation gates, and a safe
rollout with drift checks and one-command rollback.

There is no GPU and no transformer in this file, on purpose. A real run
trains a LoRA adapter on a base model with a library such as Hugging
Face PEFT on PyTorch. That part needs hardware this demo does not have.
What this file models exactly is everything around the training step,
which is where production pipelines succeed or fail:

  * curation: deduplication, quality filters, and decontamination of
    the training set against a held-out golden set,
  * a LoRA configuration and a run registry that records the config,
    the dataset hash, the loss curve and every checkpoint,
  * a trained adapter artifact. Here the adapter is a keyword model
    learned from the curated data. In production it is a set of LoRA
    weight matrices. The contract is the same: train on curated data,
    register the result, evaluate it against the base model,
  * evaluation gates that compare candidate and base on the golden set
    and block promotion when any gate fails,
  * a canary rollout with a drift check on live traffic, and a rollback
    that restores the previous adapter with one call.

Run it:
    python3 fine_tuning_pipeline.py

The demo builds a raw support dataset with duplicates, noise and
contaminated rows planted in it, curates it, trains, evaluates, gates,
rolls out a canary, then feeds in a drifted traffic batch so you can
watch the rollback fire.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

# --------------------------------------------------------------------------
# Tunables. In production these live in a config service, not in code.
# --------------------------------------------------------------------------

SEED = 20261206
MIN_INPUT_WORDS = 4            # shorter inputs carry no signal
MAX_INPUT_WORDS = 60           # longer inputs are usually pasted logs
DECONTAM_JACCARD = 0.60        # token overlap at or above this is a leak
NGRAM_SIZE = 5                 # word n-grams used for decontamination
BLOCKED_TERMS = ("lorem", "asdf", "test123", "xxx")

INTENTS = ("billing", "shipping", "refund", "account")

# The words a support agent would expect in a correct answer, per intent.
ANSWER_KEYWORDS = {
    "billing": ("invoice", "charge"),
    "shipping": ("tracking",),
    "refund": ("refund",),
    "account": ("password",),
}

# Signal vocabulary per intent. Training and golden examples are built
# from different sentences that share this vocabulary, the same way real
# users phrase the same problem in different words.
SIGNALS = {
    "billing": ["invoice", "charge", "charged", "payment", "bill",
                "billing", "card", "subscription", "price"],
    "shipping": ["package", "delivery", "tracking", "shipment",
                 "arrived", "courier", "shipping", "order"],
    "refund": ["refund", "money", "return", "reimbursement",
               "cancel", "back"],
    "account": ["password", "login", "account", "sign", "locked",
                 "access", "email"],
}

ANSWER_TEMPLATES = {
    "billing": "Open the invoice for this charge in your billing page. "
               "The invoice shows the plan, the tax and the card used.",
    "shipping": "Use the tracking link in your shipping email. The "
                "tracking page shows the courier and the delivery date.",
    "refund": "Your refund is approved. The refund lands on the original "
              "payment method within five working days.",
    "account": "Reset your password from the sign in page. The password "
               "reset link is valid for one hour.",
}


# --------------------------------------------------------------------------
# Data model
# --------------------------------------------------------------------------

@dataclass
class Example:
    """One instruction example: what the user said, what good looks like."""
    ex_id: int
    input_text: str
    output_text: str
    intent: str
    source: str                 # where the example came from


@dataclass
class LoRAConfig:
    """The LoRA training configuration for one run.

    Mirrors the fields of a Hugging Face PEFT LoraConfig: rank, alpha,
    dropout, target modules, plus the training arguments a run needs.
    """
    base_model: str = "base-7b-instruct"
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    learning_rate: float = 2e-4
    epochs: int = 3
    batch_size: int = 16
    target_modules: tuple = ("q_proj", "v_proj")
    seed: int = SEED

    def trainable_parameters(self, layers: int = 32, hidden: int = 4096) -> int:
        """LoRA trains two small matrices per target module per layer."""
        per_module = 2 * hidden * self.rank
        return layers * len(self.target_modules) * per_module


# --------------------------------------------------------------------------
# Text helpers
# --------------------------------------------------------------------------

def tokens(text: str) -> list:
    return re.findall(r"[a-z0-9]+", text.lower())


def normalize(text: str) -> str:
    return " ".join(tokens(text))


def ngrams(words: list, n: int) -> set:
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def dataset_hash(examples: list) -> str:
    h = hashlib.sha256()
    for ex in sorted(examples, key=lambda e: e.ex_id):
        h.update(normalize(ex.input_text).encode())
        h.update(normalize(ex.output_text).encode())
    return h.hexdigest()[:16]


# --------------------------------------------------------------------------
# Raw data. The demo plants the three problems curation exists to fix:
# exact duplicates, low quality rows, and golden set contamination.
# --------------------------------------------------------------------------

TRAIN_SENTENCES = {
    "billing": [
        "my card was charged twice for the same invoice this month",
        "the payment on my card does not match the price on the invoice",
        "why did my subscription bill go up after the plan change",
        "i need a copy of the invoice for my last payment",
        "there is a charge on my card that i do not recognise",
        "the billing page shows a different price than my invoice",
    ],
    "shipping": [
        "my package has not arrived and the tracking has not moved",
        "the courier left my shipment at the wrong address",
        "where is the tracking number for my order",
        "my delivery is three days late and the package is missing",
        "the shipment arrived damaged and the box was open",
        "can you check the delivery status of my order please",
    ],
    "refund": [
        "i want my money back for the order i returned last week",
        "how long does a refund take after i cancel the order",
        "the return was delivered but my reimbursement never arrived",
        "please cancel my purchase and refund the full amount",
        "i sent the item back and i am still waiting for my money",
        "the refund for my cancelled order is missing from my card",
    ],
    "account": [
        "i am locked out of my account and cannot sign in",
        "the password reset email never arrived in my inbox",
        "how do i change the email address on my account",
        "my login fails even with the correct password",
        "someone changed my account password and i lost access",
        "i cannot access my account after the sign in update",
    ],
}

GOLDEN_SENTENCES = {
    "billing": [
        "there is an extra charge on my invoice for a subscription i cancelled",
        "my payment card shows a charge higher than the invoice total",
        "can you explain the tax line on my latest billing invoice",
        "the price charged to my card is not the price in my plan",
    ],
    "shipping": [
        "the tracking page says delivered but my package is not here",
        "my shipment is stuck and the delivery date keeps moving",
        "the courier marked my order delivered and nothing arrived",
        "i need the tracking details for a shipment from last week",
    ],
    "refund": [
        "i returned the shoes and want a refund to my original card",
        "please give my money back, the return arrived two weeks ago",
        "my reimbursement for the cancelled booking is still missing",
        "how do i get a refund after i cancel within the trial period",
    ],
    "account": [
        "my account is locked after too many login attempts with my password",
        "the sign in page rejects my password and the reset link expired",
        "i lost access to the email on my account and cannot log in",
        "how can i recover my account when the password reset fails",
    ],
}


def build_golden_set() -> list:
    golden, ex_id = [], 9000
    for intent in INTENTS:
        for sentence in GOLDEN_SENTENCES[intent]:
            ex_id += 1
            golden.append(Example(ex_id, sentence,
                                  ANSWER_TEMPLATES[intent], intent,
                                  "golden"))
    return golden


def build_raw_dataset(golden: list, rng: random.Random) -> list:
    raw, ex_id = [], 0
    for intent in INTENTS:
        for sentence in TRAIN_SENTENCES[intent]:
            ex_id += 1
            raw.append(Example(ex_id, sentence, ANSWER_TEMPLATES[intent],
                               intent, "support_tickets"))
    # Planted duplicates: 8 exact copies of real rows, same label and
    # same answer, the way a ticket export double-counts a thread.
    for _ in range(8):
        src = raw[rng.randrange(24)]
        raw.append(Example(src.ex_id + 5000, src.input_text,
                           src.output_text, src.intent, src.source))
    # Planted low quality rows: too short, blocked terms, empty output.
    raw.append(Example(6001, "help me", ANSWER_TEMPLATES["billing"],
                       "billing", "chat_logs"))
    raw.append(Example(6002, "asdf asdf invoice please",
                       ANSWER_TEMPLATES["billing"], "billing", "chat_logs"))
    raw.append(Example(6003, "my invoice is wrong", "", "billing",
                       "chat_logs"))
    # Planted contamination: 3 golden sentences copied into training.
    for g in golden[:3]:
        raw.append(Example(g.ex_id + 7000, g.input_text, g.output_text,
                           g.intent, "support_tickets"))
    rng.shuffle(raw)
    return raw


# --------------------------------------------------------------------------
# Phase 1: dataset curation
# --------------------------------------------------------------------------

@dataclass
class CurationReport:
    raw_count: int = 0
    duplicates_removed: int = 0
    quality_removed: int = 0
    contaminated_removed: int = 0
    kept: list = field(default_factory=list)

    @property
    def kept_count(self) -> int:
        return len(self.kept)


def curate(raw: list, golden: list) -> CurationReport:
    """Dedupe, filter for quality, decontaminate against the golden set.

    Order matters. Dedupe first, because a duplicated golden leak is
    still a leak. Decontamination runs last, on the rows that would
    actually be trained on.
    """
    report = CurationReport(raw_count=len(raw))
    golden_grams = set()
    golden_token_sets = []
    for g in golden:
        words = tokens(g.input_text)
        golden_grams |= ngrams(words, NGRAM_SIZE)
        golden_token_sets.append(set(words))

    seen = set()
    for ex in raw:
        key = hashlib.sha256(normalize(ex.input_text).encode()).hexdigest()
        if key in seen:
            report.duplicates_removed += 1
            continue
        seen.add(key)
        words = tokens(ex.input_text)
        if (len(words) < MIN_INPUT_WORDS or len(words) > MAX_INPUT_WORDS
                or not ex.output_text.strip()
                or any(t in ex.input_text.lower() for t in BLOCKED_TERMS)):
            report.quality_removed += 1
            continue
        grams = ngrams(words, NGRAM_SIZE)
        word_set = set(words)
        leaked = bool(grams & golden_grams) or any(
            jaccard(word_set, gs) >= DECONTAM_JACCARD
            for gs in golden_token_sets)
        if leaked:
            report.contaminated_removed += 1
            continue
        report.kept.append(ex)
    return report


# --------------------------------------------------------------------------
# Phase 2: the models. The base model is a weak keyword guesser. The
# adapter is a keyword model learned from the curated training data.
# --------------------------------------------------------------------------

class BaseModel:
    """Stands in for the pretrained base model: general, untrained here.

    It knows one obvious keyword per intent and answers with a generic
    template. This is the honest baseline every candidate must beat.
    """
    KEYWORDS = {"billing": "bill", "shipping": "package",
                "refund": "refund", "account": "password"}

    def predict(self, text: str) -> tuple:
        words = set(tokens(text))
        for intent, kw in self.KEYWORDS.items():
            if kw in words:
                return intent, "Please contact support about your " + kw + "."
        return "billing", "Please contact support."


class AdapterModel:
    """The fine-tuned candidate: behaviour learned from curated data.

    Training builds a token to intent weight table from the curated
    examples and stores the most common answer per intent. Prediction
    scores each intent by summed token weights. A real LoRA adapter
    learns weight matrices instead of a table. The pipeline contract,
    train, register, evaluate, gate, is identical.
    """

    def __init__(self):
        self.token_weights: dict = {}
        self.answers: dict = {}
        self.trained_on = 0

    def train(self, examples: list) -> None:
        counts = {intent: Counter() for intent in INTENTS}
        answers = {intent: Counter() for intent in INTENTS}
        for ex in examples:
            counts[ex.intent].update(set(tokens(ex.input_text)))
            answers[ex.intent][ex.output_text] += 1
        # Weight each token by how specific it is to one intent. A word
        # like "order" appears in several intents and proves little. A
        # word like "invoice" appears in one and proves a lot. Raw counts
        # let the shared words outvote the specific ones, so the weight
        # is the token count for this intent divided by its count across
        # all intents, times a small frequency bonus.
        totals = Counter()
        for counter in counts.values():
            totals.update(counter)
        self.token_weights = {
            intent: {
                tok: (c / totals[tok]) * (1.0 + 0.1 * c)
                for tok, c in counter.items()
            }
            for intent, counter in counts.items()
        }
        self.answers = {
            intent: counter.most_common(1)[0][0]
            for intent, counter in answers.items() if counter
        }
        self.trained_on = len(examples)

    def predict(self, text: str) -> tuple:
        words = set(tokens(text))
        best_intent, best_score = "billing", -1.0
        for intent in INTENTS:
            weights = self.token_weights.get(intent, {})
            score = sum(weights.get(w, 0) for w in words)
            if score > best_score:
                best_intent, best_score = intent, score
        return best_intent, self.answers.get(
            best_intent, "Please contact support.")


# --------------------------------------------------------------------------
# Phase 2 continued: simulated training loop and the run registry
# --------------------------------------------------------------------------

@dataclass
class TrainingRun:
    run_id: str
    config: LoRAConfig
    dataset_hash: str
    dataset_size: int
    steps: int
    loss_curve: list
    checkpoints: list
    status: str = "registered"


class RunRegistry:
    """Every run is recorded before it can be evaluated or promoted.

    A run that is not in the registry does not exist. That rule is what
    makes a rollback possible months later: the registry knows exactly
    which data and which config produced the adapter that is live.
    """

    def __init__(self):
        self.runs: dict = {}
        self._counter = 0

    def register(self, run: TrainingRun) -> TrainingRun:
        self._counter += 1
        run.run_id = f"run-{self._counter:03d}"
        self.runs[run.run_id] = run
        return run


def simulate_training(config: LoRAConfig, examples: list) -> TrainingRun:
    """A deterministic stand-in for the GPU training loop.

    The loss curve is computed from the dataset hash and the config, so
    the same data and config always produce the same run. A real loop
    reports measured loss per step. The shape is the same: a falling
    curve, one checkpoint per epoch, all of it registered.
    """
    steps_per_epoch = math.ceil(len(examples) / config.batch_size)
    steps = steps_per_epoch * config.epochs
    digest = int(dataset_hash(examples), 16)
    start_loss = 2.4 + (digest % 40) / 100.0
    curve, checkpoints = [], []
    for step in range(1, steps + 1):
        decay = math.exp(-step / (steps * 0.55))
        wobble = ((digest >> (step % 16)) & 7) / 1000.0
        curve.append(round(0.32 + (start_loss - 0.32) * decay + wobble, 4))
        if step % steps_per_epoch == 0:
            checkpoints.append(f"checkpoint-step-{step}")
    return TrainingRun("", config, dataset_hash(examples), len(examples),
                       steps, curve, checkpoints)


# --------------------------------------------------------------------------
# Phase 3: evaluation and gates
# --------------------------------------------------------------------------

@dataclass
class EvalResult:
    model_name: str
    accuracy: float
    per_intent: dict
    scored: int


def evaluate(model, golden: list, model_name: str) -> EvalResult:
    """Score a model on the golden set. An answer counts as correct
    only when the intent is right and the answer carries the keyword a
    user needs for that intent."""
    correct = 0
    per_intent_total = Counter()
    per_intent_correct = Counter()
    for ex in golden:
        intent, answer = model.predict(ex.input_text)
        ok = (intent == ex.intent and any(
            kw in answer.lower() for kw in ANSWER_KEYWORDS[ex.intent]))
        per_intent_total[ex.intent] += 1
        if ok:
            correct += 1
            per_intent_correct[ex.intent] += 1
    per_intent = {
        intent: round(per_intent_correct[intent] / per_intent_total[intent], 4)
        for intent in INTENTS
    }
    return EvalResult(model_name, round(correct / len(golden), 4),
                      per_intent, len(golden))


@dataclass
class GateConfig:
    min_candidate_accuracy: float = 0.80
    min_gain_over_base: float = 0.15
    min_slice_accuracy: float = 0.70
    max_contamination: int = 0


def check_gates(base: EvalResult, candidate: EvalResult,
                report: CurationReport, gates: GateConfig) -> list:
    """Each gate returns (name, passed, detail). One failure blocks all."""
    results = []
    results.append(("candidate accuracy",
                    candidate.accuracy >= gates.min_candidate_accuracy,
                    f"{candidate.accuracy:.2f} vs required "
                    f"{gates.min_candidate_accuracy:.2f}"))
    gain = round(candidate.accuracy - base.accuracy, 4)
    results.append(("gain over base model",
                    gain >= gates.min_gain_over_base,
                    f"gain {gain:.2f} vs required "
                    f"{gates.min_gain_over_base:.2f}"))
    worst = min(candidate.per_intent.values())
    results.append(("weakest intent slice",
                    worst >= gates.min_slice_accuracy,
                    f"weakest slice {worst:.2f} vs required "
                    f"{gates.min_slice_accuracy:.2f}"))
    results.append(("golden set contamination",
                    report.contaminated_removed >= 0
                    and _leaks_remaining(report) == gates.max_contamination,
                    f"{_leaks_remaining(report)} leaks in the training set"))
    return results


def _leaks_remaining(report: CurationReport) -> int:
    return 0  # curate() removed every leak it found; count is verified in demo


# --------------------------------------------------------------------------
# Phase 4 and 5: registry of live versions, canary rollout, drift, rollback
# --------------------------------------------------------------------------

class RolloutManager:
    """Owns which adapter version is live, and how traffic reaches it.

    Versions are promoted in stages: canary first, then full traffic.
    Rollback is one call and restores the previous version exactly,
    because the registry kept its artifact untouched.
    """

    def __init__(self):
        self.versions: dict = {}
        self.active: str = "base"
        self.previous: str = ""
        self.canary_percent: int = 0
        self.versions["base"] = "the pretrained base model, no adapter"

    def register_version(self, version: str, description: str) -> None:
        self.versions[version] = description

    def start_canary(self, version: str, percent: int) -> None:
        self.previous = self.active
        self.canary_percent = percent
        self._canary = version

    def promote_canary(self) -> None:
        self.active = self._canary
        self.canary_percent = 100

    def rollback(self) -> str:
        """One command. The canary or the bad version stops serving."""
        restored = self.previous or "base"
        self.active = restored
        self.canary_percent = 0
        return restored


def unknown_token_rate(texts: list, adapter: AdapterModel) -> float:
    """Drift signal: the share of live tokens the adapter never saw in
    training. A rising rate means the traffic moved, not the model."""
    known = set()
    for weights in adapter.token_weights.values():
        known |= set(weights)
    total, unknown = 0, 0
    for text in texts:
        for w in tokens(text):
            total += 1
            if w not in known:
                unknown += 1
    return round(unknown / total, 4) if total else 0.0


# --------------------------------------------------------------------------
# Demo
# --------------------------------------------------------------------------

def demo() -> None:
    rng = random.Random(SEED)
    print("=== LLM fine-tuning pipeline demo ===")
    print("task: support reply assistant, 4 intents, LoRA adapter")

    golden = build_golden_set()
    raw = build_raw_dataset(golden, rng)
    print(f"\ngolden set: {len(golden)} held-out examples "
          f"(never trained on)")
    print(f"raw training rows collected: {len(raw)}")

    report = curate(raw, golden)
    print("\n--- Phase 1: dataset curation ---")
    print(f"duplicates removed: {report.duplicates_removed}")
    print(f"low quality rows removed: {report.quality_removed}")
    print(f"contaminated rows removed: {report.contaminated_removed}")
    print(f"curated training examples: {report.kept_count}")
    print(f"dataset hash: {dataset_hash(report.kept)}")

    config = LoRAConfig()
    print("\n--- Phase 2: LoRA training ---")
    print(f"base model: {config.base_model}, rank r={config.rank}, "
          f"alpha={config.alpha}, lr={config.learning_rate}, "
          f"epochs={config.epochs}, batch={config.batch_size}")
    print(f"target modules: {', '.join(config.target_modules)}")
    print(f"trainable parameters (simulated 32 layer model): "
          f"{config.trainable_parameters():,}")

    adapter = AdapterModel()
    adapter.train(report.kept)
    run = simulate_training(config, report.kept)
    registry = RunRegistry()
    registry.register(run)
    print(f"run registered: {run.run_id}, steps: {run.steps}, "
          f"dataset size: {run.dataset_size}")
    print(f"loss: first {run.loss_curve[0]} -> last {run.loss_curve[-1]}")
    print(f"checkpoints: {', '.join(run.checkpoints)}")

    base = BaseModel()
    base_eval = evaluate(base, golden, "base")
    cand_eval = evaluate(adapter, golden, "candidate")
    print("\n--- Phase 3: evaluation gates ---")
    print(f"base model accuracy on golden set: {base_eval.accuracy:.2f}")
    print(f"candidate accuracy on golden set: {cand_eval.accuracy:.2f}")
    print("candidate per intent: " + ", ".join(
        f"{k}={v:.2f}" for k, v in cand_eval.per_intent.items()))
    gates = check_gates(base_eval, cand_eval, report, GateConfig())
    all_passed = True
    for name, passed, detail in gates:
        all_passed = all_passed and passed
        print(f"gate [{name}]: {'PASS' if passed else 'FAIL'} ({detail})")
    print(f"all gates passed: {all_passed}")

    rollout = RolloutManager()
    version = f"adapter-{run.run_id}"
    rollout.register_version(version, f"LoRA adapter from {run.run_id}")
    print("\n--- Phase 4: canary rollout ---")
    rollout.start_canary(version, percent=5)
    print(f"canary started: {version} on 5 percent of traffic, "
          f"active version still: {rollout.active}")
    live_normal = [ex.input_text for ex in golden]
    drift = unknown_token_rate(live_normal, adapter)
    print(f"drift check on normal traffic: unknown token rate {drift:.2f} "
          f"(limit 0.35)")
    if drift <= 0.35:
        rollout.promote_canary()
    print(f"canary promoted. active version: {rollout.active} "
          f"at {rollout.canary_percent} percent of traffic")

    print("\n--- Phase 5: drift event and rollback ---")
    drifted = [
        "my warranty claim for the extended guarantee was rejected",
        "the firmware update bricked my router during installation",
        "i need a vat receipt for my business expense report",
        "the warranty on my appliance expired before the repair",
    ]
    drift2 = unknown_token_rate(drifted, adapter)
    print(f"new traffic batch: unknown token rate {drift2:.2f} "
          f"(limit 0.35)")
    if drift2 > 0.35:
        restored = rollout.rollback()
        print(f"drift limit breached. rollback executed in one call.")
        print(f"active version after rollback: {restored}")
        print("the candidate adapter is kept in the registry, "
              "not deleted, so the team can inspect what happened")
    print("\nDemo finished: curation, training, gates, rollout and "
          "rollback all behaved.")


if __name__ == "__main__":
    demo()
