# How to Build a Production LLM Evaluation Pipeline

Companion code for the How-to guide by Eng. Mauro Tommasi (18 November 2026).

`eval_pipeline.py` is the complete pipeline from the guide in one file,
standard library only: a versioned eval set (12 teaching cases: 5 golden,
4 adversarial, 3 regression), a judge with a rubric and a Cohen's kappa
calibration check, a runner that stores every result as JSONL, the four
release metrics, and the release gate.

Run it:

    python3 eval_pipeline.py

It prints the calibration result (kappa 0.78, bar 0.70), the baseline
summary (accuracy 58.3%, groundedness 25.0%, hallucination 33.3%, median
latency 4.5 s), the candidate summary (100.0%, 91.7%, 0.0%, 2.7 s) and
the gate verdict. `expected_output.txt` is a captured real run.

The demo judge is a deterministic stand-in with the same interface as a
production LLM judge: swap `LocalJudge` for a model call using the
`RUBRIC` text in the file, and the canned candidate answers for calls to
your assistant, and the rest of the pipeline is unchanged.
