# Production Model Distillation and Compression Pipeline

Companion code for the How-to guide "Production Model Distillation and
Compression" (How-To Series, Mauro Tommasi, 28 December 2026).

`distillation_pipeline.py` is a complete, runnable miniature of the
pipeline the guide teaches, in pure Python standard library:

- a task contract with a maximum quality gap overall (0.04) and per
  slice (0.05), fixed before training starts
- teacher pinning: teacher-7b-v3, version 3.2.1, weights hash
  63a90d8aa8b7dff7, tokenizer tok-v5
- a distillation dataset built from 1,200 real and 480 synthetic
  inputs: 1,800 raw rows, 96 duplicates removed, 24 evaluation
  overlaps removed by decontamination, 1,680 training rows labelled
  by the teacher with soft probabilities at temperature 2.0
- training that combines hard labels (weight 0.3), soft teacher
  probabilities (0.6) and intermediate layer matching (0.1) over
  6 epochs: combined loss 1.897 down to 0.558, layer gap 0.184 down
  to 0.041
- compression one step at a time: structured pruning to 154 M
  parameters, then int8 quantization, each followed by a recovery
  pass and a fresh parity evaluation
- per slice parity evaluation on a frozen set of 240 cases, sliced by
  language, tenant type, input length and risk: the distilled student
  scores 219, the pruned and recovered student 217, the raw int8
  student 208 and is blocked on every slice, and the recovered int8
  student 218 and passes, against the teacher at 225
- measured budgets: p95 latency 58 ms against a 60 ms budget
  (teacher 840 ms), 158 MB of weights against 26,800 MB for the
  teacher (169.6x smaller), cost $0.32 per 1,000 requests against
  $4.20 for the teacher
- staged rollout from shadow mode to a 50 pct share across
  41,000 requests, with 2,384 low confidence requests falling back
  to the teacher, blended serving cost $22.37 against $172.20
- drift monitoring by offline teacher rescoring: disagreement climbs
  3.10, 3.55, 4.20 and 6.05 pct across four weeks, crosses the
  5.0 pct limit in week 4, triggers retraining and rolls the student
  back to shadow with high risk traffic returned to the teacher

Total pipeline cost in the demo run: $79.25 (labelling $18.48, parity
evaluation $38.40, rollout serving $22.37).

## Run it

```bash
python3 distillation_pipeline.py
```

Python 3.10 or newer, standard library only. The program prints the
full run and ends with `ALL TESTS PASSED`. Compare with
`expected_output.txt`.
