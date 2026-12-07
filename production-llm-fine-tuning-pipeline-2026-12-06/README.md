# How to Build a Production LLM Fine-Tuning Pipeline (2026-12-06)

Dataset curation, LoRA training, evaluation gates and safe rollout: the full pipeline around the training run, built as an extended guide with complete runnable code.

The guide: turn raw examples into a curated, deduplicated, decontaminated dataset with a held-out golden set, train a LoRA adapter with a frozen config and a run registry, prove the candidate beats the base model behind four evaluation gates, then ship it behind a canary with a drift check and a one-command rollback.

## Contents

- `how-to-llm-fine-tuning-pipeline-2026-12-06.pdf`: the extended guide. Six phase architecture with a colour per phase, a step-by-step walkthrough, the code explained twice, a data section, a vocabulary, an illustrative case study with its own numbers and costs, pitfalls and a production checklist.
- `fine_tuning_pipeline.py`: the complete runnable program. Standard library only, no GPU and no model weights needed. It models the pipeline around the training step: curation, a run registry, evaluation gates, canary rollout, drift check and rollback, with a small learned keyword model standing in for the LoRA adapter.

## Run the code

```bash
python3 fine_tuning_pipeline.py
```

The demo builds a raw support dataset with duplicates, junk rows and golden set contamination planted in it, curates it (38 raw rows down to 24), trains and registers a run, scores base (0.31) against candidate (0.94) on the golden set, passes all four gates, promotes a canary, then feeds in a drifted traffic batch so you can watch the rollback fire.

## Sources

- Hu et al., LoRA: Low-Rank Adaptation of Large Language Models, arXiv: https://arxiv.org/pdf/2106.09685
- Hugging Face, Parameter-efficient fine-tuning with PEFT: https://huggingface.co/docs/transformers/peft
- Hugging Face, PEFT adapter and LoRA guide: https://huggingface.co/docs/peft/en/conceptual_guides/adapter
- Hugging Face, Trainer documentation: https://huggingface.co/docs/transformers/v4.57.3/en/main_classes/trainer
- Hugging Face TRL, SFT Trainer documentation: https://huggingface.co/docs/trl/v1.14.1/sft_trainer

By Mauro Tommasi, Senior AI and Cloud Engineer. Follow along on LinkedIn: linkedin.com/in/maurotommasi
