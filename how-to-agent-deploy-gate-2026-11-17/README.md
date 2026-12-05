# How to Build an Agent Deploy Gate

Mini ebook (32 pages) plus the complete runnable code for the deploy
gate guide of 17 November 2026.

- `how-to-agent-deploy-gate-2026-11-17.pdf` - the guide.
- `deploy_gate.py` - the complete gate in one Python file, standard
  library only: policy as data, staging validation, human approval,
  audit log, rollback store, kill switch, a patch path, and the
  45 case validation set.
- `expected_output.txt` - the full output of a real run.

Run it:

    python3 deploy_gate.py

Expected demo result: 10 proposed actions, 6 executed, 2 denied,
1 refused by a human, 1 failed validation, validation set 45 of 45,
gate verdict PASS.
