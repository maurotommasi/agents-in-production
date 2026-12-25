# Production Computer-Use and Browser Agent Environment

Code for the How-to guide by Mauro Tommasi, 24 December 2026.

Run:

    python3 browser_agent_env.py

Needs Python 3.10 or newer, standard library only. It provisions a clean
sandbox config, records a session with secret redaction, fills a credential
through a vault so the agent sees only a filled marker, gates irreversible
actions behind human approval with timeout cancel, enforces tool and domain
allowlists, stops a runaway loop at the step cap, preserves the recording on
kill, and verifies the audit log by replay. Expected output is in
expected_output.txt and the program ends with ALL TESTS PASSED.
