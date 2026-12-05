# How to Build a Production AI Code Review System, code, 2026-11-24

Complete runnable code, Python standard library only. Diff parser, static checks, model findings step, approval policy, audit records.

Run: python3 run_demo.py

Second edition: seven pull requests in the demo. The original four decisions are unchanged (clean approved, hardcoded key blocked critical, auth change needs a human, eval plus shell=True blocked high). Three new cases prove the second edition fixes: an unparseable diff goes to a human (it was approved before), an author notes file is approved (the old substring check routed it as an auth change), and a clean diff over the size limit goes to a human (the policy had no size limit before). The demo asserts every decision and ends with: All checks passed.
