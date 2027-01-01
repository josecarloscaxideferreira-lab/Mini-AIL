# Gate history

## Gate v1: failed
Three of six hashes matched the upload labelled d806d169 (newer planner, more
tests, verifier atol 1e-5 changed to 1e-6). No gate timings were collected.

## Exploratory sessions
explore_s1..s3 record commit 1961c020, a local sandbox snapshot that was never
pushed. Their six recorded source hashes match the d806d169 upload. They
predate the chunk-width guard and are not Gate v2 evidence.

## Gate v2: reference is the tag v2-gate-reference
Changes: chunk-width guard in _fused_kernel, one regression test,
native_check.py expects the refusal. Pass: nine hashes OK, 35 tests,
verifier 31/31, clean tree. The result is whatever gate_v2.sh prints.
