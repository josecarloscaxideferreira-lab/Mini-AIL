# mini-AIL v0.1

A small, executable proof of concept for a **canonical, cost-aware intermediate
representation for AI computation**.

One compact definition of a tensor program should drive:

- static graph construction
- exact analytical cost accounting (FLOPs and logical tensor traffic)
- deterministic JSON serialization
- NumPy execution
- numerical verification against an independent reference

The prototype is one Python file, uses only NumPy, and targets a single canonical
workload: a 7-node split feed-forward block (RMSNorm → two projections →
SiLU gate → elementwise multiply → down projection → residual add).

---

## Status

**Working prototype.** It demonstrates that the central mechanism works on a
small example. It is not a compiler, a serving engine, or a replacement for
existing ML frameworks.

| Capability | Status |
|---|---|
| Canonical graph representation | Working |
| Deterministic JSON serialization | Tested |
| Operation / reference / shape validation | Tested for implemented cases |
| Analytical FLOP accounting | Tested, exact |
| Logical tensor traffic accounting | Tested, exact |
| NumPy execution | Tested |
| Numerical comparison with independent reference | Passed |
| GPU / accelerator backend | Not implemented |
| Hardware timing (`time`) and prediction (`predict`) | Not wired into mini-AIL yet |
| Compiler / production language | Not implemented |

---

## Quickstart

Requirements: Python 3 and NumPy.

```bash
python3 mini_ail.py