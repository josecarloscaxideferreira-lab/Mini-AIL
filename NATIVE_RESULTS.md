# Mini-AIL: native planner against an independent check

31 December 2026. Code: the uploaded `main` (matches commit 770e7fb).
Python 3.12.3, NumPy 2.5.4, one core of a shared Intel Xeon.

## Run it

Put these files beside `mini_ail.py`:

    python3 mini_ail_verify.py            # verifier's own tests
    python3 native_check.py mutations
    python3 native_check.py numerics      # writes numerical_equivalence.csv
    python3 native_check.py timing

## Results

| Question | Status | Result |
|---|---|---|
| Existing repository tests | FAILED | 28 of 29: `README.md` was replaced by the one-block README |
| Verifier v0.5 as uploaded (`mini_ail8.txt`) | FAILED | 30 of 31: a stale expectation; corrected gives 31 of 31 |
| `plan()` output accepted | TESTED | All 175 plans returned across five budgets on 45 shapes, 125 of them chunked |
| Fixed-width plans accepted | TESTED | All 225 built with the planner's step builder at chosen widths |
| Corrupted plans rejected | TESTED | All 9 kinds, after the fix below |
| Activation bytes, workspace, peak | TESTED | Recomputation matches the planner exactly on every plan checked |
| Traced allocations | MEASURED | 1,276 to 2,508 bytes above the planned peak |
| Numerical agreement, inputs and weights scaled 0.02 | MEASURED | 1,125 of 1,125 executions within tolerance |
| Numerical agreement, unit-scale inputs | FAILED | 11 of 1,125 outside tolerance against float64 |
| Speed | MEASURED | No consistent difference between direct, fused and chunked |
| Planner choosing by cost | NOT TESTED | The planner chooses by memory only; it has no time model |
| Effects (`dropout`, `load`, `store`) | NOT TESTED | The verifier does not support them |

## Verifier bug found and fixed

v0.5 did not check the operand order of the final matrix multiply. A graph
computing `down @ product` was accepted as the fusion, which computes
`product @ down`. With identity weights the numbers agree and v0.5 reports a
valid plan. With its random feeds the difference was only about 2e-6. The
fixed matcher rejects it on structure.

## What the v0.5 verifier cannot see

It ignores chunk width and byte declarations, so it accepted all of those
corruptions; `native_check.py` adds the checks. This matters because the
executor does not validate steps: with chunk width -1 it raises no error and
returns the input unchanged. `plan()` does not produce such a width.

## Numerical tolerance

The declared criterion was `rtol=1e-4, atol=1e-6`, and it was not changed.
At unit scale the failures are all in chunked plans (widths 1, 37 and a third
of the inner size), on elements near zero; direct and full-width plans passed.
The largest relative L2 error anywhere was 7.3e-07. A criterion relative to the
size of the whole output would suit float32 better, but it must be declared
before a new run.

## Timing

Median of 30 shuffled repetitions, relative to direct execution:
0.99 to 1.00 at B=8, H=1024, I=16384 (about 79 ms), and 0.91 to 1.08 at
B=8, H=512, I=1024 (under 1 ms, too noisy to interpret). Checking one plan took
about ten times as long as executing it at the larger size, because the
verifier recomputes the whole graph.

## Limits

These are tests on one graph family, the gated feed-forward block, not a proof.
The activation figures exclude inputs, weights and BLAS buffers. FLOP counts
come from the graph; the extra additions made by chunking are not counted.
