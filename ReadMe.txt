Here is a clean, honest README you can paste at the top of the repo (or into the folder where `mini_ail.py` lives). It presents the prototype as what it is—an executable proof of concept—without overselling it or drowning it in the earlier spec memos.

```markdown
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
```

Expected output:

```text
canonical FFN: 7 nodes
  total FLOPs:  11,275,763,712
  total bytes:  2,828,009,472
executed small FFN: out (2, 512), finite=True
```

Additional checks (deterministic JSON, canonical IDs, validation errors) are
shown below.

---

## The language in one glance

One statement per line. Comments start with `#`.

```text
input input = [8, 8192]
param up    = [8192, 28672]
param gate  = [8192, 28672]
param down  = [28672, 8192]

n0 = rmsnorm(input)
n1 = matmul(n0, up)
n2 = matmul(n0, gate)
n3 = silu(n2)
n4 = multiply(n1, n3)
n5 = matmul(n4, down)
n6 = add(input, n5)
```

- `input` declares a runtime tensor.
- `param` declares an explicit parameter input (no hidden weight globals).
- Each subsequent line names the result, the operation, and its arguments.
- Operations are pure; argument order and node order are preserved.
- Node IDs are taken from the left-hand side and must be unique.

### Canonical operations

| Op | Semantics | Shape rule |
|---|---|---|
| `rmsnorm` | `x / sqrt(mean(x², axis=-1) + 1e-5)` | same as input |
| `matmul` | `A @ W` | `(M, K) @ (K, N) → (M, N)`, rank-2 only |
| `silu` | `x / (1 + exp(-x))` | same as input |
| `multiply` | elementwise `a * b` | exact equal shape |
| `add` | elementwise `a + b` | exact equal shape |

`rmsnorm` uses a fixed `eps = 1e-5`. Rank > 2, broadcasting beyond exact shape
equality, dynamic shapes, and layout information are out of scope for v0.1.

---

## Canonical graph schema

`to_graph()` emits versioned, deterministic JSON:

```json
{
  "version": "0.1",
  "inputs": [
    {"id": "input", "kind": "input", "name": "input", "shape": [8, 8192], "dtype": "float32"},
    {"id": "up",    "kind": "param", "name": "up",    "shape": [8192, 28672], "dtype": "float32"},
    {"id": "gate",  "kind": "param", "name": "gate",  "shape": [8192, 28672], "dtype": "float32"},
    {"id": "down",  "kind": "param", "name": "down",  "shape": [28672, 8192], "dtype": "float32"}
  ],
  "nodes": [
    {"id": "n0", "op": "rmsnorm",  "args": ["input"], "shape": [8, 8192],  "dtype": "float32"},
    {"id": "n1", "op": "matmul",   "args": ["n0", "up"],   "shape": [8, 28672], "dtype": "float32"},
    {"id": "n2", "op": "matmul",   "args": ["n0", "gate"], "shape": [8, 28672], "dtype": "float32"},
    {"id": "n3", "op": "silu",     "args": ["n2"],         "shape": [8, 28672], "dtype": "float32"},
    {"id": "n4", "op": "multiply", "args": ["n1", "n3"],   "shape": [8, 28672], "dtype": "float32"},
    {"id": "n5", "op": "matmul",   "args": ["n4", "down"], "shape": [8, 8192],  "dtype": "float32"},
    {"id": "n6", "op": "add",      "args": ["input", "n5"], "shape": [8, 8192], "dtype": "float32"}
  ],
  "outputs": ["n6"]
}
```

Conventions:

- `"args"` references previously declared input IDs or prior node IDs only.
- Input order and node order are preserved.
- JSON is dumped with sorted keys and fixed separators, so identical source and
  shapes produce byte-identical output.
- Cost data is not stored inside graph nodes; `build()` / `count` produce a
  separate cost report from the same node list.

---

## Cost conventions (v0.1)

Analytical, exact integer arithmetic from declared shapes. Logical bytes are
tensor traffic (read + write), **not** DRAM traffic—cache reuse is not modeled.

| Op | FLOPs | Logical bytes |
|---|---:|---:|
| `rmsnorm` | `4N` | `8N` |
| `silu` | `4N` | `8N` |
| `multiply` | `N` | `12N` |
| `add` | `N` | `12N` |
| `matmul` | `2·M·K·N` | `(M·K + K·N + M·N)·4` |

For the canonical FFN (`B=8`, `H=8192`, `I=28672`, float32):

- **FLOPs:** `11,275,763,712`
- **Logical bytes:** `2,828,009,472`

Those totals are reproduced exactly by the prototype.

---

## Verified behavior

Executed in a Python/NumPy sandbox:

```text
canonical nodes: 7
deterministic: True
graph version: 0.1
FLOPs: 11,275,763,712
logical bytes: 2,828,009,472
small execution: (2, 512) finite= True
NumPy reference match: True
```

Validation tests pass for these invalid cases:

- missing feed for a declared input
- feed shape does not match the declared shape
- undefined identifier reference
- duplicate identifier
- matmul dimension mismatch

The small FFN execution was also compared against an independently written
NumPy reference (`rtol=1e-5`, `atol=1e-6`) and matched.

---

## Why this exists

Execution code, cost estimators, and benchmarks are often implemented
separately. They drift: the planner counts one thing, the benchmark measures
another, and the runtime does a third.

This prototype tests a simple idea: **define the computation once, then derive
execution, cost accounting, and serialization from the same canonical graph.**
The graph—not the Python function or a separate benchmark script—is the source
of truth.

The individual components (matrix multiplication, RMSNorm, SiLU, graph
serialization, FLOP counting) already exist elsewhere. The point here is the
unification and the absence of drift.

---

## Known limits

- CPU / NumPy float32 only.
- One block type (the 7-node FFN); no attention block yet.
- No `time` / `predict` integration into mini-AIL. Timing and calibration
  measurements elsewhere in the repo exercise an earlier fused implementation,
  not this canonical split graph.
- Logical traffic is not hardware DRAM traffic.
- No GPU backend, no multi-chip scaling, no compiler.
- No optimizer, fusion, CSE, or dynamic shapes.

---

## Possible next steps

- Wire per-op `time` measurements and a shape-keyed `predict` lookup for the
  same canonical graph (closing the measure/predict loop on CPU).
- Add an independent graph validator that recomputes shapes from `args` and
  rejects stored-shape mismatches.
- Test a second frontend or a second CPU execution path emitting the same JSON
  graph.
- Only after that: evaluate a GPU backend or compare against existing IRs
  (ONNX, JAXPR, TVM Relax, tinygrad).

---

## Context

This prototype grew out of an earlier experiment in the same repository using
a tiny Lisp effect-handler interpreter (`lang-2.py`, `ffn.lisp`) to give one
block definition multiple interpretations (run / count / time). The Python
mini-AIL implementation is the smallest working version of the same principle:
one definition, deterministic graph, exact costs, executable NumPy, and
verification from the same source.

It is meant to be read and run, not admired.
```

That README keeps the repo's story straight: what was actually executed, what the numbers are, what's missing, and why anyone should care.