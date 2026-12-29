# Mini-AIL v0.1

A small proof of concept for a cost-aware tensor representation. One program
text drives shape checking, FLOP and traffic counting, JSON serialization,
peak-memory planning and NumPy execution.

It is not a compiler. Memory budgets cover activation arrays only. To meet them
it can reorder operations and apply one rewrite.

## Run

Requires Python 3 and NumPy.

```bash
pip install -r requirements.txt
python3 mini_ail.py
python3 -m unittest -v
```

Expected output of `python3 mini_ail.py`:

```text
canonical FFN: 7 nodes
  total FLOPs:  11,275,763,712
  total bytes:  2,828,009,472
executed small FFN: out (2, 512), finite=True
canonical activation peak: 3,670,016
  reordered:  3,014,656 (no chunking)
  under 1 MiB: 1,048,512 (chunk 2,730)
```

## Language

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
output n6
```

One statement per line; `#` starts a comment. Names are defined once, before
use. `output` is required, comes last and may list several names.

| Operation | Shape rule | FLOPs | Logical bytes |
|---|---|---:|---:|
| `rmsnorm(x)` | same as `x` | 4N | 8N |
| `silu(x)` | same as `x` | 4N | 8N |
| `dropout(x)` | same as `x` | 2N | 8N |
| `add(a, b)`, `multiply(a, b)` | equal shapes | N | 12N |
| `matmul(a, b)` | (m,k), (k,n) → (m,n) | 2mkn | 4(mk + kn + mn) |

N is the number of output elements. The FLOP figures are counting conventions.
Logical bytes are tensor reads and writes summed over operations: they are
neither DRAM traffic nor memory footprint. All tensors are float32.

## Python interface

| Function | Purpose |
|---|---|
| `build(source)` | parse source text into a graph (`to_graph` is an alias) |
| `from_graph(graph)` | validate a graph; unknown fields are errors |
| `canonical_json(graph)` | deterministic JSON |
| `count(graph)` | FLOPs and logical bytes |
| `plan(graph, budget=None)` | choose a schedule and give its peak activation bytes |
| `run(graph, feeds, budget=None, seed=None)` | execute with NumPy |
| `check_order(steps, order)` | reject an illegal reordering |
| `verify(actual, reference)` | compare shapes and values within a tolerance |
| `time(graph, feeds)` | measure on this machine |
| `predict(graph, calib_db)` | sum your own per-node timings; an estimate only |

## Memory budgets

```python
graph = build(CANONICAL_FFN)
plan(graph)["peak_activation_bytes"]          # 3,670,016
plan(graph, budget=2**20)["chunk"]            # 2730
run(graph, feeds, budget=2**20)               # raises BudgetError if impossible
```

**What is counted.** Array data allocated during execution: intermediate
values, kernel workspace and outputs. Values are released after their last use.
Inputs, parameters, Python object overhead and BLAS internal buffers are **not**
counted, so this is not a bound on process memory.

**Order.** If source order is too large, all legal orders are searched for the
least peak. The search stops at 4,096 states and then keeps source order. On the
canonical block it computes the gate branch first. Reordering does not change
which kernels run or on what values.

**Workspace per operation.** `silu` uses 4N bytes, `rmsnorm` one float64 row,
the others none.

**Rewrite.** If the direct schedule is too large, this pattern is computed over
column blocks of U and G, provided its intermediates are used nowhere else:

```text
matmul(multiply(matmul(a, U), silu(matmul(a, G))), D)
```

The rewrite is an identity over the real numbers. In float32 the results are
close but generally not bitwise equal. A `BudgetError` means the schedules tried
do not fit, not that no schedule could.

**Evidence.** The tests compare planned peaks with `tracemalloc` on random
graphs: traced memory is never below the plan, and exceeds it by at most
4096 + 512 × (number of steps) bytes. That is a test on CPython and NumPy, not
a proof.

One manual measurement (Linux, one core, H=1024, B=8, I=65536 and 131072)
showed resident memory rising about 1–1.5 MB more than the plan, the same for
both values of I.

## Effects

`dropout(x)` keeps each element with probability 1/2 and doubles the kept ones.
It is the only operation with an effect: it draws from a random stream shared by
the whole execution, so `run` requires `seed=`.

A legal schedule runs every step once, after its inputs, and keeps random steps
in source order. `check_order` enforces this; a test shows that swapping two
dropouts is rejected and would change the result. Dropout inside the gated
pattern blocks chunking.

Giving each random operation its own key would make it pure and remove the
ordering constraint. That is a design choice still open.

## Benchmark

```bash
OMP_NUM_THREADS=1 python3 bench.py --out mymachine.json
python3 bench.py --compare first.json second.json
```

## Known limits

- `canonical_json` is deterministic but not canonical: renaming a node or
  reordering independent nodes changes the text.
- The order search is exponential and only practical for small graphs.
- `rmsnorm` loops over rows in Python, which is slow for many short rows.
- `time` and `predict` describe the direct schedule, not a chunked one.
- Non-finite values are not rejected; `matmul` can overflow float32.
- Elementwise operations accept any equal shapes; `matmul` is rank 2 only.
- CPU only. No GPU backend; no other fusion or optimization.
- The random stream is NumPy's; a seed need not reproduce across NumPy versions.
