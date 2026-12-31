# Mini-AIL v0.1

A small proof of concept: one definition of a tensor program drives shape checks,
FLOP and logical-byte counts, a memory-aware plan and NumPy execution.
It is not a compiler. Memory budgets cover activation arrays only.

## Run
    pip install numpy
    python3 mini_ail.py
    python3 -m unittest test_mini_ail test_native_planner_verifier

## Demo output
```
canonical FFN: 7 nodes
  total FLOPs:  11,275,763,712
  total bytes:  2,828,009,472
executed small FFN: out (2, 512), finite=True
canonical activation peak: 3,670,016
  reordered:  3,014,656 (no chunking)
  under 1 MiB: 1,048,512 (chunk 2,730)
```

## Checked
`test_native_planner_verifier.py` checks real `plan()` output with its own
structure rules, memory calculation and reference evaluation: the gated
feed-forward block at two small sizes, float32, CPU.

## Not established
Speed, physical memory (RSS), other graph shapes, GPUs, and formal equivalence.
`mini_ail8.txt` tests its own scheduler, not this planner.

The separate timing experiment is in `one-block/`.
