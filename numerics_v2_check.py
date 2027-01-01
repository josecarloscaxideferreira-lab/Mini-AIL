"""Proposed v2 numerical rule: max |candidate - float64| <= 2 x max |unfused float32 - float64|."""
import os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[v] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, mini_ail as m, bench_chunks as b
from test_native_planner_verifier import evaluate

def faults(f, K):
    def change(name, edit):
        g = dict(f); g[name] = f[name].copy(); edit(g[name]); return g
    def one_column(a): a[:, K // 2] = 0
    def one_chunk(a): a[:, :32] = 0
    def scaled(a): a *= 1.0001
    def tiny(a): a *= 1.000001
    return {"one column lost": change("up", one_column), "32 columns lost": change("gate", one_chunk),
            "up/gate swapped": {**f, "up": f["gate"], "gate": f["up"]},
            "weights off by 1e-4": change("down", scaled), "weights off by 1e-6": change("down", tiny)}

for name, dims in b.SIZES.items():
    g, f = b.setup(*dims)
    exact = evaluate(g, {k: v.astype(np.float64) for k, v in f.items()})
    base = np.abs(b.output(g, f, m.plan(g)["steps"]) - exact).max()
    ratio = lambda y: np.abs(y - exact).max() / base
    correct = {w: ratio(b.output(g, f, m._schedule(g, w))) for w in (529, 256, 113, 64, 32, 8)}
    print(f"{name}: correct widths ratio " + " ".join(f"{w}={r:.2f}" for w, r in correct.items()))
    steps = m._schedule(g, 32)
    for label, bad in faults(f, dims[2]).items():
        r = ratio(b.output(g, bad, steps))
        print(f"    {label:22} ratio {r:10.2f}  {'caught' if r > 2 else 'MISSED'}")
