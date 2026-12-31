"""Check plans produced by the real mini_ail.plan(), without using its matcher,
accounting or kernels for the checks.   python3 test_native_planner_verifier.py

Covers the gated feed-forward block only. Dropout is not supported here.
"""
import copy, tracemalloc, unittest
import numpy as np
import mini_ail

RTOL, ATOL = 1e-4, 1e-5            # fixed before running; change only with a written reason
OVERHEAD = 16 * 1024               # allowance for Python objects in traced memory

def source(B, H, I):
    return f"""
input input = [{B}, {H}]
param up = [{H}, {I}]
param gate = [{H}, {I}]
param down = [{I}, {H}]
n0 = rmsnorm(input)
n1 = matmul(n0, up)
n2 = matmul(n0, gate)
n3 = silu(n2)
n4 = multiply(n1, n3)
n5 = matmul(n4, down)
n6 = add(input, n5)
output n6
"""

def silu(a):
    return a / (1 + np.exp(-a))

def evaluate(graph, feeds):
    """The verifier's own reference evaluation of the canonical graph."""
    v = dict(feeds)
    for n in graph["nodes"]:
        a = [v[x] for x in n["args"]]
        v[n["id"]] = {
            "rmsnorm": lambda: a[0] / np.sqrt(np.mean(a[0] ** 2, -1, keepdims=True) + 1e-5),
            "matmul": lambda: a[0] @ a[1], "silu": lambda: silu(a[0]),
            "multiply": lambda: a[0] * a[1], "add": lambda: a[0] + a[1]}[n["op"]]()
    return v[graph["outputs"][0]]

def gated_parts(graph, final):
    """If `final` closes a gated block, return (absorbed ids, [u, g, d, a])."""
    nodes = {n["id"]: n for n in graph["nodes"]}
    uses = [x for n in graph["nodes"] for x in n["args"]] + graph["outputs"]
    def only(i, op):
        assert i in nodes and nodes[i]["op"] == op and uses.count(i) == 1, f"cannot absorb {i}"
        return nodes[i]
    product = only(nodes[final]["args"][0], "multiply")
    x, y = product["args"]
    if nodes[x]["op"] == "silu":
        x, y = y, x
    left, act = only(x, "matmul"), only(y, "silu")
    gate = only(act["args"][0], "matmul")
    assert left["args"][0] == gate["args"][0], "projections read different inputs"
    return ([left["id"], gate["id"], act["id"], product["id"]],
            [left["args"][1], gate["args"][1], nodes[final]["args"][1], left["args"][0]])

def check_structure(graph, steps):
    nodes = {n["id"]: n for n in graph["nodes"]}
    ready = {i["id"] for i in graph["inputs"]}
    covered = []
    for s in steps:
        assert s["id"] in nodes, f"unknown step {s['id']}"
        absorbed, args = [], nodes[s["id"]]["args"]
        if s["kind"] == "gated_matmul":
            absorbed, args = gated_parts(graph, s["id"])
            assert s["chunk"] >= 1, "bad chunk"
        else:
            assert s["kind"] == nodes[s["id"]]["op"], f"wrong op at {s['id']}"
        assert list(s["args"]) == list(args), f"wrong arguments at {s['id']}"
        assert all(a in ready for a in args), f"argument not ready at {s['id']}"
        ready.add(s["id"])
        covered += absorbed + [s["id"]]
    assert sorted(covered) == sorted(nodes), "nodes missing or repeated"

def peak_bytes(graph, steps):
    shape = {n["id"]: n["shape"] for n in graph["inputs"] + graph["nodes"]}
    size = {n["id"]: 4 * int(np.prod(n["shape"])) for n in graph["nodes"]}
    live, peak, alive = 0, 0, set()
    for i, s in enumerate(steps):
        out, work = size[s["id"]], 0
        if s["kind"] == "rmsnorm":
            work = 8 * shape[s["id"]][-1]
        elif s["kind"] == "silu":
            work = out
        elif s["kind"] == "gated_matmul":
            rows, k = shape[s["args"][3]][0], shape[s["args"][0]][1]
            work = out + 3 * 4 * rows * min(s["chunk"], k)
        peak = max(peak, live + out + work)
        live, alive = live + out, alive | {s["id"]}
        needed = {a for later in steps[i + 1:] for a in later["args"]} | set(graph["outputs"])
        for dead in alive - needed:
            live, alive = live - size[dead], alive - {dead}
    return peak

def setup(B, H, I):
    graph = mini_ail.to_graph(source(B, H, I))
    rng = np.random.default_rng(0)
    feeds = {i["id"]: (rng.standard_normal(i["shape"]) * 0.05).astype(np.float32)
             for i in graph["inputs"]}
    return graph, feeds

def budgets(graph):
    full = mini_ail.plan(graph)["peak_activation_bytes"]
    return [None] + [int(full * f) for f in (0.95, 0.85, 0.6, 0.45, 0.4)]

class NativePlans(unittest.TestCase):
    def test_plans_are_valid_match_memory_and_numbers(self):
        for dims in ((2, 64, 128), (8, 512, 1792)):
            graph, feeds = setup(*dims)
            reference, kinds, order = evaluate(graph, feeds), set(), None
            for budget in budgets(graph):
                with self.subTest(dims=dims, budget=budget):
                    try:
                        p = mini_ail.plan(graph, budget)
                    except mini_ail.BudgetError:
                        continue
                    check_structure(graph, p["steps"])
                    self.assertEqual(peak_bytes(graph, p["steps"]), p["peak_activation_bytes"])
                    tracemalloc.start()
                    start = tracemalloc.get_traced_memory()[0]
                    tracemalloc.reset_peak()
                    out = mini_ail._execute(graph, feeds, p["steps"])
                    traced = tracemalloc.get_traced_memory()[1] - start
                    tracemalloc.stop()
                    self.assertLessEqual(traced, p["peak_activation_bytes"] + OVERHEAD)
                    out = next(iter(out.values())) if isinstance(out, dict) else out
                    np.testing.assert_allclose(out, reference, rtol=RTOL, atol=ATOL)
                    ids = [s["id"] for s in p["steps"]]
                    order = order or ids
                    kinds.add("fused" if p["fused"] else "source" if ids == order else "reordered")
            # every plan class must really have been exercised
            self.assertEqual(kinds, {"source", "reordered", "fused"}, dims)

    def test_corrupted_plans_are_rejected(self):
        graph, _ = setup(2, 64, 128)
        good = mini_ail.plan(graph, budgets(graph)[-2])["steps"]
        check_structure(graph, good)
        f = next(i for i, s in enumerate(good) if s["kind"] == "gated_matmul")
        def swap_weights(s): a = s[f]["args"]; a[0], a[1] = a[1], a[0]
        def wrong_input(s): s[f]["args"][3] = "input"
        def drop_add(s): s.pop()
        def duplicate(s): s.append(copy.deepcopy(s[-1]))
        def reorder(s): s.reverse()
        for corrupt in (swap_weights, wrong_input, drop_add, duplicate, reorder):
            with self.subTest(corrupt.__name__):
                steps = copy.deepcopy(good)
                corrupt(steps)
                with self.assertRaises(AssertionError):
                    check_structure(graph, steps)

if __name__ == "__main__":
    unittest.main()
