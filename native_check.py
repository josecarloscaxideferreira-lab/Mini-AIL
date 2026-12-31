"""Check real mini_ail plans against the canonical graph.

    python3 native_check.py mutations    9 kinds of corrupted plan must be rejected
    python3 native_check.py numerics     grid of shapes, chunk widths and seeds
    python3 native_check.py timing       direct, fused and chunked execution

Needs mini_ail.py (under test) and mini_ail_verify.py (verifier v0.5) beside it.
Covers rmsnorm, matmul, silu, multiply and add. Effects are not supported.
"""
import copy
import csv
import random
import statistics
import sys
import time
import tracemalloc

import numpy as np

import mini_ail
import mini_ail_verify as verifier

RTOL, ATOL = 1e-4, 1e-6          # as declared in plan_to_be_computed.txt


def adapt(graph, plan):
    """Translate the schema only; correctness is decided elsewhere."""
    steps = [{"op": s["kind"], "args": list(s["args"]), "out": s["id"]}
             for s in plan["steps"]]
    return {"steps": steps, "outputs": list(graph["outputs"])}


def check_metadata(graph, plan):
    """Recompute chunk, lifetimes and bytes from the graph, not the planner."""
    shape = {x["id"]: x["shape"] for x in graph["inputs"] + graph["nodes"]}
    size = lambda name: 4 * int(np.prod(shape[name]))
    steps = plan["steps"]
    fused = [s for s in steps if s["kind"] == "gated_matmul"]

    if plan["order"] != [s["id"] for s in steps]:
        return "order does not list the steps"
    if plan["fused"] != [s["id"] for s in fused]:
        return "fused does not list the fused steps"
    if bool(fused) != (plan["chunk"] is not None):
        return "plan chunk must be set exactly when a step is fused"

    live, peak = {}, 0
    for number, s in enumerate(steps):
        name, kind = s["id"], s["kind"]
        work = 0
        if kind == "gated_matmul":
            up, _, down, x = s["args"]
            m, k, n = shape[x][0], shape[up][1], shape[down][1]
            width = s["chunk"]
            if type(width) is not int or not 1 <= width <= k:
                return f"{name}: chunk width {width!r} outside 1..{k}"
            if type(plan["chunk"]) is not int or width != min(plan["chunk"], k):
                return f"{name}: chunk width {width} disagrees with plan chunk {plan['chunk']}"
            work = 4 * m * (3 * width + n)    # left, gate, silu workspace, term
        elif kind == "silu":
            work = size(name)
        elif kind == "rmsnorm":
            work = 8 * shape[name][-1]        # one float64 row
        if s["out_bytes"] != size(name):
            return f"{name}: out_bytes {s['out_bytes']} != {size(name)}"
        if s["workspace_bytes"] != work:
            return f"{name}: workspace_bytes {s['workspace_bytes']} != {work}"

        peak = max(peak, sum(live.values()) + size(name) + work)
        live[name] = size(name)
        later = {a for t in steps[number + 1:] for a in t["args"]}
        live = {v: b for v, b in live.items() if v in later or v in graph["outputs"]}

    copies = sum(size(o) for o in graph["outputs"]
                 if o in {x["id"] for x in graph["inputs"]})
    peak = max(peak, sum(live.values()) + copies)
    if plan["peak_activation_bytes"] != peak:
        return f"peak {plan['peak_activation_bytes']} != {peak}"
    return None


def check_plan(graph, plan, seed=0):
    """Return None, or (stage, reason) for the first problem found."""
    report = verifier.verify_plan(graph, adapt(graph, plan), seed=seed)
    for stage in ("canonical", "structural", "coverage"):
        if report[stage] != "ok":
            return stage, report[stage]
    if not report["ok"]:
        return "semantic", str(report["semantic"])
    problem = check_metadata(graph, plan)
    return ("metadata", problem) if problem else None


def reference(graph, feeds):
    """The canonical graph in float64, sharing no code with mini_ail."""
    v = {k: np.asarray(a, np.float64) for k, a in feeds.items()}
    for node in graph["nodes"]:
        a = [v[x] for x in node["args"]]
        v[node["id"]] = {
            "rmsnorm": lambda: a[0] / np.sqrt((a[0] ** 2).mean(-1, keepdims=True) + 1e-5),
            "silu": lambda: a[0] / (1 + np.exp(-a[0])),
            "matmul": lambda: a[0] @ a[1],
            "multiply": lambda: a[0] * a[1],
            "add": lambda: a[0] + a[1],
        }[node["op"]]()
    return {o: v[o] for o in graph["outputs"]}


def ffn(batch, hidden, inner):
    source = (mini_ail.CANONICAL_FFN
              .replace("[8, 8192]", f"[{batch}, {hidden}]")
              .replace("[8192, 28672]", f"[{hidden}, {inner}]")
              .replace("[28672, 8192]", f"[{inner}, {hidden}]"))
    return mini_ail.build(source)


def make_feeds(graph, seed, scale):
    rng = np.random.default_rng(seed)
    out = {}
    for item in graph["inputs"]:
        a = rng.standard_normal(item["shape"], dtype=np.float32)
        if scale == "0.02":
            a *= np.float32(0.02)
        elif item["kind"] == "param":
            a /= np.float32(np.sqrt(item["shape"][0]))
        out[item["id"]] = a
    return out


def forced_plan(graph, width):
    """A plan with a given chunk width (None: not fused), as plan() lays it out."""
    steps = mini_ail._steps(graph, width)
    fused = [s["id"] for s in steps if s["kind"] == "gated_matmul"]
    return {"steps": steps, "chunk": width, "fused": fused,
            "order": [s["id"] for s in steps],
            "peak_activation_bytes": mini_ail._account(graph, steps)}


def mutations():
    graph = ffn(8, 512, 1024)
    good = mini_ail.plan(graph, budget=64 * 1024)
    step = next(i for i, s in enumerate(good["steps"]) if s["kind"] == "gated_matmul")
    print(f"native plan: {good['order']}, chunk {good['chunk']}, "
          f"peak {good['peak_activation_bytes']}")
    print("accepted unmodified:", check_plan(graph, good) is None)

    def fused(p):
        return p["steps"][step]

    def width(value):
        def change(p):
            fused(p)["chunk"] = value
        return change

    def add_first(p):
        p["steps"].insert(step, p["steps"].pop())
        p["order"] = [s["id"] for s in p["steps"]]

    def drop_add(p):
        p["steps"].pop()
        p["order"].pop()

    cases = {
        "1 swap up and gate": lambda p: fused(p)["args"].__setitem__(
            slice(0, 2), fused(p)["args"][1::-1]),
        "2 remove an operation": drop_add,
        "3 change fused input": lambda p: fused(p)["args"].__setitem__(3, "input"),
        "4 chunk width 0": width(0),
        "4 chunk width -1": width(-1),
        "4 chunk width too large": width(1025),
        "5 false out_bytes": lambda p: fused(p).__setitem__("out_bytes", 1),
        "6 false workspace": lambda p: fused(p).__setitem__("workspace_bytes", 1),
        "7 false peak": lambda p: p.__setitem__("peak_activation_bytes", 1),
        "8 break a dependency": add_first,
    }
    feeds = make_feeds(graph, 0, "0.02")
    want = reference(graph, feeds)["n6"]
    all_rejected = True
    for name, change in cases.items():
        plan = copy.deepcopy(good)
        change(plan)
        found = check_plan(graph, plan)
        alone = verifier.verify_plan(graph, adapt(graph, plan))["ok"]
        all_rejected &= found is not None
        print(f"{name:26} {'rejected' if found else 'ACCEPTED'} "
              f"[v0.5 alone: {'accepts' if alone else 'rejects'}] "
              f"{found[0] + ': ' + found[1][:75] if found else ''}")

    # 9: a graph computing down @ product must not be accepted as the fusion.
    # Identity weights make both orders agree, so only structure can catch it.
    swapped = ffn(4, 4, 4)
    final = next(n for n in swapped["nodes"] if n["id"] == "n5")
    final["args"] = final["args"][::-1]
    plan = {"steps": [{"op": "rmsnorm", "args": ["input"], "out": "n0"},
                      {"op": "gated_matmul", "args": ["up", "gate", "down", "n0"],
                       "out": "n5"},
                      {"op": "add", "args": ["input", "n5"], "out": "n6"}],
            "outputs": ["n6"]}
    eyes = {i["id"]: np.eye(4, dtype=np.float32) for i in swapped["inputs"]}
    report = verifier.verify_plan(swapped, plan, feeds=eyes)
    all_rejected &= not report["ok"]
    print(f"{'9 reversed final operands':26} "
          f"{'rejected' if not report['ok'] else 'ACCEPTED'} {report['coverage'][:75]}")

    bad = copy.deepcopy(good)
    fused(bad)["chunk"] = -1
    out = mini_ail._execute(graph, feeds, bad["steps"])["n6"]
    print(f"executing chunk -1 anyway: no error; output equals the input: "
          f"{np.array_equal(out, feeds['input'])}; allclose to reference: "
          f"{np.allclose(out, want, rtol=RTOL, atol=ATOL)}")
    return all_rejected


def numerics():
    rows = []
    grid = [(b, h, i) for b in (1, 2, 8, 16, 32) for h in (128, 256, 512)
            for i in (256, 512, 1024)]
    checked, slack, chosen, refused, chunked = 0, [], 0, 0, 0
    for batch, hidden, inner in grid:
        graph = ffn(batch, hidden, inner)
        widths = {"direct": None, "full": inner, "third": inner // 3, "w37": 37, "w1": 1}
        plans = {k: forced_plan(graph, w) for k, w in widths.items()}
        for name, plan in plans.items():
            problem = check_plan(graph, plan)
            if problem:
                raise SystemExit(f"{batch},{hidden},{inner},{name}: {problem}")
            checked += 1
            feeds = make_feeds(graph, 0, "0.02")
            mini_ail._execute(graph, feeds, plan["steps"])
            tracemalloc.start()
            mini_ail._execute(graph, feeds, plan["steps"])
            traced = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            slack.append((traced - plan["peak_activation_bytes"], len(plan["steps"])))
        direct_peak = mini_ail.plan(graph)["peak_activation_bytes"]
        for fraction in (1.0, 0.8, 0.6, 0.5, 0.4):
            try:
                plan = mini_ail.plan(graph, int(direct_peak * fraction))
            except mini_ail.BudgetError:
                refused += 1
                continue
            problem = check_plan(graph, plan)
            if problem:
                raise SystemExit(f"{batch},{hidden},{inner},{fraction}: {problem}")
            chosen += 1
            chunked += plan["chunk"] is not None
        for scale in ("0.02", "unit"):
            for seed in range(5):
                feeds = make_feeds(graph, seed, scale)
                want = reference(graph, feeds)["n6"]
                direct = None
                for name, plan in plans.items():
                    got = mini_ail._execute(graph, feeds, plan["steps"])["n6"]
                    direct = got if direct is None else direct
                    diff = np.abs(got - want)
                    rows.append({
                        "batch": batch, "hidden": hidden, "inner": inner,
                        "scale": scale, "seed": seed, "plan": name,
                        "max_abs": float(diff.max()), "mean_abs": float(diff.mean()),
                        "max_rel": float((diff / np.maximum(np.abs(want), 1e-12)).max()),
                        "rel_l2": float(np.linalg.norm(got - want) / np.linalg.norm(want)),
                        "allclose_reference": bool(np.allclose(got, want, rtol=RTOL, atol=ATOL)),
                        "allclose_direct": bool(np.allclose(got, direct, rtol=RTOL, atol=ATOL)),
                        "nonfinite": int((~np.isfinite(got)).sum()),
                    })
    with open("numerical_equivalence.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(grid)} shapes, {checked} plans checked, {len(rows)} executions")
    print(f"plan() output accepted: {chosen} plans ({chunked} chunked); "
          f"{refused} budgets refused")
    low = min(s for s, _ in slack)
    over = max(s - 4096 - 512 * n for s, n in slack)
    print(f"traced minus planned: min {low}, max {max(s for s, _ in slack)} bytes; "
          f"beyond 4096+512*steps: {max(over, 0)}")
    for scale in ("0.02", "unit"):
        part = [r for r in rows if r["scale"] == scale]
        print(f"scale {scale}: fail vs float64 reference "
              f"{sum(not r['allclose_reference'] for r in part)}/{len(part)}, "
              f"fail vs direct {sum(not r['allclose_direct'] for r in part)}/{len(part)}, "
              f"max rel_L2 {max(r['rel_l2'] for r in part):.1e}, "
              f"max abs {max(r['max_abs'] for r in part):.1e}, "
              f"non-finite {sum(r['nonfinite'] for r in part)}")


def timing(repetitions=30):
    for batch, hidden, inner, budgets in ((8, 512, 1024, [64 * 1024, 56 * 1024]),
                                          (8, 1024, 16384, [1 << 20, 1 << 19])):
        graph = ffn(batch, hidden, inner)
        feeds = make_feeds(graph, 0, "0.02")
        plans = {"direct": mini_ail.plan(graph), "fused full": forced_plan(graph, inner)}
        for budget in budgets:
            plans[f"{budget // 1024} KiB"] = mini_ail.plan(graph, budget)
        samples = {k: [] for k in plans}
        order = list(plans)
        for plan in plans.values():
            mini_ail._execute(graph, feeds, plan["steps"])
        for _ in range(repetitions):
            random.shuffle(order)
            for name in order:
                start = time.perf_counter()
                mini_ail._execute(graph, feeds, plans[name]["steps"])
                samples[name].append(time.perf_counter() - start)
        print(f"B={batch} H={hidden} I={inner}, {repetitions} repetitions (ms)")
        base = statistics.median(samples["direct"])
        for name, plan in plans.items():
            s = samples[name]
            print(f"  {name:11} chunk {str(plan['chunk']):6} peak "
                  f"{plan['peak_activation_bytes']:8} median {1000 * statistics.median(s):7.2f} "
                  f"min {1000 * min(s):7.2f} max {1000 * max(s):7.2f}  "
                  f"ratio {statistics.median(s) / base:.3f}")
        for label, action in (("plan()", lambda: mini_ail.plan(graph, budgets[0])),
                              ("check_plan()", lambda: check_plan(graph, plans["direct"]))):
            t = []
            for _ in range(5):
                start = time.perf_counter()
                action()
                t.append(time.perf_counter() - start)
            print(f"  {label:13} median {1000 * statistics.median(t):8.2f} ms")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) == 2 else ""
    if mode == "mutations":
        sys.exit(0 if mutations() else 1)
    elif mode == "numerics":
        numerics()
    elif mode == "timing":
        timing()
    else:
        sys.exit(__doc__)
