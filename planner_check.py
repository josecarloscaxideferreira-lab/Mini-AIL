"""Compare mini_ail.plan() with an exhaustive search that shares none of its code.

    python3 planner_check.py        (about 4 minutes; exit code 1 on any wrong decision)

Small graphs only: every legal order, every chunk width and every subset of the
gated blocks is enumerated, with memory computed here from the graph.
"""
import itertools
import random

import mini_ail


def gated_blocks(graph):
    """{final id: (absorbed ids, [u, g, d, a])} for each private gated block."""
    nodes = {n["id"]: n for n in graph["nodes"]}
    uses = [a for n in graph["nodes"] for a in n["args"]] + graph["outputs"]

    def private(name, op):
        n = nodes.get(name)
        return n if n and n["op"] == op and uses.count(name) == 1 else None

    found = {}
    for n in graph["nodes"]:
        product = private(n["args"][0], "multiply") if n["op"] == "matmul" else None
        if not product:
            continue
        for x, y in (product["args"], product["args"][::-1]):
            left, act = private(x, "matmul"), private(y, "silu")
            gate = private(act["args"][0], "matmul") if act else None
            if left and gate and left["args"][0] == gate["args"][0]:
                found[n["id"]] = ([left["id"], gate["id"], act["id"], product["id"]],
                                  [left["args"][1], gate["args"][1], n["args"][1],
                                   left["args"][0]])
                break
    return found


def build_steps(graph, blocks, fused, width):
    """(id, args, output bytes, workspace bytes) with the given blocks fused."""
    shape = {x["id"]: x["shape"] for x in graph["inputs"] + graph["nodes"]}
    size = lambda s: 4 * s[0] * s[1]
    skipped = {m for f in fused for m in blocks[f][0]}
    steps = []
    for n in graph["nodes"]:
        name = n["id"]
        if name in skipped:
            continue
        args, work = n["args"], 0
        if name in fused:
            args = blocks[name][1]
            up, _, down, x = args
            m, w = shape[x][0], min(width, shape[up][1])
            work = 4 * m * (3 * w + shape[down][1])
        elif n["op"] == "silu":
            work = size(n["shape"])
        elif n["op"] == "rmsnorm":
            work = 8 * n["shape"][1]
        steps.append((name, args, size(n["shape"]), work))
    return steps


def least_peak(steps, outputs, shape):
    """Least peak over every legal order (search over sets of finished steps)."""
    ids = [s[0] for s in steps]
    index = {name: i for i, name in enumerate(ids)}
    needs = [{index[a] for a in s[1] if a in index} for s in steps]
    memo = {}

    def solve(done):
        if len(done) == len(steps):
            return 0
        if done not in memo:
            held = sum(steps[i][2] for i in done
                       if ids[i] in outputs
                       or any(i in needs[j] for j in range(len(steps)) if j not in done))
            memo[done] = min(
                max(held + steps[i][2] + steps[i][3], solve(done | {i}))
                for i in range(len(steps))
                if i not in done and needs[i] <= done)
        return memo[done]

    # An output that is also an input is copied after the last step.
    computed = sum(b for name, _, b, _ in steps if name in outputs)
    copies = sum(4 * shape[o][0] * shape[o][1] for o in outputs if o not in ids)
    return max(solve(frozenset()), computed + copies)


def candidates(graph):
    """{(fused blocks, width): least peak} for every subset and useful width."""
    blocks = gated_blocks(graph)
    shape = {x["id"]: x["shape"] for x in graph["inputs"] + graph["nodes"]}
    out = {(frozenset(), None): least_peak(build_steps(graph, blocks, (), 0),
                                           graph["outputs"], shape)}
    for count in range(1, len(blocks) + 1):
        for fused in itertools.combinations(blocks, count):
            widest = max(shape[blocks[f][1][0]][1] for f in fused)
            for width in range(1, widest + 1):
                steps = build_steps(graph, blocks, fused, width)
                out[frozenset(fused), width] = least_peak(steps, graph["outputs"], shape)
    return blocks, out


def judge(graph, tally):
    blocks, found = candidates(graph)
    everything = frozenset(blocks)
    shape = {x["id"]: x["shape"] for x in graph["inputs"] + graph["nodes"]}
    inner = {f: shape[blocks[f][1][0]][1] for f in blocks}
    direct = found[frozenset(), None]
    peaks = sorted(set(found.values()))
    budgets = sorted(set(peaks) | {p - 1 for p in peaks})
    if len(budgets) > 40:
        budgets = budgets[::len(budgets) // 40 + 1] + [budgets[-1]]

    def widest(fused, budget):
        return max((w for (f, w), p in found.items() if f == fused and w and p <= budget),
                   default=None)

    for budget in budgets:
        tally["budgets"] += 1
        fits = {f for (f, _), p in found.items() if p <= budget}
        try:
            plan = mini_ail.plan(graph, budget)
        except mini_ail.BudgetError:
            tally["refused"] += 1
            if fits:
                tally["WRONG: refused although a plan fits"] += 1
            continue
        tally["planned"] += 1
        if plan["peak_activation_bytes"] > budget:
            tally["WRONG: over budget"] += 1
        chosen = frozenset(plan["fused"])
        if plan["chunk"] is None:
            continue
        if direct <= budget:
            tally["WRONG: chunked although direct order fits"] += 1
            continue
        width = min(plan["chunk"], max(inner[f] for f in chosen))
        if width != widest(chosen, budget):
            tally["WRONG: not the widest chunk that fits"] += 1
        if chosen == everything:
            continue
        tally["planned by fusing only some blocks"] += 1
        if everything in fits:
            tally["WRONG: partial although fusing all fits"] += 1
        fewest = min(len(f) for f in fits if f)
        if len(chosen) != fewest:
            tally["WRONG: more blocks fused than needed"] += 1
            continue

        def rank(f):
            w = widest(f, budget)
            passes = sum(-(-inner[b] // min(w, inner[b])) for b in f)
            return passes, found[f, w]

        if rank(chosen) != min(rank(f) for f in fits if len(f) == fewest):
            tally["WRONG: a better-ranked subset exists"] += 1


def block(i, x, hidden, inner, out):
    decl = [f"param u{i} = [{hidden}, {inner}]", f"param g{i} = [{hidden}, {inner}]",
            f"param d{i} = [{inner}, {out}]"]
    body = [f"p{i} = matmul({x}, u{i})", f"q{i} = matmul({x}, g{i})",
            f"s{i} = silu(q{i})", f"r{i} = multiply(p{i}, s{i})",
            f"y{i} = matmul(r{i}, d{i})"]
    return decl, body


def random_graph(seed):
    r = random.Random(seed)
    m, h = r.choice([1, 2, 5]), r.choice([1, 3, 8, 24])
    decl, body = [f"input x = [{m}, {h}]", f"param w = [{h}, {h}]"], []
    pool = ["x"]
    for i in range(r.randint(1, 4)):
        a = r.choice(pool)
        op = r.choice(["rmsnorm", "silu", "add", "multiply", "matmul", "ffn", "ffn"])
        if op == "ffn":
            d, b = block(i, a, h, r.choice([1, 2, 8, 32]), h)
            decl += d
            body += b
            pool.append(f"y{i}")
        else:
            args = {"rmsnorm": [a], "silu": [a], "matmul": [a, "w"]}.get(op)
            body.append(f"v{i} = {op}({', '.join(args or [a, r.choice(pool)])})")
            pool.append(f"v{i}")
    outputs = dict.fromkeys([pool[-1]] + [r.choice(pool) for _ in range(r.randint(0, 1))])
    return mini_ail.build("\n".join(decl + body + ["output " + ", ".join(outputs)]))


def several_blocks(seed):
    """Two to four gated blocks with unlike sizes: where subsets matter."""
    r = random.Random(seed)
    m, h = r.choice([1, 2, 5]), r.choice([3, 8, 24])
    decl, body, pool, outputs = [f"input x = [{m}, {h}]"], [], ["x"], []
    for i in range(r.randint(2, 4)):
        out = r.choice([h, h, 64, 256])
        d, b = block(i, r.choice(pool), h, r.choice([1, 2, 8, 32, 64]), out)
        decl += d
        body += b
        if out == h and r.random() < 0.7:
            pool.append(f"y{i}")
        else:
            outputs.append(f"y{i}")
    if pool[-1] != "x":
        outputs.append(pool[-1])
    outputs = list(dict.fromkeys(outputs)) or [pool[-1]]
    return mini_ail.build("\n".join(decl + body + ["output " + ", ".join(outputs)]))


def two_heads():
    """A block that must be chunked beside one that costs memory when fused."""
    d1, b1 = block(1, "x", 64, 8192, 64)
    d2, b2 = block(2, "x", 64, 1, 4096)
    return mini_ail.build("\n".join(["input x = [2, 64]"] + d1 + d2 + b1 + b2
                                    + ["output y1, y2"]))


def main():
    names = (
        "graphs", "budgets", "planned", "planned by fusing only some blocks", "refused",
        "WRONG: over budget", "WRONG: chunked although direct order fits",
        "WRONG: not the widest chunk that fits", "WRONG: partial although fusing all fits",
        "WRONG: more blocks fused than needed", "WRONG: a better-ranked subset exists",
        "WRONG: refused although a plan fits")
    tally = {k: 0 for k in names}
    for graph in ([random_graph(seed) for seed in range(300)]
                  + [several_blocks(seed) for seed in range(700)]):
        tally["graphs"] += 1
        judge(graph, tally)
    for key, value in tally.items():
        print(f"{key:46} {value}")

    graph = two_heads()
    blocks = gated_blocks(graph)
    shape = {x["id"]: x["shape"] for x in graph["inputs"] + graph["nodes"]}
    print("\ntwo-block example, least peak at chunk width 1:")
    for label, fused in (("both fused", ("y1", "y2")), ("only the large one", ("y1",))):
        steps = build_steps(graph, blocks, fused, 1)
        print(f"  {label:20} {least_peak(steps, graph['outputs'], shape)}")
    try:
        plan = mini_ail.plan(graph, 40_000)
        print("  planner at 40,000:   fused", plan["fused"], "peak", plan["peak_activation_bytes"])
    except mini_ail.BudgetError as error:
        print("  planner at 40,000:   BudgetError:", error)
    return sum(v for k, v in tally.items() if k.startswith("WRONG"))


if __name__ == "__main__":
    raise SystemExit(1 if main() else 0)
