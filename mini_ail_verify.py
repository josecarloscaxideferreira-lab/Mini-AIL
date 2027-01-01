#!/usr/bin/env python3
"""mini_ail_verify.py — Mini-AIL verifier v0.5.1, its stand-in scheduler and tests.

Changes from mini_ail8.txt: the final matmul of a gated_matmul fusion must have
its operands in order, its output width may differ from its input width, and
one test expectation was corrected.

    python3 mini_ail_verify.py

1. Graph      — canonical FFN (7 nodes)
2. Scheduler  — candidate plans: plain, gated_mul, fused_gate_mul, gated_matmul
3. Verifier   — v0.5: canonical validation, feed validation, structural,
                coverage via verifier-owned fusion registry, internal-use,
                multi-output, multi-seed, dtype consistency
4. Tests      — 23 unit tests (verifier v0.5) + 8 integration tests (scheduler -> verifier)
"""
import sys
import numpy as np

VERSION = "0.1"
DTYPE = "float32"
EPS = 1e-5
DTYPES = {"float32": np.float32, "float16": np.float16}

CANON_ARITY = {"rmsnorm": 1, "silu": 1, "multiply": 2, "add": 2, "matmul": 2}
FUSED_OPS = {"gated_mul": 2, "fused_gate_mul": 3, "gated_matmul": 4}
PLAN_ARITY = {**CANON_ARITY, **FUSED_OPS}


def shape_for(op, arg_shapes):
    if op in ("rmsnorm", "silu"):
        return tuple(arg_shapes[0])
    if op in ("multiply", "add", "gated_mul"):
        a, b = tuple(arg_shapes[0]), tuple(arg_shapes[1])
        if a != b:
            raise ValueError(f"{op}: {a} vs {b}")
        return a
    if op == "matmul":
        a, b = tuple(arg_shapes[0]), tuple(arg_shapes[1])
        if len(a) != 2 or len(b) != 2 or a[1] != b[0]:
            raise ValueError(f"matmul: {a} @ {b}")
        return (a[0], b[1])
    if op == "fused_gate_mul":
        a, x, gate = (tuple(s) for s in arg_shapes)
        if x[1] != gate[0] or a != (x[0], gate[1]):
            raise ValueError(f"fused_gate_mul: a={a}, x={x}, gate={gate}")
        return a
    if op == "gated_matmul":
        up, gate, down, x = (tuple(s) for s in arg_shapes)
        if not all(len(s) == 2 for s in (up, gate, down, x)):
            raise ValueError("gated_matmul: rank-2 required")
        H, I = up
        # The output width is down's; it need not equal the input width H.
        if gate != (H, I) or down[0] != I or x[1] != H:
            raise ValueError(f"gated_matmul: incompatible {up},{gate},{down},{x}")
        return (x[0], down[1])
    raise ValueError(f"unknown op: {op}")


def dtype_for(op, arg_dtypes):
    ds = set(arg_dtypes)
    if len(ds) != 1:
        raise ValueError(f"{op}: mixed dtypes {sorted(ds)}")
    d = ds.pop()
    if d not in DTYPES:
        raise ValueError(f"{op}: unknown dtype {d!r}")
    return d


def kernel(op, args, v):
    if op == "rmsnorm":
        x = v[args[0]]
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS)
    if op == "silu":
        x = v[args[0]]
        return x / (1.0 + np.exp(-x))
    if op == "multiply":
        return v[args[0]] * v[args[1]]
    if op == "add":
        return v[args[0]] + v[args[1]]
    if op == "matmul":
        return v[args[0]] @ v[args[1]]
    if op == "gated_mul":
        a, b = v[args[0]], v[args[1]]
        return a * (b / (1.0 + np.exp(-b)))
    if op == "fused_gate_mul":
        a, x, gate = v[args[0]], v[args[1]], v[args[2]]
        g = x @ gate
        return a * (g / (1.0 + np.exp(-g)))
    if op == "gated_matmul":
        up, gate, down, x = v[args[0]], v[args[1]], v[args[2]], v[args[3]]
        g = x @ gate
        return ((x @ up) * (g / (1.0 + np.exp(-g)))) @ down
    raise ValueError(f"unknown op: {op}")


def _infer_graph(graph):
    errors = []
    shapes, dtypes, seen = {}, {}, set()
    for it in graph.get("inputs", []):
        sid = it.get("id")
        if not sid:
            errors.append("input missing id"); continue
        if sid in seen:
            errors.append(f"duplicate id {sid}")
        seen.add(sid)
        try:
            shape = tuple(it["shape"])
        except (KeyError, TypeError):
            errors.append(f"input {sid}: missing/invalid shape"); continue
        if not shape or any((not isinstance(d, int)) or d <= 0 for d in shape):
            errors.append(f"input {sid}: non-positive dim {shape}"); continue
        dt = it.get("dtype")
        if dt not in DTYPES:
            errors.append(f"input {sid}: unknown dtype {dt!r}"); continue
        shapes[sid] = shape
        dtypes[sid] = dt
    for n in graph.get("nodes", []):
        nid = n.get("id")
        if not nid:
            errors.append("node missing id"); continue
        if nid in seen:
            errors.append(f"duplicate id {nid}")
        seen.add(nid)
        op = n.get("op")
        if op not in CANON_ARITY:
            errors.append(f"{nid}: unknown canonical op {op!r}"); continue
        args = n.get("args", [])
        if len(args) != CANON_ARITY[op]:
            errors.append(f"{nid}: {op} arity {len(args)} != {CANON_ARITY[op]}"); continue
        missing_args = [a for a in args if a not in shapes]
        if missing_args:
            errors.append(f"{nid}: undefined args {missing_args}"); continue
        try:
            sh = shape_for(op, [shapes[a] for a in args])
            dt = dtype_for(op, [dtypes[a] for a in args])
        except ValueError as e:
            errors.append(f"{nid}: {e}"); continue
        if "shape" in n and tuple(n["shape"]) != sh:
            errors.append(f"{nid}: declared shape {n['shape']} != inferred {list(sh)}")
        if "dtype" in n and n["dtype"] != dt:
            errors.append(f"{nid}: declared dtype {n['dtype']!r} != inferred {dt!r}")
        shapes[nid] = sh
        dtypes[nid] = dt
    for oid in graph.get("outputs", []):
        if oid not in shapes:
            errors.append(f"output {oid!r} not defined")
    return errors, shapes, dtypes


def _validate_feeds(graph, feeds, shapes, dtypes):
    expected = {it["id"] for it in graph["inputs"]}
    given = set(feeds.keys())
    if given - expected:
        return f"unexpected feeds: {sorted(given - expected)}"
    if expected - given:
        return f"missing feeds: {sorted(expected - given)}"
    for sid in sorted(expected):
        arr = np.asarray(feeds[sid])
        if tuple(arr.shape) != shapes[sid]:
            return f"feed {sid}: shape {arr.shape} != declared {list(shapes[sid])}"
        want = np.dtype(DTYPES[dtypes[sid]])
        if arr.dtype != want:
            return f"feed {sid}: dtype {arr.dtype} != declared {dtypes[sid]}"
    return None


def _check_internal(graph, covers, step_out):
    internal = set(covers) - {step_out}
    if not internal:
        return None
    problems = []
    for n in graph["nodes"]:
        if n["id"] in covers:
            continue
        for a in n.get("args", []):
            if a in internal:
                problems.append(f"{a} used by {n['id']}")
    for oid in graph.get("outputs", []):
        if oid in internal:
            problems.append(f"{oid} is graph output")
    return problems or None


def _match_gated_mul(graph, args, out_id):
    if len(args) != 2:
        return None, "gated_mul wants 2 args"
    a, b = args
    canon = {n["id"]: n for n in graph["nodes"]}
    out_node = canon.get(out_id)
    if not out_node or out_node["op"] != "multiply":
        return None, f"output {out_id!r} is not multiply"
    for n in graph["nodes"]:
        if n["op"] == "silu" and n["args"] == [b]:
            if set(out_node["args"]) == {a, n["id"]}:
                return [n["id"], out_id], None
    return None, f"no silu({b!r})->multiply({a!r},...) matching gated_mul({a!r},{b!r})"


def _match_fused_gate_mul(graph, args, out_id):
    if len(args) != 3:
        return None, "fused_gate_mul wants 3 args"
    a, x, gate = args
    canon = {n["id"]: n for n in graph["nodes"]}
    out_node = canon.get(out_id)
    if not out_node or out_node["op"] != "multiply":
        return None, f"output {out_id!r} is not multiply"
    for m in graph["nodes"]:
        if m["op"] == "matmul" and m["args"] == [x, gate]:
            for s in graph["nodes"]:
                if s["op"] == "silu" and s["args"] == [m["id"]]:
                    if set(out_node["args"]) == {a, s["id"]}:
                        return [m["id"], s["id"], out_id], None
    return None, f"no matmul({x!r},{gate!r})->silu->multiply({a!r},...)"


def _match_gated_matmul(graph, args, out_id):
    if len(args) != 4:
        return None, "gated_matmul wants 4 args"
    up, gate, down, x = args
    canon = {n["id"]: n for n in graph["nodes"]}
    out_node = canon.get(out_id)
    if not out_node or out_node["op"] != "matmul":
        return None, f"output {out_id!r} is not matmul"
    # Matrix multiplication does not commute: it must be (product, down).
    if len(out_node["args"]) != 2 or out_node["args"][1] != down:
        return None, f"output is not matmul(product, {down!r}): {out_node['args']}"
    n_mul_id = out_node["args"][0]
    n_mul = canon.get(n_mul_id)
    if not n_mul or n_mul["op"] != "multiply":
        return None, f"{n_mul_id!r} is not multiply"
    found_up = found_silu = None
    for arg_id in n_mul["args"]:
        cn = canon.get(arg_id)
        if not cn:
            continue
        if cn["op"] == "matmul" and cn["args"] == [x, up]:
            found_up = arg_id
        elif cn["op"] == "silu":
            found_silu = arg_id
    if not found_up or not found_silu:
        return None, f"multiply args {n_mul['args']} do not include matmul({x!r},{up!r}) and silu"
    silu_node = canon[found_silu]
    if len(silu_node["args"]) != 1:
        return None, "silu has wrong arity"
    n_gate_id = silu_node["args"][0]
    n_gate = canon.get(n_gate_id)
    if not n_gate or n_gate["op"] != "matmul" or n_gate["args"] != [x, gate]:
        return None, f"silu arg {n_gate_id!r} is not matmul({x!r},{gate!r})"
    return [found_up, n_gate_id, found_silu, n_mul_id, out_id], None


FUSION_MATCHERS = {
    "gated_mul": _match_gated_mul,
    "fused_gate_mul": _match_fused_gate_mul,
    "gated_matmul": _match_gated_matmul,
}


def derive_covers(graph, step):
    op = step["op"]
    if op in CANON_ARITY:
        return [step["out"]], None
    if op in FUSION_MATCHERS:
        return FUSION_MATCHERS[op](graph, step["args"], step["out"])
    return None, f"unknown op {op!r}"


def verify_plan(graph, plan, feeds=None, rtol=1e-5, atol=1e-6, seed=0):
    rep = {"ok": False, "canonical": None, "feeds": None,
           "structural": None, "coverage": None, "semantic": None, "seed": seed}

    cerr, shapes, dtypes = _infer_graph(graph)
    if cerr:
        rep["canonical"] = cerr[0]; return rep
    rep["canonical"] = "ok"

    if feeds is not None:
        ferr = _validate_feeds(graph, feeds, shapes, dtypes)
        if ferr:
            rep["feeds"] = ferr; return rep
        rep["feeds"] = "ok"
    else:
        rep["feeds"] = "random"

    input_ids = {it["id"] for it in graph["inputs"]}
    canon = {n["id"]: n for n in graph["nodes"]}
    p_shapes = {sid: shapes[sid] for sid in input_ids}
    p_dtypes = {sid: dtypes[sid] for sid in input_ids}
    produced = set(input_ids)
    steps_out = set()

    for i, st in enumerate(plan["steps"]):
        op, args, out = st.get("op"), st.get("args", []), st.get("out")
        if op not in PLAN_ARITY:
            rep["structural"] = f"step {i}: unknown op {op!r}"; return rep
        if len(args) != PLAN_ARITY[op]:
            rep["structural"] = f"step {i}: {op} wants {PLAN_ARITY[op]} args"; return rep
        for a in args:
            if a not in produced:
                rep["structural"] = f"step {i}: arg {a!r} not defined yet"; return rep
        if out in input_ids:
            rep["structural"] = f"step {i}: overwrites input {out!r}"; return rep
        if out in steps_out:
            rep["structural"] = f"step {i}: redefinition of {out!r}"; return rep
        try:
            sh = shape_for(op, [p_shapes[a] for a in args])
            dt = dtype_for(op, [p_dtypes[a] for a in args])
        except ValueError as e:
            rep["structural"] = f"step {i}: {e}"; return rep
        if "shape" in st and tuple(st["shape"]) != sh:
            rep["structural"] = f"step {i}: declared shape {st['shape']} != {list(sh)}"
            return rep
        if "dtype" in st and st["dtype"] != dt:
            rep["structural"] = f"step {i}: declared dtype {st['dtype']!r} != {dt!r}"
            return rep
        p_shapes[out] = sh
        p_dtypes[out] = dt
        produced.add(out)
        steps_out.add(out)
    rep["structural"] = "ok"

    covered = {}
    for i, st in enumerate(plan["steps"]):
        op = st["op"]
        covers, err = derive_covers(graph, st)
        if err:
            rep["coverage"] = f"step {i}: {err}"; return rep
        if op in CANON_ARITY:
            cn = canon.get(st["out"])
            if not cn or cn["op"] != op or list(cn["args"]) != list(st["args"]):
                rep["coverage"] = (f"step {i}: op/args do not match canonical node "
                                   f"{st['out']!r}")
                return rep
        if st.get("covers") is not None:
            if set(st["covers"]) != set(covers):
                rep["coverage"] = (f"step {i}: declared covers {st['covers']} "
                                   f"!= derived {covers}")
                return rep
        for c in covers:
            if c in covered:
                rep["coverage"] = (f"step {i}: canonical node {c!r} already covered "
                                   f"by step {covered[c]}")
                return rep
            if c not in canon:
                rep["coverage"] = f"step {i}: covers {c!r} not in canonical graph"
                return rep
            covered[c] = i
        if op in FUSED_OPS:
            ip = _check_internal(graph, covers, st["out"])
            if ip:
                rep["coverage"] = f"step {i}: internal node issue: {ip}"; return rep
    missing = set(canon) - set(covered)
    if missing:
        rep["coverage"] = f"canonical nodes not covered: {sorted(missing)}"; return rep
    rep["coverage"] = "ok"

    for oid in plan.get("outputs", []):
        if oid not in produced:
            rep["structural"] = f"output {oid!r} not produced"; return rep
    if set(plan.get("outputs", [])) != set(graph["outputs"]):
        rep["structural"] = f"outputs {plan.get('outputs')} != {graph['outputs']}"; return rep

    if feeds is None:
        rng = np.random.default_rng(seed)
        feeds = {it["id"]: (rng.standard_normal(tuple(it["shape"])) * 0.05).astype(
                     np.dtype(DTYPES[it["dtype"]]))
                 for it in graph["inputs"]}

    gv = {sid: np.asarray(feeds[sid], dtype=np.dtype(DTYPES[dtypes[sid]]))
          for sid in input_ids}
    pv = dict(gv)
    for node in graph["nodes"]:
        gv[node["id"]] = kernel(node["op"], node["args"], gv)
    for st in plan["steps"]:
        pv[st["out"]] = kernel(st["op"], st["args"], pv)

    worst = 0.0
    for oid in graph["outputs"]:
        a, b = gv[oid], pv[oid]
        if a.shape != b.shape:
            rep["semantic"] = f"output {oid}: shape {b.shape} != {a.shape}"; return rep
        if not np.allclose(a, b, rtol=rtol, atol=atol):
            rep["semantic"] = {"ok": False, "bad_output": oid,
                               "max_abs_diff": float(np.max(np.abs(a - b)))}
            return rep
        worst = max(worst, float(np.max(np.abs(a - b))))
    rep["semantic"] = {"ok": True, "max_abs_diff": worst}
    rep["ok"] = True
    return rep


def verify_multi(graph, plan, seeds=(0, 1, 2, 3, 4), **kw):
    results = [verify_plan(graph, plan, seed=s, **kw) for s in seeds]
    diffs = [r["semantic"]["max_abs_diff"] for r in results
             if isinstance(r["semantic"], dict)]
    return {"ok": all(r["ok"] for r in results),
            "worst_diff": max(diffs) if diffs else None,
            "seeds": list(seeds),
            "results": results}


# ---------------------------------------------------------------- graph, scheduler
def graph_ffn(B=2, H=8, I=16):
    return {
        "version": VERSION,
        "inputs": [
            {"id": "input", "kind": "input", "name": "input", "shape": [B, H], "dtype": DTYPE},
            {"id": "up",    "kind": "param", "name": "up",    "shape": [H, I], "dtype": DTYPE},
            {"id": "gate",  "kind": "param", "name": "gate",  "shape": [H, I], "dtype": DTYPE},
            {"id": "down",  "kind": "param", "name": "down",  "shape": [I, H], "dtype": DTYPE},
        ],
        "nodes": [
            {"id": "n0", "op": "rmsnorm",  "args": ["input"],       "shape": [B, H], "dtype": DTYPE},
            {"id": "n1", "op": "matmul",   "args": ["n0", "up"],    "shape": [B, I], "dtype": DTYPE},
            {"id": "n2", "op": "matmul",   "args": ["n0", "gate"],  "shape": [B, I], "dtype": DTYPE},
            {"id": "n3", "op": "silu",     "args": ["n2"],          "shape": [B, I], "dtype": DTYPE},
            {"id": "n4", "op": "multiply", "args": ["n1", "n3"],    "shape": [B, I], "dtype": DTYPE},
            {"id": "n5", "op": "matmul",   "args": ["n4", "down"],  "shape": [B, H], "dtype": DTYPE},
            {"id": "n6", "op": "add",      "args": ["input", "n5"], "shape": [B, H], "dtype": DTYPE},
        ],
        "outputs": ["n6"],
    }


def schedule(graph, kind="plain"):
    """Candidate plan generator. kinds: plain, gated_mul, fused_gate_mul, gated_matmul."""
    outs = list(graph["outputs"])
    if kind == "plain":
        steps = [{"id": f"s{i}", "op": n["op"], "args": list(n["args"]), "out": n["id"]}
                 for i, n in enumerate(graph["nodes"])]
        return {"steps": steps, "outputs": outs}
    if kind == "gated_mul":
        return {"steps": [
            {"id": "s0", "op": "rmsnorm",   "args": ["input"],       "out": "n0"},
            {"id": "s1", "op": "matmul",    "args": ["n0", "up"],    "out": "n1"},
            {"id": "s2", "op": "matmul",    "args": ["n0", "gate"],  "out": "n2"},
            {"id": "s3", "op": "gated_mul", "args": ["n1", "n2"],    "out": "n4",
             "covers": ["n3", "n4"]},
            {"id": "s4", "op": "matmul",    "args": ["n4", "down"],  "out": "n5"},
            {"id": "s5", "op": "add",       "args": ["input", "n5"], "out": "n6"},
        ], "outputs": outs}
    if kind == "fused_gate_mul":
        return {"steps": [
            {"id": "s0", "op": "rmsnorm",        "args": ["input"],            "out": "n0"},
            {"id": "s1", "op": "matmul",         "args": ["n0", "up"],         "out": "n1"},
            {"id": "s2", "op": "fused_gate_mul", "args": ["n1", "n0", "gate"], "out": "n4",
             "covers": ["n2", "n3", "n4"]},
            {"id": "s3", "op": "matmul",         "args": ["n4", "down"],       "out": "n5"},
            {"id": "s4", "op": "add",            "args": ["input", "n5"],      "out": "n6"},
        ], "outputs": outs}
    if kind == "gated_matmul":
        return {"steps": [
            {"id": "s0", "op": "rmsnorm",      "args": ["input"],                   "out": "n0"},
            {"id": "s1", "op": "gated_matmul", "args": ["up", "gate", "down", "n0"], "out": "n5",
             "covers": ["n1", "n2", "n3", "n4", "n5"]},
            {"id": "s2", "op": "add",          "args": ["input", "n5"],             "out": "n6"},
        ], "outputs": outs}
    raise ValueError(f"unknown schedule kind: {kind!r}")


def plan_plain(g):
    return schedule(g, "plain")


def plan_gated_mul(g, declare_covers=False):
    p = schedule(g, "gated_mul")
    if not declare_covers:
        for st in p["steps"]:
            st.pop("covers", None)
    return p


def plan_fused_gate_mul(g):
    return schedule(g, "fused_gate_mul")


def plan_gated_matmul(g):
    return schedule(g, "gated_matmul")


def feeds_for(g, seed=42):
    rng = np.random.default_rng(seed)
    return {it["id"]: (rng.standard_normal(tuple(it["shape"])) * 0.05).astype(
                np.dtype(DTYPES[it["dtype"]]))
            for it in g["inputs"]}


# ---------------------------------------------------------------- unit tests (v0.5)
def run_tests(seeds=(0, 1, 2, 3, 4)):
    rows = []

    def t(name, graph, plan, expect_ok, stage=None, prefix=None, feeds="__default__"):
        if feeds == "__default__":
            m = verify_multi(graph, plan, seeds=seeds)
            r0 = m["results"][0]
            worst = m["worst_diff"]
            ok_all = m["ok"]
        else:
            r0 = verify_plan(graph, plan, feeds=feeds, seed=0)
            worst = r0["semantic"]["max_abs_diff"] if isinstance(r0["semantic"], dict) else None
            ok_all = r0["ok"]
        ok = (ok_all == expect_ok)
        if stage:
            got = r0.get(stage)
            if prefix is not None:
                ok = ok and str(got or "").startswith(prefix)
            elif stage == "semantic" and isinstance(got, dict):
                ok = ok and (got["ok"] == expect_ok)
            else:
                ok = ok and (got == "ok")
        rows.append((name, ok))
        print(f"  {'PASS' if ok else 'FAIL'}  {name:52s} ok={ok_all!s:5s} "
              f"canon={str(r0['canonical'])[:8]:8s} feeds={str(r0['feeds'])[:22]:22s} "
              f"struct={str(r0['structural'])[:34]:34s} cov={str(r0['coverage'])[:44]:44s} "
              f"diff={worst}")
        return r0

    g = graph_ffn()

    print("UNIT — valid plans (6)")
    t("plain plan", g, plan_plain(g), True, stage="semantic")
    t("gated_mul plan (no covers)", g, plan_gated_mul(g, False), True, stage="semantic")
    t("gated_mul plan (matching covers)", g, plan_gated_mul(g, True), True, stage="semantic")
    t("fused_gate_mul plan", g, plan_fused_gate_mul(g), True, stage="semantic")
    t("gated_matmul plan", g, plan_gated_matmul(g), True, stage="semantic")

    g_multi = graph_ffn()
    g_multi["outputs"] = ["n6", "n4"]
    t("multi-output plan (n6, n4)", g_multi, plan_plain(g_multi), True, stage="semantic")

    print("UNIT — structural (5)")
    p = plan_plain(g); p["steps"].pop(3)
    t("dropped silu", g, p, False, stage="structural",
      prefix="step 3: arg 'n3' not defined yet")

    p = plan_plain(g)
    i4 = next(i for i, s in enumerate(p["steps"]) if s["out"] == "n4")
    i5 = next(i for i, s in enumerate(p["steps"]) if s["out"] == "n5")
    p["steps"][i4], p["steps"][i5] = p["steps"][i5], p["steps"][i4]
    t("wrong order (n5 before n4)", g, p, False, stage="structural",
      prefix="step 4: arg 'n4' not defined yet")

    p = plan_plain(g); p["steps"][1]["out"] = "n0"
    t("duplicate output id", g, p, False, stage="structural",
      prefix="step 1: redefinition")

    p = plan_plain(g); p["outputs"] = ["n5"]
    t("plan outputs != graph outputs", g, p, False, stage="structural",
      prefix="outputs ['n5'] != ['n6']")

    p = plan_plain(g); p["steps"][0]["dtype"] = "float16"
    t("step declared dtype mismatch", g, p, False, stage="structural",
      prefix="step 0: declared dtype 'float16' != 'float32'")

    print("UNIT — coverage (4)")
    p = plan_plain(g)
    p["steps"][1]["args"] = ["n0", "gate"]
    p["steps"][2]["args"] = ["n0", "up"]
    t("wrong wiring (up/gate matmuls swapped)", g, p, False, stage="coverage",
      prefix="step 1: op/args do not match canonical node")

    p = plan_gated_mul(g, True)
    p["steps"][3]["covers"] = ["n3"]
    t("declared covers != derived", g, p, False, stage="coverage",
      prefix="step 3: declared covers")

    p = plan_gated_mul(g, False)
    p["steps"][3]["args"] = ["n1", "n1"]
    t("gated_mul wrong args (no silu(n1))", g, p, False, stage="coverage",
      prefix="step 3:")

    p = plan_gated_matmul(g)
    p["steps"][1]["args"] = ["gate", "up", "down", "n0"]
    t("gated_matmul up/gate swapped", g, p, False, stage="coverage",
      prefix="step 1:")

    print("UNIT — internal use (2)")
    g2 = graph_ffn()
    g2["nodes"].append({"id": "n_extra", "op": "add", "args": ["n3", "n1"],
                        "shape": [2, 16], "dtype": DTYPE})
    t("gated_mul internal n3 has external use",
      g2, plan_gated_mul(g2, False), False, stage="coverage",
      prefix="step 3: internal node issue")

    g3 = graph_ffn()
    g3["outputs"] = ["n6", "n3"]
    t("gated_mul internal n3 is graph output",
      g3, plan_gated_mul(g3, False), False, stage="coverage",
      prefix="step 3: internal node issue")

    print("UNIT — canonical validation (2)")
    g4 = graph_ffn(); g4["nodes"][2]["shape"] = [2, 32]
    t("canonical wrong declared shape", g4, plan_plain(g4), False, stage="canonical",
      prefix="n2: declared shape")

    g5 = graph_ffn(); g5["nodes"][2]["dtype"] = "float16"
    t("canonical wrong declared dtype", g5, plan_plain(g5), False, stage="canonical",
      prefix="n2: declared dtype")

    print("UNIT — feed validation (4)")
    f = feeds_for(g)
    f_missing = {k: v for k, v in f.items() if k != "down"}
    t("feed missing 'down'", g, plan_plain(g), False, stage="feeds",
      prefix="missing feeds: ['down']", feeds=f_missing)

    f_extra = dict(f); f_extra["extra"] = np.zeros((2, 8), np.float32)
    t("feed extra id", g, plan_plain(g), False, stage="feeds",
      prefix="unexpected feeds: ['extra']", feeds=f_extra)

    f_shape = dict(f); f_shape["input"] = np.zeros((3, 8), np.float32)
    t("feed wrong shape", g, plan_plain(g), False, stage="feeds",
      prefix="feed input: shape (3, 8) != declared [2, 8]", feeds=f_shape)

    f_dtype = dict(f); f_dtype["input"] = f["input"].astype(np.float64)
    t("feed wrong dtype", g, plan_plain(g), False, stage="feeds",
      prefix="feed input: dtype float64 != declared float32", feeds=f_dtype)

    return all(ok for _, ok in rows), rows


# ---------------------------------------------------------------- integration tests
def integration_tests(seeds=(0, 1, 2, 3, 4)):
    g = graph_ffn()
    rows = []

    def it(name, plan, expect_ok, stage=None, prefix=None):
        m = verify_multi(g, plan, seeds=seeds)
        r0 = m["results"][0]
        ok = (m["ok"] == expect_ok)
        if stage:
            got = r0.get(stage)
            if prefix is not None:
                ok = ok and str(got or "").startswith(prefix)
            elif stage == "semantic" and isinstance(got, dict):
                ok = ok and (got["ok"] == expect_ok)
            else:
                ok = ok and (got == "ok")
        rows.append((name, ok))
        print(f"  {'PASS' if ok else 'FAIL'}  {name:52s} ok={m['ok']!s:5s} "
              f"struct={str(r0['structural'])[:40]:40s} cov={str(r0['coverage'])[:44]:44s} "
              f"diff={m['worst_diff']}")
        return m

    print("INTEGRATION — scheduler output accepted (4)")
    for kind in ("plain", "gated_mul", "fused_gate_mul", "gated_matmul"):
        it(f"scheduler[{kind}] accepted", schedule(g, kind), True, stage="semantic")

    print("INTEGRATION — corrupted planner output rejected (4)")
    p = schedule(g, "gated_matmul")
    p["steps"][1]["args"] = ["gate", "up", "down", "n0"]
    it("corrupt: gated_matmul up/gate swapped", p, False, stage="coverage",
       prefix="step 1:")

    p = schedule(g, "gated_mul")
    p["steps"][3]["args"] = ["n1", "n1"]
    it("corrupt: gated_mul args no silu", p, False, stage="coverage", prefix="step 3:")

    p = schedule(g, "plain")
    p["steps"][1]["args"] = ["n0", "gate"]
    it("corrupt: plain up/gate args swapped", p, False, stage="coverage",
       prefix="step 1: op/args do not match canonical node")

    p = schedule(g, "gated_matmul")
    p["steps"].pop(2)  # drop the final add
    it("corrupt: gated_matmul plan drops add", p, False, stage="coverage",
       prefix="canonical nodes not covered: ['n6']")

    return all(ok for _, ok in rows), rows


def main():
    unit_ok, unit_rows = run_tests()
    int_ok, int_rows = integration_tests()
    all_rows = unit_rows + int_rows
    passed = sum(1 for _, ok in all_rows if ok)
    print()
    print("=" * 78)
    print(f"UNIT TESTS        : {sum(1 for _, ok in unit_rows if ok)}/{len(unit_rows)}")
    print(f"INTEGRATION TESTS : {sum(1 for _, ok in int_rows if ok)}/{len(int_rows)}")
    print(f"TOTAL             : {passed}/{len(all_rows)}")
    print("=" * 78)
    if passed == len(all_rows):
        print("VERDICT: ALL TESTS PASSED")
        print("  verifier accepts scheduler plans (plain + 3 fusions),")
        print("  rejects corrupted plans, missing feeds, wrong shapes/dtypes,")
        print("  uncovered canonical nodes, internal-node misuse, bad order.")
    else:
        print("VERDICT: FAILURES PRESENT — see rows above")
    return 0 if passed == len(all_rows) else 1


if __name__ == "__main__":
    sys.exit(main())
