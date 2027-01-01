"""Mini-AIL v0.1: a small, cost-aware tensor IR with a NumPy reference backend.

Run "python3 mini_ail.py" for the demo and
"python3 -m unittest -v" for the tests.
"""

import itertools
import json
import math
import re
import statistics
import time as _time

import numpy as np

VERSION = "0.1"
DTYPE = "float32"

SUPPORTED_OPS = {
    "rmsnorm", "matmul", "silu", "multiply", "add", "dropout"
}

# Operations with an effect. "rng" operations draw from one random stream, so
# a schedule must keep them in source order and run each exactly once.
EFFECTS = {"dropout": "rng"}

CANONICAL_FFN = """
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
"""

SMALL_FFN = """
input input = [2, 512]
param up    = [512, 1024]
param gate  = [512, 1024]
param down  = [1024, 512]
n0 = rmsnorm(input)
n1 = matmul(n0, up)
n2 = matmul(n0, gate)
n3 = silu(n2)
n4 = multiply(n1, n3)
n5 = matmul(n4, down)
n6 = add(input, n5)
output n6
"""

_IDENT = r"[A-Za-z_][A-Za-z0-9_]*"
_IDENT_RE = re.compile(_IDENT)
_DECL_RE = re.compile(
    rf"(input|param)\s+({_IDENT})\s*=\s*"
    r"\[\s*([0-9]+(?:\s*,\s*[0-9]+)*)\s*\]"
)
_NODE_RE = re.compile(rf"({_IDENT})\s*=\s*({_IDENT})\s*\((.*)\)")
_OUTPUT_RE = re.compile(rf"output\s+({_IDENT}(?:\s*,\s*{_IDENT})*)")

_GRAPH_KEYS = {"version", "inputs", "nodes", "outputs"}
_INPUT_KEYS = {"id", "kind", "name", "shape", "dtype"}
_NODE_KEYS = {"id", "op", "args", "shape", "dtype"}


# ------------------------------------------------------------
# Shape and graph validation
# ------------------------------------------------------------

def _shape(value, label="shape"):
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"{label} must be a non-empty list")

    result = []

    for dim in value:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
            raise ValueError(
                f"{label} dimensions must be positive integers"
            )
        result.append(int(dim))

    return result


def _numel(shape):
    return math.prod(shape)


def _infer(op, arg_shapes):
    if op in {"rmsnorm", "silu", "dropout"}:
        if len(arg_shapes) != 1:
            raise ValueError(f"{op} expects 1 argument")
        return list(arg_shapes[0])

    if op in {"multiply", "add"}:
        if len(arg_shapes) != 2:
            raise ValueError(f"{op} expects 2 arguments")

        if arg_shapes[0] != arg_shapes[1]:
            raise ValueError(
                f"{op} requires identical shapes: {arg_shapes}"
            )

        return list(arg_shapes[0])

    if op == "matmul":
        if len(arg_shapes) != 2:
            raise ValueError("matmul expects 2 arguments")

        left, right = arg_shapes

        if len(left) != 2 or len(right) != 2:
            raise ValueError("matmul supports rank-2 tensors only")

        if left[1] != right[0]:
            raise ValueError(
                f"matmul dimensions do not match: {left}, {right}"
            )

        return [left[0], right[1]]

    raise ValueError(f"unsupported operation: {op}")


def _check_keys(obj, allowed, label):
    unknown = sorted(str(key) for key in set(obj) - allowed)
    if unknown:
        raise ValueError(f"{label}: unknown fields {unknown}")


def _check_ident(ident, label):
    if (
        not isinstance(ident, str)
        or not _IDENT_RE.fullmatch(ident)
        or ident == "output"
    ):
        raise ValueError(f"{label} is not a valid identifier: {ident!r}")


def from_graph(graph):
    """Validate and normalize a serialized graph."""

    if not isinstance(graph, dict):
        raise ValueError("graph must be an object")

    _check_keys(graph, _GRAPH_KEYS, "graph")

    if graph.get("version") != VERSION:
        raise ValueError(
            f"unsupported graph version: {graph.get('version')!r}"
        )

    raw_inputs = graph.get("inputs")
    raw_nodes = graph.get("nodes")
    raw_outputs = graph.get("outputs")

    if not isinstance(raw_inputs, list) or not raw_inputs:
        raise ValueError("graph inputs must be a non-empty list")

    if not isinstance(raw_nodes, list) or not raw_nodes:
        raise ValueError("graph nodes must be a non-empty list")

    if not isinstance(raw_outputs, list) or not raw_outputs:
        raise ValueError("graph outputs must be a non-empty list")

    inputs = []
    nodes = []
    known = {}

    for item in raw_inputs:
        if not isinstance(item, dict):
            raise ValueError("input declarations must be objects")

        _check_keys(item, _INPUT_KEYS, "input declaration")

        ident = item.get("id")
        kind = item.get("kind")

        _check_ident(ident, "input id")

        if ident in known:
            raise ValueError(f"duplicate identifier: {ident}")

        if kind not in {"input", "param"}:
            raise ValueError(f"invalid input kind: {kind!r}")

        dtype = item.get("dtype", DTYPE)

        if dtype != DTYPE:
            raise ValueError(f"only {DTYPE} is supported")

        name = item.get("name", ident)

        if not isinstance(name, str):
            raise ValueError(f"input {ident}: name must be a string")

        shape = _shape(item.get("shape"), f"{ident} shape")

        inputs.append({
            "id": ident,
            "kind": kind,
            "name": name,
            "shape": shape,
            "dtype": dtype,
        })

        known[ident] = shape

    for item in raw_nodes:
        if not isinstance(item, dict):
            raise ValueError("nodes must be objects")

        _check_keys(item, _NODE_KEYS, "node")

        ident = item.get("id")
        op = item.get("op")
        args = item.get("args")

        _check_ident(ident, "node id")

        if ident in known:
            raise ValueError(f"duplicate identifier: {ident}")

        if not isinstance(op, str) or op not in SUPPORTED_OPS:
            raise ValueError(f"unsupported operation: {op!r}")

        if not isinstance(args, list):
            raise ValueError(f"node {ident}: args must be a list")

        if not all(isinstance(arg, str) for arg in args):
            raise ValueError(f"node {ident}: arguments must be strings")

        if any(arg not in known for arg in args):
            raise ValueError(
                f"node {ident}: undefined or forward reference"
            )

        inferred = _infer(
            op,
            [known[arg] for arg in args]
        )

        declared = _shape(item.get("shape"), f"{ident} shape")

        if declared != inferred:
            raise ValueError(
                f"node {ident}: declared shape {declared}, "
                f"inferred shape {inferred}"
            )

        dtype = item.get("dtype", DTYPE)

        if dtype != DTYPE:
            raise ValueError(f"node {ident}: only {DTYPE} is supported")

        nodes.append({
            "id": ident,
            "op": op,
            "args": list(args),
            "shape": inferred,
            "dtype": dtype,
        })

        known[ident] = inferred

    for output in raw_outputs:
        if not isinstance(output, str) or output not in known:
            raise ValueError(f"invalid graph output: {output!r}")

    if len(set(raw_outputs)) != len(raw_outputs):
        raise ValueError("duplicate graph output")

    return {
        "version": VERSION,
        "inputs": inputs,
        "nodes": nodes,
        "outputs": list(raw_outputs),
    }


# ------------------------------------------------------------
# DSL parser
# ------------------------------------------------------------

def build(source):
    """Parse Mini-AIL source text into a validated graph.

    The last statement must be "output a, b, ...". Shape and reference
    errors are reported by from_graph().
    """

    if not isinstance(source, str):
        raise TypeError("source must be a string")

    inputs = []
    nodes = []
    outputs = None
    known = {}

    for line_no, raw in enumerate(source.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()

        if not line:
            continue

        def fail(message):
            raise ValueError(f"line {line_no}: {message}")

        if outputs is not None:
            fail("no statement may follow output")

        match = _OUTPUT_RE.fullmatch(line)

        if match:
            outputs = [name.strip() for name in match.group(1).split(",")]

            for name in outputs:
                if name not in known:
                    fail(f"undefined output {name}")

            if len(set(outputs)) != len(outputs):
                fail("duplicate output")

            continue

        decl = _DECL_RE.fullmatch(line)
        node = None if decl else _NODE_RE.fullmatch(line)

        if decl:
            kind, name, dims = decl.groups()
        elif node:
            name, op, args_text = node.groups()
        else:
            fail(f"cannot parse {line!r}")

        if name == "output":
            fail("'output' is a reserved word")

        if name in known:
            fail(f"duplicate identifier {name}")

        if decl:
            shape = [int(d) for d in dims.split(",")]

            if any(d <= 0 for d in shape):
                fail("dimensions must be positive integers")

            inputs.append({
                "id": name,
                "kind": kind,
                "name": name,
                "shape": shape,
                "dtype": DTYPE,
            })
        else:
            if op not in SUPPORTED_OPS:
                fail(f"unsupported operation {op}")

            args = [arg.strip() for arg in args_text.split(",")]

            if not all(_IDENT_RE.fullmatch(arg) for arg in args):
                fail(f"malformed argument list ({args_text})")

            if any(arg not in known for arg in args):
                fail("undefined or forward reference")

            try:
                shape = _infer(op, [known[arg] for arg in args])
            except ValueError as error:
                fail(str(error))

            nodes.append({
                "id": name,
                "op": op,
                "args": args,
                "shape": shape,
                "dtype": DTYPE,
            })

        known[name] = shape

    if outputs is None:
        raise ValueError("missing output statement")

    return from_graph({
        "version": VERSION,
        "inputs": inputs,
        "nodes": nodes,
        "outputs": outputs,
    })


def to_graph(source):
    """Convert DSL source into a canonical graph."""
    return build(source)


def canonical_json(graph, indent=2):
    """Return deterministic JSON for a graph.

    The same graph always gives the same text. This is not a canonical
    form: renaming a node or reordering independent nodes changes it.
    """

    graph = from_graph(graph)

    return json.dumps(
        graph,
        sort_keys=True,
        indent=indent,
        separators=(",", ":") if indent is None else None
    )


# ------------------------------------------------------------
# Analytical cost model
# ------------------------------------------------------------

def _node_cost(node, shapes):
    op = node["op"]
    out_n = _numel(node["shape"])

    if op == "matmul":
        m, k = shapes[node["args"][0]]
        _, n = shapes[node["args"][1]]

        flops = 2 * m * k * n
        logical_bytes = 4 * (m * k + k * n + m * n)

    elif op in {"rmsnorm", "silu"}:
        flops = 4 * out_n
        logical_bytes = 8 * out_n

    elif op == "dropout":
        flops = 2 * out_n
        logical_bytes = 8 * out_n

    elif op in {"multiply", "add"}:
        flops = out_n
        logical_bytes = 12 * out_n

    else:
        raise ValueError(f"unsupported operation: {op}")

    return flops, logical_bytes


def count(graph):
    """Count analytical FLOPs and logical bytes."""

    graph = from_graph(graph)

    shapes = {
        item["id"]: item["shape"]
        for item in graph["inputs"]
    }

    rows = []
    total_flops = 0
    total_bytes = 0

    for node in graph["nodes"]:
        flops, nbytes = _node_cost(node, shapes)

        rows.append({
            "id": node["id"],
            "op": node["op"],
            "flops": flops,
            "logical_bytes": nbytes,
        })

        total_flops += flops
        total_bytes += nbytes

        shapes[node["id"]] = node["shape"]

    return {
        "version": VERSION,
        "nodes": rows,
        "total_flops": total_flops,
        "total_logical_bytes": total_bytes,
    }


# ------------------------------------------------------------
# NumPy execution
# ------------------------------------------------------------

def _prepare(graph, feeds):
    graph = from_graph(graph)

    if not isinstance(feeds, dict):
        raise TypeError("feeds must be a dictionary")

    expected = {
        item["id"]: item
        for item in graph["inputs"]
    }

    missing = sorted(set(expected) - set(feeds))
    extra = sorted(set(feeds) - set(expected))

    if missing:
        raise ValueError(f"missing feeds: {missing}")

    if extra:
        raise ValueError(f"unexpected feeds: {extra}")

    values = {}

    for ident, spec in expected.items():
        # Contiguous, aligned feeds let the kernels run without hidden copies.
        arr = np.require(feeds[ident], dtype=np.float32, requirements=["C", "A"])

        if list(arr.shape) != spec["shape"]:
            raise ValueError(
                f"feed {ident} has shape {list(arr.shape)}, "
                f"expected {spec['shape']}"
            )

        values[ident] = arr

    return graph, values


# Each kernel allocates its output (4 bytes per element) and at most the
# workspace returned by _workspace(). Peak-memory figures rest on this, and
# test_mini_ail.py checks it against traced allocations.

def _rmsnorm(x):
    out = np.empty(x.shape, np.float32)
    # One float64 row: large finite float32 values overflow when squared.
    row = np.empty(x.shape[-1], np.float64)

    width = x.shape[-1]

    for source, target in zip(x.reshape(-1, width), out.reshape(-1, width)):
        row[:] = source
        np.square(row, out=row)
        np.divide(source, math.sqrt(row.mean() + 1e-5), out=target)

    return out


def _silu(x, out, work):
    """Write x * sigmoid(x) into out. out may be x itself; work may not."""
    # x * sigmoid(x) = x * exp(min(x, 0)) / (1 + exp(-|x|)), with no overflow.
    # Clipping at -200 changes no float32 result and avoids -inf * 0.
    np.maximum(x, -200.0, out=work)
    np.minimum(work, 0.0, out=out)
    np.exp(out, out=out)
    np.multiply(out, work, out=out)
    np.abs(work, out=work)
    np.negative(work, out=work)
    np.exp(work, out=work)
    np.add(work, 1.0, out=work)
    np.divide(out, work, out=out)
    return out


def _workspace(node):
    if node["op"] == "rmsnorm":
        return 8 * node["shape"][-1]

    if node["op"] == "silu":
        return 4 * _numel(node["shape"])

    return 0


def _dropout(x, out, rng):
    """Keep each element with probability 1/2 and double what is kept."""
    rng.random(dtype=np.float32, out=out)
    np.multiply(out, 2.0, out=out)
    np.floor(out, out=out)          # 0 or 1
    np.multiply(out, 2.0, out=out)  # 0 or 2
    return np.multiply(out, x, out=out)


def _kernel(node, args, rng=None):
    op = node["op"]

    if op == "rmsnorm":
        return _rmsnorm(args[0])

    out = np.empty(node["shape"], np.float32)

    if op == "dropout":
        return _dropout(args[0], out, rng)

    if op == "silu":
        return _silu(args[0], out, np.empty(node["shape"], np.float32))

    ufunc = {"matmul": np.matmul, "multiply": np.multiply, "add": np.add}[op]
    return ufunc(args[0], args[1], out=out)


def _fused_kernel(step, u, g, d, a):
    """(a@u * silu(a@g)) @ d, computed over column blocks of u and g."""
    width = step.get("chunk")
    if not isinstance(width, int) or isinstance(width, bool) or width < 1:
        raise ValueError(f"chunk width must be a positive integer, got {width!r}")

    m, _ = a.shape
    k, n = d.shape
    out = np.zeros((m, n), np.float32)
    term = np.empty((m, n), np.float32)

    for start in range(0, k, step["chunk"]):
        stop = min(start + step["chunk"], k)
        shape = (m, stop - start)
        left = np.matmul(a, u[:, start:stop], out=np.empty(shape, np.float32))
        gate = np.matmul(a, g[:, start:stop], out=np.empty(shape, np.float32))
        _silu(gate, gate, np.empty(shape, np.float32))
        np.multiply(left, gate, out=left)
        np.matmul(left, d[start:stop], out=term)
        np.add(out, term, out=out)
        del left, gate

    return out


# ------------------------------------------------------------
# Schedules, peak memory and budgets
# ------------------------------------------------------------

class BudgetError(ValueError):
    """No available schedule fits the activation budget."""


def _match_gated(node, by_id, uses, outputs):
    """Match y = matmul(multiply(matmul(a, u), silu(matmul(a, g))), d)."""

    def private(ident, op):
        found = by_id.get(ident)
        if found and found["op"] == op and uses[ident] == 1 and ident not in outputs:
            return found
        return None

    if node["op"] != "matmul":
        return None

    product = private(node["args"][0], "multiply")

    if not product:
        return None

    for left_id, silu_id in (product["args"], product["args"][::-1]):
        left = private(left_id, "matmul")
        silu = private(silu_id, "silu")
        gate = private(silu["args"][0], "matmul") if silu else None

        if left and gate and left["args"][0] == gate["args"][0]:
            return {
                "members": [left["id"], gate["id"], silu["id"], product["id"]],
                "args": [left["args"][1], gate["args"][1], node["args"][1],
                         left["args"][0]],
            }

    return None


def _steps(graph, chunk=None, only=None):
    """The execution steps of a graph; chunk=None means no fusion.

    only is a set of final node ids: fuse just those blocks (None: all).
    """

    by_id = {node["id"]: node for node in graph["nodes"]}
    uses = {}

    for node in graph["nodes"]:
        for arg in node["args"]:
            uses[arg] = uses.get(arg, 0) + 1

    fused = {}

    if chunk is not None:
        for node in graph["nodes"]:
            match = _match_gated(node, by_id, uses, set(graph["outputs"]))

            if match and (only is None or node["id"] in only):
                fused[node["id"]] = match

    skipped = {m for match in fused.values() for m in match["members"]}
    steps = []

    for node in graph["nodes"]:
        ident = node["id"]

        if ident in skipped:
            continue

        out_bytes = 4 * _numel(node["shape"])

        if ident in fused:
            inner = by_id[fused[ident]["members"][0]]
            m = node["shape"][0]
            k = inner["shape"][1]
            width = min(chunk, k)
            steps.append({
                "id": ident,
                "kind": "gated_matmul",
                "args": fused[ident]["args"],
                "chunk": width,
                "out_bytes": out_bytes,
                # left, gate and silu workspace, plus one partial product
                "workspace_bytes": 12 * m * width + out_bytes,
            })
        else:
            steps.append({
                "id": ident,
                "kind": node["op"],
                "args": node["args"],
                "node": node,
                "out_bytes": out_bytes,
                "workspace_bytes": _workspace(node),
            })

    return steps


def _releases(steps, outputs):
    """For each step, the computed values that are dead once it has run."""

    last = {}

    for index, step in enumerate(steps):
        last[step["id"]] = index

        for arg in step["args"]:
            if arg in last:
                last[arg] = index

    release = [[] for _ in steps]

    for ident, index in last.items():
        if ident not in outputs:
            release[index].append(ident)

    return release


def _account(graph, steps):
    """Peak bytes of array data allocated while executing the steps."""

    release = _releases(steps, set(graph["outputs"]))
    size = {}
    live = 0
    peak = 0

    for step, dead in zip(steps, release):
        size[step["id"]] = step["out_bytes"]
        peak = max(peak, live + step["out_bytes"] + step["workspace_bytes"])
        live += step["out_bytes"]
        live -= sum(size[ident] for ident in dead)

    # Outputs that are also feeds are copied before returning.
    shapes = {item["id"]: item["shape"] for item in graph["inputs"]}
    copies = sum(4 * _numel(shapes[o]) for o in graph["outputs"] if o in shapes)
    return max(peak, live + copies)


class ScheduleError(ValueError):
    """A schedule breaks a data or effect dependency."""


def _requirements(steps):
    """For each step, the indices of the steps that must run before it."""

    index = {step["id"]: i for i, step in enumerate(steps)}
    required = [{index[a] for a in step["args"] if a in index} for step in steps]
    previous = None

    for i, step in enumerate(steps):
        if step["kind"] in EFFECTS:
            if previous is not None:
                required[i].add(previous)
            previous = i

    return required


def check_order(source_steps, ordered_steps):
    """Raise ScheduleError unless ordered_steps is a legal reordering."""

    ids = [step["id"] for step in source_steps]
    order = [step["id"] for step in ordered_steps]

    if sorted(ids) != sorted(order):
        raise ScheduleError("every step must run exactly once")

    position = {ident: i for i, ident in enumerate(order)}

    for i, before in enumerate(_requirements(source_steps)):
        for j in before:
            if position[ids[j]] > position[ids[i]]:
                raise ScheduleError(f"{ids[j]} must run before {ids[i]}")


def _best_order(steps, outputs, max_states=4096):
    """An order of least peak among all legal orders.

    Exhaustive dynamic programming over the sets of finished steps. Returns
    None if more than max_states sets would be needed.
    """

    required = [sum(1 << j for j in before) for before in _requirements(steps)]
    index = {step["id"]: i for i, step in enumerate(steps)}
    consumers = [0] * len(steps)

    for i, step in enumerate(steps):
        for arg in step["args"]:
            if arg in index:
                consumers[index[arg]] |= 1 << i

    full = (1 << len(steps)) - 1
    memo = {full: (0, None)}

    def live(done):
        return sum(
            step["out_bytes"]
            for i, step in enumerate(steps)
            if done >> i & 1
            and (step["id"] in outputs or consumers[i] & ~done)
        )

    def solve(done):
        if done in memo:
            return memo[done][0]

        if len(memo) >= max_states:
            raise OverflowError

        held = live(done)
        best = None

        for i, step in enumerate(steps):
            if done >> i & 1 or required[i] & ~done:
                continue

            here = held + step["out_bytes"] + step["workspace_bytes"]
            peak = max(here, solve(done | 1 << i))

            if best is None or peak < best[0]:
                best = (peak, i)

        memo[done] = best
        return best[0]

    try:
        solve(0)
    except (OverflowError, RecursionError):
        return None

    done, order = 0, []

    while done != full:
        i = memo[done][1]
        order.append(steps[i])
        done |= 1 << i

    return order


def _schedule(graph, chunk, only=None):
    """Source order, or a legal order with a lower peak if one is found."""

    steps = _steps(graph, chunk, only)
    better = _best_order(steps, set(graph["outputs"]))

    if better and _account(graph, better) < _account(graph, steps):
        check_order(steps, better)
        return better

    return steps


# Beyond this many gated blocks, subsets of them are not searched.
MAX_PARTIAL_BLOCKS = 8


def _floor(steps, outputs):
    """No order of these steps can peak below this many bytes."""

    size = {s["id"]: s["out_bytes"] for s in steps}
    # A step needs its output, workspace and computed arguments at once.
    at_once = max(
        s["out_bytes"] + s["workspace_bytes"]
        + sum(size[a] for a in set(s["args"]) if a in size)
        for s in steps
    )
    # Every computed output is still held at the end.
    return max(at_once, sum(size[o] for o in outputs if o in size))


def _widest(graph, budget, only=None):
    """The widest chunk that fits when the blocks in only are fused.

    Returns ((chunk, steps, peak) or None, the smallest peak seen). The least
    peak over all orders never decreases as the chunk widens. If the order
    search gives up, the result still fits the budget but may not use the
    widest chunk.
    """

    low, high = 1, max(
        d for item in graph["inputs"] + graph["nodes"] for d in item["shape"]
    )
    found, smallest = None, None

    while low <= high:
        middle = (low + high) // 2
        candidate = _schedule(graph, middle, only)
        size = _account(graph, candidate)
        smallest = size if smallest is None else min(smallest, size)

        if size <= budget:
            found, low = (middle, candidate, size), middle + 1
        else:
            high = middle - 1

    return found, smallest


def _fuse_some(graph, budget):
    """Fuse only some gated blocks, for when all of them will not fit.

    Among the subsets that fit, takes the fewest blocks, then the fewest chunk
    passes, then the lowest peak. The preference is a rule of thumb: nothing
    here predicts which plan runs fastest.
    """

    shape = {x["id"]: x["shape"] for x in graph["inputs"] + graph["nodes"]}
    blocks = [s["id"] for s in _steps(graph, 1) if s["kind"] == "gated_matmul"]
    smallest = None

    if len(blocks) > MAX_PARTIAL_BLOCKS:
        return None, smallest

    def passes(steps):
        return sum(
            -(-shape[s["args"][0]][1] // s["chunk"])
            for s in steps if s["kind"] == "gated_matmul"
        )

    for count in range(1, len(blocks)):
        best = None

        for chosen in itertools.combinations(blocks, count):
            only = set(chosen)

            # Skip the order search when no order could fit.
            if _floor(_steps(graph, 1, only), graph["outputs"]) > budget:
                continue

            # Width 1 needs the least memory, so it decides feasibility.
            narrow = _schedule(graph, 1, only)
            size = _account(graph, narrow)
            smallest = size if smallest is None else min(smallest, size)

            if size > budget:
                continue

            found = _widest(graph, budget, only)[0] or (1, narrow, size)
            rank = (passes(found[1]), found[2])

            if best is None or rank < best[0]:
                best = (rank, found)

        if best:
            return best[1], smallest

    return None, smallest


def plan(graph, budget=None):
    """Choose a schedule whose activation peak is at most budget bytes.

    "Activations" are arrays allocated during execution, outputs included.
    Inputs, parameters, Python object overhead and BLAS internal buffers are
    not counted. Tried in turn: source order; a reordering; every gated
    feed-forward block chunked with the widest chunk that fits; and chunking
    only some of those blocks. Operations with effects keep their source
    order. BudgetError does not show that no schedule of any kind exists: one
    chunk width is shared, and the order search and the subset search are
    both bounded.
    """

    graph = from_graph(graph)
    steps = _steps(graph)
    peak = _account(graph, steps)
    chunk = None

    if budget is not None:
        if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
            raise ValueError("budget must be a non-negative integer (bytes)")

        if peak > budget:
            steps = _schedule(graph, None)
            peak = _account(graph, steps)

        if peak > budget:
            found, narrowest = _widest(graph, budget)
            smallest = min(peak, narrowest)

            if found is None:
                found, partial = _fuse_some(graph, budget)
                smallest = smallest if partial is None else min(smallest, partial)

            if found is None:
                raise BudgetError(
                    f"budget {budget} bytes; smallest peak found "
                    f"is {smallest} bytes"
                )

            chunk, steps, peak = found

    fused = [step["id"] for step in steps if step["kind"] == "gated_matmul"]

    return {
        "peak_activation_bytes": peak,
        "chunk": chunk,
        "fused": fused,
        "order": [step["id"] for step in steps],
        "steps": steps,
    }


# ------------------------------------------------------------
# Execution
# ------------------------------------------------------------

def _stream(graph, seed):
    """The random stream of one execution, or None if the graph needs none."""

    if not any(node["op"] in EFFECTS for node in graph["nodes"]):
        return None

    if seed is None:
        raise ValueError("this graph uses random operations: pass seed=")

    return np.random.default_rng(seed)


def run(graph, feeds, budget=None, seed=None):
    """Execute a graph with NumPy and return {output id: float32 array}.

    With a budget (bytes), raise BudgetError before computing anything if
    plan() cannot meet it.
    """

    graph, feeds = _prepare(graph, feeds)
    steps = plan(graph, budget)["steps"]
    return _execute(graph, feeds, steps, _stream(graph, seed))


def _execute(graph, feeds, steps, rng=None):
    """Execute planned steps, releasing each value after its last use."""

    values = dict(feeds)

    for step, dead in zip(steps, _releases(steps, set(graph["outputs"]))):
        args = [values[arg] for arg in step["args"]]

        if step["kind"] == "gated_matmul":
            values[step["id"]] = _fused_kernel(step, *args)
        else:
            values[step["id"]] = _kernel(step["node"], args, rng)

        args = None

        for ident in dead:
            del values[ident]

    # An output that is also an input is copied, so callers cannot alias feeds.
    return {
        ident: values[ident].copy() if ident in feeds else values[ident]
        for ident in graph["outputs"]
    }


# ------------------------------------------------------------
# Verification
# ------------------------------------------------------------

def verify(actual, reference, rtol=1e-4, atol=1e-5):
    """Compare arrays or output dictionaries."""

    if isinstance(actual, dict) and isinstance(reference, dict):
        if set(actual) != set(reference):
            raise AssertionError("output keys differ")

        for key in actual:
            if np.shape(actual[key]) != np.shape(reference[key]):
                raise AssertionError(f"output {key}: shapes differ")

            np.testing.assert_allclose(
                actual[key],
                reference[key],
                rtol=rtol,
                atol=atol,
                err_msg=f"output {key} differs"
            )

        return True

    if np.shape(actual) != np.shape(reference):
        raise AssertionError("shapes differ")

    np.testing.assert_allclose(
        actual,
        reference,
        rtol=rtol,
        atol=atol
    )

    return True


# ------------------------------------------------------------
# Runtime measurement
# ------------------------------------------------------------

def time(graph, feeds, n=5):
    """Measure CPU execution time in seconds, excluding validation."""

    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer")

    graph, feeds = _prepare(graph, feeds)

    steps = plan(graph)["steps"]
    _execute(graph, feeds, steps, _stream(graph, 0))  # Warm-up

    samples = []

    for _ in range(n):
        rng = _stream(graph, 0)
        start = _time.perf_counter()
        _execute(graph, feeds, steps, rng)
        samples.append(_time.perf_counter() - start)

    return {
        "unit": "seconds",
        "iterations": n,
        "samples": samples,
        "median": statistics.median(samples),
        "mean": statistics.mean(samples),
        "min": min(samples),
    }


# ------------------------------------------------------------
# Calibration-based prediction
# ------------------------------------------------------------

def _calibration_key(node, shapes):
    """Generate op|M|K|N|dtype calibration key."""

    op = node["op"]
    arg_shapes = [
        shapes[arg]
        for arg in node["args"]
    ]

    if op == "matmul":
        m, k = arg_shapes[0]
        _, n = arg_shapes[1]

    else:
        out = node["shape"]
        m = _numel(out[:-1]) if len(out) > 1 else 1
        k = out[-1]
        n = 1

    return f"{op}|{m}|{k}|{n}|{node['dtype']}"


def predict(graph, calib_db):
    """Estimate runtime by summing per-node calibration medians.

    Example calibration database:

        {
            "matmul|2|512|1024|float32": [
                0.0010,
                0.0011,
                0.0009
            ]
        }

    Entries may be:
      - a list of measurements in seconds;
      - a single numeric measurement;
      - a dictionary containing {"median": seconds}.

    This is a simple node-wise estimate, not a full-graph
    hardware latency prediction.
    """

    graph = from_graph(graph)

    if not isinstance(calib_db, dict):
        raise TypeError("calib_db must be a dictionary")

    shapes = {
        item["id"]: item["shape"]
        for item in graph["inputs"]
    }

    rows = []
    missing = []
    total = 0.0

    for node in graph["nodes"]:
        key = _calibration_key(node, shapes)
        entry = calib_db.get(key)

        estimate = None

        if isinstance(entry, bool):
            raise ValueError(f"invalid calibration value for {key}")

        if isinstance(entry, dict):
            if "median" in entry:
                estimate = float(entry["median"])

        elif isinstance(entry, (int, float)):
            estimate = float(entry)

        elif isinstance(entry, (list, tuple)) and entry:
            estimate = float(
                statistics.median(entry)
            )

        if estimate is not None:
            if not math.isfinite(estimate) or estimate < 0:
                raise ValueError(
                    f"invalid calibration value for {key}"
                )

            total += estimate

        else:
            missing.append(key)

        rows.append({
            "id": node["id"],
            "op": node["op"],
            "key": key,
            "predicted_seconds": estimate,
        })

        shapes[node["id"]] = node["shape"]

    return {
        "unit": "seconds",
        "method": "sum of per-node calibration medians",
        "nodes": rows,
        "missing_keys": sorted(set(missing)),
        "total_seconds": None if missing else total,
    }


# ------------------------------------------------------------
# Demo
# ------------------------------------------------------------

def _demo():
    costs = count(build(CANONICAL_FFN))
    print(f"canonical FFN: {len(costs['nodes'])} nodes")
    print(f"  total FLOPs:  {costs['total_flops']:,}")
    print(f"  total bytes:  {costs['total_logical_bytes']:,}")

    graph = build(SMALL_FFN)
    rng = np.random.default_rng(7)
    feeds = {
        item["id"]: rng.standard_normal(item["shape"], dtype=np.float32) * 0.02
        for item in graph["inputs"]
    }
    out = run(graph, feeds)["n6"]
    print(f"executed small FFN: out {out.shape}, finite={np.isfinite(out).all()}")

    canonical = build(CANONICAL_FFN)
    print(f"canonical activation peak: {plan(canonical)['peak_activation_bytes']:,}")
    moved = plan(canonical, budget=3 * 1024 * 1024)
    print(f"  reordered:  {moved['peak_activation_bytes']:,} (no chunking)")
    tight = plan(canonical, budget=1024 * 1024)
    print(f"  under 1 MiB: {tight['peak_activation_bytes']:,} (chunk {tight['chunk']:,})")


if __name__ == "__main__":
    _demo()
