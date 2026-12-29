Absolutely. Below is the complete `mini_ail.py` source. Copy it into a plain-text editor and save it as **`mini_ail.py`** in your repository.

It implements the Mini-AIL v0.1 graph format, DSL parser, validation, analytical cost counting, NumPy execution, timing, calibration-based prediction, and output verification. It requires NumPy.

**Install dependency:**
```bash
pip install numpy
```

**`mini_ail.py`**

```python
"""Mini-AIL v0.1: canonical, cost-aware tensor IR reference implementation."""

import json
import math
import re
import statistics
import time as _time

import numpy as np

VERSION = "0.1"
DTYPE = "float32"

SUPPORTED_OPS = {
    "rmsnorm", "matmul", "silu", "multiply", "add"
}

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
"""

_DECL_RE = re.compile(
    r"^(input|param)\s+([A-Za-z_]\w*)\s*=\s*(\[[0-9,\s]+\])$"
)

_NODE_RE = re.compile(
    r"^([A-Za-z_]\w*)\s*=\s*([A-Za-z_]\w*)\((.*?)\)$"
)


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
    if op in {"rmsnorm", "silu"}:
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


def from_graph(graph):
    """Validate and normalize a serialized graph."""

    if not isinstance(graph, dict):
        raise ValueError("graph must be an object")

    if graph.get("version") != VERSION:
        raise ValueError(
            f"unsupported graph version: {graph.get('version')!r}"
        )

    raw_inputs = graph.get("inputs")
    raw_nodes = graph.get("nodes")
    raw_outputs = graph.get("outputs")

    if not isinstance(raw_inputs, list):
        raise ValueError("graph inputs must be a list")

    if not isinstance(raw_nodes, list):
        raise ValueError("graph nodes must be a list")

    if not isinstance(raw_outputs, list) or not raw_outputs:
        raise ValueError("graph outputs must be a non-empty list")

    inputs = []
    nodes = []
    known = {}

    for item in raw_inputs:
        if not isinstance(item, dict):
            raise ValueError("input declarations must be objects")

        ident = item.get("id")
        kind = item.get("kind")

        if not isinstance(ident, str) or not ident:
            raise ValueError("input id must be a non-empty string")

        if ident in known:
            raise ValueError(f"duplicate identifier: {ident}")

        if kind not in {"input", "param"}:
            raise ValueError(f"invalid input kind: {kind!r}")

        dtype = item.get("dtype", DTYPE)

        if dtype != DTYPE:
            raise ValueError(f"only {DTYPE} is supported")

        shape = _shape(item.get("shape"), f"{ident} shape")

        inputs.append({
            "id": ident,
            "kind": kind,
            "name": str(item.get("name", ident)),
            "shape": shape,
            "dtype": dtype,
        })

        known[ident] = shape

    for item in raw_nodes:
        if not isinstance(item, dict):
            raise ValueError("nodes must be objects")

        ident = item.get("id")
        op = item.get("op")
        args = item.get("args")

        if not isinstance(ident, str) or not ident:
            raise ValueError("node id must be a non-empty string")

        if ident in known:
            raise ValueError(f"duplicate identifier: {ident}")

        if op not in SUPPORTED_OPS:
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
    """Parse Mini-AIL DSL into a canonical graph."""

    if not isinstance(source, str):
        raise TypeError("source must be a string")

    inputs = []
    nodes = []
    known = {}
    outputs = []

    for line_no, raw in enumerate(source.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()

        if not line:
            continue

        decl = _DECL_RE.match(line)

        if decl:
            kind, name, shape_text = decl.groups()

            if name in known:
                raise ValueError(
                    f"line {line_no}: duplicate identifier {name}"
                )

            shape = _shape(
                json.loads(shape_text),
                f"line {line_no} shape"
            )

            inputs.append({
                "id": name,
                "kind": kind,
                "name": name,
                "shape": shape,
                "dtype": DTYPE,
            })

            known[name] = shape
            continue

        match = _NODE_RE.match(line)

        if not match:
            raise ValueError(
                f"line {line_no}: cannot parse {line!r}"
            )

        node_id, op, args_text = match.groups()

        if node_id in known:
            raise ValueError(
                f"line {line_no}: duplicate identifier {node_id}"
            )

        if op not in SUPPORTED_OPS:
            raise ValueError(
                f"line {line_no}: unsupported operation {op}"
            )

        args = [
            arg.strip()
            for arg in args_text.split(",")
            if arg.strip()
        ]

        if any(arg not in known for arg in args):
            raise ValueError(
                f"line {line_no}: undefined or forward reference"
            )

        shape = _infer(
            op,
            [known[arg] for arg in args]
        )

        nodes.append({
            "id": node_id,
            "op": op,
            "args": args,
            "shape": shape,
            "dtype": DTYPE,
        })

        known[node_id] = shape
        outputs = [node_id]

    if not inputs:
        raise ValueError("graph must declare at least one input")

    if not nodes:
        raise ValueError("graph must contain at least one node")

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
    """Return deterministic JSON for a graph."""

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
        arr = np.asarray(feeds[ident], dtype=np.float32)

        if list(arr.shape) != spec["shape"]:
            raise ValueError(
                f"feed {ident} has shape {list(arr.shape)}, "
                f"expected {spec['shape']}"
            )

        values[ident] = arr

    return graph, values


def run(graph, feeds):
    """Execute a graph using NumPy float32 operations."""

    graph, values = _prepare(graph, feeds)

    for node in graph["nodes"]:
        args = [
            values[arg]
            for arg in node["args"]
        ]

        op = node["op"]

        if op == "rmsnorm":
            x = args[0]
            mean_sq = np.mean(
                np.square(x),
                axis=-1,
                keepdims=True
            )
            result = x / np.sqrt(mean_sq + np.float32(1e-5))

        elif op == "matmul":
            result = np.matmul(args[0], args[1])

        elif op == "silu":
            x = args[0]
            result = x / (1.0 + np.exp(-x))

        elif op == "multiply":
            result = args[0] * args[1]

        elif op == "add":
            result = args[0] + args[1]

        else:
            raise ValueError(f"unsupported operation: {op}")

        values[node["id"]] = np.asarray(
            result,
            dtype=np.float32
        )

    return {
        ident: values[ident]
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
            np.testing.assert_allclose(
                actual[key],
                reference[key],
                rtol=rtol,
                atol=atol,
                err_msg=f"output {key} differs"
            )

        return True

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
    """Measure end-to-end CPU execution time in seconds."""

    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer")

    graph, feeds = _prepare(graph, feeds)

    run(graph, feeds)  # Warm-up

    samples = []

    for _ in range(n):
        start = _time.perf_counter()
        run(graph, feeds)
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
    graph = build(SMALL_FFN)

    rng = np.random.default_rng(7)

    feeds = {
        "input": rng.standard_normal(
            (2, 512), dtype=np.float32
        ),
        "up": rng.standard_normal(
            (512, 1024), dtype=np.float32
        ) * 0.02,
        "gate": rng.standard_normal(
            (512, 1024), dtype=np.float32
        ) * 0.02,
        "down": rng.standard_normal(
            (1024, 512), dtype=np.float32
        ) * 0.02,
    }

    print("Canonical graph:")
    print(canonical_json(graph))

    print("\nAnalytical costs:")
    print(json.dumps(count(graph), indent=2))

    print("\nExecution output shapes:")
    print({
        key: value.shape
        for key, value in run(graph, feeds).items()
    })

    print("\nCPU timing:")
    print(json.dumps(time(graph, feeds, n=3), indent=2))


if __name__ == "__main__":
    _demo()
```

## Quick test after saving

From the repository directory, run:

```bash
pip install numpy
python mini_ail.py
```

You should see the canonical graph, analytical cost report, execution output shape, and CPU timing.

To check the larger graph's analytical totals:

```bash
python -c "import mini_ail; print(mini_ail.count(mini_ail.build(mini_ail.CANONICAL_FFN)))"
```

Expected totals:

| Metric | Expected |
|---|---:|
| FLOPs | 11,275,763,712 |
| Logical bytes | 2,828,009,472 |

**Important limitations:** This is a NumPy reference implementation. The cost model uses analytical conventions, and `predict()` sums per-node calibration measurements; neither should be presented as validated GPU performance.

Once you've saved it, the next step is to add the automated tests and README before treating the repository as a release.