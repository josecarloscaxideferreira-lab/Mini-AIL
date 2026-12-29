"""mini-AIL: a tiny AI-native tensor language.
Paste into any Python/NumPy sandbox: python3 mini_ail.py
"""
import numpy as np, math

# ---- 1. shape rules ----
def shape_of(op, args, shapes):
    if op in ("rmsnorm", "silu"):
        return shapes[args[0]]
    if op in ("multiply", "add"):
        a, b = shapes[args[0]], shapes[args[1]]
        assert a == b, f"{op} mismatch {a} vs {b}"
        return a
    if op == "matmul":
        a, b = shapes[args[0]], shapes[args[1]]
        assert a[1] == b[0], f"matmul {a}@{b}"
        return (a[0], b[1])
    raise ValueError(op)

# ---- 2. cost rules (FLOPs, logical bytes) ----
def cost_of(op, args, shapes):
    if op == "matmul":
        (M, K), (_, N) = shapes[args[0]], shapes[args[1]]
        return 2*M*K*N, 4*(M*K + K*N + M*N)
    n = math.prod(shapes[args[0]])
    if op in ("rmsnorm", "silu"): return 4*n, 8*n
    if op == "multiply": return n, 12*n
    if op == "add": return n, 12*n
    raise ValueError(op)

# ---- 3. kernels ----
def kernel(op, args, v):
    if op == "rmsnorm":
        x = v[args[0]]; return x / np.sqrt((x*x).mean(-1, keepdims=True) + 1e-5)
    if op == "silu":
        x = v[args[0]]; return x / (1 + np.exp(-x))
    if op == "multiply": return v[args[0]] * v[args[1]]
    if op == "add":      return v[args[0]] + v[args[1]]
    if op == "matmul":   return v[args[0]] @ v[args[1]]
    raise ValueError(op)

# ---- 4. parser ----
def parse(src):
    ins, stmts = [], []
    for raw in src.strip().splitlines():
        line = raw.split("#")[0].strip()
        if not line: continue
        if line.split(" ", 1)[0] in ("input", "param"):
            kind, rest = line.split(" ", 1)
            name, dims = rest.split("=", 1)
            shape = tuple(int(d) for d in dims.strip().strip("[]").split(","))
            ins.append((name.strip(), kind, shape))
        else:
            lhs, rhs = line.split("=", 1)
            op, rest = rhs.strip().split("(", 1)
            args = tuple(a.strip() for a in rest.rstrip(")").split(",") if a.strip())
            stmts.append((lhs.strip(), op.strip(), args))
    return ins, stmts

# ---- 5. static build (no arrays allocated) ----
def build(src):
    ins, stmts = parse(src)
    shapes = {n: s for n, _, s in ins}
    nodes = []
    for name, op, args in stmts:
        s = shape_of(op, args, shapes)
        fl, by = cost_of(op, args, shapes)
        nodes.append(dict(id=name, op=op, args=list(args), shape=list(s), flops=fl, bytes=by))
        shapes[name] = s
    return ins, nodes

# ---- 6. execute ----
def run(src, feeds):
    ins, stmts = parse(src)
    shapes = {n: s for n, _, s in ins}
    vals = {n: feeds[n] for n, _, _ in ins}
    for name, op, args in stmts:
        s = shape_of(op, args, shapes)
        vals[name] = kernel(op, args, vals)
        shapes[name] = s
    return vals

CANON = """
input x    = [8, 8192]
param up   = [8192, 28672]
param gate = [8192, 28672]
param down = [28672, 8192]
n0 = rmsnorm(x)
n1 = matmul(n0, up)
n2 = matmul(n0, gate)
n3 = silu(n2)
n4 = multiply(n1, n3)
n5 = matmul(n4, down)
out = add(x, n5)
"""

SMALL = """
input x    = [2, 512]
param up   = [512, 1024]
param gate = [512, 1024]
param down = [1024, 512]
n0 = rmsnorm(x)
n1 = matmul(n0, up)
n2 = matmul(n0, gate)
n3 = silu(n2)
n4 = multiply(n1, n3)
n5 = matmul(n4, down)
out = add(x, n5)
"""

if __name__ == "__main__":
    _, nodes = build(CANON)
    print(f"canonical FFN: {len(nodes)} nodes")
    print(f"  total FLOPs:  {sum(n['flops'] for n in nodes):,}")
    print(f"  total bytes:  {sum(n['bytes'] for n in nodes):,}")
    rng = np.random.default_rng(0)
    f = lambda *s: (rng.standard_normal(s) * 0.05).astype(np.float32)
    vals = run(SMALL, {"x": f(2,512), "up": f(512,1024), "gate": f(512,1024), "down": f(1024,512)})
    print(f"executed small FFN: out {vals['out'].shape}, finite={np.isfinite(vals['out']).all()}")