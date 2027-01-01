"""Chunk-width benchmark, revision 2 (proposed; bench_chunks.py is unchanged).

    python3 bench_chunks_v2.py run s1.json
    python3 bench_chunks_v2.py run s2.json
    python3 bench_chunks_v2.py compare s1.json s2.json     (--smoke: tiny, not evidence)

Two changes from revision 1:
1. Numerics are judged against a float64 reference, relative L2 error <= 1e-5.
   The old check (allclose with unfused float32, atol 1e-5) is still recorded.
   Reason: at H >= 2048 the unfused path itself fails the old tolerance against
   float64, so the check could not tell chunking errors from float32 rounding.
2. Result files no longer make the next session refuse to start. Every file in
   FILES must be committed and no tracked file may be modified.
"""
import os, sys
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
import hashlib, json, platform, random, statistics, subprocess, time, tracemalloc
import numpy as np
import mini_ail as m
from test_native_planner_verifier import setup, check_structure

SIZES = {"small": (8, 512, 1792), "medium": (8, 2048, 7168), "large": (8, 4096, 14336)}
WIDTHS = ["full", 529, 256, 113, 64, 32, 8]
WARMUP, TIMED, RTOL, ATOL, MARGIN, SEED = 5, 20, 1e-4, 1e-5, 0.05, 1234
REL_L2_LIMIT = 1e-5
FILES = ["mini_ail.py", "test_mini_ail.py", "test_native_planner_verifier.py", "README.md", "bench_chunks_v2.py"]

def sh(*cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else "unavailable"

def cpu():
    try:
        return next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor()

def environment():
    return {"commit": sh("git", "rev-parse", "HEAD"), "status": sh("git", "status", "--porcelain", "--untracked-files=no"),
            "sha256": {f: hashlib.sha256(open(f, "rb").read()).hexdigest() for f in FILES},
            "python": platform.python_version(), "numpy": np.__version__, "cpu": cpu(),
            "os": platform.platform(), "threads": 1, "seed": SEED}

def output(graph, feeds, steps):
    y = m._execute(graph, feeds, steps)
    return next(iter(y.values())) if isinstance(y, dict) else y

def reference64(feeds, block=1024):
    """The FFN in float64, converting one slice of the weights at a time."""
    x = feeds["input"].astype(np.float64)
    n0 = x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5)
    total = x.copy()
    for i in range(0, feeds["up"].shape[1], block):
        gate = n0 @ feeds["gate"][:, i:i + block].astype(np.float64)
        up = n0 @ feeds["up"][:, i:i + block].astype(np.float64)
        total += (up * (gate / (1 + np.exp(-gate)))) @ feeds["down"][i:i + block].astype(np.float64)
    return total

def check_identity(requested, steps, K):
    """Stop if a candidate is not what its name says."""
    widths = [s["chunk"] for s in steps if s["kind"] == "gated_matmul"]
    expected = [] if requested == "unfused" else [K if requested == "full" else requested]
    if widths != expected:
        raise SystemExit(f"candidate {requested}: expected fused widths {expected}, got {widths}")
    return widths[0] if widths else None

def candidates(graph, K):
    """The public plan() cannot be asked for a width, so fused plans use _schedule."""
    out = {}
    for w in ["unfused"] + WIDTHS:
        if w not in ("unfused", "full") and w > K:
            continue
        start = time.perf_counter()
        if w == "unfused":
            p = m.plan(graph)
            steps, peak = p["steps"], p["peak_activation_bytes"]
        else:
            steps = m._schedule(graph, K if w == "full" else w)
            peak = m._account(graph, steps)
        seconds = time.perf_counter() - start
        check_structure(graph, steps)
        width = check_identity(w, steps, K)
        timer = "planning_plan_s" if w == "unfused" else "planning_schedule_s"   # not comparable
        out[str(w)] = {"steps": steps, "width": width, "planned": peak, timer: seconds, "times": []}
    return out

def run(sizes):
    result = {"environment": environment(), "sizes": {}}
    for name, dims in sizes.items():
        graph, feeds = setup(*dims)
        cand = candidates(graph, dims[2])
        reference = output(graph, feeds, cand["unfused"]["steps"])
        exact = reference64(feeds)
        for c in cand.values():
            tracemalloc.start()
            before = tracemalloc.get_traced_memory()[0]
            tracemalloc.reset_peak()
            y = output(graph, feeds, c["steps"])
            c["traced"] = tracemalloc.get_traced_memory()[1] - before
            tracemalloc.stop()
            c["max_abs_error"] = float(np.abs(y - reference).max())
            c["rel_l2_float64"] = float(np.linalg.norm(y - exact) / np.linalg.norm(exact))
            c["pass"] = c["rel_l2_float64"] <= REL_L2_LIMIT
            c["pass_revision_1"] = bool(np.allclose(y, reference, rtol=RTOL, atol=ATOL))
        rng = random.Random(SEED)
        for r in range(WARMUP + TIMED):
            order = list(cand)
            rng.shuffle(order)
            for k in order:
                start = time.perf_counter()
                output(graph, feeds, cand[k]["steps"])
                if r >= WARMUP:
                    cand[k]["times"].append(time.perf_counter() - start)
        for k, c in cand.items():
            del c["steps"]
            t = c["times"]
            c.update(median=statistics.median(t), min=min(t), max=max(t))
            print(f"{name:6} {k:8} width={c['width']} median {c['median']*1e3:8.2f} ms "
                  f"planned {c['planned']} traced {c['traced']} ok={c['pass']}")
        result["sizes"][name] = cand
    return result

def verdict(a, b):
    if all(d <= -MARGIN for d in (a, b)): return "faster"
    if all(d >= MARGIN for d in (a, b)): return "slower"
    if all(abs(d) < MARGIN for d in (a, b)): return "equivalent"
    return "inconclusive"

def check_sessions(one, two):
    for key in ("commit", "status", "sha256", "python", "numpy", "cpu", "os", "threads", "seed"):
        if one["environment"][key] != two["environment"][key]:
            sys.exit(f"sessions differ in {key}")
    def shape(run):
        return {n: {k: c["width"] for k, c in cand.items()} for n, cand in run["sizes"].items()}
    if shape(one) != shape(two):
        sys.exit("sessions differ in sizes, candidates or widths")

def compare(one, two):
    check_sessions(one, two)
    for name, cand in one["sizes"].items():
        other = two["sizes"][name]
        for k, c in cand.items():
            if k == "unfused": continue
            a, b = (s[k]["median"] / s["unfused"]["median"] - 1 for s in (cand, other))
            v = verdict(a, b) if c["pass"] and other[k]["pass"] else "failed numerics"
            print(f"{name:6} {k:8} {a:+.1%} {b:+.1%}  {v}")

if __name__ == "__main__":
    if sys.argv[1] == "compare":
        compare(*(json.load(open(p)) for p in sys.argv[2:4]))
    else:
        smoke = "--smoke" in sys.argv
        if not smoke and os.path.exists(sys.argv[2]):
            sys.exit("output file exists: keep every session")
        env = environment()
        tracked = all(sh("git", "ls-files", "--error-unmatch", f) != "unavailable" for f in FILES)
        if not smoke and (env["status"] != "" or env["commit"] == "unavailable" or not tracked):
            sys.exit("real runs need a committed, clean git working tree")
        data = run({"smoke": (2, 64, 1024)} if smoke else SIZES)
        json.dump(data, open(sys.argv[2], "w"), indent=1)
