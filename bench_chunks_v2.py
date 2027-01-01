"""Chunk-width benchmark, VERSION 2.
python3 bench_chunks_v2.py run ../v2_s1.json            (then ../v2_s2.json, ../v2_s3.json)
python3 bench_chunks_v2.py compare S1.json S2.json [S3.json]    (--smoke: tiny size, not evidence)

Numerical rule: max|candidate - float64| <= 5 * max|unfused float32 - float64|.
If the unfused error is zero, the candidate's must be zero too.

Qualifications
- Chosen AFTER seeing version 1 data; not pre-registered. Version 1 and its failures stand.
- Injected faults were tried only at width 32: this is not comprehensive fault coverage.
- A 1-in-1,000,000 weight change is below what this rule detected in the tested cases.
- A width is "faster" only if a third independent session also shows it.
"""
import os, sys
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
import hashlib, json, platform, random, statistics, subprocess, time, tracemalloc
import numpy as np
import mini_ail as m
from test_native_planner_verifier import setup, check_structure, evaluate

SIZES = {"small": (8, 512, 1792), "medium": (8, 2048, 7168), "large": (8, 4096, 14336)}
WIDTHS = ["full", 529, 256, 113, 64, 32, 8]
WARMUP, TIMED, LIMIT, MARGIN, SEED = 5, 20, 5.0, 0.05, 1234
RULE = "v2: max error against float64 <= 5 x unfused float32 error"
FILES = ["mini_ail.py", "test_mini_ail.py", "test_native_planner_verifier.py", "README.md", "bench_chunks.py", "bench_chunks_v2.py"]

def sh(*cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else "unavailable"

def cpu():
    try:
        return next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor()

def environment():
    return {"commit": sh("git", "rev-parse", "HEAD"), "status": sh("git", "status", "--porcelain"),
            "sha256": {f: hashlib.sha256(open(f, "rb").read()).hexdigest() for f in FILES},
            "python": platform.python_version(), "numpy": np.__version__, "cpu": cpu(),
            "os": platform.platform(), "threads": 1, "seed": SEED, "rule": RULE}

def output(graph, feeds, steps):
    y = m._execute(graph, feeds, steps)
    return next(iter(y.values())) if isinstance(y, dict) else y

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

def within_limit(error, unfused_error):
    """False for NaN or infinite errors; a zero unfused error demands a zero error."""
    return bool(np.isfinite(error) and np.isfinite(unfused_error) and error <= LIMIT * unfused_error)

def exact_output(graph, feeds):
    return evaluate(graph, {k: v.astype(np.float64) for k, v in feeds.items()})

def run(sizes):
    result = {"environment": environment(), "sizes": {}}
    for name, dims in sizes.items():
        graph, feeds = setup(*dims)
        cand = candidates(graph, dims[2])
        exact = exact_output(graph, feeds)
        base = float(np.abs(output(graph, feeds, cand["unfused"]["steps"]) - exact).max())
        for c in cand.values():
            tracemalloc.start()
            before = tracemalloc.get_traced_memory()[0]
            tracemalloc.reset_peak()
            y = output(graph, feeds, c["steps"])
            c["traced"] = tracemalloc.get_traced_memory()[1] - before
            tracemalloc.stop()
            c["max_abs_error_vs_float64"] = error = float(np.abs(y - exact).max())
            c["ratio"] = error / base if base else None
            c["pass"] = within_limit(error, base)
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
    for key in ("commit", "status", "sha256", "python", "numpy", "cpu", "os", "threads", "seed", "rule"):
        if one["environment"][key] != two["environment"][key]:
            sys.exit(f"sessions differ in {key}")
    def shape(run):
        return {n: {k: c["width"] for k, c in cand.items()} for n, cand in run["sizes"].items()}
    if shape(one) != shape(two):
        sys.exit("sessions differ in sizes, candidates or widths")

def compare(*sessions):
    first = sessions[0]
    for other in sessions[1:]:
        if first["environment"].get("rule") != RULE:
            sys.exit("not version 2 results")
        check_sessions(first, other)
    for name, cand in first["sizes"].items():
        for k, c in cand.items():
            if k == "unfused": continue
            runs = [s["sizes"][name] for s in sessions]
            d = [r[k]["median"] / r["unfused"]["median"] - 1 for r in runs]
            v = verdict(*d[:2])
            if not all(r[k]["pass"] for r in runs):
                v = "failed numerics"
            elif v == "faster":
                v = ("provisionally faster: needs session 3" if len(d) == 2 else
                     "faster (confirmed)" if d[2] <= -MARGIN else "not confirmed by session 3")
            print(f"{name:6} {k:8} " + " ".join(f"{x:+.1%}" for x in d) + f"  {v}")

if __name__ == "__main__":
    if sys.argv[1] == "compare":
        if len(sys.argv) not in (4, 5):
            sys.exit("compare needs two or three session files")
        compare(*(json.load(open(p)) for p in sys.argv[2:]))
    else:
        smoke = "--smoke" in sys.argv
        if not smoke and os.path.exists(sys.argv[2]):
            sys.exit("output file exists: keep every session")
        env = environment()
        if not smoke and (env["status"] != "" or env["commit"] == "unavailable"):
            sys.exit("real runs need a committed, clean git working tree")
        data = run({"smoke": (2, 64, 1024)} if smoke else SIZES)
        json.dump(data, open(sys.argv[2], "w"), indent=1)
