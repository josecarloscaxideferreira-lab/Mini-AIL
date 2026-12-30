"""One model block in ordinary Python; run it, count it or time it. CPU, float32, NumPy.
usage: python3 blocks.py calibrate 1 8 48     then, separately:  python3 blocks.py check 1 8 12 24 48
"""
import os, sys
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
import json, platform, time
import numpy as np

# ---- the block: no framework, no handlers in sight ----
def ffn(x, w):
    n = norm(x)
    return x + (silu(n @ w["gate"]) * (n @ w["up"])) @ w["down"]

def norm(a):
    if isinstance(a, Value): return a.op("norm", norm, a.shape, 4)
    return a / np.sqrt((a * a).mean(-1, keepdims=True) + 1e-5)

def silu(a):
    if isinstance(a, Value): return a.op("silu", silu, a.shape, 4)
    return a / (1 + np.exp(-a))

class Value:
    """Stands in for an array. Subclasses decide what an operation means."""
    def same(self, o):
        if tuple(self.shape) != tuple(o.shape):
            raise ValueError(f"shape mismatch: {self.shape} and {o.shape}")
    def __matmul__(self, o):
        if self.shape[1] != o.shape[0]:
            raise ValueError(f"shape mismatch: {self.shape} @ {o.shape}")
        out = (self.shape[0], o.shape[1])
        return self.op("matmul", np.matmul, out, 2 * o.shape[0], self, o)
    def __mul__(self, o): self.same(o); return self.op("mul", np.multiply, self.shape, 1, self, o)
    def __add__(self, o): self.same(o); return self.op("add", np.add, self.shape, 1, self, o)

class Count(Value):                       # shapes only: no numbers are computed
    def __init__(self, shape, log): self.shape, self.log = shape, log
    def op(self, name, f, out, per_output, *args):
        self.log.append((f"{len(self.log)}:{name}", per_output * out[0] * out[1]))
        return Count(out, self.log)

class Timed(Value):                       # real arrays, each operation timed
    def __init__(self, a, times): self.a, self.shape, self.times = a, a.shape, times
    def op(self, name, f, out, per_output, *args):
        arrays = [v.a for v in args or (self,)]
        result, t = f(*arrays), []
        for _ in range(5):
            s = time.perf_counter(); f(*arrays); t.append(time.perf_counter() - s)
        self.times[f"{len(self.times)}:{name}"] = sorted(t)[2]
        return Timed(result, self.times)

def count(batch, H, I):
    log = []
    w = {k: Count(s, log) for k, s in (("gate", (H, I)), ("up", (H, I)), ("down", (I, H)))}
    ffn(Count((batch, H), log), w)
    return dict(log)

def timed(x, w):
    times = {}
    out = ffn(Timed(x, times), {k: Timed(v, times) for k, v in w.items()})
    return out.a, times

if __name__ == "__main__":
    mode, batches, H, I = sys.argv[1], [int(a) for a in sys.argv[2:]], 8192, 28672
    rng = np.random.default_rng(0)
    buf = rng.random((H, I), np.float32) * 0.001             # one buffer shared by all weights
    w = {"gate": buf, "up": buf, "down": buf.T}
    setup = f"{platform.node()} {platform.machine()} threads=1 H={H} I={I} numpy"
    if mode == "check" and not os.path.exists("block_calib.json"):
        sys.exit("no calibration yet: run `calibrate` first")
    saved = {} if mode == "calibrate" else json.load(open("block_calib.json"))
    if saved and saved.pop("setup", None) != setup:
        sys.exit("calibration came from a different setup: run `calibrate` again")
    for b in batches:
        x = rng.random((b, H), np.float32)
        out, times = timed(x, w)
        flops, total = count(b, H, I), sum(times.values())
        assert flops.keys() == times.keys() and np.allclose(out, ffn(x, w))
        if mode == "calibrate":
            saved[str(b)] = times      # seconds per operation
            print(f"batch {b:3}: measured {total*1e3:.0f} ms")
        else:
            ns = sorted(int(n) for n in saved)
            if not ns[0] <= b <= ns[-1]:
                sys.exit(f"batch {b} is outside the calibrated range")
            how = "calibrated size" if b in ns else "interpolated"
            pred = sum(np.interp(b, ns, [saved[str(n)][k] for n in ns]) for k in times)   # straight line
            print(f"batch {b:3}: measured {total*1e3:5.0f} ms  error {pred/total-1:+.0%}  ({how})")
    if mode == "calibrate":
        json.dump({**saved, "setup": setup}, open("block_calib.json", "w"))
