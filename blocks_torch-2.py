"""One model block in ordinary Python; run it, count it or time it. PyTorch, GPU if present, else CPU.
usage: python3 blocks_torch.py calibrate 1 8 48   then:  python3 blocks_torch.py check 1 8 12 24 48
Options via environment: H, I (layer sizes), DTYPE (float32, float16, bfloat16),
SHARED=1 to share one weight buffer (less memory, less realistic).
"""
import os, sys
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
import json, platform, time
import numpy as np
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def sync():                                # GPUs work asynchronously: wait before reading the clock
    if DEVICE == "cuda":
        torch.cuda.synchronize()

# ---- the block: no framework, no handlers in sight ----
def ffn(x, w):
    n = norm(x)
    return x + (silu(n @ w["gate"]) * (n @ w["up"])) @ w["down"]

def norm(a):
    if isinstance(a, Value): return a.op("norm", norm, a.shape, 4)
    return a / torch.sqrt((a * a).mean(-1, keepdim=True) + 1e-5)

def silu(a):
    if isinstance(a, Value): return a.op("silu", silu, a.shape, 4)
    return a * torch.sigmoid(a)

def measure(f, seconds=0.3, least=7):     # median of many runs, after warm-up
    f(); f(); sync()
    t, spent = [], 0.0
    while len(t) < least or (spent < seconds and len(t) < 1000):
        s = time.perf_counter(); f(); sync(); t.append(time.perf_counter() - s)
        spent += t[-1]
    return sorted(t)[len(t) // 2]

class Value:
    """Stands in for an array. Subclasses decide what an operation means."""
    def same(self, o):
        if tuple(self.shape) != tuple(o.shape):
            raise ValueError(f"shape mismatch: {self.shape} and {o.shape}")
    def __matmul__(self, o):
        if self.shape[1] != o.shape[0]:
            raise ValueError(f"shape mismatch: {self.shape} @ {o.shape}")
        out = (self.shape[0], o.shape[1])
        return self.op("matmul", torch.matmul, out, 2 * o.shape[0], self, o)
    def __mul__(self, o): self.same(o); return self.op("mul", torch.mul, self.shape, 1, self, o)
    def __add__(self, o): self.same(o); return self.op("add", torch.add, self.shape, 1, self, o)

class Count(Value):                       # shapes only: no numbers are computed
    def __init__(self, shape, log): self.shape, self.log = shape, log
    def op(self, name, f, out, per_output, *args):
        self.log.append((f"{len(self.log)}:{name}", per_output * out[0] * out[1]))
        return Count(out, self.log)

class Timed(Value):                       # real arrays, each operation timed
    def __init__(self, a, times): self.a, self.shape, self.times = a, a.shape, times
    def op(self, name, f, out, per_output, *args):
        arrays = [v.a for v in args or (self,)]
        result = f(*arrays)
        self.times[f"{len(self.times)}:{name}"] = measure(lambda: f(*arrays))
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
    mode, batches = sys.argv[1], [int(a) for a in sys.argv[2:]]
    H, I = int(os.environ.get("H", 8192)), int(os.environ.get("I", 28672))
    dtype = getattr(torch, os.environ.get("DTYPE", "float32"))
    torch.manual_seed(0)
    torch.set_num_threads(1)
    def random(*shape):
        return torch.rand(shape, dtype=dtype, device=DEVICE)
    shared = os.environ.get("SHARED") == "1"
    if shared:
        buf = random(H, I) * 0.001
        w = {"gate": buf, "up": buf, "down": buf.T}
    else:
        w = {"gate": random(H, I) * 0.001, "up": random(H, I) * 0.001, "down": random(I, H) * 0.001}
    name = torch.cuda.get_device_name() if DEVICE == "cuda" else "CPU"
    print(f"{name}  H={H} I={I} {dtype}")
    setup = f"{platform.node()} {platform.machine()} {name} threads=1 {H} {I} {dtype} shared={shared}"
    if mode == "check" and not os.path.exists("torch_calib.json"):
        sys.exit("no calibration yet: run `calibrate` first")
    saved = {} if mode == "calibrate" else json.load(open("torch_calib.json"))
    if saved and saved["setup"] != setup:
        sys.exit(f"calibration was made for: {saved['setup']}")
    for b in batches:
        x = random(b, H)
        passes = [timed(x, w) for _ in range(3)]
        out = passes[0][0]
        times = {k: sorted(p[1][k] for p in passes)[1] for k in passes[0][1]}
        sums = [sum(p[1].values()) for p in passes]
        flops, total = count(b, H, I), sum(times.values())
        whole = measure(lambda: ffn(x, w))                   # the block as it really runs
        assert flops.keys() == times.keys() and torch.allclose(out, ffn(x, w), rtol=1e-5 if dtype == torch.float32 else 1e-2)
        line = (f"batch {b:3}: sum of ops {total*1e3:8.2f} ms  whole block {whole*1e3:8.2f} ms  "
                f"spread {(max(sums) - min(sums)) / total:4.0%}")
        if mode == "calibrate":
            saved[str(b)] = {**times, "whole": whole}   # seconds
        else:
            ns = sorted(int(n) for n in saved if n != "setup")
            if not ns[0] <= b <= ns[-1]:
                sys.exit(f"batch {b} is outside the calibrated range")
            how = "calibrated size" if b in ns else "interpolated"
            pred = sum(np.interp(b, ns, [saved[str(n)][k] for n in ns]) for k in times)   # straight line
            direct = np.interp(b, ns, [saved[str(n)]["whole"] for n in ns])   # from whole-block times
            line += f"  error: sum of ops {pred/total-1:+.0%}, whole block {direct/whole-1:+.0%}  ({how})"
        print(line)
    if mode == "calibrate":
        json.dump({**saved, "setup": setup}, open("torch_calib.json", "w"))
