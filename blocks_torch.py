"""One model block in ordinary Python; run it, count it or time it. PyTorch, GPU if present, else CPU.
usage: python3 blocks_torch.py calibrate 1 8 48   then:  python3 blocks_torch.py check 1 8 12 24 48
Options via environment: H, I (layer sizes), DTYPE (float32, float16, bfloat16).
"""
import os, sys
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
import json, time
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

class Value:
    """Stands in for an array. Subclasses decide what an operation means."""
    def __matmul__(self, o):
        assert self.shape[1] == o.shape[0], f"shape mismatch: {self.shape} @ {o.shape}"
        out = (self.shape[0], o.shape[1])
        return self.op("matmul", torch.matmul, out, 2 * o.shape[0], self, o)
    def __mul__(self, o): return self.op("mul", torch.mul, self.shape, 1, self, o)
    def __add__(self, o): return self.op("add", torch.add, self.shape, 1, self, o)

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
            sync(); s = time.perf_counter(); f(*arrays); sync(); t.append(time.perf_counter() - s)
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
    mode, batches = sys.argv[1], [int(a) for a in sys.argv[2:]]
    H, I = int(os.environ.get("H", 8192)), int(os.environ.get("I", 28672))
    dtype = getattr(torch, os.environ.get("DTYPE", "float32"))
    torch.manual_seed(0)
    torch.set_num_threads(1)
    def random(*shape):
        return torch.rand(shape, dtype=dtype, device=DEVICE)
    buf = random(H, I) * 0.001                               # one buffer shared by all weights
    w = {"gate": buf, "up": buf, "down": buf.T}
    name = torch.cuda.get_device_name() if DEVICE == "cuda" else "CPU"
    print(f"{name}  H={H} I={I} {dtype}")
    setup = f"{name} {H} {I} {dtype}"
    saved = {} if mode == "calibrate" else json.load(open("torch_calib.json"))
    if saved and saved["setup"] != setup:
        sys.exit(f"calibration was made for: {saved['setup']}")
    for b in batches:
        x = random(b, H)
        out, times = timed(x, w)
        flops, total = count(b, H, I), sum(times.values())
        assert flops.keys() == times.keys() and torch.allclose(out, ffn(x, w), rtol=1e-2)
        if mode == "calibrate":
            saved[str(b)] = {k: flops[k] / times[k] for k in times}
            print(f"batch {b:3}: measured {total*1e3:.0f} ms")
        else:
            ns = sorted(int(n) for n in saved if n != "setup")
            pred = sum(flops[k] / np.interp(np.log2(b), np.log2(ns), [saved[str(n)][k] for n in ns])
                       for k in times)
            print(f"batch {b:3}: measured {total*1e3:5.0f} ms  error {pred/total-1:+.0%}")
    if mode == "calibrate":
        json.dump({**saved, "setup": setup}, open("torch_calib.json", "w"))
