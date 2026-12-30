"""One model block in ordinary Python; run it, count it or time it.
PyTorch, GPU if present, else CPU.

usage:
  python3 blocks_torch.py calibrate 1 8 48
  python3 blocks_torch.py check 8 12 24     # run in separate processes

Options via environment: H, I (layer sizes), DTYPE (float32, float16, bfloat16),
SHARED=1 to share one weight buffer.
"""
import os, sys
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
import json, platform, time
import numpy as np
import torch

CALIB_VERSION = 2
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def cpu_model():
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


# ---- the block: no framework, no handlers in sight ----
def ffn(x, w):
    n = norm(x)
    return x + (silu(n @ w["gate"]) * (n @ w["up"])) @ w["down"]


def norm(a):
    if isinstance(a, Value):
        return a.op("norm", norm, a.shape, 4)
    return a / torch.sqrt((a * a).mean(-1, keepdim=True) + 1e-5)


def silu(a):
    if isinstance(a, Value):
        return a.op("silu", silu, a.shape, 4)
    return a * torch.sigmoid(a)


def measure(f, seconds=0.3, least=7):
    f(); f(); sync()
    t, spent = [], 0.0
    while len(t) < least or (spent < seconds and len(t) < 1000):
        s = time.perf_counter(); f(); sync()
        dt = time.perf_counter() - s
        t.append(dt); spent += dt
    return sorted(t)[len(t) // 2]


class Value:
    """Stands in for an array. Subclasses decide what an operation means."""
    def same(self, o):
        if tuple(self.shape) != tuple(o.shape):
            raise ValueError(f"shape mismatch: {self.shape} and {o.shape}")

    def __matmul__(self, o):
        if len(self.shape) != 2 or len(o.shape) != 2:
            raise ValueError(f"matmul needs rank-2 shapes: {self.shape} @ {o.shape}")
        if self.shape[1] != o.shape[0]:
            raise ValueError(f"shape mismatch: {self.shape} @ {o.shape}")
        out = (self.shape[0], o.shape[1])
        return self.op("matmul", torch.matmul, out, 2 * o.shape[0], self, o)

    def __mul__(self, o):
        self.same(o)
        return self.op("mul", torch.mul, self.shape, 1, self, o)

    def __add__(self, o):
        self.same(o)
        return self.op("add", torch.add, self.shape, 1, self, o)


class Count(Value):
    """Shapes only: no numbers are computed."""
    def __init__(self, shape, log):
        self.shape, self.log = shape, log

    def op(self, name, f, out, per_output, *args):
        self.log.append((f"{len(self.log)}:{name}", per_output * out[0] * out[1]))
        return Count(out, self.log)


class Timed(Value):
    """Real arrays, each operation timed."""
    def __init__(self, a, times):
        self.a, self.shape, self.times = a, a.shape, times

    def op(self, name, f, out, per_output, *args):
        arrays = [v.a for v in (args or (self,))]
        result = f(*arrays)
        self.times[f"{len(self.times)}:{name}"] = measure(lambda: f(*arrays))
        return Timed(result, self.times)


def count(batch, H, I):
    log = []
    w = {k: Count(s, log) for k, s in (
        ("gate", (H, I)), ("up", (H, I)), ("down", (I, H))
    )}
    ffn(Count((batch, H), log), w)
    return dict(log)


def timed(x, w):
    times = {}
    out = ffn(Timed(x, times), {k: Timed(v, times) for k, v in w.items()})
    return out.a, times


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("calibrate", "check"):
        sys.exit("usage: python3 blocks_torch.py calibrate 1 8 48   |   check 8 12 24")

    mode, batches = sys.argv[1], [int(a) for a in sys.argv[2:]]
    H = int(os.environ.get("H", 8192))
    I = int(os.environ.get("I", 28672))
    dtype_name = os.environ.get("DTYPE", "float32")
    if not hasattr(torch, dtype_name):
        sys.exit(f"unknown DTYPE: {dtype_name}")
    dtype = getattr(torch, dtype_name)

    torch.manual_seed(0)
    torch.set_num_threads(1)

    def random(*shape):
        return torch.rand(shape, dtype=dtype, device=DEVICE)

    shared = os.environ.get("SHARED") == "1"
    if shared:
        buf = random(H, I) * 0.001
        w = {"gate": buf, "up": buf, "down": buf.T}
    else:
        w = {
            "gate": random(H, I) * 0.001,
            "up":   random(H, I) * 0.001,
            "down": random(I, H) * 0.001,
        }

    device_name = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU"
    setup = (
        f"device={device_name} cpu={cpu_model()} "
        f"platform={platform.system()} {platform.machine()} "
        f"torch={torch.__version__} numpy={np.__version__} "
        f"threads=1 H={H} I={I} dtype={dtype_name} shared={shared}"
    )
    print(device_name, f"H={H} I={I} {dtype_name}", f"torch={torch.__version__}")

    calib_path = "torch_calib.json"
    if mode == "check":
        if not os.path.exists(calib_path):
            sys.exit("no calibration yet: run `calibrate` first")
        doc = json.load(open(calib_path))
        if doc.get("calib_version") != CALIB_VERSION:
            sys.exit("old calibration format: delete torch_calib.json and run `calibrate` again")
        if doc.get("setup") != setup:
            sys.exit(
                "calibration was made for a different setup:\n"
                f"  saved: {doc.get('setup')}\n"
                f"  now:   {setup}"
            )
        saved_ops = {int(k): v for k, v in doc["ops"].items()}
        saved_whole = {int(k): v for k, v in doc["whole"].items()}
        ns = sorted(saved_ops)
        if not ns:
            sys.exit("calibration has no batch entries")
        if set(ns) != set(saved_whole):
            sys.exit("calibration is missing whole-block entries for some batches")
    else:
        saved_ops, saved_whole = {}, {}

    for b in batches:
        x = random(b, H)
        passes = [timed(x, w) for _ in range(3)]
        out = passes[0][0]
        keys = list(passes[0][1].keys())
        times = {k: sorted(p[1][k] for p in passes)[1] for k in keys}
        sums = [sum(p[1].values()) for p in passes]
        flops = count(b, H, I)
        total = sum(times.values())
        whole = measure(lambda: ffn(x, w))

        assert flops.keys() == times.keys(), "count/timed op keys differ"
        tol = 1e-5 if dtype == torch.float32 else 1e-2
        assert torch.allclose(out, ffn(x, w), rtol=tol), "timed output != plain output"

        line = (
            f"batch {b:3}: sum of ops {total*1e3:8.2f} ms  "
            f"whole block {whole*1e3:8.2f} ms  "
            f"spread {(max(sums) - min(sums)) / total:4.0%}"
        )

        if mode == "calibrate":
            saved_ops[b] = times
            saved_whole[b] = whole
        else:
            if not ns[0] <= b <= ns[-1]:
                sys.exit(f"batch {b} is outside the calibrated range {ns[0]}..{ns[-1]}")
            if set(keys) != set(saved_ops[ns[0]]):
                sys.exit("calibration op keys differ from current block keys")
            how = "calibrated size" if b in saved_ops else "interpolated"
            pred_sum = sum(
                np.interp(b, ns, [saved_ops[n][k] for n in ns]) for k in times
            )
            pred_whole = float(np.interp(b, ns, [saved_whole[n] for n in ns]))
            line += (
                f"  sum err {pred_sum/total-1:+.0%}"
                f"  whole err {pred_whole/whole-1:+.0%}  ({how})"
            )

        print(line)

    if mode == "calibrate":
        json.dump(
            {
                "calib_version": CALIB_VERSION,
                "setup": setup,
                "ops": {str(k): v for k, v in saved_ops.items()},
                "whole": {str(k): v for k, v in saved_whole.items()},
            },
            open(calib_path, "w"),
            indent=2,
            sort_keys=True,
        )