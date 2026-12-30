"""Which way of estimating an uncalibrated batch size works best? Uses blocks.py (NumPy, CPU).
usage: python3 compare_predictors.py calibrate, then run `... check` in separate processes
"""
import json, sys, time
import numpy as np
from blocks import ffn, timed, count

H, I = 8192, 28672
CAL, TEST = [1, 8, 48], [12, 24]

def whole(x, w):
    ffn(x, w)
    t = []
    for _ in range(5):
        s = time.perf_counter(); ffn(x, w); t.append(time.perf_counter() - s)
    return sorted(t)[2]

rng = np.random.default_rng(0)
buf = rng.random((H, I), np.float32) * 0.001
w = {"gate": buf, "up": buf, "down": buf.T}
mode = sys.argv[1]
saved = {} if mode == "calibrate" else json.load(open("pred_calib.json"))
for b in (CAL if mode == "calibrate" else TEST):
    x = rng.random((b, H), np.float32)
    ops = timed(x, w)[1]
    if mode == "calibrate":
        saved[str(b)] = {"ops": ops, "whole": whole(x, w)}
        continue
    n = [int(k) for k in saved]
    speed = sum(count(b, H, I)[k] / np.interp(np.log2(b), np.log2(n),
                [count(m, H, I)[k] / saved[str(m)]["ops"][k] for m in n]) for k in ops)
    linear = sum(np.interp(b, n, [saved[str(m)]["ops"][k] for m in n]) for k in ops)
    direct = np.interp(b, n, [saved[str(m)]["whole"] for m in n])
    real, real_whole = sum(ops.values()), whole(x, w)
    print(f"batch {b}: old method {speed/real-1:+.0%} | straight-line time per op {linear/real-1:+.0%} "
          f"| straight-line whole block {direct/real_whole-1:+.0%}")
if mode == "calibrate":
    json.dump(saved, open("pred_calib.json", "w"))
