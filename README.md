# One block: run, count, time

A feed-forward block is written once as an ordinary Python function (`ffn`).
The same function runs on real arrays, runs on shapes to count operations, or
runs with each operation timed.

| File | What it is | Status |
|---|---|---|
| `blocks.py` | NumPy, CPU, shared weight buffer | tested on one sandbox CPU |
| `blocks_torch.py` | PyTorch, GPU if present, else CPU | earlier version run on real PyTorch, CPU only |
| `compare_predictors.py` | compares ways of estimating unmeasured batch sizes | run on the same CPU |

## Use
Calibrate and check in separate processes:

    python3 blocks.py calibrate 1 8 48
    python3 blocks.py check 8 12 24

For PyTorch, use `blocks_torch.py` with the same arguments. Optional settings:
`H`, `I` (layer sizes, default 8192 and 28672), `DTYPE` (float32, float16,
bfloat16), `SHARED=1` (one weight buffer, less memory).
Delete old `*_calib.json` files after updating the code.

## Results
Prediction draws a straight line between measured times, per operation.
- `blocks.py`, three fresh checks: within 5% at batches 8, 12 and 24.
- `compare_predictors.py`, five runs, batches 12 and 24: within 11%, against
  25% for the earlier method (speed interpolated on a log scale).

An outside run used the previous `blocks_torch.py` with PyTorch 2.10.0 on a
CPU (`H=2048`, `I=7168`, independent weights, one thread), three checks:
- Uncalibrated batches 12 and 24: sum of operations within 4%.
- Sum-of-operations prediction against whole-block time: low by up to 14%.

The current version predicts whole-block time from whole-block calibration
times. That change has not run on real PyTorch. No GPU has been tested.

## Limits
It only predicts between batch sizes measured on the same machine. It covers one
block with random weights, is not a serving simulator, and is not a new
programming language. The operation count covers arithmetic, not bytes, and is
not used in the prediction.
