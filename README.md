# One block: run, count, time

A model block is written once as an ordinary Python function (`ffn`). The same
function runs on real arrays, runs on shapes to count operations, or runs with
each operation timed.

- `blocks.py`: NumPy, CPU. Tested.
- `blocks_torch.py`: PyTorch, GPU or CPU. Check the note below before relying on it.

    python3 blocks.py calibrate 1 8 48
    python3 blocks.py check 1 8 12 24 48     # run as a separate process

PyTorch version (GPU if present, else CPU; calibration goes to `torch_calib.json`):

    export H=2048 I=7168          # optional smaller layer; default 8192 and 28672
    python3 blocks_torch.py calibrate 1 8 48
    python3 blocks_torch.py check 1 8 12 24 48

`DTYPE` selects float32, float16 or bfloat16. `SHARED=1` uses one weight buffer.
A review ran the first PyTorch version on a CPU and found predictions off by up
to 116%. Timing was then changed; the new version has not run on real PyTorch.

## What it shows
These results are from the NumPy version. The list of counted operations cannot drift from what executes. On one
sandbox CPU, calibrated batch sizes were predicted within 9% and uncalibrated
ones (12, 24) within 21%, across three runs.

## What it does not show
It cannot predict hardware it has not measured. It covers one feed-forward
block with random weights (the NumPy version shares one buffer). It is not a serving simulator
and not a new programming language. The count is arithmetic only, not bytes.
