# One block: run, count, time

A model block is written once as an ordinary Python function (`ffn`). The same
function runs on real arrays, runs on shapes to count operations, or runs with
each operation timed.

- `blocks.py`: NumPy, CPU. Tested.
- `blocks_torch.py`: PyTorch, GPU or CPU. Check the note below before relying on it.

    python3 blocks.py calibrate 1 8 48
    python3 blocks.py check 1 8 12 24 48     # run as a separate process

## What it shows
The list of counted operations cannot drift from what executes. On one
sandbox CPU, calibrated batch sizes were predicted within 9% and uncalibrated
ones (12, 24) within 21%, across three runs.

## What it does not show
It cannot predict hardware it has not measured. It covers one feed-forward
block with random weights sharing one buffer. It is not a serving simulator
and not a new programming language. The count is arithmetic only, not bytes.
