## Prediction claim

On CPU, PyTorch 2.10.0, one thread, H=2048, I=7168, independent weights:

- Operation-sum prediction was within 4% at uncalibrated batches 12 and 24
  across three fresh check processes.
- Whole-block prediction is kept only if batches 12 and 24 are within 10% in
  all three checks. Batch 8 is reported as a repeatability check; if batch 8
  alone drifts past 10%, the timing is treated as too unstable to judge.