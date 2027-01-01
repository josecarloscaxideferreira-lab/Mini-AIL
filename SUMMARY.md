# Mini-AIL computed data (EXPLORATORY)
Source: uploaded ZIP labelled commit d806d169d91de3f96c716ebed24769466ddb6b4d.
Timings used a local snapshot commit, not a clone; the version 2 gate was not passed (three hashes differ).
CPU: Intel(R) Xeon(R) Processor @ 2.10GHz; Python 3.12.3; NumPy 2.5.4; Linux-6.18.44-fc-v5796-x86_64-with-glibc2.39.

- Unit tests: 34/34. Verifier: 31/31. Planner vs exhaustive search: 1000 graphs, 0 wrong decisions.
- Corrupted plans: all rejected. Numerics scaled 0.02: 0/1125 fail; unit scale: 11/1125 fail.
- Executor accepts chunk width -1 without error and returns the input.
- Chunk timings: chunk_timings.csv, compare3.txt.
