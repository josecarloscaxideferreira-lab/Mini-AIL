# Mini-AIL: nine-hash gate

2 January 2027. Archive `Mini-AIL-main_1.zip`, identical to commit `d806d16`.

## Result: the gate fails at step 1

On `d806d16` three of the six expected files differ: `mini_ail.py`,
`test_mini_ail.py` and `test_native_planner_verifier.py`. They changed in the
upload that added partial fusion, and the tests there number 34, not 31.

None of the 30 commits on GitHub contains all six expected files. The closest
have five: `820f98c` (no `bench_chunks_v2.py`) and `bfdb6f7` to `818c1bb`
(an earlier `bench_chunks_v2.py`). The six hashes combine the old code with the
new v2 file, and that combination was never committed.

## A reference that passes

`make_reference.sh` builds it: commit `820f98c`, plus `bench_chunks_v2.py` from
`d806d16`, plus `planner_check.py` from `bfdb6f7`. Tested here in a fresh clone:
9 of 9 hashes, 31 tests, clean tree, HEAD equal to the tag.

`expected.sha256` holds the nine hashes. The last three are computed from those
file versions; recompute them at your own tag, as your procedure says.

This reference leaves out partial fusion. That does not change the benchmark:
all 24 benchmark plans and the execution kernels are identical in both versions.

If your Codespace has the old code with the new v2 file and has not pulled the
later upload, all six may match its working tree. Check there with `sha256sum`.

## Frozen 5x rule, numbers only

Largest candidate error divided by the unfused error, both against float64.
Measured on a shared Intel Xeon with NumPy 2.5.4; other machines may differ.

| Size | full | w=529 | w=256 | w=113 | w=64 | w=32 | w=8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| small | 1.00 | 1.05 | 0.94 | 1.16 | 1.10 | 1.28 | 0.78 |
| medium | 1.00 | 1.05 | 0.95 | 0.91 | 1.01 | 1.85 | 2.17 |
| large | 1.00 | 0.99 | 0.99 | 0.96 | 1.12 | 1.31 | 2.69 |

Every correct plan is within the limit of 5.

| Injected fault (width 32) | small | medium | large |
|---|---:|---:|---:|
| one column lost | 13,631 | 20,130 | 12,571 |
| 32 columns lost | 222,684 | 143,771 | 80,018 |
| up/gate swapped | 1,257,270 | 1,551,384 | 1,511,609 |
| weights off by 1e-4 | 147 | 153 | 148 |
| weights off by 1e-6 | 1.97 (missed) | 2.49 (missed) | 2.09 (missed) |

The rule misses only the change of one part in a million, as the v2 file says.
`numerics_v2_check.py` uses a limit of 2, which would reject the correct width-8
plans at medium and large sizes. Do not mix it with the frozen rule.

## Not done

No timings were run: your protocol stops them when the gate fails.
