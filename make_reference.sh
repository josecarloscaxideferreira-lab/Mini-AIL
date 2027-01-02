git checkout -b v2-gate 820f98c
git checkout d806d16 -- bench_chunks_v2.py bench_chunks_v2.sha256
git checkout bfdb6f7 -- planner_check.py
git commit -m "v2 gate reference: the six expected files"
git tag v2-gate-reference
