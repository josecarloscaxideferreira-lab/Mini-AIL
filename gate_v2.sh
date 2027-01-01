#!/usr/bin/env bash
# Usage: bash gate_v2.sh /path/to/unzipped-gate-folder     (run from inside the Mini-AIL checkout)
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
KIT="$(cd "$1" && pwd)"
cd "$(git rev-parse --show-toplevel)"
[ -z "$(git status --porcelain)" ] || { echo "STOP: working tree is not clean"; exit 1; }
[ "$(git branch --show-current)" = main ] || { echo "STOP: not on main"; exit 1; }
git pull --ff-only

# 0. before touching anything: is this the code the kit was built for?
sha256sum -c "$KIT/expected-before.sha256" || { echo "STOP: repository differs from the reviewed files; nothing was changed"; exit 1; }

# 1. tidy, one file at a time
mkdir -p archive evidence docs
move() { dest=$1; shift; for f in "$@"; do [ -e "$f" ] || continue; git mv -- "$f" "$dest/"; done; }
move archive deepseek_* *heav*.txt needingithub.txt pythonfile.txt readmeinstr.txt ReadMe*.txt \
     plan_to_be_computed.txt mini_ail[2-8].txt summary.txt summary1.txt summary_mini_ail.txt \
     *.zip *.patch 1mini_ail.py Mini_AIL.py bench_chunks-1.py blocks*.py compare_predictors.py \
     chunked_ffn_experiment.py
move evidence session1.json session2.json chunk_timings.csv compare3.txt explore_s*.json explore_s*.txt \
     numerical_equivalence*.csv unittests.txt verifier.txt planner_check.txt native_timing.txt \
     demo.txt chunked_ffn_experiment.txt

# 2. the fix and the gate record, committed together
cp "$KIT/mini_ail.py" "$KIT/test_mini_ail.py" "$KIT/native_check.py" .
cp "$KIT/GATE.md" docs/
sha256sum -c "$KIT/expected-v2.sha256"
python3 -m unittest test_mini_ail test_native_planner_verifier
python3 mini_ail_verify.py | grep TOTAL
python3 native_check.py mutations
git add -A
git commit -m "tidy; reject invalid chunk width; Gate v2 record"
git tag v2-gate-reference
git push --atomic origin main v2-gate-reference

# 3. fresh clone, checked against the pinned hashes
CLONE="$(mktemp -d)/clone"
git clone -q "$(git remote get-url origin)" "$CLONE"
cd "$CLONE"
git checkout -q v2-gate-reference
sha256sum -c "$KIT/expected-v2.sha256"
python3 -m unittest test_mini_ail test_native_planner_verifier
python3 mini_ail_verify.py | grep TOTAL
[ -z "$(git status --porcelain)" ] || { echo "GATE FAILED: tree not clean"; exit 1; }
echo "GATE PASSED at $(git rev-parse HEAD)"
echo "clone: $CLONE"
