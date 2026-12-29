"""Time the direct schedule against budgeted schedules on this machine.

    python3 bench.py --out laptop.json
    python3 bench.py --compare laptop.json desktop.json

For comparable results, fix the BLAS thread count first, for example with
OMP_NUM_THREADS=1 (or OPENBLAS_NUM_THREADS / MKL_NUM_THREADS).
"""

import argparse
import json
import os
import platform
import random
import statistics
import time

import numpy as np

import mini_ail as ail

BATCH, HIDDEN = 8, 1024
BUDGETS = [None, 1 << 20, 1 << 19]


def measure(width, repetitions):
    source = (ail.CANONICAL_FFN.replace("8192", str(HIDDEN))
              .replace("28672", str(width)))
    graph = ail.build(source)
    rng = np.random.default_rng(0)
    feeds = {
        item["id"]: rng.standard_normal(item["shape"], dtype=np.float32) * 0.02
        for item in graph["inputs"]
    }
    plans = {budget: ail.plan(graph, budget) for budget in BUDGETS}
    samples = {budget: [] for budget in BUDGETS}
    outputs = {
        budget: ail._execute(graph, feeds, p["steps"])["n6"]  # warm-up
        for budget, p in plans.items()
    }
    order = list(BUDGETS)

    # Schedules are shuffled in every round, so that drift affects all alike.
    for _ in range(repetitions):
        random.shuffle(order)

        for budget in order:
            start = time.perf_counter()
            ail._execute(graph, feeds, plans[budget]["steps"])
            samples[budget].append(time.perf_counter() - start)

    reference = outputs[None]
    rows = []

    for budget in BUDGETS:
        ratios = [s / d for s, d in zip(samples[budget], samples[None])]
        low, median, high = statistics.quantiles(ratios, n=4)
        rows.append({
            "width": width,
            "budget": budget,
            "chunk": plans[budget]["chunk"],
            "planned_peak_bytes": plans[budget]["peak_activation_bytes"],
            "median_ms": 1000 * statistics.median(samples[budget]),
            "ratio_to_direct": {"q1": low, "median": median, "q3": high},
            "max_relative_difference": float(
                np.abs(outputs[budget] - reference).max()
                / np.abs(reference).max()),
            "samples_s": samples[budget],
        })

    return rows


def show(report):
    machine = report["machine"]
    print(f"{machine['platform']}, {machine['cpu_count']} CPUs, "
          f"NumPy {machine['numpy']}, threads {machine['threads']}")
    print(f"{'width':>7} {'budget':>9} {'chunk':>6} {'ms':>8}  "
          f"time/direct [quartiles]  rel.diff")

    for row in report["rows"]:
        r = row["ratio_to_direct"]
        print(f"{row['width']:>7} {row['budget'] or 'none':>9} "
              f"{row['chunk'] or '-':>6} {row['median_ms']:>8.1f}  "
              f"{r['median']:.3f} [{r['q1']:.3f}, {r['q3']:.3f}]   "
              f"{row['max_relative_difference']:.1e}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", help="write the full report to this file")
    parser.add_argument("--widths", type=int, nargs="+",
                        default=[4096, 16384, 65536])
    parser.add_argument("--repetitions", type=int, default=30)
    parser.add_argument("--compare", nargs="+", help="print saved reports")
    args = parser.parse_args()

    if args.compare:
        for path in args.compare:
            with open(path, encoding="utf-8") as handle:
                print(f"\n== {path}")
                show(json.load(handle))
        return

    if args.repetitions < 2:
        parser.error("--repetitions must be at least 2")

    report = {
        "machine": {
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "cpu_count": os.cpu_count(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "threads": {
                name: os.environ[name]
                for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                             "MKL_NUM_THREADS")
                if name in os.environ
            } or "library default",
        },
        "batch": BATCH,
        "hidden": HIDDEN,
        "repetitions": args.repetitions,
        "rows": [row for width in args.widths
                 for row in measure(width, args.repetitions)],
    }
    show(report)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=1)


if __name__ == "__main__":
    main()
