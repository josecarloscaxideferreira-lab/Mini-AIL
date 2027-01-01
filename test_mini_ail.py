import itertools
import json
import math
import pathlib
import random
import subprocess
import sys
import tracemalloc
import unittest
from unittest import mock

import numpy as np

import bench
import mini_ail as ail

HERE = pathlib.Path(__file__).resolve().parent
HEADER = "input x = [2, 4]\nparam w = [4, 4]\n"


def reference_ffn(x, up, gate, down):
    """The FFN written directly in float64, without any mini_ail code."""
    x, up, gate, down = (np.asarray(a, np.float64) for a in (x, up, gate, down))
    n0 = x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5)
    z = n0 @ gate
    return x + ((n0 @ up) * (z / (1.0 + np.exp(-z)))) @ down


def small_feeds(seed=7):
    rng = np.random.default_rng(seed)
    return {
        item["id"]: rng.standard_normal(item["shape"], dtype=np.float32) * 0.02
        for item in ail.build(ail.SMALL_FFN)["inputs"]
    }


class Costs(unittest.TestCase):
    def test_canonical_totals(self):
        costs = ail.count(ail.build(ail.CANONICAL_FFN))
        self.assertEqual(len(costs["nodes"]), 7)
        self.assertEqual(costs["total_flops"], 11_275_763_712)
        self.assertEqual(costs["total_logical_bytes"], 2_828_009_472)

    def test_matmul_formula(self):
        graph = ail.build("input a = [2, 3]\nparam b = [3, 5]\n"
                          "y = matmul(a, b)\noutput y")
        costs = ail.count(graph)
        self.assertEqual(costs["total_flops"], 2 * 2 * 3 * 5)
        self.assertEqual(costs["total_logical_bytes"], 4 * (6 + 15 + 10))


class Execution(unittest.TestCase):
    def test_ffn_matches_independent_reference(self):
        feeds = small_feeds()
        out = ail.run(ail.build(ail.SMALL_FFN), feeds)["n6"]
        ref = reference_ffn(feeds["input"], feeds["up"],
                            feeds["gate"], feeds["down"])
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_allclose(out, ref, rtol=1e-4, atol=1e-6)

    def test_multiple_outputs_and_no_aliasing(self):
        graph = ail.build(HEADER + "y = matmul(x, w)\nz = silu(x)\noutput y, x")
        feeds = {"x": np.ones((2, 4), np.float32),
                 "w": np.eye(4, dtype=np.float32)}
        out = ail.run(graph, feeds)
        self.assertEqual(list(out), ["y", "x"])
        out["x"][0, 0] = 5
        self.assertEqual(feeds["x"][0, 0], 1)

    def test_rmsnorm_large_values(self):
        graph = ail.build("input x = [1, 2]\ny = rmsnorm(x)\noutput y")
        out = ail.run(graph, {"x": [[1e20, 1e20]]})["y"]
        np.testing.assert_allclose(out, [[1.0, 1.0]], rtol=1e-6)

    def test_silu_extremes(self):
        graph = ail.build("input x = [1, 5]\ny = silu(x)\noutput y")
        x = [[-np.inf, -200.0, 0.0, 200.0, np.inf]]
        with np.errstate(over="raise", invalid="raise"):
            out = ail.run(graph, {"x": x})["y"]
        np.testing.assert_array_equal(out, [[0.0, 0.0, 0.0, 200.0, np.inf]])

    def test_bad_feeds(self):
        graph = ail.build(HEADER + "y = matmul(x, w)\noutput y")
        x, w = np.ones((2, 4)), np.ones((4, 4))
        for feeds in ({"x": x}, {"x": x, "w": w, "extra": w},
                      {"x": w, "w": w}):
            with self.assertRaises(ValueError):
                ail.run(graph, feeds)


class Parser(unittest.TestCase):
    def test_rejected_sources(self):
        cases = {
            "empty argument": "y = matmul(x,,w)\noutput y",
            "trailing comma": "y = matmul(x, w,)\noutput y",
            "arity": "y = matmul(x)\noutput y",
            "unknown op": "y = relu(x)\noutput y",
            "forward reference": "y = silu(q)\nq = silu(x)\noutput y",
            "duplicate": "x = silu(x)\noutput x",
            "reserved word": "output = silu(x)\noutput x",
            "missing output": "y = silu(x)",
            "undefined output": "y = silu(x)\noutput q",
            "duplicate output": "y = silu(x)\noutput y, y",
            "after output": "y = silu(x)\noutput y\nz = silu(x)",
            "shape mismatch": "y = add(x, w)\noutput y",
            "zero dimension": "input q = [0, 4]\ny = silu(q)\noutput y",
            "bad shape": "input q = [4,,4]\ny = silu(q)\noutput y",
        }
        for label, body in cases.items():
            with self.subTest(label), self.assertRaises(ValueError):
                ail.build(HEADER + body)


class Serialization(unittest.TestCase):
    def setUp(self):
        self.graph = ail.build(ail.SMALL_FFN)

    def test_round_trip_is_deterministic(self):
        text = ail.canonical_json(self.graph)
        self.assertEqual(ail.canonical_json(json.loads(text)), text)

    def test_unknown_fields_rejected(self):
        for target in ("graph", "inputs", "nodes"):
            graph = json.loads(ail.canonical_json(self.graph))
            item = graph if target == "graph" else graph[target][0]
            item["effects"] = []
            with self.subTest(target), self.assertRaises(ValueError):
                ail.from_graph(graph)

    def test_wrong_declared_shape_rejected(self):
        graph = json.loads(ail.canonical_json(self.graph))
        graph["nodes"][0]["shape"] = [1, 1]
        with self.assertRaises(ValueError):
            ail.from_graph(graph)


def random_case(seed):
    """A random graph, mixing single operations and gated feed-forward blocks."""
    r = random.Random(seed)
    g = np.random.default_rng(seed)

    def dim():
        return r.choice([1, 2, 3, 17, 64, 200])

    m, h, k = dim(), dim(), r.choice([1, 5, 64, 300, 1024])
    src = [f"input x = [{m}, {h}]", f"param u = [{h}, {k}]",
           f"param g = [{h}, {k}]", f"param d = [{k}, {h}]",
           f"param w = [{h}, {h}]"]
    pool = ["x"]

    for i in range(r.randint(1, 6)):
        op = r.choice(["rmsnorm", "silu", "add", "multiply", "matmul",
                       "dropout", "ffn", "ffn"])
        a = r.choice(pool)

        if op == "ffn":
            pair = r.choice([f"p{i}, s{i}", f"s{i}, p{i}"])
            src += [f"p{i} = matmul({a}, u)", f"q{i} = matmul({a}, g)",
                    f"s{i} = silu(q{i})", f"r{i} = multiply({pair})",
                    f"v{i} = matmul(r{i}, d)"]
        else:
            args = {"rmsnorm": [a], "silu": [a], "dropout": [a],
                    "matmul": [a, "w"]}.get(op)
            args = args or [a, r.choice(pool)]
            src.append(f"v{i} = {op}({', '.join(args)})")

        pool.append(f"v{i}")

    extra = [r.choice(pool) for _ in range(r.randint(0, 2))]
    src.append("output " + ", ".join(dict.fromkeys([pool[-1]] + extra)))
    graph = ail.build("\n".join(src))
    feeds = {}

    for item in graph["inputs"]:
        value = g.standard_normal(item["shape"], dtype=np.float32)

        if item["kind"] == "param":
            value *= np.float32(0.3 / math.sqrt(item["shape"][0]))

        feeds[item["id"]] = value

    return graph, feeds


def traced_run(graph, feeds, steps):
    ail._execute(graph, feeds, steps, ail._stream(graph, 0))  # warm-up
    rng = ail._stream(graph, 0)
    tracemalloc.start()
    try:
        out = ail._execute(graph, feeds, steps, rng)
        return out, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


class Memory(unittest.TestCase):
    def test_canonical_peaks(self):
        graph = ail.build(ail.CANONICAL_FFN)
        # n1, n2, n3 (917,504 bytes each) plus the silu workspace
        self.assertEqual(ail.plan(graph)["peak_activation_bytes"], 4 * 917_504)
        tight = ail.plan(graph, budget=2 ** 20)
        self.assertEqual(tight["chunk"], 2730)
        self.assertEqual(tight["peak_activation_bytes"],
                         3 * 262_144 + 12 * 8 * 2730)
        wider = 3 * 262_144 + 12 * 8 * 2731
        self.assertGreater(wider, 2 ** 20)

    def test_traced_memory_matches_plan(self):
        for seed in range(120):
            graph, feeds = random_case(seed)
            full = ail.plan(graph)
            reference, _ = traced_run(graph, feeds, full["steps"])

            for fraction in (1.0, 0.5, 0.1):
                budget = int(full["peak_activation_bytes"] * fraction)

                try:
                    chosen = ail.plan(graph, budget)
                except ail.BudgetError:
                    continue

                with self.subTest(seed=seed, fraction=fraction):
                    planned = chosen["peak_activation_bytes"]
                    self.assertLessEqual(planned, budget)
                    out, traced = traced_run(graph, feeds, chosen["steps"])
                    # Array data is all there; the rest is object overhead.
                    self.assertGreaterEqual(traced, planned)
                    self.assertLessEqual(
                        traced, planned + 4096 + 512 * len(chosen["steps"]))

                    for key, value in reference.items():
                        scale = max(1e-3, float(np.abs(value).max()))
                        np.testing.assert_allclose(
                            out[key], value, rtol=0, atol=1e-4 * scale)

    def test_budgeted_run_matches_independent_reference(self):
        graph = ail.build(ail.SMALL_FFN)
        feeds = small_feeds()
        budget = 20_000
        self.assertEqual(ail.plan(graph, budget)["fused"], ["n5"])
        out = ail.run(graph, feeds, budget=budget)["n6"]
        ref = reference_ffn(feeds["input"], feeds["up"],
                            feeds["gate"], feeds["down"])
        np.testing.assert_allclose(out, ref, rtol=1e-4, atol=1e-6)

    def test_infeasible_and_invalid_budgets(self):
        graph = ail.build(ail.SMALL_FFN)

        with self.assertRaises(ail.BudgetError):
            ail.run(graph, small_feeds(), budget=1000)

        for bad in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                ail.plan(graph, bad)

    def test_visible_intermediate_is_not_fused(self):
        source = ail.SMALL_FFN.replace("output n6", "output n6, n2")
        with self.assertRaises(ail.BudgetError):
            ail.plan(ail.build(source), budget=20_000)

    def test_non_contiguous_feeds(self):
        graph = ail.build(HEADER + "y = matmul(x, w)\noutput y")
        x = np.arange(16, dtype=np.float32).reshape(4, 4)[::2]
        w = np.asfortranarray(np.arange(16, dtype=np.float32).reshape(4, 4))
        np.testing.assert_allclose(ail.run(graph, {"x": x, "w": w})["y"], x @ w)


TWO_DROPOUTS = """
input x = [4, 64]
a = silu(x)
p = dropout(a)
q = dropout(x)
y = add(p, q)
output y
"""


class Ordering(unittest.TestCase):
    def test_reordering_lowers_the_canonical_peak(self):
        graph = ail.build(ail.CANONICAL_FFN)
        moved = ail.plan(graph, budget=3 * 2 ** 20)
        self.assertIsNone(moved["chunk"])
        self.assertEqual(moved["peak_activation_bytes"], 3_014_656)
        self.assertLess(moved["order"].index("n2"), moved["order"].index("n1"))

    def test_reordering_is_bitwise_identical(self):
        graph = ail.build(ail.SMALL_FFN)
        feeds = small_feeds()
        budget = 30_000
        self.assertIsNone(ail.plan(graph, budget)["chunk"])
        np.testing.assert_array_equal(
            ail.run(graph, feeds, budget=budget)["n6"],
            ail.run(graph, feeds)["n6"])

    def test_order_is_optimal_on_small_graphs(self):
        checked = 0

        for seed in range(400):
            graph, _ = random_case(seed)
            steps = ail._steps(graph)

            if len(steps) > 6:
                continue

            peaks = []

            for order in itertools.permutations(steps):
                try:
                    ail.check_order(steps, order)
                except ail.ScheduleError:
                    continue
                peaks.append(ail._account(graph, order))

            found = ail._best_order(steps, set(graph["outputs"]))
            self.assertEqual(ail._account(graph, found), min(peaks))
            checked += 1

        self.assertGreater(checked, 50)


class PartialFusion(unittest.TestCase):
    """Two gated blocks: one must be chunked, fusing the other costs memory."""

    def setUp(self):
        def block(i, inner, out):
            return [f"param u{i} = [16, {inner}]", f"param g{i} = [16, {inner}]",
                    f"param d{i} = [{inner}, {out}]", f"p{i} = matmul(x, u{i})",
                    f"q{i} = matmul(x, g{i})", f"s{i} = silu(q{i})",
                    f"r{i} = multiply(p{i}, s{i})", f"y{i} = matmul(r{i}, d{i})"]

        self.graph = ail.build("\n".join(
            ["input x = [2, 16]"] + block(1, 512, 16) + block(2, 1, 256)
            + ["output y1, y2"]))
        rng = np.random.default_rng(0)
        self.feeds = {
            item["id"]: rng.standard_normal(item["shape"], dtype=np.float32)
            * np.float32(0.02)
            for item in self.graph["inputs"]
        }

    def test_fuses_only_the_block_that_needs_it(self):
        # Direct order needs 12,288 bytes and fusing both 4,120.
        chosen = ail.plan(self.graph, budget=3000)
        self.assertEqual(chosen["fused"], ["y1"])
        self.assertLessEqual(chosen["peak_activation_bytes"], 3000)
        direct = ail.run(self.graph, self.feeds)
        out, traced = traced_run(self.graph, self.feeds, chosen["steps"])

        for name, value in direct.items():
            np.testing.assert_allclose(out[name], value, rtol=1e-4, atol=1e-6)

        self.assertGreaterEqual(traced, chosen["peak_activation_bytes"])
        self.assertLessEqual(
            traced,
            chosen["peak_activation_bytes"] + 4096 + 512 * len(chosen["steps"]))

    def test_refuses_below_the_best_subset(self):
        with self.assertRaises(ail.BudgetError):
            ail.plan(self.graph, budget=2000)

    def test_subset_search_is_bounded(self):
        with mock.patch.object(ail, "MAX_PARTIAL_BLOCKS", 1):
            with self.assertRaises(ail.BudgetError):
                ail.plan(self.graph, budget=3000)


class Effects(unittest.TestCase):
    def setUp(self):
        self.graph = ail.build(TWO_DROPOUTS)
        self.feeds = {"x": np.ones((4, 64), np.float32)}
        self.steps = ail._steps(self.graph)

    def test_seed_is_required_and_reproducible(self):
        with self.assertRaises(ValueError):
            ail.run(self.graph, self.feeds)
        first = ail.run(self.graph, self.feeds, seed=3)["y"]
        np.testing.assert_array_equal(
            ail.run(self.graph, self.feeds, seed=3)["y"], first)
        self.assertFalse(np.array_equal(
            ail.run(self.graph, self.feeds, seed=4)["y"], first))

    def test_dropout_values(self):
        graph = ail.build("input x = [50, 200]\ny = dropout(x)\noutput y")
        out = ail.run(graph, {"x": np.ones((50, 200))}, seed=0)["y"]
        self.assertEqual(set(np.unique(out)), {0.0, 2.0})
        self.assertAlmostEqual(float(out.mean()), 1.0, delta=0.05)

    def test_swapping_random_operations_is_rejected(self):
        by_id = {step["id"]: step for step in self.steps}
        swapped = [by_id[i] for i in ("q", "a", "p", "y")]
        with self.assertRaises(ail.ScheduleError):
            ail.check_order(self.steps, swapped)
        # The rejection matters: this order computes something else.
        legal = ail._execute(self.graph, self.feeds, self.steps,
                             np.random.default_rng(3))["y"]
        illegal = ail._execute(self.graph, self.feeds, swapped,
                               np.random.default_rng(3))["y"]
        self.assertFalse(np.array_equal(legal, illegal))

    def test_repeating_or_skipping_a_step_is_rejected(self):
        for order in (self.steps + self.steps[1:2], self.steps[:-1]):
            with self.assertRaises(ail.ScheduleError):
                ail.check_order(self.steps, order)


class Tools(unittest.TestCase):
    def test_verify(self):
        self.assertTrue(ail.verify(np.ones(3), np.ones(3)))
        for other in (np.zeros(3), np.ones((2, 3))):
            with self.assertRaises(AssertionError):
                ail.verify(np.ones(3), other)

    def test_time(self):
        result = ail.time(ail.build(ail.SMALL_FFN), small_feeds(), n=2)
        self.assertEqual(len(result["samples"]), 2)

    def test_predict(self):
        graph = ail.build(ail.SMALL_FFN)
        empty = ail.predict(graph, {})
        self.assertIsNone(empty["total_seconds"])
        db = {key: 0.5 for key in empty["missing_keys"]}
        total = ail.predict(graph, db)["total_seconds"]
        self.assertTrue(math.isclose(total, 0.5 * 7))
        for bad in (-1.0, float("nan"), True):
            with self.assertRaises(ValueError):
                ail.predict(graph, {key: bad for key in db})


class Benchmark(unittest.TestCase):
    def test_small_measurement(self):
        rows = bench.measure(64, 2)
        self.assertEqual([row["budget"] for row in rows], bench.BUDGETS)


class Readme(unittest.TestCase):
    def test_demo_output_matches_readme(self):
        out = subprocess.run(
            [sys.executable, str(HERE / "mini_ail.py")],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        self.assertIn(out, (HERE / "README.md").read_text(encoding="utf-8"))


class InvalidChunkWidth(unittest.TestCase):
    def test_executor_rejects_invalid_chunk_width(self):
        u = g = np.ones((4, 8), np.float32)
        d, a = np.ones((8, 4), np.float32), np.ones((2, 4), np.float32)
        for bad in (0, -1, True, 1.5, "8", None):
            with self.subTest(chunk=bad), self.assertRaises(ValueError):
                ail._fused_kernel({"chunk": bad}, u, g, d, a)


if __name__ == "__main__":
    unittest.main()
