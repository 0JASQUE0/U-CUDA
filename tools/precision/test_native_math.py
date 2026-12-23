"""Numerical checks for the native-tabs worker, using the packaged CUDA DLL."""
import csv
from pathlib import Path
import tempfile
import unittest

import gmpy2 as g

import native_math as m
import runner

F = g.mpfr
MODES = ("float", "double", "quad_full", "octuple_full")


class Numerics(unittest.TestCase):
    def test_components(self):
        # A mixed component is labelled by the earliest fixed point. The
        # first and third points connect only through the middle one.
        with g.ieee(128):
            data = [(F(x), F(0), r) for x, r in [(0, 1), (1, 1), (2, -1), (4, 1), (5, 0), (6, -1)]]
            self.assertEqual(m.cluster(data, F(1)), [-1, -1, -1, 1, 0, -2])
            data = [(F(1), F(1), 1), (F("1.00000000000000000001"), F(1), 1)]
            self.assertEqual(m.cluster(data, F("1e-21")), [1, 2])
            self.assertEqual(m.cluster(data, F("1e-19")), [1, 1])
            with self.assertRaises(RuntimeError):
                m.cluster(data, F(1), lambda _: 0)

    def test_peak_anchor_and_plateau(self):
        with g.ieee(256):
            values = list(map(F, [0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0]))
            self.assertEqual(list(m.peak_stream(values, F(1), {"peak_interp": "0"})),
                             [(1, 4, 5), (1, 3, 8)])
            self.assertEqual(list(m.peak_stream(values, F(1), {"peak_interval": "5"})), [(1, 7, 8)])
            values[9] += F("1e-60")
            self.assertGreater(list(m.peak_stream(values, F(1), {}))[-1][0], 1)

    def test_dense_cells_and_distance_boundary(self):
        with g.ieee(128):
            point = (F(0), F(0), 1)
            right = (F("1.125"), F(0), 1)
            repeated = [point]*4096 + [right]*4096
            self.assertEqual(m.cluster(repeated, F(1)), [1]*4096 + [2]*4096)
            # The two dense cells touch at exactly eps only at one corner.
            left = [(F(i)/512, F(0), 1) for i in range(65)]
            data = left + [(x+right[0], y, r) for x, y, r in left]
            self.assertEqual(m.cluster(data, F(1)), [1]*130)
            self.assertEqual(m.cluster(data, F(1), strict=True), [1]*65 + [2]*65)
            # Each individual axis gap is below eps, yet the diagonal exceeds it.
            separated = list(left)
            separated.extend((x+1, F(".8"), r) for x, y, r in left)
            self.assertEqual(m.cluster(separated, F(1)), [1]*65 + [2]*65)

    def test_resolution_and_floor(self):
        with g.ieee(256):
            self.assertEqual(m._step(F(1), F("0.38"), True), (3, F(1)/3))
            self.assertEqual(m._step(F(1), F("0.38"), False), (2, F("0.38")))
            self.assertEqual(m._step(F(1), F(2), True), (1, F(1)))
            self.assertEqual(m._estimate([[F(1)]]*3, 2)[-1], 2)
            self.assertEqual(m._estimate([[F(0)], [F(1)], [F(4)]], 2)[-1], 3)
            for h in (F(0), F("1e-29")):
                with self.assertRaises(ValueError):
                    m._step(F(1), h, True)


def calculate(method, mode="quad_full", **options):
    job = dict(native="1", method=method, mode=mode, model="custom", rhs_x="-p*x",
               scheme="euler", x0="1", h="0.125", duration="1", discard="0", p="1",
               n="2", lo="0.0625", hi="0.125", axis="h")
    job.update(options)
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        (root/"job.txt").write_text("".join(f"{k}={v}\n" for k,v in job.items()), encoding="utf-8")
        meta = runner.execute(root)
        tables = {}
        for path in root.glob("*.csv"):
            with path.open(newline="") as stream:
                tables[path.stem] = list(csv.DictReader(stream))
        return tables, meta


class Live(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        print(runner.device()[1])

    def test_all_modes_and_order(self):
        for mode in MODES:
            with self.subTest(mode=mode), g.ieee(runner.MODES[mode]):
                t, meta = calculate("order", mode, endpoint="1")
                self.assertEqual(meta["io_bits"], runner.MODES[mode])
                self.assertEqual([x["steps"] for x in t["steps"]], ["16", "8"])
                self.assertEqual([F(x["h"]) for x in t["steps"]], [F(1)/16, F(1)/8])
                for row in t["result"]:
                    self.assertEqual(row["class"], "0")
                    self.assertLess(abs(F(row["value"])-1), F("0.15"))
                    self.assertGreater(F(row["aux"]), F(row["third"]))

    def test_order_grid_and_performance(self):
        with g.ieee(128):
            fields = dict(axis="p", lo="0.5", hi="1")
            t, _ = calculate("order_2d", axis2="h", lo2="0.0625", hi2="0.125", **fields)
            self.assertEqual([(r["i"], r["j"]) for r in t["result"]],
                             [("0", "0"), ("1", "0"), ("0", "1"), ("1", "1")])
            self.assertEqual([r["steps"] for r in t["steps"]], ["16", "16", "8", "8"])
            t, meta = calculate("performance", refscheme="rk4", substeps="2",
                                repeats="2", warmup="1", replicas="3", **fields)
            for row, info in zip(t["result"], t["steps"]):
                self.assertTrue(0 < F(row["y"]) <= F(row["value"]) <= F(info["tmax"]))
                self.assertGreater(F(row["third"]), F(row["aux"]))
            self.assertEqual(len(meta["kernel_ms"]), 10)  # 4 error runs + 2*(1 warmup + 2 samples)

    def test_error_time(self):
        # x'= -x, y'= -2y. One coarse Euler step and two half steps
        # differ by h²/4 and h², both exactly representable here.
        with g.ieee(128):
            t, _ = calculate("error_time", rhs_y="-2*y", y0="1", errnorm="1", errorder="1")
            self.assertEqual(len(t["result"]), 8)
            self.assertEqual(len(t["steps"]), 1)
            summary = t["error_summary"]
            self.assertEqual([s["component"] for s in summary], ["-2", "-1", "0", "1"])
            self.assertEqual(F(summary[0]["maximum"]), max(F(row["value"]) for row in t["result"]))
            energy = sum((F(row["value"])**2 for row in t["result"]), F(0))
            self.assertLess(abs(F(summary[0]["rms"])-g.sqrt(energy/8)), F("1e-32"))
            self.assertEqual([F(t["errors"][0][k]) for k in ("e0", "e1", "e2")], [F(1)/256, F(1)/64, 0])
            self.assertEqual(F(t["result"][0]["value"]), g.sqrt(F(17))/256)
            self.assertEqual(F(t["result"][0]["aux"]), g.sqrt(F(17))/128)
            self.assertEqual(F(t["result"][-1]["x"]), 1)

    def test_stability(self):
        with g.ieee(128):
            t, _ = calculate("stability", axis="p", axis2="q", n="3", k="2", r="-2",
                             rhs_x="2*p*x-2*q*y", rhs_y="q*x+p*y", h="0.5",
                             lo="-2", hi="0", lo2="-1", hi2="1")
            self.assertEqual(len(t["result"]), 9)
            for row in t["result"]:
                sigma, omega = F(row["x"]), F(row["y"])
                expected = g.hypot(1+sigma/2, omega/2)
                self.assertLess(abs(F(row["value"])-expected), F("1e-16"))
                self.assertEqual(row["class"], "0")
                self.assertGreaterEqual(F(row["aux"]), 0)
                self.assertEqual(F(row["third"]), int(F(row["value"]) <= 1))

    def test_basins_preserve_subdouble_separation(self):
        with g.ieee(256):
            t, _ = calculate("basins", "octuple_full", axis="x0", axis2="y0",
                             rhs_x="0", rhs_y="0", lo="1", hi="1.0000000000000000000000000000000000000001",
                             lo2="0", hi2="1", eps="1e-41", stride="2")
            self.assertEqual([r["class"] for r in t["result"]], ["-1", "-2", "-1", "-2"])
            self.assertGreater(F(t["result"][1]["value"]), F(t["result"][0]["value"]))


if __name__ == "__main__":
    unittest.main()
