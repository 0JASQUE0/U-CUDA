"""Network tests exercise the normal precision worker without a GPU."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import gmpy2 as g
from runner import Problem, execute

F = g.mpfr


def job(**args):
    settings = dict(native="1", method="network", model="custom", mode="quad_full", scheme="euler",
                    rhs_x="0", h=".5", duration="1", n="2", nodes="0;2|0;0", coupling="1",
                    edges="0;1;1;0;1", laws="K*(u0-v0)")
    return {**settings, **args}


def calculate(progress=lambda _: 1, **args):
    pb = Problem(job(**args))
    with g.ieee(pb.bits):
        return list(pb.rows(progress))


class Network(unittest.TestCase):
    def test_simultaneous_pre_step_states(self):
        rows = calculate()
        self.assertEqual([r[4] for r in rows], [2, 0, 1, 1, 1, 1])
        with g.ieee(128):
            for scheme, expected in (("midpoint", F(".25")), ("rk4", F(41)/192)):
                rows = calculate(rhs_x="-v0", scheme=scheme)
                self.assertLess(abs(rows[2][4]-expected), F(2)**-110)
                self.assertEqual(rows[3][4], 1)

    def test_directed_edges_and_indegree(self):
        args = dict(n="3", nodes="0;2|0;4|0;0", edges="0;2;0;0;2|1;2;0;1;3|2;2;0;0;7",
                    laws="K*(u0-v0)|K*u0/2", duration=".5")
        for normalize, value in (("1", F("2.5")), ("0", F(5))):
            rows = calculate(normalize=normalize, **args)
            self.assertEqual([r[4] for r in rows[3:]], [2, 4, value])

    def test_own_parameters_and_custom_law(self):
        rows = calculate(nodes="0;2;4;1;3|0;0;1;1;2", rhs_x="v3", rhs_y="v0-v3",
                         rhs_z="sqrt(v1)", laws="0;K*(u3-v3);K*(u1-v1)",
                         edges="0;1;0;0;1", duration=".5")
        self.assertEqual([(r[4], r[5], r[7]) for r in rows[2:]],
                         [(F("3.5"), F("3.5"), 2), (1, F(".5"), 3)])

    def test_seed_and_explicit_initial_condition(self):
        with g.ieee(128):
            rows = calculate(spread=".125", random_seed="1", nodes="0;2|1;0")
            self.assertEqual(rows[0][4], F(2) + F(".125")*(2*F(3316356330981164)/(1 << 53)-1))
            self.assertEqual(rows[1][4], 0)

    def test_weight_and_state_precision(self):
        for mode, bits in (("float", 32), ("double", 64), ("quad_full", 128), ("octuple_full", 256)):
            with g.ieee(bits) as ctx:
                for digits in (8, 20, 40):
                    raw = "1." + "0"*(digits-1) + "1"
                    rows = calculate(mode=mode, nodes="0;1;-1|0;0;0", edges="0;1;0;0;"+raw,
                                     rhs_x="v1", h="1", duration="2")
                    weight = F(raw)
                    self.assertEqual(rows[3][4], weight)
                    self.assertEqual(rows[5][4], weight - weight*weight)
                    self.assertEqual(rows[5][4].precision, ctx.precision)

    def test_transient_decimation_and_map(self):
        rows = calculate(rhs_x="v0+1", scheme="map", discard="2", duration="10", edges="",
                         max_points="4")
        self.assertEqual([r[2] for r in rows[::2]], [2, 6, 10])
        self.assertEqual([r[4] for r in rows[::2]], [4, 8, 12])
        self.assertEqual(len(calculate(stride="5")), 2)

    def test_worker_files_and_divergence(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            cfg = job(mode="octuple_full", rhs_x="v0", edges="", maximum="3")
            (path/"job.txt").write_text("".join(f"{k}={v}\n" for k, v in cfg.items()))
            meta = execute(path)
            self.assertEqual((meta["device"], meta["bits"], meta["io_bits"]), ("CPU MPFR", 256, 256))
            self.assertEqual(meta["rows"], 6)
            with (path/"network.csv").open() as stream:
                a, b = csv.DictReader(stream)
            self.assertEqual((a["status"], b["status"], b["recorded"]), ("1", "0", "2"))
            self.assertEqual((F(a["h"]), F(a["t0"]), F(a["dt"])), (F(".5"), 0, F(".5")))
            with (path/"result.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([F(r["value"]) for r in rows[:4]], [2, 0, 3, 0])
            self.assertEqual([r["value"] for r in rows[4:]], ["nan", "nan"])

    def test_unsupported_jobs_and_cancel(self):
        for options in (dict(mode="quad_mixed"), dict(nodes="0;1"), dict(edges="1;2;0;0;1"),
                        dict(edges="1;0;0;1;1"), dict(rhs_x="t"), dict(rhs_x="u0"),
                        dict(laws="v4"), dict(laws="v0.real"), dict(max_points="1")):
            with self.subTest(options=options), self.assertRaises(ValueError):
                calculate(**options)
        with self.assertRaisesRegex(RuntimeError, "Cancelled"):
            calculate(progress=lambda _: 0)


if __name__ == "__main__":
    unittest.main()
