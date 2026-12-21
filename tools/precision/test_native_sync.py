"""CPU-only checks for the native FastSync On Attractor worker."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import gmpy2 as g
from runner import Problem, execute

F = g.mpfr


def calculate(progress=lambda _: 1, **options):
    job = dict(native="1", method="native_fastsync", model="custom", mode="quad_full", scheme="euler",
               rhs_x="0", x0="1", slave_x="0", kf_x="2", kb_x="1", h=".125",
               duration=".25", discard="0", window=".375", iter_of_synchr="1",
               pre_scaller="1", error_estim="2", err_var="-1", type_of_synch="0",
               fs_error_trs="1e-12", maximum="1e6")
    job.update(options)
    pb = Problem(job)
    with g.ieee(pb.bits):
        return list(pb.rows(progress))


class FastSync(unittest.TestCase):
    def test_master_sampling_and_csv_order(self):
        # 5.92 recorded steps, 1.92 discarded, 3.92 points/window. All truncate.
        rows = calculate(rhs_x="sqrt(abs(q))", q="-4", rhs_y="-p", p="2", rhs_z="x+y+1",
                         x0="0", y0="0", z0="0", duration=".74", discard=".24",
                         window=".49", pre_scaller="2")
        self.assertEqual(len(rows), 2)
        for i, t in enumerate((F(".125"), F(".375"))):
            index, j, x, y, error, z, cls, time = rows[i]
            self.assertEqual((index, j, x, y, z, cls, time), (i, 0, 2*t, -2*t, t, 0, t))
            self.assertTrue(g.is_finite(error))

    def test_proportional_contraction(self):
        # For x'=0 the gap contracts by (1 - h*K) per step, or (1 - 2*h*K)
        # if both systems are pulled. Each cycle has two steps each way.
        for direction, factor in (("0", F(".75")*F(".875")), ("1", F(".5")*F(".75"))):
            settings = dict(type_of_synch=direction, iter_of_synchr="2", window=".49")
            ratio = factor**4
            with g.ieee(128):
                for code, want in (("4", ratio), ("5", g.log10(ratio)), ("6", g.log10(ratio)/2)):
                    value = calculate(error_estim=code, **settings)[0][4]
                    self.assertEqual(value, want)

    def test_forward_estimators(self):
        with g.ieee(128):
            self.assertEqual(calculate(error_estim="0")[0][4], g.log10(g.sqrt(F("0.78125"))))
            self.assertEqual(calculate(error_estim="2")[0][4], g.log10(F(".75")))
            self.assertEqual(calculate(rhs_y="0", y0="3", window=".25", err_var="1")[0][4], g.log10(F(3)))
        self.assertEqual(calculate(error_estim="1", iter_of_synchr="3", fs_error_trs=".5")[0][4], 2)
        self.assertEqual(calculate(error_estim="3", fs_error_trs=".8")[0][4], F(".25"))
        self.assertEqual(calculate(error_estim="3")[0][4], F(".375"))
        self.assertEqual(calculate(x0="0")[0][4], -12)
        self.assertEqual(calculate(x0="10000")[0][4], 3)
        self.assertEqual(calculate(mode="double", h=".1", window=".3", kf_x="5", error_estim="4",
                                   kb_x="0", duration=".2")[0][4], F(".25"))

    def test_explicit_schemes(self):
        with g.ieee(128):
            # Stability polynomials of the native schemes evaluated at z=-1/2.
            for scheme, want in (("euler", F(".5")), ("midpoint", F(".625")), ("rk4", F(233)/384),
                                 ("rk45", F(23291)/38400), ("rk6", F(33539)/55296)):
                rows = calculate(scheme=scheme, rhs_x="-x", h=".5", duration="1", window="1")
                self.assertLessEqual(abs(rows[1][2]-want), F(2)**-112)
            rows = calculate(scheme="euler_cromer", rhs_x="-x", rhs_y="x", y0="0", h=".5",
                             duration="1", window="1")
            self.assertEqual(rows[1][2:4], (F(".5"), F(".25")))

    def test_input_and_state_precision(self):
        for mode, precision in (("float", 24), ("double", 53), ("quad_full", 113), ("octuple_full", 237)):
            for digits, needed in ((8, 53), (20, 113), (50, 237)):
                text = "1." + "0"*(digits-1) + "1"
                rows = calculate(mode=mode, x0=text, rhs_x="-1", h="1", duration="2", window="2")
                self.assertEqual(rows[1][2] > 0, precision >= needed)
                for column in (2, 3, 4, 5, 7):
                    self.assertEqual(rows[1][column].precision, precision)

    def test_worker_export(self):
        x0 = "1." + "0"*49 + "1"
        with TemporaryDirectory() as directory:
            path = Path(directory)
            (path/"job.txt").write_text(
                "native=1\nmethod=native_fastsync\nmodel=custom\nmode=octuple_full\n"
                f"scheme=euler\nrhs_x=-1\nx0={x0}\nh=1\nduration=2\nwindow=2\niter_of_synchr=1\n")
            meta = execute(path)
            self.assertEqual((meta["device"], meta["bits"], meta["io_bits"]), ("CPU MPFR", 256, 256))
            self.assertEqual(meta["kernel_ms"], [])
            self.assertIsNone(meta["raw_gpu_sha256"])
            with (path/"result.csv").open() as stream:
                first, second = csv.DictReader(stream)
            with g.ieee(256):
                self.assertEqual(F(first["x"]), F(x0))
                self.assertEqual(F(second["x"]), F(x0)-1)
                self.assertNotEqual(F(first["value"]), 0)

    def test_unsupported_and_oversized_jobs(self):
        for args in (dict(mode="quad_mixed"), dict(rhs_x="t"), dict(scheme="map"),
                     dict(error_estim="7"), dict(err_var="1"), dict(window=".125"),
                     dict(pre_scaller="3"), dict(iter_of_synchr="0"), dict(type_of_synch="2")):
            with self.subTest(args=args), self.assertRaises(ValueError):
                calculate(**args)
        with self.assertRaisesRegex(ValueError, "16777216"):
            calculate(duration="100", window="50", h=".01", iter_of_synchr="100")
        with self.assertRaisesRegex(ArithmeticError, "contraction"):
            calculate(x0="0", error_estim="4")
        with self.assertRaisesRegex(RuntimeError, "Cancelled"):
            calculate(progress=lambda _: 0)


if __name__ == "__main__":
    unittest.main()
