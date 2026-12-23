"""Signal metrics and fixed-point classification in all four full precisions."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import gmpy2 as g
import native_metrics as metrics
import runner

F = g.mpfr
MODES = ("float", "double", "quad_full", "octuple_full")
PULSES = [0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0]


def signal(y, probe=(0, 1), d=1, column=0, **job):
    mode = next(m for m in MODES if g.ieee(runner.MODES[m]).precision == g.get_context().precision)
    job.update({"rhs_"+axis: "0" for axis in "xyz"[:d]})
    pb = runner.Problem(dict(native="1", method="metrics", mode=mode, stride="2", h=".25",
                             column=str(column), duration=str(F(len(y)//d)/2), **job))
    return metrics.calculate(pb, list(map(F, [*y, *probe])), F(".25"))


class Signal(unittest.TestCase):
    def test_all_metrics(self):
        for mode in MODES:
            with self.subTest(mode=mode), g.ieee(runner.MODES[mode]) as ctx:
                # The pulse train has 4 ones, 6 nonzero differences and
                # second differences whose squared sum is 16. Peaks 2,6,9.
                values, regime = signal(PULSES, peak_interp="0")
                raw = g.sqrt(F(27)/11)
                expected = [1, 0, 1, F(1)/3, F(7)/12, F(4)/7, F(2)/9, 2*raw,
                            g.sqrt(F(44)/15)/raw, 2, F("1.5"), F(".5"), F("1.75"), 1]
                self.assertEqual(regime, 1)
                self.assertEqual(len(values), 14)
                for key, actual, want in zip(metrics.HEAD, values, expected):
                    self.assertEqual(actual.precision, ctx.precision)
                    self.assertLess(abs(actual-want), g.mul_2exp(F(1), 6-ctx.precision), key)

    def test_fixed_point_uses_last_recorded_sample(self):
        with g.ieee(128):
            values, regime = signal([0, 1, 2], probe=(9, "9.00000000000001"))
            self.assertEqual((regime, values[:7], values[13]), (-1, [2, 2, 0, 2, 0, 0, 0], 0))
            self.assertTrue(all(map(g.is_nan, values[7:13])))
            # A constant observed coordinate is not enough to declare equilibrium.
            values, regime = signal([1, 0, 1, 1, 1, 2], (1, 3, 1, 4), d=2)
            self.assertEqual((regime, values[6]), (1, 0))
            self.assertTrue(all(g.is_nan(values[i]) for i in (4, 5, 7, 8, 9)))

    def test_interpolated_extrema_preserve_mean_and_volume(self):
        with g.ieee(256):
            data = [0, 2, 1, 0, -2, -1, 0]
            plain, _ = signal(data)
            values, _ = signal(data, minmax_interp_fixed="1")
            hi = 2 + F(1)/24
            self.assertEqual(plain[:3], [2, -2, 4])
            self.assertEqual(values[:4], [hi, -hi, 2*hi, 0])
            self.assertEqual(values[13], 4)
            self.assertEqual(signal([1, 2, 3], minmax_interp_fixed="1")[0][:3], [3, 1, 2])

    def test_peaks_disabled_or_filtered(self):
        with g.ieee(128):
            for options in (dict(peaks="0"), dict(peak_limit="1", peak_interval="2.5"),
                            dict(peak_threshold="1")):
                values, _ = signal(PULSES, **options)
                self.assertTrue(all(g.is_nan(values[i]) for i in (4, 5, 9, 10, 11, 12)))
            values, _ = signal(PULSES, peak_limit="1", peak_interp="0")
            self.assertEqual(values[9:13], [2, 2, 0, 2])

    def test_projection_and_volume_exclude_probes(self):
        for mode in MODES:
            with g.ieee(runner.MODES[mode]):
                values, _ = signal([0, 0, 0, 2, 3, 4], (5, 6, 7, 8, 9, 10), d=3, column=-1)
                self.assertEqual(values[0], 2 + 3*g.const_pi() + 4*g.exp(F(1)))
                self.assertEqual(values[13], 24)

    def test_sub_double_signal(self):
        with g.ieee(256):
            x = "1." + "0"*39 + "1"
            values, _ = signal([1, x, 1, x])
            self.assertEqual(values[2], F(x)-1)
            self.assertEqual(values[6], (F(x)-1)**2/4)
            self.assertGreater(values[6], 0)


class Worker(unittest.TestCase):
    def test_regimes_and_csv(self):
        for mode in MODES:
            with self.subTest(mode=mode), TemporaryDirectory() as directory:
                folder = Path(directory)
                (folder/"job.txt").write_text(
                    f"native=1\nmethod=metrics\nmode={mode}\nscheme=euler\nrhs_x=p\nx0=0\n"
                    "n=3\nlo=0\nhi=2\nh=1\nduration=3\nmaximum=6\nminmax_interp_fixed=1\n")
                runner.execute(folder)
                with (folder/"result.csv").open() as stream:
                    self.assertEqual([r["class"] for r in csv.DictReader(stream)], ["-1", "1", "0"])
                with (folder/"metrics.csv").open() as stream:
                    header, fixed, regular, unbounded = csv.reader(stream)
                self.assertEqual(header, metrics.HEAD)
                self.assertEqual([F(x) for x in fixed[:7]], [0]*7)
                self.assertEqual([F(x) for x in regular[:4]], [3, 1, 2, 2])
                self.assertEqual(unbounded, ["nan"]*14)

    def test_grid_decimation_and_h_sweep(self):
        with g.ieee(128):
            pb = runner.Problem(dict(native="1", method="metrics_2d", mode="quad_full", scheme="euler",
                                     axis="h", axis2="p", lo=".25", hi=".5", lo2="1", hi2="2", n="2",
                                     x0="0", rhs_x="p", column="-1", duration="1.125", stride="2"))
            rows = list(pb.rows(lambda _: 1))
            self.assertEqual([r[:2] for r in rows], [(0, 0), (1, 0), (0, 1), (1, 1)])
            self.assertEqual([r[4] for r in rows], [1, F("1.5"), 2, 3])


if __name__ == "__main__":
    unittest.main()
