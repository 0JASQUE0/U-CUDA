"""Compare all CSV bytes from the compact and full CUDA signal paths."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import runner
from test_vector_analysis import ADAPTIVE_SOURCE
import vector_analysis as va
from vector_problem import VectorProblem


class WideSignals(unittest.TestCase):
    def test_overflow_streams_in_grid_order(self):
        from cuda_step import CudaStep
        from types import SimpleNamespace
        kernel = CudaStep.__new__(CudaStep)
        kernel.dim, kernel.size = 1, 16
        kernel.module = SimpleNamespace(adaptive=False)
        seeds = [bytes([i])*64 for i in range(9)]
        # Each oversized lane needs 16 MiB. Two groups must be consumed
        # separately, even with divergent and short trajectories interleaved.
        first = [2**20, None, 2**20, 2**20, ("small",None), 2**20, 2**20, None, 2**20]
        with patch.object(kernel, "_launch", side_effect=[first, list("abcd"), list("ef")]) as run:
            output = kernel.basin_batch(seeds,0,500000,1,0,layout=(4,3))
            self.assertEqual(next(output), "a")
            self.assertEqual(run.call_count, 2)
            self.assertEqual(run.call_args.args[0], [seeds[i] for i in (0,2,3,5)])
            self.assertEqual(list(output), [None,"b","c",("small",None),"d","e",None,"f"])
            self.assertEqual(run.call_args.args[0], [seeds[6],seeds[8]])

    def execute(self, job, body, source):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            (path/"body.cpp").write_text(body, encoding="utf-8")
            (path/"adaptive_source.cpp").write_text(source, encoding="utf-8")
            (path/"job.txt").write_text("".join(f"{k}={v}\n" for k,v in job.items()), encoding="utf-8")
            meta = runner.execute(path, compiled_krs=True)
            self.assertTrue(meta["device"].startswith("CUDA"))
            self.assertTrue(meta["kernel_ms"])
            return {file.name:file.read_bytes() for file in path.glob("*.csv")}

    def compare(self, method, body="X[0]=-X[0]; X[1]+=h*X[0];", source=ADAPTIVE_SOURCE, **options):
        job = dict(native="1", vector="1", method=method, model="custom", backend="cuda",
                   scheme="Signal", dims="2", nparams="1", h=".125", duration="10", discard=".25",
                   x1=".7", n="3", axis="x0", lo="0", hi=".5", peaks="1", column="0")
        if method.endswith("_2d"):
            job.update(axis2="x1",lo2=".125",hi2=".5")
        job.update(options)
        for mode in ("quad_full", "octuple_full"):
            with self.subTest(method=method, mode=mode, **options):
                job["mode"] = mode
                with patch.object(va,"_compact_signals",return_value=False):
                    expected = self.execute(job, body, source)
                with patch.object(va,"_compact_signals",return_value=True), \
                        patch.object(VectorProblem,"sample_batches",side_effect=AssertionError), \
                        patch.object(VectorProblem,"samples",side_effect=AssertionError):
                    actual = self.execute(job, body, source)
                self.assertEqual(expected, actual)

    def test_fixed(self):
        self.compare("metrics_2d", column="-1", minmax_interp_fixed="1")
        self.compare("metrics", peaks="0", maximum=".7", stride="3")
        self.compare("bifurcation_1d")
        self.compare("bifurcation_2d", peak_interval=".4", peak_limit="3")
        self.compare("bifurcation_1d", peaks="0", stride="3")
        self.compare("bifurcation_2d", peaks="0", duration=".125")

    def test_adaptive(self):
        for raw in ("0", "1"):
            opts = dict(adaptive="1", raw_nodes=raw, duration=".75", stride="2", column="-1")
            self.compare("metrics_2d", **opts)
            self.compare("bifurcation_1d", **opts)
            self.compare("bifurcation_2d", peaks="0", **opts)

    def test_raw_extrema(self):
        # An accepted synthetic pair that rotates by a quarter turn per step.
        source = ADAPTIVE_SOURCE.replace("for (int i=0; i<AMOUNTOFX; ++i) f[i]=-x[i];",
                                         "f[0]=x[1]; f[1]=-x[0];")
        source = source[:source.index("        for (int i=0; i<AMOUNTOFX; ++i) {")] + """
        y[0]=x[1]; y[1]=-x[0]; last[0]=y[1]; last[1]=-y[0];
        err[0]=err[1]=0;
    }
    """ + source[source.index("void dprep"):]
        opts = dict(adaptive="1", raw_nodes="1", duration="48", source=source)
        self.compare("metrics_2d", ad_peak_interp="1", column="-1", **opts)
        self.compare("bifurcation_1d", **opts)
        self.compare("bifurcation_1d", peaks="0", **opts)


if __name__ == "__main__":
    unittest.main()
