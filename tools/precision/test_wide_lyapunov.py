"""Compare the deployed wide CUDA grid kernels to serial point-by-point execution."""
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import vector_analysis as va
import test_vector_analysis
from cuda_step import CudaStep
from vector_problem import VectorProblem


class WideGrid(unittest.TestCase):
    execute = test_vector_analysis.Compiled.execute

    def compare(self, method, **config):
        opts = dict(backend="cuda", dims="2", n="2", axis="p0", lo=".1", hi=".3",
                    x0=".2", x1=".7", h=".125", duration="1", period=".25", eps=".001",
                    body="X[0]+=h*(a[1]*X[0]+a[0]*ucuda_t); X[1]-=h*X[1];")
        if method.endswith("_2d"):
            opts.update(axis2="symmetry", lo2=".25", hi2=".75")
        opts.update(config)
        name = "adaptive_batch" if opts.get("adaptive") == "1" else "series_batch"
        original = getattr(CudaStep, name)
        widths = []

        def record(kernel, rows, *args, **kwargs):
            widths.append(len(rows))
            return original(kernel, rows, *args, **kwargs)

        for mode in ("quad_full", "octuple_full"):
            with self.subTest(method=method, mode=mode):
                widths.clear()
                with patch.object(va, "_wide_cuda", return_value=False):
                    expected = self.execute(mode, method, **opts)
                with patch.object(CudaStep, name, record), \
                        patch.object(VectorProblem, "_batch_size", return_value=7), \
                        patch.object(VectorProblem, "step", side_effect=AssertionError), \
                        patch.object(VectorProblem, "series", side_effect=AssertionError), \
                        patch.object(VectorProblem, "lyapunov", side_effect=AssertionError):
                    actual = self.execute(mode, method, **opts)
                self.assertGreater(max(widths), 1)
                if method == "performance":
                    for tables in (expected, actual):
                        for row in tables["result"]:
                            self.assertGreater(float(row.pop("y")), 0)
                            self.assertGreater(float(row.pop("value")), 0)
                        for row in tables["steps"]:
                            self.assertGreater(float(row.pop("tmax")), 0)
                self.assertEqual(expected, actual)

    def test_fixed(self):
        self.compare("ls_2d", vtr=".25", discard=".125", classify="1", lc_p="0",
                     lc_angle=".001", lc_gap=".001", lc_zero="-1", lc_hyp=".05", lc_speed="0",
                     lc_window="2", lc_back="1", lc_map="0", lc_timed="0")
        self.compare("lle_1d", dae_nx="1", body="X[0]+=h*X[1]; X[1]=a[1]*X[0];")

    def test_adaptive(self):
        for method, renorm in (("ls_2d", "1"), ("lle_1d", "0")):
            self.compare(method, adaptive="1", n="3", axis="ad4", lo=".001", hi=".004",
                         lyap_renorm=renorm, vtr=".25")

    def test_stability(self):
        self.compare("stability", nparams="4", axis="p", lo="-2", hi="1", axis2="q",
                     lo2="0", hi2="2", maximum="1", stab_idx_a="1", stab_idx_b="2",
                     stab_idx_c="3", stab_idx_d="4",
                     body="""numb x=X[0], y=X[1];
                             X[0]+=h*(a[1]*x+a[2]*y); X[1]+=h*(a[3]*x+a[4]*y);""")

    def test_order_and_performance(self):
        self.compare("order_2d", n="3", axis="h", lo=".1", hi=".25")
        self.compare("order", axis="x0", hi=".9", endpoint="1", maximum=".7")
        self.compare("performance", dims="4", axis="symmetry", refscheme="exp",
                     repeats="1", warmup="0", replicas="8")

    def test_order_stops_on_coarse_divergence(self):
        # A fourfold refinement would exceed MAX_STEPS, but neither lane survives.
        with TemporaryDirectory() as folder:
            pb = test_vector_analysis.problem(folder, "order", backend="cuda", n="2",
                                              axis="x0", lo="1", hi="2", endpoint="1",
                                              duration="5000000", h="1")
            kernel = pb._kernels[False]
            kernel.series_batch = Mock(return_value=[None, None])
            rows, _ = test_vector_analysis.run(pb)
            self.assertEqual([row[6] for row in rows], [1, 1])
            kernel.series_batch.assert_called_once()

    def test_performance_refines_only_survivors(self):
        with TemporaryDirectory() as folder:
            pb = test_vector_analysis.problem(folder, "performance", backend="cuda", n="3",
                                              axis="x0", lo="1", hi="3", duration="2", h="1")
            calls = []

            def batch(seeds, steps, stride):
                calls.append((steps, [int(x[0][0]) for x in seeds]))
                return [None if x[0] == steps//2 else [x] for x, *_ in seeds]

            pb._kernels[False].series_batch = pb._kernels[True].series_batch = batch
            result = list(va._order_batches(pb, pb.progress, True, 8))
            self.assertEqual(calls, [(2, [1, 2, 3]), (4, [2, 3]), (8, [3]), (16, [3])])
            self.assertEqual(result[:2], [None, None])
            self.assertEqual(len(result[2]), 4)

    def test_order_oversized_series_uses_scalar_chunks(self):
        with TemporaryDirectory() as folder:
            pb = test_vector_analysis.problem(folder, "order", backend="cuda", n="2",
                                              axis="x0", lo="1", hi="2", duration="5000000", h="1")
            kernel = pb._kernels[False]
            kernel.series = Mock(side_effect=ArithmeticError)
            rows, _ = test_vector_analysis.run(pb)
            self.assertEqual([row[6] for row in rows], [1, 1])
            self.assertEqual(kernel.series.call_count, 2)
            self.assertTrue(all(call.args[4] < pb.steps for call in kernel.series.call_args_list))
