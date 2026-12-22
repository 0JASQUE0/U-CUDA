"""Numerical parity against the previous CUDA integration + MPFR analyses."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import vector_analysis as va
import test_vector_analysis
import native_sync
from vector_problem import VectorProblem


class WideAnalysis(unittest.TestCase):
    execute = test_vector_analysis.Compiled.execute

    def compare_sync(self, **job):
        opts = dict(backend="cuda", dims="2", x0=".1", x1=".7", h=".125",
                    duration=".5", window=".5", discard=".25", slave_discard=".125",
                    kf_0="1", kb_0=".5", kf_1="2", kb_1=".1", iter_of_synchr="2",
                    slave_0=".33", slave_1=".74", pid="1", kif_0=".05", kdb_1=".125",
                    body="X[0]+=h*(a[0]*X[1]+ucuda_t); X[1]-=h*X[0];")
        opts.update(job)
        for mode in ("quad_full","octuple_full"):
            with self.subTest(mode=mode, **job):
                with patch.object(native_sync,"_wide_sync",return_value=False):
                    expected = self.execute(mode,"native_fastsync",**opts)
                with patch.object(VectorProblem,"step",side_effect=AssertionError):
                    self.assertEqual(self.execute(mode,"native_fastsync",**opts),expected)

    def test_sync(self):
        for i in range(7):
            self.compare_sync(error_estim=str(i),sync_method=str(2*(i%2)),gn_obs="1",
                              type_of_synch=str(i%2),ic_random=str(i%2),
                              fs_error_trs="10" if i in (1,3) else ".0001",
                              pre_scaller="2",err_var="1")

    def test_sync_grid(self):
        grid = dict(sync_grid="1",n="2",axis="x0",axis2="x1",lo=".125",hi="1",
                    lo2=".5",hi2="1",swap="1",ic_random="1")
        self.compare_sync(**grid, error_estim="5",iter_of_synchr="6",type_of_synch="1")
        self.compare_sync(**grid, error_estim="2",maximum=".9",pid="0")

    def test_sync_overflow_and_early_hit(self):
        self.compare_sync(x0="1e3000",pid="0",body="",maximum="0",error_estim="2")
        self.compare_sync(error_estim="3",iter_of_synchr="10000",fs_error_trs="10")

    def test_master_overlap_and_gaps(self):
        from cuda_sync import _master
        def series(state,params,h,t,n,step,offset,maximum):
            self.assertEqual(state,(offset,))
            return [(offset+i,) for i in range(step,n+1,step)]
        pb = SimpleNamespace(a={"h":1,"maximum":0},initial=(0,),params=(),window=4,
                             transient=3,_kernel=lambda:SimpleNamespace(series=series),
                             _values=tuple)
        for stride in (1,4,6):
            for block,points in enumerate(_master(pb,5,2,stride)):
                for lane in range(1 if block==2 else 2):
                    start = 3+(2*block+lane)*stride
                    self.assertEqual(points[lane*stride:lane*stride+4],[(start+j,) for j in range(4)])

    def test_dft_phase_restarts(self):
        opts = dict(backend="cuda", dims="2", n="3", axis="x0", lo=".1", hi=".3",
                    x1=".7", h=".125", duration="251", stride="2", column="-1",
                    body="X[0]+=h*(a[1]*X[0]+a[0]*ucuda_t); X[1]=-X[1];",
                    window="4", flo="0", fhi=".75", nfreq="22")
        for mode in ("quad_full", "octuple_full"):
            with self.subTest(mode=mode):
                with patch.object(va,"_wide_dft",return_value=False):
                    expected = self.execute(mode, "dft", **opts)
                import cuda_dft
                with patch.object(cuda_dft,"spectra",wraps=cuda_dft.spectra) as gpu:
                    self.assertEqual(self.execute(mode, "dft", **opts), expected)
                    gpu.assert_called_once()
