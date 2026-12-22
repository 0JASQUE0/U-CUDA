"""Exercise VectorProblem with deterministic steps and real MSVC KRS modules.

Read output tables at the selected precision, including component 33.
"""
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import gmpy2 as g

import runner
import vector_analysis as va
from vector_problem import VectorProblem

F = g.mpfr
MODES = ("float", "double", "quad_full", "octuple_full")

# A user Heun/Euler pair for x'=-x, with linear dense output. The first
# trial is intentionally too large to pass the embedded error test.
ADAPTIVE_SOURCE = """
#define UCUDA_AD_ALL_CTRL
#include "ucuda_adaptive.cuh"
struct UcudaKrsFns {
    void rhs(const numb* x, const numb*, numb* f) const {
        for (int i=0; i<AMOUNTOFX; ++i) f[i]=-x[i];
    }
    void emb(const numb* x, const numb* f, const numb*, numb h,
             numb* y, numb* err, numb* last, numb*) const {
        for (int i=0; i<AMOUNTOFX; ++i) {
            const numb low = x[i]+h*f[i];
            y[i] = x[i]+h*(f[i]-low)/2;
            err[i] = y[i]-low;
            last[i] = -y[i];
        }
    }
    void dprep(const numb* x, const numb* y, const numb*, const numb*, const numb*, numb,
               numb*, numb* d) const {
        for (int i=0; i<AMOUNTOFX; ++i) { d[i]=x[i]; d[i+AMOUNTOFX]=y[i]-x[i]; }
    }
    void deval(const numb* d, numb u, numb* y) const {
        for (int i=0; i<AMOUNTOFX; ++i) y[i]=d[i]+u*d[i+AMOUNTOFX];
    }
};
void configure_adaptive(UcudaAdaptParams& p) {
    p.q=1; p.nlo=1; p.ctrl=UCUDA_CTRL_SCIPY; p.emb_rhs=2;
    p.rtol=1e-4; p.h0=1; p.hmax=1;
    p.c[0]=0.9; p.c[1]=0.2; p.c[2]=10;
    for (int i=0; i<AMOUNTOFX; ++i) p.atol[i]=1e-6;
}
"""


class Kernel:
    def __init__(self, step):
        self._step = step

    def step(self, x, params, h, t, maximum=None):
        return self._step(x, params, h, t)

    def series(self, x, params, h, t, steps, stride, maximum=None, offset=0):
        out = []
        for i in range(steps):
            x = self._step(x, params, h, t+(offset+i)*h)
            if not (i+1) % stride:
                out.append(x)
        return out


def identity(x, a, h, t):
    return x


def decay(x, a, h, t):
    return tuple(v-h*v for v in x)


def problem(folder, method, step=identity, **options):
    job = dict(native="1", vector="1", method=method, model="custom", mode="quad_full",
               scheme="User step", dims="5", nparams="1", h=".25", duration="2",
               order="1", p0="1", x4="1", maximum="1e6")
    job.update(options)
    pb = VectorProblem(job, folder)
    pb._kernels[False] = Kernel(step)
    pb._kernels[True] = Kernel(identity)
    return pb


def run(pb, progress=lambda _: 1):
    with g.ieee(pb.bits):
        rows = list(pb.rows(progress))
        tables = {}
        for file in pb.folder.glob("*.csv"):
            with file.open(encoding="ascii") as stream:
                tables[file.stem] = list(csv.DictReader(stream))
        return rows, tables


class Vectors(unittest.TestCase):
    def test_single_axis_and_single_variable(self):
        for mode in MODES:
            with self.subTest(mode=mode), TemporaryDirectory() as folder:
                pb = problem(folder, "dft", mode=mode, nparams="0", dims="1", axis="x0", n="1",
                             lo="2", hi="2", column="-1", nfreq="1", flo="0", h=".25", duration=".89")
                rows, _ = run(pb)
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0], (0, 0, 2, 0, 2, 2, 0, 0))

    def test_step_sweep_rounding_and_dft_full_samples(self):
        def clock(x, a, h, t):
            return (t+h,)
        with TemporaryDirectory() as folder:
            pb = problem(folder, "bifurcation_1d", clock, dims="1", axis="h", lo=".25",
                         duration=".6", discard=".1", peaks="0")
            rows, _ = run(pb)
            self.assertEqual([r[4] for r in rows], [F(".5"), F(".75"), 1])
        with TemporaryDirectory() as folder:
            pb = problem(folder, "dft", clock, dims="1", axis="x0", lo="0", nfreq="1", flo="0",
                         h=".125", stride="2", duration=".89")
            rows, _ = run(pb)
            self.assertEqual(rows[0][4], F(".5"))

    def test_long_state_and_precision(self):
        def subtract(x, a, h, t):
            return x[:-1]+(x[-1]-a[1],)
        for mode, digits in zip(MODES, (5, 12, 26, 60)):
            with self.subTest(mode=mode), TemporaryDirectory() as folder:
                text = "1."+"0"*(digits-1)+"1"
                pb = problem(folder, "trajectory", subtract, mode=mode, dims="33", x32=text,
                             duration="4", h="1", stride="2")
                rows, out = run(pb)
                self.assertEqual(len(out["vectors"][0]), 37)
                self.assertEqual([r[2] for r in rows], [0, 2])
                with g.ieee(pb.bits):
                    self.assertEqual(F(out["vectors"][0]["v32"]), F(text))
                    self.assertEqual(F(out["vectors"][1]["v32"]), F(text)-2)
                    self.assertNotEqual(F(out["vectors"][1]["v32"]), -1)

    def test_phase_peaks_and_bifurcation(self):
        def cycle(x, a, h, t):
            return x[:4]+(-x[4],)
        for method in ("trajectory", "bifurcation_1d", "bifurcation_2d"):
            with self.subTest(method=method), TemporaryDirectory() as folder:
                opts = {} if method == "trajectory" else dict(axis="x4", lo="1", hi="2", n="2")
                if method.endswith("2d"):
                    opts.update(axis2="x3", lo2="2", hi2="4")
                pb = problem(folder, method, cycle, peaks="1", column="4", h="1",
                             duration="12", peak_interp="0", **opts)
                rows, out = run(pb)
                if method == "trajectory":
                    peaks = [r for r in out["peaks"] if r["column"] == "4"]
                    self.assertEqual([F(r["time"]) for r in peaks], [2, 4, 6, 8])
                elif method.endswith("1d"):
                    self.assertEqual([r[4] for r in rows], [1]*3+[2]*3)
                    self.assertEqual({r[5] for r in rows}, {2})
                else:
                    self.assertEqual([r[4] for r in rows], [1]*4)

    def test_metrics_and_basins(self):
        for method in ("metrics", "metrics_2d", "basins"):
            with self.subTest(method=method), TemporaryDirectory() as folder:
                opts = dict(axis="x4", lo="1", hi="2", n="2")
                if method != "metrics":
                    opts.update(axis2="x3", lo2="2", hi2="4")
                pb = problem(folder, method, column="4", eps=".1", **opts)
                rows, out = run(pb)
                self.assertEqual([r[4] for r in rows], [1, 2]*(len(rows)//2))
                if method == "basins":
                    self.assertEqual([r[6] for r in rows], [-1, -2, -1, -2])
                else:
                    self.assertTrue(all(r[6] == -1 for r in rows))
                    self.assertEqual([F(r["mean"]) for r in out["metrics_full"]], [r[4] for r in rows])

    def test_dft_all_windows(self):
        def cycle(x, a, h, t):
            return x[:4]+(-x[4],)
        for window in range(5):
            with self.subTest(window=window), TemporaryDirectory() as folder:
                pb = problem(folder, "dft", cycle, column="4", axis="x4", n="2", lo="1", hi="2",
                             h="1", duration="16", nfreq="2", flo=".25", fhi=".5", window=str(window))
                rows, _ = run(pb)
                self.assertEqual([r[:2] for r in rows], [(0, 0), (1, 0), (0, 1), (1, 1)])
                self.assertLess(abs(rows[-1][5]+2), F("1e-30"))
                self.assertLess(abs(rows[-1][7]), F("1e-30"))

    def test_lyapunov_fixed_and_dae(self):
        for mode in MODES:
            for method in ("ls_1d", "ls_2d", "lle_1d", "lle_2d"):
                with self.subTest(mode=mode, method=method), TemporaryDirectory() as folder:
                    second = dict(axis2="x0") if method.endswith("2d") else {}
                    pb = problem(folder, method, decay, mode=mode, x4="0", axis="p0", lo="1", lo2="0",
                                 discard=".25", period=".5", vtr=".5", eps=".125", **second)
                    rows, out = run(pb)
                    with g.ieee(pb.bits) as ctx:
                        expected = 4*g.log(F(".75"))
                        tol = g.mul_2exp(F(1), 9-ctx.precision)
                        self.assertLess(abs(rows[0][4]-expected), tol)
                        if method.startswith("ls"):
                            for k in range(pb.dims):
                                self.assertLess(abs(F(out["vectors"][0]["v"+str(k)])-expected), tol)
        projections = []
        def project(x, a, h, t):
            if not h:
                projections.append(t)
            return x[:4]+(sum(x[:4]),)
        with TemporaryDirectory() as folder:
            pb = problem(folder, "ls_1d", project, dae_nx="4", axis="p0", eps=".01")
            _, out = run(pb)
            self.assertEqual(len(out["vectors"][0]), 8)
            self.assertGreater(len(projections), 4)

    def test_network_parameter_symmetry_and_bidirectional_coupling(self):
        def local(x, a, h, t):
            return x[:4]+(x[4]+h*a[0]*a[1],)
        with TemporaryDirectory() as folder:
            pb = problem(folder, "network", local, n="2", h="1", duration="1", coupling="1",
                         node_s="2;3", nodes="0;0;0;0;0;2;1|0;0;0;0;0;0;2",
                         laws="0;0;0;0;K*(u4-v4)", edges="0;1;1;0;1")
            _, out = run(pb)
            self.assertEqual([F(r["v4"]) for r in out["vectors"]], [2, 0, 2, 8])
            self.assertEqual([r["status"] for r in out["network"]], ["0", "0"])

    def test_network_large_override_mask_and_empty_interval(self):
        mask = "0b1"+"0"*32
        fields = mask+";0"*32+";1"
        with TemporaryDirectory() as folder:
            pb = problem(folder, "network", nparams="0", dims="33", nodes=fields, spread="1")
            _, out = run(pb)
            self.assertEqual(F(out["vectors"][0]["v32"]), 1)
            self.assertNotEqual(F(out["vectors"][0]["v31"]), 0)
        with TemporaryDirectory() as folder, self.assertRaises(ValueError):
            pb = problem(folder, "network", nparams="0", dims="1", nodes="0;0", duration=".1")
            run(pb)

    def test_lyapunov_incomplete_warmup(self):
        for adaptive in ("0", "1"):
            with self.subTest(adaptive=adaptive), TemporaryDirectory() as folder, \
                    self.assertRaisesRegex(ValueError, "warmup"):
                pb = problem(folder, "lle_1d", adaptive=adaptive, vtr=".625", period=".5")
                run(pb)

    def test_fastsync_bidirectional_last_coordinate(self):
        with TemporaryDirectory() as folder:
            pb = problem(folder, "native_fastsync", h=".125", duration=".25", window=".375",
                         type_of_synch="1", error_estim="4", err_var="4", iter_of_synchr="1",
                         kf_4="2", kb_4="1", slave_4="0")
            rows, out = run(pb)
            self.assertEqual([row[4] for row in rows], [F(".375")**2]*2)
            self.assertEqual([F(r["v4"]) for r in out["vectors"]], [1, 1])
            self.assertEqual([F(r["y"]) for r in out["vectors"]], [row[4] for row in rows])

    def test_order_and_performance(self):
        for method in ("order", "order_2d", "performance"):
            with self.subTest(method=method), TemporaryDirectory() as folder:
                opts = dict(axis="h", lo=".25", hi=".5", n="2")
                if method == "order_2d":
                    opts.update(axis2="x4", lo2="1", hi2="2")
                if method == "performance":
                    opts.update(repeats="2", warmup="1", replicas="2", refscheme="Reference")
                pb = problem(folder, method, decay, endpoint="1", **opts)
                with patch.object(va, "perf_counter_ns", side_effect=range(0, 12000, 1000)):
                    rows, out = run(pb)
                self.assertEqual(len(rows), 4 if method == "order_2d" else 2)
                self.assertEqual(rows[1][5], F(".75")**8-F(".5")**4)
                self.assertEqual([int(v["steps"]) for v in out["steps"]][:2], [8, 4])
                if method == "performance":
                    self.assertEqual(rows[1][4], 1)
                    self.assertEqual(rows[1][7], 1-F(".5")**4)

    def test_component_errors_and_richardson(self):
        with TemporaryDirectory() as folder:
            pb = problem(folder, "error_time", decay, errnorm="1")
            rows, out = run(pb)
            self.assertEqual(len(out["errors"][0]), 6)
            self.assertEqual(len(out["error_summary"]), 7)
            self.assertEqual(F(out["errors"][0]["e4"]), F(".015625"))
            self.assertEqual(rows[0][5], F(".03125"))

    def test_stability_matrix_slots(self):
        def matrix(x, params, h, t):
            a, b, c, d = params[1:5]
            return x[0]+h*(a*x[0]+b*x[1]), x[1]+h*(c*x[0]+d*x[1])
        with TemporaryDirectory() as folder:
            pb = problem(folder, "stability", matrix, dims="2", nparams="4", axis="p", axis2="q",
                         lo="-1", lo2="0", stab_idx_a="1", stab_idx_b="2", stab_idx_c="3", stab_idx_d="4")
            rows, _ = run(pb)
            self.assertEqual(rows[0][4], F(".75"))
            self.assertEqual(rows[0][7], 1)

    def test_cancel(self):
        with TemporaryDirectory() as folder:
            pb = problem(folder, "trajectory")
            with self.assertRaisesRegex(RuntimeError, "Cancelled"):
                run(pb, lambda _: 0)


class Adaptive(unittest.TestCase):
    def test_nodes_interpolation_and_initial_anchor(self):
        for mode in MODES:
            with self.subTest(mode=mode), g.ieee(runner.MODES[mode]):
                t = list(map(F, (0, "1.5", 3, 4)))
                y, dy = [4-(s-2)**2 for s in t], [-2*(s-2) for s in t]
                for interp, expected in ((0, (F("3.75"), F("1.5"))), (1, (4, 2)), (2, (4, 2))):
                    options = dict(ad_peak_interp=str(interp))
                    peaks = list(va._node_peaks(t, y, dy, options, True))
                    self.assertEqual(peaks, [(expected[0], 0, expected[1])])
                    self.assertEqual(va._node_extrema(t, y, dy, interp), (expected[0], 0))

    def test_irregular_sampling_weighted_metrics(self):
        for mode in MODES:
            with self.subTest(mode=mode), TemporaryDirectory() as folder, g.ieee(runner.MODES[mode]) as ctx:
                pb = problem(folder, "metrics", adaptive="1", raw_nodes="1", column="4",
                             mode=mode, duration="1", discard="2")
                times = [F(0), F(".0625"), F(".125"), F(".25"), F(1)]
                pb.samples = lambda *a, **k: [(t, (t,)*5) for t in times]
                calls = []
                def rhs(x, p, t):
                    calls.append(t)
                    return (F(1),)*5
                pb.rhs = rhs
                rows, out = run(pb)
                self.assertEqual(calls, [t+2 for t in times])
                self.assertEqual(rows[0][4], F(".5"))
                m = out["metrics"][0]
                self.assertEqual(F(m["volume"]), 1)
                self.assertLess(abs(F(m["variance"])-F(1)/12), g.mul_2exp(F(1), 5-ctx.precision))
                self.assertTrue(g.is_nan(F(m["mobility"])))
                self.assertTrue(g.is_nan(F(m["complexity"])))

    def test_accepted_node_phase_and_peak_intervals(self):
        with g.ieee(128):
            times = list(map(F, ("0", ".5", "1.5", "2.5", "3.5", "4.5")))
            displacement = [t-(1 if t < 2 else 3 if t < 4 else 5) for t in times]
            for method in ("trajectory", "bifurcation_1d", "metrics"):
                with self.subTest(method=method), TemporaryDirectory() as folder:
                    pb = problem(folder, method, adaptive="1", raw_nodes="1", column="4",
                                 duration="4.5", ad_peak_interp="2", peaks="1")
                    pb.samples = lambda *a, **k: [(t, (F(1)-x*x,)*5) for t, x in zip(times, displacement)]
                    pb.rhs = lambda x, p, t: (-2*displacement[times.index(t)],)*5
                    rows, out = run(pb)
                    if method == "trajectory":
                        self.assertEqual([F(row["x"]) for row in out["vectors"]], times)
                        peaks = [row for row in out["peaks"] if row["column"] == "4"]
                        self.assertEqual([F(p["time"]) for p in peaks], [1, 3])
                    elif method == "metrics":
                        self.assertEqual(F(out["metrics"][0]["interval_mean"]), 2)
                    else:
                        self.assertEqual((rows[0][3], rows[0][4], rows[0][5]), (3, 1, 2))

    def test_adaptive_lyapunov_and_dae_dimension(self):
        with TemporaryDirectory() as folder:
            pb = problem(folder, "ls_2d", adaptive="1", dae_nx="4", axis="ad4", lo="1e-6",
                         hi="1e-9", log1="1", axis2="x3", n="2")
            pb.lyapunov = lambda x, p, h, i: (F(1), F(-1), F(-2), pb._settings[0][1])
            _, out = run(pb)
            self.assertEqual(len(out["vectors"][0]), 8)
            with g.ieee(128):
                self.assertEqual([F(r["v3"]) for r in out["vectors"]], [F("1e-6"), F("1e-9")]*2)


class CudaBatches(unittest.TestCase):
    """Validate lane ordering and the kernel contract separately from NVRTC."""

    def test_driver_and_reference_kernel_share_telemetry(self):
        def constructor(bits,dims,body,extra_source):
            return SimpleNamespace(bits=bits,dims=dims,body=body,source=extra_source)
        with TemporaryDirectory() as folder, \
                patch.dict(sys.modules,{"cuda_step":SimpleNamespace(CudaStep=constructor)}):
            pb = problem(folder,"ls_1d",backend="cuda",adaptive="1",dae_nx="4",extra_x="1")
            pb._kernels.clear()
            for name,text in (("body","step"),("ref_body","reference"),("adaptive_source","driver")):
                (Path(folder)/(name+".cpp")).write_text(text,encoding="utf-8")
            main, reference = pb._kernel(), pb._kernel(True)
            self.assertEqual((main.bits,main.dims,main.body),(128,6,"step"))
            self.assertEqual(main.source,"#define UCUDA_AD_LYAPUNOV\n#define VECTOR_LYAP_COUNT 4\ndriver\n")
            self.assertEqual((reference.dims,reference.body,reference.source),(5,"reference",""))
            pb.progress = lambda _: 0
            for kernel in (main,reference):
                self.assertIs(kernel.ms,pb.ms)
                self.assertIs(kernel.hash,pb.hash)
                with self.assertRaisesRegex(RuntimeError,"Cancelled"):
                    kernel.check()

    @patch.object(va, "_compact_basins", lambda pb: False)
    @patch.object(va, "_compact_signals", lambda pb: False)
    def test_batch_matches_single_path_after_transient(self):
        def step(x, a, h, t):
            return x[:-1]+(x[-1]+h*(a[0]+a[1]+t),)
        for mode in MODES:
            for method in ("metrics_2d", "bifurcation_2d", "basins"):
                with self.subTest(mode=mode, method=method), TemporaryDirectory() as folder, \
                        TemporaryDirectory() as control:
                    opts = dict(mode=mode, n="3", column="4", axis="p0", axis2="symmetry",
                                lo="1", hi="2", lo2="2", hi2="4", discard=".5", stride="2")
                    expected = run(problem(control, method, step, **opts))
                    pb = problem(folder, method, step, backend="cuda", **opts)
                    kernel = pb._kernels[False]
                    calls = []
                    def series_batch(seeds, steps, stride):
                        calls.append((len(seeds),steps,stride))
                        return [kernel.series(x,p,h,t,steps,stride) for x,p,h,t,_ in seeds]
                    kernel.series_batch = series_batch
                    self.assertEqual(run(pb),expected)
                    self.assertEqual(calls,[(9,2,2),(9,12,2)])

    def test_transient_batches_are_independent_of_sample_count(self):
        # Five lanes fit during discard. During sampling only two fit.
        # Lose one entire block, one interior lane and a sampled trajectory.
        with TemporaryDirectory() as folder:
            pb = problem(folder,"basins",backend="cuda",n="3",axis="x4",lo="1",hi="3",
                         axis2="x3",lo2="1",hi2="3",column="4",discard=".5")
            pb._batch_size = lambda count: 5 if count==1 else 2
            pb.progress = lambda _: 1
            calls = []
            def batch(seeds,steps,stride):
                ids = [int(x[4]+3*(x[3]-1)) for x,*_ in seeds]
                calls.append((steps,stride,ids))
                bad = (1,2,4) if steps==2 else (8,)
                return [None if k in bad else [seed[0]]*(steps//stride)
                        for k,seed in zip(ids,seeds)]
            pb._kernels[False].series_batch = batch
            rows = list(pb.sample_batches(F(1),F(".5")))
            self.assertEqual(calls,[(2,2,[1,2,3,4,5]),(4,1,[3]),(4,1,[5]),
                                    (2,2,[6,7,8,9]),(4,1,[6,7]),(4,1,[8,9])])
            self.assertEqual([r[-1][1][4] if r else None for r in rows],
                             [None,None,3,None,2,3,1,None,3])

    @patch.object(va, "_compact_basins", lambda pb: False)
    def test_divergence_does_not_shift_basin_labels(self):
        with TemporaryDirectory() as folder:
            pb = problem(folder,"basins",backend="cuda",n="2",axis="x4",lo="1",hi="2",
                         axis2="x3",lo2="0",hi2="1",column="4",discard=".25")
            def batch(seeds, steps, stride):
                bad = 1 if steps==1 else 2
                return [None if k==bad else [x]*(steps//stride) for k,(x,*_) in enumerate(seeds)]
            pb._kernels[False].series_batch = batch
            rows, _ = run(pb)
            self.assertEqual([r[6] for r in rows],[-1,0,-1,0])
            self.assertEqual([r[4] for r in rows],[1,999,1,999])

    @patch.object(va, "_compact_signals", lambda pb: False)
    def test_adaptive_axis_and_scratch_rows(self):
        for mode in MODES:
            with self.subTest(mode=mode), TemporaryDirectory() as folder:
                pb = problem(folder,"metrics_2d",mode=mode,backend="cuda",adaptive="1",extra_x="1",
                             n="2",axis="ad4",lo=".125",hi=".25",axis2="x4",lo2="1",hi2="2",
                             column="4",discard=".5",stride="2")
                def adaptive_batch(inputs,npar,kind,samples,stride,initial,axis0,axis1,*args):
                    self.assertEqual((npar,kind,samples,stride,initial,axis0,axis1),(6,0,6,2,1,4,0))
                    self.assertEqual([v[-3] for v in inputs],[F(".125"),F(".25")]*2)
                    self.assertTrue(all(isinstance(x,F) for row in inputs for x in row))
                    output = []
                    for i,v in enumerate(inputs):
                        self.assertEqual(v[5],0)
                        rows = [(F(k)/2,(*v[:4],v[4]+v[-3],F(99))) for k in range(samples)]
                        output.append((rows,list(map(F,[i+1,0,0,10,1,1,1]))))
                    return output
                pb._kernels[False].adaptive_batch = adaptive_batch
                rows, out = run(pb)
                self.assertEqual([r[4] for r in rows],list(map(F,("1.125","1.25","2.125","2.25"))))
                self.assertEqual([int(F(r["accepted"])) for r in out["adaptive"]],[1,2,3,4])

    def test_device_workspace_limits_batch_size(self):
        with TemporaryDirectory() as folder:
            pb = problem(folder, "metrics", backend="cuda", adaptive="1")
            pb._kernels[False].module = SimpleNamespace(workspace=8*1024*1024)
            self.assertEqual(pb._batch_size(1),8)
            self.assertEqual(pb._batch_size(100000),1)

    def test_variable_h_falls_back_to_cuda_series(self):
        with TemporaryDirectory() as folder:
            pb = problem(folder,"bifurcation_1d",backend="cuda",n="2",axis="h",lo=".25",hi=".5")
            rows, _ = run(pb)
            self.assertEqual([r[0] for r in rows],[0]*8+[1]*4)

    @patch.object(va, "_compact_signals", lambda pb: False)
    def test_derivatives_are_batched_at_absolute_time(self):
        with TemporaryDirectory() as folder, g.ieee(128):
            pb = problem(folder,"metrics",backend="cuda",adaptive="1",raw_nodes="1",discard="2",
                         duration="1",column="4")
            kernel = pb._kernels[False]
            times = [F(0),F(".125"),F(".75"),F(1)]
            kernel.adaptive = lambda *args: ([(t,(t,)*5) for t in times],[F(1)]*7)
            calls = []
            def rhs(inputs,npar,kind,samples,stride,initial,*args):
                self.assertEqual((kind,samples,stride,initial),(2,1,1,0))
                calls.append([row[-7] for row in inputs])
                return [([(row[-7],(F(1),)*5)],[]) for row in inputs]
            kernel.adaptive_batch = rhs
            rows, out = run(pb)
            self.assertEqual(calls,[[t+2 for t in times]])
            self.assertEqual(rows[0][4],F(".5"))
            self.assertEqual(len(out["adaptive"]),1)

    def test_multiple_dft_batches_keep_transposed_order(self):
        with TemporaryDirectory() as folder:
            pb = problem(folder,"dft",backend="cuda",axis="x4",lo="1",hi="5",n="5",
                         column="4",nfreq="2",flo="0",fhi="1")
            calls = []
            def batch(seeds, steps, stride):
                calls.append(len(seeds))
                return [[row[0]]*(steps//stride) for row in seeds]
            pb._kernels[False].series_batch = batch
            pb._batch_size = lambda count: 2
            rows, _ = run(pb)
            self.assertEqual(calls,[2,2,1])
            self.assertEqual([r[4] for r in rows[:5]],[1,2,3,4,5])
            self.assertEqual([r[1] for r in rows],[0]*5+[1]*5)

    @patch.object(va, "_compact_basins", lambda pb: False)
    def test_cancel_before_second_launch(self):
        with TemporaryDirectory() as folder:
            pb = problem(folder,"basins",backend="cuda",n="2",axis="x4",axis2="x3",discard=".25")
            calls = []
            def batch(seeds, steps, stride):
                calls.append(steps)
                return [[row[0]] for row in seeds]
            pb._kernels[False].series_batch = batch
            with self.assertRaisesRegex(RuntimeError,"Cancelled"):
                run(pb,lambda _: not calls)
            self.assertEqual(calls,[1])

    def test_replica_timing_uses_all_cuda_events_after_warmup(self):
        for adaptive in ("0","1"):
            with self.subTest(adaptive=adaptive), TemporaryDirectory() as folder, g.ieee(128):
                pb = problem(folder,"performance",backend="cuda",adaptive=adaptive,
                             warmup="1",repeats="2",replicas="3")
                pb.progress = lambda _: 1
                pb._batch_size = lambda count: 2
                calls = []
                def launch(seeds,*args,**kwargs):
                    calls.append(len(seeds))
                    pb.ms.extend([len(calls),F(".5")])
                    return [()] * len(seeds)
                pb._kernels[False].series_batch = launch
                pb._kernels[False].adaptive_batch = launch
                times = va._timing(pb,pb.initial,pb.params,F(".25"),4,pb.progress,0)
                self.assertEqual(calls,[2,1]*3)
                self.assertEqual(times,(8000,10000,12000))

    def test_cuda_lyapunov_frame_and_hard_node_limit(self):
        with TemporaryDirectory() as folder:
            pb = problem(folder,"ls_1d",backend="cuda",adaptive="1",dae_nx="4",vtr=".5",
                         period=".5",eps=".125",lyap_renorm="1")
            def lyap(inputs,npar,kind,samples,stride,initial,axis0,axis1,index,blocks,warm,renorm,limit):
                self.assertEqual((kind,blocks,warm,renorm),(3,4,1,1))
                self.assertEqual(inputs[-3:],(F(".5"),F(".125"),F("1e6")))
                return [(F(2),tuple(map(F,range(5))))],[F(1)]*7
            pb._kernels[False].adaptive = lyap
            _, out = run(pb)
            self.assertEqual(out["vectors"][0]["v3"],"3.0")
            self.assertNotIn("v4",out["vectors"][0])
        with TemporaryDirectory() as folder:
            pb = problem(folder,"trajectory",backend="cuda",adaptive="1",raw_nodes="1",max_points="2")
            pb._kernels[False].adaptive = lambda *args: ([(F(i),pb.initial) for i in range(3)],[])
            with self.assertRaisesRegex(ValueError,"Too many adaptive nodes"):
                run(pb)


class Compiled(unittest.TestCase):
    """Run the same four-state custom method through real MSVC-built KRS code."""

    def execute(self, mode, method, *, body="X[3] += h * (a[1]*X[3] + a[2]);",
                adaptive_source=ADAPTIVE_SOURCE, **options):
        job = dict(native="1", vector="1", method=method, model="custom", mode=mode,
                   scheme="Fourth component", dims="4", nparams="2", h="1", duration="2",
                   x3="1", order="1")
        job.update(options)
        with TemporaryDirectory() as directory:
            path = Path(directory)
            (path/"body.cpp").write_text(body, encoding="utf-8")
            if job.get("refscheme"):
                (path/"ref_body.cpp").write_text("X[3] *= exp(-h);", encoding="utf-8")
            if job.get("adaptive") == "1":
                (path/"adaptive_source.cpp").write_text(adaptive_source, encoding="utf-8")
            (path/"job.txt").write_text("".join(f"{k}={v}\n" for k, v in job.items()), encoding="utf-8")
            meta = runner.execute(path, compiled_krs=True)
            self.assertEqual((meta["bits"], meta["io_bits"]), (runner.MODES[mode],)*2)
            if job.get("backend") == "cuda":
                self.assertTrue(meta["device"].startswith("CUDA"), meta["device"])
                self.assertTrue(meta["kernel_ms"])
                self.assertEqual(len(meta["raw_gpu_sha256"]), 64)
            tables = {}
            for file in path.glob("*.csv"):
                with file.open(encoding="ascii") as stream:
                    tables[file.stem] = list(csv.DictReader(stream))
            return tables

    def test_native_scalar_units(self):
        for mode in MODES:
            with self.subTest(mode=mode), g.ieee(runner.MODES[mode]):
                self.assertEqual(runner.scalar("PI/2"),g.const_pi()/2)
                self.assertEqual(runner.scalar("10n"),F("1e-8"))
                self.assertEqual(runner.scalar("1.5meg + 2k"),F(1502000))
                self.assertEqual(runner.scalar("4u"),runner.scalar("4µ"))
                with self.assertRaises((ValueError,SyntaxError)):
                    runner.scalar("1kHz")

    def test_job_cannot_authorize_native_compilation(self):
        with TemporaryDirectory() as directory:
            path=Path(directory)
            (path/"job.txt").write_text("native=1\nvector=1\ncompiled_krs=1\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"desktop analysis"):
                runner.execute(path)

    def test_vector_limits_and_disabled_fields(self):
        job=dict(native="1", vector="1", method="trajectory", mode="float", scheme="Test",
                 dims="4", nparams="0", max_points="unused", cd_fp_iters="", newton_tol="")
        self.assertEqual(VectorProblem(job,".").a["cd_fp_iters"],4)
        for key,bad in (("cd_fp_iters","2.5"),("newton_tol","-1"),("maximum","-1"),
                        ("newton_max_iters","0"),("column","4")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                VectorProblem({**job,key:bad},".")

    def test_adaptive_custom_pair_all_formats(self):
        for mode in MODES:
            with self.subTest(mode=mode), g.ieee(runner.MODES[mode]):
                cfg = dict(adaptive="1", duration="1", h=".125", column="3", peaks="0")
                out = self.execute(mode, "trajectory", raw_nodes="1", stride="3", **cfg)
                self.assertGreater(int(out["adaptive"][0]["rejected"]), 0)
                self.assertEqual(F(out["vectors"][-1]["x"]), 1)
                self.assertLess(abs(F(out["vectors"][-1]["v3"])-g.exp(F(-1))), F(".0002"))
                out = self.execute(mode, "trajectory", raw_nodes="0", **cfg)
                self.assertEqual(len(out["vectors"]), 8)
                self.assertLess(abs(F(out["vectors"][4]["v3"])-g.exp(F("-.5"))), F(".0002"))
                out = self.execute(mode, "metrics", raw_nodes="1", **cfg)
                mean = F(out["metrics"][0]["mean"])
                self.assertLess(abs(mean-(1-g.exp(F(-1)))), F(".0002"))

    def test_adaptive_spectrum_both_renormalizations(self):
        for mode in MODES:
            for renorm in ("0", "1"):
                with self.subTest(mode=mode, renorm=renorm), g.ieee(runner.MODES[mode]):
                    out = self.execute(mode, "ls_1d", adaptive="1", duration="1", h=".125",
                                       axis="p0", lo="0", eps=".125", period=".25", lyap_renorm=renorm)
                    for k in range(4):
                        self.assertLess(abs(F(out["vectors"][0]["v"+str(k)])+1), F(".0002"))

    def test_adaptive_performance_endpoint(self):
        for mode in MODES:
            with self.subTest(mode=mode), g.ieee(runner.MODES[mode]), \
                    patch.object(va, "perf_counter_ns", side_effect=range(0, 8000, 1000)):
                out = self.execute(mode, "performance", adaptive="1", duration="1", h=".3",
                                   axis="ad4", lo="1e-3", hi="1e-4", n="2", log1="1", snap="0",
                                   refscheme="Exact step", substeps="1", warmup="1", repeats="1")
                n = [int(r["steps"]) for r in out["steps"]]
                self.assertGreater(n[1], n[0])
                for i, row in enumerate(out["result"]):
                    stats = out["adaptive_performance"][i]
                    self.assertEqual(int(stats["i"]), i)
                    self.assertGreater(int(stats["n_rhs"]), n[i])
                    self.assertGreater(int(stats["n_rej"]), 0)
                    self.assertEqual(row["class"], "0")
                    self.assertEqual(F(row["value"]), 1)
                    self.assertLess(abs(F(out["steps"][i]["h"])*n[i]-1), F("1e-5"))
                    self.assertTrue(0 < F(row["third"]) < F("1e-3"))

    def test_fourth_component_all_formats(self):
        for mode, digits in zip(MODES, (5, 12, 26, 60)):
            with self.subTest(mode=mode), g.ieee(runner.MODES[mode]):
                text = "1."+"0"*(digits-1)+"1"
                out = self.execute(mode, "trajectory", p1="-1", x3=text)
                self.assertEqual([F(row["v3"]) for row in out["vectors"]], [F(text), F(text)-1])
                self.assertGreater(F(out["vectors"][1]["v3"]), 0)
                self.assertEqual([F(row["value"]) for row in out["result"]], [0, 0])

    def test_coupled_and_dft_high_precision(self):
        for mode, digits in (("quad_full", 24), ("octuple_full", 50)):
            with self.subTest(mode=mode), g.ieee(runner.MODES[mode]) as ctx:
                w = "1."+"0"*(digits-1)+"1"
                out = self.execute(mode, "network", n="2", coupling="1",
                                   nodes="0;0;0;0;1;0;-1|0;0;0;0;0;0;0",
                                   laws="0;0;0;K*(u3-v3)", edges="0;1;0;0;"+w)
                self.assertEqual([F(row["v3"]) for row in out["vectors"]],
                                 [1, 0, 0, F(w), -1, F(w)-F(w)*F(w)])
                out = self.execute(mode, "native_fastsync", h=".125", duration=".25", window=".375",
                                   kf_3="2", kb_3="1", slave_3="0", error_estim="4", err_var="3",
                                   iter_of_synchr="1", x3=w)
                self.assertEqual([F(row["v3"]) for row in out["vectors"]], [F(w)]*2)
                tol = g.mul_2exp(F(1), 8-ctx.precision)
                self.assertLess(abs(F(out["result"][0]["value"])-(F(".75")*F(".875"))**2), tol)
                out = self.execute(mode, "dft", n="2", axis="x3", lo="1", hi=w, column="3", p0="-2",
                                   duration="32", window="1", nfreq="2", flo=".25", fhi=".5")
                self.assertEqual(len(out["result"]), 4)
                self.assertLess(abs(F(out["result"][-1]["aux"])+F(w)), tol)

    def test_fourth_component_sweeps(self):
        for mode in MODES:
            with self.subTest(mode=mode), g.ieee(runner.MODES[mode]) as ctx:
                grid = dict(n="2", axis="x3", lo="1", hi="2", axis2="x2", lo2="0", hi2="1")
                out = self.execute(mode, "metrics_2d", column="3", **grid)
                self.assertEqual([F(r["mean"]) for r in out["metrics_full"]], [1, 2, 1, 2])
                out = self.execute(mode, "basins", column="3", **grid)
                self.assertEqual([r["class"] for r in out["result"]], ["-1", "-2", "-1", "-2"])
                out = self.execute(mode, "bifurcation_2d", p0="-2", column="3", peaks="1",
                                   duration="12", **grid)
                self.assertEqual([F(r["value"]) for r in out["result"]], [1]*4)
                out = self.execute(mode, "ls_1d", x3="0", axis="p0", lo="0", eps=".125")
                self.assertEqual(len(out["vectors"][0]), 8)
                self.assertLess(abs(F(out["vectors"][0]["v3"])), g.mul_2exp(F(1), 9-ctx.precision))
                out = self.execute(mode, "error_time", p0="-1", h=".25")
                self.assertEqual(F(out["errors"][0]["e3"]), F(".015625"))
                out = self.execute(mode, "order", p0="-1", axis="h", lo=".5", endpoint="1")
                self.assertEqual(F(out["result"][0]["aux"]), F(".75")**8-F(".5")**4)


class CudaGrid(unittest.TestCase):
    """Run multi-lane vector jobs through the deployed CUDA DLL and NVRTC."""
    execute = Compiled.execute

    def compare_quad_basins(self, mode="quad_full", **cfg):
        with patch.object(va, "_compact_basins", return_value=False):
            reference = self.execute(mode, "basins", backend="cuda", **cfg)
        # A silent fallback to copying full trajectories would also compare equal.
        with patch.object(VectorProblem, "sample_batches", side_effect=AssertionError), \
                patch.object(VectorProblem, "samples", side_effect=AssertionError):
            compact = self.execute(mode, "basins", backend="cuda", **cfg)
        self.assertEqual(compact, reference)
        return compact

    def test_octuple_basins(self):
        cfg = dict(mode="octuple_full", n="3", axis="x0", lo="-1", hi="1", axis2="x1",
                   lo2=".5", hi2="1", column="1", h=".125", duration="2",
                   discard=".25", stride="2", body="X[1]=-X[1]+h*X[0];")
        self.compare_quad_basins(**cfg)
        self.compare_quad_basins(**cfg, adaptive="1", dims="2", raw_nodes="1")

    def test_quad_basins_across_fixed_chunks(self):
        # The three-sample plateau crosses the 256-step launch boundary.
        # Other lanes reach equilibrium or diverge during the transient.
        body = """
        int k = int(ucuda_t/h)/2+1, phase = k%8;
        if (X[0] < 0) X[2] = X[1];
        else if (X[0] == 0) X[2] = 99;
        else X[2] = X[1]*(phase < 3 ? 4 : phase-4) + numb(k/8)/100;
        """
        cfg = dict(body=body, n="3", axis="x0", lo="-1", hi="1", axis2="x1",
                   lo2="1.0000000000000000000000001", hi2="2", maximum="10", column="-1",
                   discard=".375", h=".125", stride="2", duration="65",
                   peak_interval="3", peak_limit="13", mult2="1")
        for f1, f2 in ((0,1),(2,3),(4,5),(12,6)):
            with self.subTest(features=(f1,f2)), g.ieee(128):
                out = self.compare_quad_basins(feature1=str(f1), feature2=str(f2), **cfg)
                self.assertEqual([F(r["third"]) for r in out["result"]], [-1,0,1]*3)
                if f2 == 1:
                    self.assertEqual([F(r["aux"]) for r in out["result"][2::3]], [4]*3)

    def test_quad_basins_adaptive_peaks_and_counters(self):
        # Heun/Euler for x'=y, y'=-x, reusing the linear dense interpolant.
        source = ADAPTIVE_SOURCE.replace("struct UcudaKrsFns", "struct LinearOutput")
        source = source.replace("p.rtol=1e-4", "p.rtol=1e-2") + """
        struct UcudaKrsFns : LinearOutput {
            void rhs(const numb* x, const numb*, numb* f) const {
                f[0] = x[1]; f[1] = -x[0];
            }
            void emb(const numb* x, const numb* f, const numb* a, numb h,
                     numb* y, numb* err, numb* last, numb*) const {
                for (int i=0; i<2; ++i) {
                    err[i] = -h*h*x[i]/2;
                    y[i] = x[i]+h*f[i]+err[i];
                }
                rhs(y,a,last);
            }
        };
        """
        cfg = dict(adaptive_source=source, adaptive="1", dims="2", n="2", axis="x0",
                   lo="0", hi="1", axis2="x1", lo2="0", hi2=".5", column="0",
                   discard=".25", h=".125", stride="2", duration="16", mult2="1")
        for raw, mode in ((0,2),(1,0),(1,1),(1,2)):
            with self.subTest(raw=raw, mode=mode), g.ieee(128):
                out = self.compare_quad_basins(raw_nodes=str(raw), ad_peak_interp=str(mode), **cfg)
                self.assertEqual(len(out["adaptive"]), 4)
                self.assertEqual([F(r["third"]) for r in out["result"]], [-1,1,1,1])
                for row in out["result"][1:]:
                    self.assertTrue(5 < F(row["aux"]) < 7)
        with self.assertRaisesRegex(ValueError, "Too many adaptive nodes"):
            self.execute("quad_full", "basins", backend="cuda", raw_nodes="1", max_points="2", **cfg)

    def test_quad_basin_unused_overflow(self):
        # A finite average with a second moment beyond binary128 range.
        with g.ieee(128):
            out = self.compare_quad_basins(body="X[0] = -X[0];", n="2", axis="x0",
                        axis2="x1", lo="1e3000", hi="2e3000", duration="20", mult2="1")
            self.assertEqual([F(row["aux"]) for row in out["result"]], [2]*4)

    def test_quad_basin_restart_during_grid(self):
        from basin_checkpoint import BasinCheckpoint
        with TemporaryDirectory() as root:
            path = Path(root)
            job = ("method=basins\nmode=quad_full\nbackend=cuda\nmodel=custom\nnative=1\nvector=1\n"
                   "scheme=Test\ndims=2\nnparams=0\nn=65\naxis=x1\naxis2=x0\n"
                   "h=0.125\nduration=1\nadaptive=1\nraw_nodes=1\n")
            for name in ("full","partial","restart"):
                folder = path/name
                folder.mkdir()
                (folder/"body.cpp").write_text("")
                (folder/"adaptive_source.cpp").write_text(ADAPTIVE_SOURCE)
                (folder/"job.txt").write_text(job+"checkpoint="+str(int(name!="full"))+"\n")
            runner.execute(path/"full",compiled_krs=True)
            save = BasinCheckpoint.save
            def cancel_after_batch(checkpoint,features):
                save(checkpoint,features)
                if checkpoint.start>=4096:
                    raise RuntimeError("Interrupted")
            with patch.object(BasinCheckpoint,"save",cancel_after_batch), self.assertRaisesRegex(RuntimeError,"Interrupted"):
                runner.execute(path/"partial",compiled_krs=True)
            meta = runner.execute(path/"restart",compiled_krs=True)
            self.assertEqual(meta["recovered_points"],4096)
            for name in ("result.csv","adaptive.csv"):
                self.assertEqual((path/"full"/name).read_bytes(),(path/"restart"/name).read_bytes())

    def test_long_stride_absolute_time_and_full_width(self):
        with TemporaryDirectory() as folder, g.ieee(128):
            pb = problem(folder, "bifurcation_1d", backend="cuda", dims="33", n="2", axis="x32",
                         lo="1", hi="2", column="32", h=".125", duration="65", stride="260",
                         discard="33", peaks="0")
            pb._kernels.clear()
            (Path(folder)/"body.cpp").write_text("X[32] += h*ucuda_t;",encoding="utf-8")
            rows, _ = run(pb)
            self.assertGreater(len(pb.ms),3)
            expected = []
            for x in (1,2):
                for n in (264+260,264+520):
                    expected.append(x+F(n*(n-1))/128)
            self.assertEqual([r[4] for r in rows],expected)
            events = pb.ms
            events.clear()
            pb.progress = lambda _: not events
            with self.assertRaisesRegex(RuntimeError,"Cancelled"):
                pb.series(pb.initial,pb.params,pb.a["h"],520,stride=260)
            self.assertEqual(len(events),1)

    def test_swept_coordinate_retains_selected_precision(self):
        for mode, digits in zip(MODES,(5,12,26,60)):
            with self.subTest(mode=mode), g.ieee(runner.MODES[mode]):
                lo = "1."+"0"*(digits-1)+"1"
                out = self.execute(mode,"bifurcation_1d",backend="cuda",axis="x3",lo=lo,
                                   hi="2",n="2",column="3",duration="1",p1="-1",peaks="0")
                self.assertEqual([F(row["value"]) for row in out["result"]],[F(lo)-1,1])
                self.assertGreater(F(out["result"][0]["value"]),0)

    def test_fixed_grid_with_divergent_transient(self):
        for mode in MODES:
            with self.subTest(mode=mode), g.ieee(runner.MODES[mode]):
                cfg = dict(axis="x3",lo="1",hi="3",n="3",axis2="x2",lo2="0",hi2=".5",
                           maximum="2.75",column="3",discard=".5",stride="2",h=".125")
                for method in ("metrics_2d","basins"):
                    cpu = self.execute(mode,method,**cfg)
                    gpu = self.execute(mode,method,backend="cuda",**cfg)
                    self.assertEqual(gpu["result"],cpu["result"])
                    self.assertEqual([row["class"] for row in gpu["result"][2::3]],["0"]*3)
                    if method=="metrics_2d":
                        self.assertEqual(gpu["metrics_full"],cpu["metrics_full"])

    def test_adaptive_tolerance_grid_after_discard(self):
        for mode in MODES:
            with self.subTest(mode=mode), g.ieee(runner.MODES[mode]):
                cfg = dict(adaptive="1",backend="cuda",axis="ad4",lo="1e-3",hi="1e-4",n="2",
                           axis2="x3",lo2="1",hi2="2",duration=".25",h=".03125",stride="2",
                           column="3",discard=".125",log1="1")
                out = self.execute(mode,"metrics_2d",**cfg)
                self.assertEqual(len(out["adaptive"]),4)
                for i, row in enumerate(out["metrics_full"]):
                    self.assertEqual((int(row["i"]),int(row["j"])),(i%2,i//2))
                    self.assertLess(abs(F(row["max"])-(1+i//2)*g.exp(F("-.125"))),F(".002"))
                accepted = [int(row["accepted"]) for row in out["adaptive"]]
                self.assertGreater(accepted[1],accepted[0])
                self.assertGreater(accepted[3],accepted[2])

    def test_accepted_node_derivatives_and_replica_timings(self):
        with g.ieee(64):
            cfg = dict(backend="cuda",adaptive="1",duration=".25",h=".03125",column="3")
            out = self.execute("double","metrics",raw_nodes="1",**cfg)
            self.assertEqual(len(out["adaptive"]),1)
            expected = 4*(1-g.exp(F("-.25")))
            self.assertLess(abs(F(out["metrics"][0]["mean"])-expected),F(".0002"))
            for adaptive in ("0","1"):
                cfg["adaptive"] = adaptive
                out = self.execute("double","performance",repeats="2",warmup="1",replicas="3",**cfg)
                self.assertTrue(0 < F(out["result"][0]["y"]) <= F(out["result"][0]["value"])
                                <= F(out["steps"][0]["tmax"]))


if __name__ == "__main__":
    unittest.main()
