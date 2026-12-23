"""Regression checks for the NVRTC adaptive KRS entry point on a real GPU."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import gmpy2 as g

import runner
from test_vector_analysis import ADAPTIVE_SOURCE, MODES
from vector_problem import VectorProblem


def prepare(path, mode, **settings):
    job = dict(native="1", vector="1", backend="cuda", adaptive="1", mode=mode,
               scheme="Custom Heun/Euler", model="custom", method="trajectory", dims="4",
               nparams="1", h=".03125", duration=".25", stride="2", x3="1", column="3")
    job.update(settings)
    (path/"job.txt").write_text("".join(f"{k}={v}\n" for k,v in job.items()), encoding="utf-8")
    (path/"body.cpp").write_text("X[3] -= h*X[3];", encoding="utf-8")
    (path/"adaptive_source.cpp").write_text(ADAPTIVE_SOURCE, encoding="utf-8")
    return job


def table(path, name):
    with (path/(name+".csv")).open(encoding="ascii") as f:
        return list(csv.DictReader(f))


class CudaAdaptive(unittest.TestCase):
    def execute(self, path, mode, **kwargs):
        prepare(path, mode, **kwargs)
        meta = runner.execute(path, compiled_krs=True)
        self.assertTrue(meta["device"].startswith("CUDA"), meta["device"])
        self.assertEqual((meta["bits"], meta["io_bits"]), (runner.MODES[mode],)*2)
        return table(path, "vectors")

    def test_dense_and_raw_after_discard(self):
        for mode, digits in zip(MODES, (5, 12, 27, 60)):
            with self.subTest(mode=mode), g.ieee(runner.MODES[mode]):
                x = "1."+"0"*digits+"1"
                with TemporaryDirectory() as d:
                    rows = self.execute(Path(d), mode, x3=x)
                    self.assertGreater(g.mpfr(x), 1)
                    self.assertEqual(g.mpfr(rows[0]["v3"]), g.mpfr(x))
                    self.assertEqual([g.mpfr(row["x"]) for row in rows], [g.mpfr(i)/16 for i in range(4)])
                    for row in rows:
                        expected = g.mpfr(x) * g.exp(-g.mpfr(row["x"]))
                        self.assertLess(abs(g.mpfr(row["v3"])-expected), g.mpfr(".0002"))
                    stats = table(Path(d), "adaptive")[0]
                    self.assertGreater(int(stats["rejected"]), 0)
                    self.assertGreater(int(stats["accepted"]), 0)
                    self.assertGreaterEqual(int(stats["rhs"]), 2*int(stats["accepted"]))
                with TemporaryDirectory() as d:
                    rows = self.execute(Path(d), mode, discard=".125", stride="3", raw_nodes="1")
                    times = [g.mpfr(row["x"]) for row in rows]
                    self.assertEqual((times[0], times[-1]), (0, g.mpfr(".25")))
                    self.assertTrue(all(b>a for a,b in zip(times,times[1:])))
                    self.assertLess(abs(g.mpfr(rows[-1]["v3"])-g.exp(g.mpfr("-.375"))), g.mpfr(".0002"))

    def test_rhs_and_failures(self):
        with TemporaryDirectory() as d, g.ieee(128):
            path = Path(d)
            job = prepare(path, "quad_full", x3="1.000000000000000000000000001")
            pb = VectorProblem(job, path)
            pb.progress = lambda _: 1
            self.assertEqual(pb.rhs(pb.initial,pb.params,0), tuple(-x for x in pb.initial))
            with self.assertRaises(ArithmeticError):
                limited = VectorProblem(dict(job, maximum=".5"), path)
                limited.progress = pb.progress
                limited.step(limited.initial,limited.params,g.mpfr(".125"))
            with self.assertRaises(ValueError):
                short = VectorProblem(dict(job, raw_nodes="1", max_points="2"), path)
                short.progress = pb.progress
                short.samples(short.initial,short.params,short.a["h"],1,0,1,True)

    def test_state_larger_than_original_adaptive_header(self):
        with TemporaryDirectory() as d, g.ieee(64):
            rows = self.execute(Path(d), "double", dims="35", column="34", x34="1.25", peaks="0")
            self.assertEqual(len(rows), 4)
            for row in rows:
                target = g.mpfr("1.25") * g.exp(-g.mpfr(row["x"]))
                self.assertLess(abs(g.mpfr(row["v34"])-target), g.mpfr(".0003"))

    def test_resume_preserves_history_and_decimation(self):
        # Force multiple launches during discard and mid-stride. Restarting
        # the controller or resetting the row counter changes these answers.
        with TemporaryDirectory() as d, g.ieee(64):
            path = Path(d)
            job = prepare(path, "double", discard=".125")
            def sample(raw, budget):
                (path/"adaptive_source.cpp").write_text(
                    f"#define KRS_AD_STEP_BUDGET {budget}\n"+ADAPTIVE_SOURCE, encoding="utf-8")
                pb = VectorProblem(dict(job, raw_nodes=str(raw)), path)
                pb.progress = lambda _: 1
                rows = pb.samples(pb.initial,pb.params,pb.a["h"],pb.a["duration"],pb.a["discard"],3,True)
                self.assertGreater(pb.last_stats[0], 10)
                return rows, pb.last_stats
            for raw in (0, 1):
                self.assertEqual(sample(raw, 2), sample(raw, 1024))
            # More than the first 256-row allocation forces a fresh launch
            # after -5. No state from the undersized output may survive.
            pb = VectorProblem(dict(job, raw_nodes="1", max_points="1024"), path)
            pb.progress = lambda _: 1
            rows = pb.samples(pb.initial,pb.params,pb.a["h"],8,0,1,True)
            self.assertGreater(len(rows), 256)
            self.assertEqual(len(rows), pb.last_stats[0]+1)
            self.assertEqual((rows[0][0], rows[-1][0]), (0,8))

    def test_lyapunov_frame(self):
        for mode in MODES:
            with self.subTest(mode=mode), TemporaryDirectory() as d, g.ieee(runner.MODES[mode]):
                rows = self.execute(Path(d), mode, method="ls_1d", axis="p0", lo="0", n="1",
                                    stride="1", period=".125", eps=".125", vtr=".125")
                self.assertEqual(len(rows), 1)
                for k in range(4):
                    self.assertLess(abs(g.mpfr(rows[0]["v"+str(k)])+1), g.mpfr(".0003"))

    def test_lyapunov_relaunch_inside_clone(self):
        # The multistep solver keeps a separate integration history for each
        # clone. A short budget interrupts both the base and the clone.
        bdf = """
#define UCUDA_BDF_DRIVER 1
#define UCUDA_BDF_NX 4
#define UCUDA_BDF_NSLOT 3
#define UCUDA_BDF_KIDX {1,1,1,1}
#include "ucuda_adaptive.cuh"
struct UcudaKrsFns {
    void rhs(const numb* x,const numb*,numb* f) const {
        for(int i=0;i<4;++i) f[i]=-x[i];
    }
    void dprep(const numb*,const numb*,const numb*,const numb*,const numb*,numb,
               numb*,numb* J) const {
        for(int i=0;i<16;++i) J[i]=(i%5==0) ? -1 : 0;
    }
};
static void configure_adaptive(UcudaAdaptParams& p) {
    p.rtol=1e-6; p.hmax=1;
    for(int i=0;i<4;++i) p.atol[i]=1e-8;
}
"""
        with TemporaryDirectory() as d,g.ieee(64):
            path = Path(d)
            job = prepare(path, "double", method="ls_1d", axis="p0", lo="1", n="1",
                          period=".125", eps=".125", discard=".125", vtr=".125")
            for code,renorm in ((ADAPTIVE_SOURCE,0),(ADAPTIVE_SOURCE,1),(bdf,0)):
                def run(budget):
                    (path/"adaptive_source.cpp").write_text(
                        f"#define UCUDA_LYAP_SLICE {budget}\n"+code,encoding="utf-8")
                    pb=VectorProblem(dict(job,lyap_renorm=str(renorm)),path)
                    pb.progress=lambda _:1
                    return pb.lyapunov(pb.initial,pb.params,pb.a["h"],0),pb.last_stats
                expected=run(4096)
                self.assertGreater(expected[1][0],4)
                self.assertTrue(all(abs(v+1)<g.mpfr(".0003") for v in expected[0]))
                self.assertEqual(expected,run(3))

    def test_wide_user_math(self):
        # Test through the same CUDA code generator as a user-supplied KRS.
        # Inputs near the exponent limit require all digits of 2/pi.
        functions = ("sin(x)", "cos(x)", "tan(x)", "atan(y)", "atan2(-y,-1)",
                     "asin(y)", "acos(y)", "sinh(y)", "cosh(y)", "tanh(y)", "asinh(y)",
                     "acosh(1+y)", "atanh(y)", "erf(y)", "erfc(2+y)", "erfc(5+y)",
                     "lgamma(y)", "tgamma(y-2)", "tgamma(numb(48))")
        body = "const numb x=X[0], y=X[1];\n" + "\n".join(
            f"X[{i}]={expr};" for i,expr in enumerate(functions))
        for mode in ("quad_full", "octuple_full"):
            with self.subTest(mode=mode), TemporaryDirectory() as d, g.ieee(runner.MODES[mode]) as ctx:
                path = Path(d)
                job = prepare(path, mode, adaptive="0", dims=str(len(functions)))
                (path/"body.cpp").write_text(body, encoding="utf-8")
                pb = VectorProblem(job, path)
                pb.progress = lambda _: 1
                y = g.mpfr(".75")
                for x in (g.const_pi()/2, g.mpfr("1e4000"), g.mul_2exp(g.mpfr("1.125"),ctx.emax-1)):
                    state = (x,y) + (g.mpfr(0),)*(len(functions)-2)
                    result = pb.step(state, pb.params, 1)
                    reference = (g.sin(x),g.cos(x),g.tan(x),g.atan(y),g.atan2(-y,-1),
                                 g.asin(y),g.acos(y),g.sinh(y),g.cosh(y),g.tanh(y),g.asinh(y),
                                 g.acosh(1+y),g.atanh(y),g.erf(y),g.erfc(2+y),g.erfc(5+y),
                                 g.lgamma(y)[0],g.gamma(y-2),g.gamma(48))
                    self.assertEqual(len(result), len(reference))
                    for expr,value,ref in zip(functions,result,reference):
                        self.assertLess(abs(value-ref), g.mul_2exp(abs(ref),10-ctx.precision), expr)


if __name__ == "__main__":
    unittest.main()
