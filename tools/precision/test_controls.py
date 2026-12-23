"""Control protocol, grid recovery, continuation and classification checks."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import time
import unittest
from unittest.mock import patch
import gmpy2 as g

import runner
from basin_checkpoint import BasinCheckpoint
from test_vector_analysis import problem, run, F, MODES
from vector_clv import angles, largest_eigenvalue


class ControlTests(unittest.TestCase):
    def test_pause_resume_and_cancel(self):
        for cancel in (False,True):
            with TemporaryDirectory() as root:
                path = Path(root)
                progress = runner.Progress(path)
                progress.report(0,"integrating")
                time.sleep(.36)
                progress.report(20,"integrating")
                before = (path/"status.txt").read_text().split()
                self.assertGreater(float(before[1]),0)
                (path/"pause").touch()
                result = []
                thread = Thread(target=lambda:result.append(progress.report(25,"recording")))
                thread.start()
                try:
                    for _ in range(100):
                        if (path/"paused").exists(): break
                        time.sleep(.02)
                    self.assertTrue((path/"paused").exists())
                    self.assertFalse(result)
                    self.assertEqual((path/"status.txt").read_text().split(),before)
                    if cancel: (path/"cancel").touch()
                finally:
                    if not cancel: (path/"pause").unlink(missing_ok=True)
                    thread.join(3)
                self.assertEqual(result,[int(not cancel)])
                self.assertFalse((path/"paused").exists())
                self.assertGreater(progress.paused,0)

    def test_checkpoint_roundtrip_and_damage(self):
        for mode in MODES:
            with self.subTest(mode=mode),TemporaryDirectory() as folder,g.ieee(runner.MODES[mode]):
                pb = problem(folder,"basins",mode=mode,n="2",axis="x0",axis2="x1")
                (pb.folder/"job.txt").write_text(mode)
                (pb.folder/"body.cpp").write_text("X[0]+=h;")
                x = g.next_above(F(1))
                features = [(x,-x,-1),(F(999),F(999),0),(F(0),F(1),1),(F(-999),F(-1),1)]
                checkpoint = BasinCheckpoint(pb)
                checkpoint.save(features)
                self.assertEqual(BasinCheckpoint(pb).restore(),features)
                (pb.folder/"body.cpp").write_text("X[0]-=h;")
                self.assertEqual(BasinCheckpoint(pb).restore(),[])
                checkpoint.saved[0].write_bytes(b"partial")
                (pb.folder/"body.cpp").write_text("X[0]+=h;")
                self.assertEqual(BasinCheckpoint(pb).restore(),[])
                checkpoint.finish()

    @patch("vector_analysis._compact_basins", lambda pb: False)
    def test_raw_basin_restart_restores_adaptive_counters(self):
        for mode in MODES:
            with self.subTest(mode=mode),TemporaryDirectory() as root,g.ieee(runner.MODES[mode]):
                def calculate(name):
                    folder = Path(root)/name
                    folder.mkdir()
                    (folder/"job.txt").write_text(mode)
                    pb = problem(folder,"basins",backend="cuda",mode=mode,n="2",axis="x0",axis2="x1",
                                 checkpoint="1",adaptive="1",raw_nodes="1",duration="1",column="0")
                    k = pb._kernels[False]
                    k.adaptive = lambda *a: ([(t,(F(1),)*5) for t in (F(0),F(".5"),F(1))],[F(1)]*7)
                    k.adaptive_batch = lambda inputs,*a: [([(v[-7],(F(0),)*5)],[]) for v in inputs]
                    return run(pb),pb
                fresh,pb = calculate("first")
                replay,again = calculate("restart")
                self.assertEqual(again.recovered,4)
                self.assertEqual(fresh,replay)
                self.assertEqual(len(replay[1]["adaptive"]),4)

    def test_continuation_direction(self):
        for mode in MODES:
            for reverse in (False,True):
                with self.subTest(mode=mode,reverse=reverse),TemporaryDirectory() as folder:
                    pb = problem(folder,"bifurcation_1d",lambda x,a,h,t:(x[0]+a[1],),
                                 mode=mode,dims="1",n="3",axis="p0",lo="1",hi="3",
                                 continuation="1",reverse=str(int(reverse)),duration=".5",peaks="0")
                    rows,_ = run(pb)
                    self.assertEqual([r[4] for r in rows],[3,6,8,10,11,12] if reverse else [1,2,4,6,9,12])

    def test_phase_observables_and_time(self):
        with TemporaryDirectory() as folder,g.ieee(256):
            pb = problem(folder,"trajectory",mode="octuple_full",dims="2",start_time="2",
                         x0="1."+"0"*39+"1",observables="2",obs0="v0-1",obs1="v3+v2",
                         continuation="1",peaks="0")
            _,tables = run(pb)
            self.assertLess(abs(F(tables["vectors"][0]["v2"])/F("1e-40")-1),F("1e-28"))
            self.assertEqual(F(tables["vectors"][1]["v3"]),F("3.25"))
            self.assertEqual(F(tables["state"][0]["time"]),F("3.75"))

    def test_clv_angles_and_hyperbolic_map(self):
        for mode in MODES:
            with self.subTest(mode=mode),TemporaryDirectory() as folder,g.ieee(runner.MODES[mode]):
                self.assertLess(abs(largest_eigenvalue([[F(2),F(1)],[F(1),F(2)]])-3),F("1e-5"))
                self.assertLess(abs(dict(angles([[F(1),F(0)],[F(1),F(1)]]))[1]-g.const_pi()/4),F("1e-5"))
                pb = problem(folder,"ls_1d",lambda x,a,h,t:(x[0]*2,x[1]/4),dims="2",mode=mode,
                             h="1",duration="40",period="1",eps=".01",classify="1",lc_p="0",
                             lc_angle=".001",lc_gap=".001",lc_zero="-1",lc_hyp=".05",lc_speed="0",
                             lc_window="8",lc_back="6",lc_map="1",lc_timed="0")
                rows,tables = run(pb)
                self.assertEqual(tables["classification"][0]["class"],"3")
                self.assertGreater(F(tables["classification"][0]["pseudo"]),1)
                self.assertLess(abs(rows[0][4]+rows[0][5]+g.log(2)),F("1e-5"))

    def test_sync_pid_random_grid_and_benettin(self):
        for mode in MODES:
            for estimator in ("4","7"):
                with self.subTest(mode=mode,estimator=estimator),TemporaryDirectory() as folder,g.ieee(runner.MODES[mode]):
                    pb = problem(folder,"native_fastsync",mode=mode,dims="2",h=".125",duration=".25",
                                 window=".375",n="2",axis="x0",axis2="x1",lo="1",hi="2",lo2="1",hi2="2",
                                 sync_grid="1",iter_of_synchr="1",err_var="0",error_estim=estimator,
                                 kf_0="2",kb_0="1",pid="1",kif_0="1",ic_random="1",ic_eps=".125")
                    rows,_ = run(pb)
                    self.assertEqual(len(rows),4)
                    # Two forward steps with a running integral, then two P-only steps.
                    expected = ((F(".75")-F(".125")**2)**2-F(".125")**2)*F(".875")**2
                    if estimator=="7": expected=g.log10(expected)
                    for row in rows:
                        self.assertLess(abs(row[4]-expected),F(".0001"))

    def test_observers_and_error_history(self):
        for mode in MODES:
            for method in (1,2,3):
                with self.subTest(mode=mode,method=method),TemporaryDirectory() as folder,g.ieee(runner.MODES[mode]):
                    def system(x,a,h,t):
                        return (x[0]+h*x[1],x[1]) if method==1 else x
                    options = {} if method==1 else {"trace_point":"0"}
                    pb = problem(folder,"native_fastsync",system,mode=mode,dims="2",h=".125",duration=".125",
                                 window=".375",iter_of_synchr="1",err_var="1" if method==1 else "0",
                                 error_estim="4",x0="1",x1="2",kf_0="2",kb_0="1",kf_1="3",kb_1="0",
                                 gn_obs="0",gn_k="1",gn_iters="5",gn_p="3",gn_bank_time="1",gn_fd=".125",
                                 rc_q="0",rc_p0="1",rc_turn="0",sync_method=str(method),**options)
                    rows,tables = run(pb)
                    expected = [None,F(0),F(".75")**2*F(".875")**2,F(2)/3][method]
                    if method==1:
                        self.assertLess(abs(rows[0][4]-expected),F(".0001"))
                    else:
                        self.assertLess(abs(rows[0][4]-g.log10(F(".75") if method==2 else F(8)/9)),F(".0001"))
                    if method!=1:
                        trace = tables["trace"]
                        self.assertEqual([int(v["index"]) for v in trace],[0,1,2,2,1,0])
                        self.assertLess(abs(F(trace[-1]["error"])-expected),F(".0001"))
                        if method==3: self.assertEqual(F(trace[0]["v"]),5)

    def test_analytic_observer_matches_scalar_covariance(self):
        from sync_observers import Riccati
        for mode in MODES:
            with self.subTest(mode=mode),TemporaryDirectory() as folder,g.ieee(runner.MODES[mode]):
                pb = problem(folder,"native_fastsync",dims="1",mode=mode,rc_q="0",rc_p0="1",
                             rc_turn="0",rc_analytic="1",gn_fd="0",window="1")
                # For x'=x the reference kernel returns its constant Jacobian.
                pb._kernels[True]._step = lambda *a: (F(1),)
                rc = Riccati(pb,0)
                h = F(".125")
                result = rc.step(lambda x,h,k:(x[0]*(1+h),),(F(0),),h,0,(F(1),))
                predicted = (1+h+h*h/2)**2
                self.assertLess(abs(result[0]-predicted/(predicted+8)),F("1e-6"))
                self.assertLess(abs(rc.p[0][0]-8*result[0]),F("1e-6"))

    def test_coupled_neural_schedules_on_cuda(self):
        for mode in MODES:
            for scheme in range(4):
                with self.subTest(mode=mode,schedule=scheme),TemporaryDirectory() as root,g.ieee(runner.MODES[mode]):
                    path = Path(root)
                    job = dict(native="1",vector="1",backend="cuda",mode=mode,method="network",model="custom",
                               neural_schedule=str(scheme),scheme="Euler",dims="1",nparams="0",n="2",pop_start="0,2",
                               nodes="0;1|0;0",edges="0;1;1;0;1",laws="K*(u0-v0)",coupling="1",h=".125",
                               duration=".125",order_var="0",normalize="0")
                    (path/"job.txt").write_text("".join(f"{k}={v}\n" for k,v in job.items()))
                    (path/"body.cpp").write_text("X[0]=0;" if scheme==3 else "X[0]+=0;")
                    meta=runner.execute(path,compiled_krs=True)
                    self.assertGreater(meta["gpu_ms"],0)
                    # x0-x1 obeys z'=-2z, and x0+x1 is conserved.
                    z=F(".75")
                    if scheme>=2: z+=F(".25")**2/2
                    if scheme==3: z+=F(".25")**4/24-F(".25")**3/6
                    final=(path/"populations.csv").read_text().splitlines()[-1].split(",")
                    self.assertEqual(F(final[2]),F(".5"))
                    self.assertLess(abs(2*F(final[3])-z),g.mul_2exp(F(1),4-g.get_context().precision))

    def test_mixing_scalar_contraction(self):
        with TemporaryDirectory() as folder:
            pb = problem(folder,"native_fastsync",dims="1",x0="1",h=".125",duration=".125",
                         window=".375",iter_of_synchr="3",error_estim="4",aa_m="1",
                         kf_0="2",kb_0="1",aa_beta="1",aa_tau="1")
            rows,_ = run(pb)
            self.assertLess(abs(rows[0][4]),F("1e-8"))
