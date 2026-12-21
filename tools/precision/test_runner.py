"""Run with the same compiled CUDA library as the precision worker."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import random
import csv
import json
import runner as r
from runner import F, g, Problem, encoded, decoded

def calculate(**job):
    p=Problem(job)
    with g.ieee(p.bits):
        return list(p.rows(lambda _:1))

class Format(unittest.TestCase):
    def test_round_trip(self):
        gen=random.Random(9217)
        for bits,f in r.FRAC.items():
            top=((1<<(bits-f-1))-1)<<f
            with g.ieee(bits):
                for payload in [0,1,1<<f,(1<<f)-1,top-1]+[gen.randrange(top) for _ in range(60)]:
                    for sign in [0,1<<(bits-1)]:
                        raw=(sign+payload).to_bytes(bits//8,"little")
                        x=decoded(raw,bits)
                        self.assertEqual(raw,encoded(x,bits))
                        self.assertEqual(raw,encoded(F(r.fmt(x,bits)),bits))

    def test_reject(self):
        for job in (dict(h="nan"),dict(steps="0"),dict(interval="0"),dict(n="-2"),
                    dict(method="basins",model="duffing",n="1025"),dict(method="unknown"),
                    dict(model="custom",rhs_x="y"),dict(model="custom",rhs_x="open('x')"),
                    dict(model="custom",rhs_x="z+x",rhs_y="x"),dict(model="custom",rhs_x="x**999"),
                    dict(method="lle_1d",mode="double",lo="1",hi="1.00000000000000000001")):
            with self.subTest(job=job),self.assertRaises((ValueError,KeyError)):Problem(job)
    def test_literal_tie(self):
        from decimal import Decimal as D, localcontext
        with localcontext() as c:
            c.prec=112
            t=format(1+D(2)**-113,"f")
        self.assertEqual(Problem(dict(mode="quad_full",p=t)).a["p"],1)
        self.assertGreater(Problem(dict(mode="octuple_full",p=t)).a["p"],1)

    def test_native_inputs(self):
        cfg=dict(native="1",mode="octuple_full",rhs_x="q+pi",x0="8/3",q="2*pi",p="1/35",
                 h=".1",duration=".3",discard=".2")
        pb=Problem(cfg)
        with g.ieee(256):
            self.assertEqual(pb.a["x0"],F(8)/3)
            self.assertEqual(pb.a["p"],F(1)/35)
            self.assertEqual(pb.a["q"],2*g.const_pi())
            self.assertEqual((pb.steps,pb.transient),(3,2))
            self.assertEqual(r.scalar("−((3^2)-1)/2"),-4)
        for bad in (dict(mode="quad_mixed"),dict(q="pi.__class__"),dict(rhs_x="max(x,1)"),
                    dict(discard="-1"),dict(method="metrics_2d",axis="p",axis2="p"),
                    dict(method="ls_1d",period="0.2",vtr=".3"),dict(x0="1/0"),
                    dict(method="dft",nfreq="12000",n="1000"),dict(column="1")):
            with self.subTest(bad=bad),self.assertRaises(ValueError):Problem({**cfg,**bad})
        with self.assertRaises(ValueError):Problem(dict(scheme="rk6"))
        with self.assertRaises(ValueError):Problem(dict(p="8/3"))

    def test_native_axes(self):
        pb=Problem(dict(native="1",method="basins",rhs_x="x",rhs_y="y",scheme="map",n="4",
                        axis="x0",axis2="y0",lo="1",hi="10",lo2="2",hi2="20",log1="1",log2="1"))
        self.assertEqual([pb.seed(i)[:2] for i in range(16)],
                         [(x,y) for y in (-20,-2,2,20) for x in (-10,-1,1,10)])
        pb=Problem(dict(native="1",method="bifurcation_1d",rhs_x="q",axis="q",
                        lo=".01",hi="100",n="3",log1="1"))
        self.assertEqual(pb.seed(1)[5],1)


class Comparisons(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.folder = Path(root.name)
        self.data = self.folder/"input"
        self.data.mkdir()
        self.meta = {"complete":True, "config":{"method":"trajectory"}, "io_bits":64, "rows":1}
        (self.data/"meta.json").write_text(json.dumps(self.meta))
        self.header = ",".join(r.HEAD)+"\n"
        self.csv = self.data/"result.csv"
        self.csv.write_text(self.header+"0,0,1,1,1,1,0,0\n")
        (self.folder/"job.txt").write_text(f"method=compare\nleft={self.data}\nright={self.data}\n",encoding="utf-8")

    def test_initial_pause_does_not_reduce_active_time(self):
        pause = self.folder/"pause"
        pause.touch()
        with patch.object(r.time, "perf_counter", return_value=1) as clock:
            def resume(_):
                pause.unlink()
                clock.return_value += 5
            with patch.object(r.time, "sleep", resume):
                meta = r.execute(self.folder)
        self.assertEqual(meta["paused_ms"],5000)
        self.assertEqual(meta["wall_ms"],0)

    def test_incomplete_files(self):
        for contents in ("",self.header,self.header+"0,0,1,1,1,1,0,0\n"*2):
            self.csv.write_text(contents)
            with self.subTest(contents=contents), self.assertRaises(ValueError):
                list(r.diff(self.data,self.data,lambda _:1))

    def test_invalid_metadata(self):
        for info in ({"rows":0},{"rows":None},{"io_bits":16},{"config":{}}):
            (self.data/"meta.json").write_text(json.dumps({**self.meta,**info}))
            with self.subTest(info=info), self.assertRaises(ValueError):
                list(r.diff(self.data,self.data,lambda _:1))


class MethodReport(unittest.TestCase):
    def test_accuracy_failure_keeps_remaining_cases(self):
        import check_methods
        from concurrent.futures import ThreadPoolExecutor
        def fixtures(args,check):
            (args[-1]/"case-1").mkdir(parents=True)
        def result(source,mode,backend):
            status="accuracy" if mode=="float" else "pass"
            return ["1","Euler",mode,status,"0.1","0.01","",backend,0,2.5]
        with tempfile.TemporaryDirectory() as work:
            path=Path(work)/"report.csv"
            argv=["check_methods.py","fixture",str(path),"--modes","float","double"]
            with patch("sys.argv",argv), patch("subprocess.run",fixtures), \
                    patch("concurrent.futures.ProcessPoolExecutor",ThreadPoolExecutor), \
                    patch.object(check_methods,"check",result), patch("builtins.print"):
                self.assertEqual(check_methods.main(),1)
            with path.open() as stream:
                self.assertCountEqual([row["status"] for row in csv.DictReader(stream)],["accuracy","pass"])


class Native(unittest.TestCase):
    modes=("float","double","quad_full","octuple_full")

    def test_coordinates_start_after_discard(self):
        for mode in self.modes:
            rows=calculate(native="1",mode=mode,scheme="map",rhs_x="x+p",rhs_y="y+q",
                           rhs_z="z+sqrt(abs(-4))",p="1",q="3",x0="0",z0="0",
                           duration="6",discard="2",stride="2")
            self.assertEqual([(x[2],x[4],x[5],x[7]) for x in rows],[(0,2,6,4),(2,4,12,8),(4,6,18,12)])
        self.assertEqual(len(calculate(native="1",rhs_x="x",duration=".3",stride="31")),1)

    def test_state_and_second_parameter_preserve_subdouble_terms(self):
        for mode in self.modes:
            rows=calculate(native="1",mode=mode,scheme="map",rhs_x="q-1",rhs_y="p-1",
                           q="1.00000000000000000001",p="1."+"0"*54+"1",duration="2")
            self.assertEqual(rows[1][4]>0,mode in ("quad_full","octuple_full"))
            self.assertEqual(rows[1][5]>0,mode=="octuple_full")

    def test_phase_peak_file(self):
        def peaks(**params):
            job=dict(native="1",method="trajectory",mode="octuple_full",scheme="map",rhs_x="-x",
                     x0="1.0000000000000000000000000000000000000001",duration="16",peak_delta="1e-14")
            with tempfile.TemporaryDirectory() as d:
                root=Path(d)
                (root/"job.txt").write_text("".join(k+"="+v+"\n" for k,v in {**job,**params}.items()))
                r.execute(root)
                with (root/"peaks.csv").open() as stream:
                    table=csv.DictReader(stream)
                    self.assertEqual(table.fieldnames,["column","time","peak","interval"])
                    return list(table)
        with g.ieee(256):
            rows=peaks(rhs_y="-y",rhs_z="-z",y0="2",z0="3",peak_interval="3",peak_limit="1")
            self.assertEqual(len(rows),12)
            for col in range(4):
                part=[x for x in rows if int(x["column"])==col]
                self.assertEqual([F(x["time"]) for x in part],[2,6,10])
                self.assertEqual([F(x["interval"]) for x in part],[0,4,4])
            self.assertGreater(F(rows[0]["peak"]),1)
            self.assertEqual(F(rows[-1]["peak"]),F(rows[0]["peak"])+2*g.const_pi()+3*g.exp(F(1)))
            parabola=peaks(rhs_x="5-(t-3.5)^2",stride="2")
            self.assertEqual(F(parabola[0]["peak"]),5)
            self.assertEqual(F(parabola[0]["time"]),F("4.5"))
            self.assertEqual(peaks(peaks="0"),[])
            self.assertEqual(peaks(peak_threshold="2"),[])

    def test_explicit_schemes_and_stage_times(self):
        for mode in self.modes:
            row=calculate(native="1",mode=mode,scheme="euler_cromer",h=".5",duration="1",
                          x0="1",y0="2",rhs_x="y",rhs_y="-x")[1]
            self.assertEqual((row[4],row[5]),(2,1))
            for scheme in ("rk4","rk45","rk6"):
                end=calculate(native="1",mode=mode,scheme=scheme,h=".125",duration="1.125",
                              x0="0",rhs_x="t^3",stride="8")[-1]
                with g.ieee(r.MODES[mode]):
                    self.assertLess(abs(end[4]-F(".25")),g.mul_2exp(F(1),5-r.FRAC[r.MODES[mode]]))

    def test_order_and_reference(self):
        for scheme,order in (("euler_cromer",1),("rk45",5),("rk6",6)):
            options=dict(native="1",scheme=scheme,rhs_x="-x",duration="1",mode="quad_full",h=".03125")
            point=calculate(**options,method="order",n="1",axis="h",lo=".03125")[0]
            self.assertEqual(point[6],0)
            self.assertLess(abs(point[4]-order),F(".05"))
            rows=calculate(**options,method="error_time",refscheme="rk6",substeps="2")
            self.assertEqual(len(rows),32)
            self.assertGreater(rows[-1][4],0)

    def test_bifurcation_sweeps(self):
        options=dict(native="1",mode="quad_full",scheme="map",rhs_x="x",rhs_y="1-y",
                     n="2",lo="0",hi="1",column="1",duration="16",peaks="1")
        peaks=calculate(**options,method="bifurcation_1d")
        self.assertTrue(all((row[4],row[5])==(1,2) for row in peaks))
        bd=calculate(**options,method="bifurcation_2d",axis2="x0",lo2="2",hi2="3")
        self.assertEqual([(row[2],row[3],row[6]) for row in bd],
                         [(0,2,1),(1,2,1),(0,3,1),(1,3,1)])
        flat=calculate(**{**options,"rhs_y":"p"},method="bifurcation_1d")
        self.assertEqual([(r[4],r[6]) for r in flat],[(0,-1),(1,-1)])
        fixed=calculate(**{**options,"rhs_y":"p"},method="bifurcation_2d")
        self.assertEqual([r[6] for r in fixed],[-1]*4)
        raw=calculate(**{**options,"peaks":"0"},method="bifurcation_2d")
        self.assertEqual([r[6] for r in raw],[2]*4)

    def test_selected_combination(self):
        opts=dict(native="1",mode="octuple_full",scheme="map",rhs_x="x",rhs_y="y",rhs_z="z",
                  column="-1",n="1",duration="8",y0="2",z0="3")
        with g.ieee(256):
            expected=F(1)+2*g.const_pi()+3*g.exp(F(1))
            samples=calculate(method="bifurcation_1d",**opts)
            self.assertEqual(samples[0][4],expected)
            dc=calculate(method="dft",nfreq="1",flo="0",**opts)
            self.assertLess(abs(dc[0][4]-expected),F("1e-68"))

    def test_lyapunov_grid_and_vector_warmup(self):
        for mode in self.modes:
            options=dict(native="1",mode=mode,scheme="map",rhs_x="p*x",rhs_y="q*y",x0="0",
                         y0="0",axis="p",axis2="q",lo=".5",hi="1",lo2="1",hi2="2",n="2",
                         duration="6",period="2",vtr="4",eps="1/8")
            rows=calculate(method="ls_2d",**options)
            with g.ieee(r.MODES[mode]):
                for row in rows:
                    # Individual finite-time exponents depend on the initial
                    # curand frame. Their sum equals log(abs(det(map))).
                    error=abs(row[4]+row[5]-g.log(row[2]*row[3]))
                    self.assertLess(error,g.mul_2exp(F(1),3-r.FRAC[r.MODES[mode]]))
                pb=Problem(dict(method="ls_2d",**options))
                raw=pb.gpu([pb.seed(3)],first=3)
                self.assertEqual(list(pb.values(raw,1,0,3)),[rows[3]])
                self.assertNotEqual(pb.gpu([pb.seed(3)],first=0),raw)
            rows=calculate(method="lle_1d",**{**options,"rhs_y":"","q":"0"})
            self.assertLess(rows[0][4],0)
            self.assertEqual(rows[1][4],0)

    def test_native_windowed_dft(self):
        for mode in self.modes:
            with g.ieee(r.MODES[mode]):
                for window in range(5):
                    rows=calculate(native="1",mode=mode,method="dft",scheme="map",rhs_x="x",rhs_y="-y",
                                   column="1",axis="y0",n="2",lo="1",hi="2",duration="16",
                                   nfreq="2",flo=".25",fhi=".5",window=str(window),flog="1")
                    self.assertEqual([row[:2] for row in rows],[(0,0),(1,0),(0,1),(1,1)])
                    tol=g.mul_2exp(F(1),8-r.FRAC[r.MODES[mode]])
                    self.assertLess(abs(rows[-1][4]-2),tol)
                    self.assertLess(abs(rows[-1][5]+2),tol)
                    self.assertLess(abs(rows[-1][7]),tol)

    def test_metrics_and_h_sweep(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/"job.txt").write_text("native=1\nmethod=metrics_2d\nmode=octuple_full\n"
                "rhs_x=p\nscheme=euler\nduration=1\naxis=h\naxis2=p\nlo=.25\nhi=.5\nlo2=1\nhi2=2\nn=2\n")
            meta=r.execute(root)
            self.assertEqual((meta["bits"],meta["io_bits"],meta["rows"]),(256,256,4))
            with (root/"metrics.csv").open() as stream:rows=list(csv.DictReader(stream))
            self.assertTrue(all(len(row)==14 for row in rows))
            self.assertEqual([F(row["mean"]) for row in rows],[1.625,1.75,2.25,2.5])
            with (root/"metrics_full.csv").open() as stream:full=list(csv.reader(stream))
            with (root/"result.csv").open() as stream:result=list(csv.reader(stream))
            with (root/"metrics.csv").open() as stream:metrics=list(csv.reader(stream))
            self.assertEqual(full,[r[:4]+m for r,m in zip(result,metrics)])

    def test_metrics_regime_and_nonfinite_columns(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/"job.txt").write_text("native=1\nmethod=metrics\nmode=quad_full\n"
                "rhs_x=p*x\nscheme=map\nduration=8\nmaximum=3\nlo=1\nhi=2\nn=2\n")
            r.execute(root)
            with (root/"result.csv").open() as stream:rows=list(csv.DictReader(stream))
            self.assertEqual([row["class"] for row in rows],["-1","0"])
            with (root/"metrics.csv").open() as stream:metrics=list(csv.DictReader(stream))
            self.assertEqual(set(metrics[1].values()),{"nan"})

    def test_divergence(self):
        with self.assertRaisesRegex(RuntimeError,"maximum"):
            calculate(native="1",scheme="map",rhs_x="2*x",duration="10",maximum="4")
        rows=calculate(native="1",method="order",scheme="euler",rhs_x="p*x",n="2",
                       lo="0",hi="10",h=".25",duration="1",maximum="3")
        self.assertEqual([x[6] for x in rows],[2,1])

class Live(unittest.TestCase):
    def test_decimal(self):
        x="1.00000000000000000001"
        for mode in r.MODES:
            row=calculate(mode=mode,model="custom",rhs_x="x-1",scheme="map",x0=x,steps="1")[0]
            self.assertEqual(row[4]>0,mode.endswith("_full"))

    def test_roundtrip_csv(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for mode in ("quad_full","octuple_full","double"):
                path=root/mode
                path.mkdir()
                (path/"job.txt").write_text("mode="+mode+"\nmodel=custom\nscheme=map\nrhs_x=x\nx0=0.1\nsteps=1\n")
                r.execute(path)
                with self.assertRaises(ValueError):r.execute(path)
            with g.ieee(256):
                first=list(r.diff(root/"quad_full",root/"double",lambda _:1))[0]
                with g.ieee(128):expected=F(".1")
                self.assertEqual(first[4],expected-F(0.1))
            (root/"octuple_full"/"result.csv").write_text("broken\n")
            with self.assertRaises(ValueError):list(r.diff(root/"octuple_full",root/"double",lambda _:1))

    def test_cancel(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            (p/"job.txt").write_text("mode=quad_full\n")
            (p/"cancel").touch()
            with self.assertRaises(RuntimeError):r.execute(p)
            self.assertFalse((p/"meta.json").exists())
            self.assertFalse((p/"result.csv").exists())

    def test_schemes(self):
        for scheme,value in (("euler",".5"),("midpoint",".625")):
            row=calculate(mode="octuple_full",scheme=scheme,p="1",h=".5",steps="1")[0]
            self.assertEqual(row[4],F(value))
        for mode in r.MODES:
            common=dict(mode=mode,h="0.015625",p="0.5",steps="512",x0="1",y0="0.25")
            l=calculate(model="custom",rhs_x="-p*x",rhs_y="-2*p*y",**common)
            self.assertEqual(l,calculate(**common))

    def test_lorenz(self):
        rows=calculate(model="lorenz",scheme="euler",mode="quad_full",steps="1",
                       h=".125",x0="1",y0="2",z0="3",p="28")
        self.assertEqual(tuple(rows[0][j] for j in (4,5,7)),(2.25,4.875,2.25))

    def test_decay_growth(self):
        rows=calculate(mode="quad_full",method="lle_1d",steps="100",n="2",lo="-1",hi="1")
        self.assertAlmostEqual(float(rows[0][4]),2,places=7)
        self.assertAlmostEqual(float(rows[1][4]),-1,places=7)

    def test_largest_discrete_multiplier(self):
        import math
        for mode in r.MODES:
            for scheme,gain in (("euler",2),("midpoint",2.5),("rk4",1.375)):
                rows=calculate(method="lle_1d",mode=mode,scheme=scheme,n="2",
                               lo="1.5",hi="1.75",x0="0",y0="0",steps="3",
                               eps="0.125",h="1",interval="1")
                self.assertAlmostEqual(float(rows[0][4]),math.log(gain),places=5)

    def test_no_false_zero(self):
        with self.assertRaisesRegex(ValueError,"halving"):
            calculate(method="order",p="1",h="5e-324",steps="1",mode="double",scheme="euler")
        for method in ("order","performance"):
            rows=calculate(method=method,p="1",h="1e-250",steps="1",mode="double",scheme="euler")
            self.assertAlmostEqual(float(rows[0][4 if method=="order" else 5])/1e-250,1)
        rows=calculate(method="order",p="1",h="0.00000000000000000001",steps="1",mode="double")
        self.assertGreater(rows[0][4],0)
        self.assertLess(float(rows[0][4]),1.01e-20)
    def test_stability(self):
        rows=calculate(method="stability",n="2",lo="-1",hi="0",lo2="0",hi2="1",mode="double")
        self.assertEqual(rows[1][4],1)
        self.assertAlmostEqual(float(rows[3][4]),abs(1+1j-0.5-1j/6+1/24),places=14)

if __name__=="__main__":unittest.main(verbosity=2)
