"""Exercise the packaged runner, generated NVRTC kernels and CSV contracts."""
import csv
import ctypes
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time

try:
    cuda = (ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32"
            else ctypes.CDLL("libcuda.so.1"))
except OSError:
    sys.exit(77)
status = cuda.cuInit(0)
if status == 100:
    sys.exit(77)
if status:
    raise RuntimeError(f"cuInit failed: {status}")

exe = Path(sys.argv[1]).resolve()
examples = Path(__file__).resolve().parents[1] / ".claude/skills/ucuda-headless/examples"


def run(job, task, *args, fail=False):
    with tempfile.TemporaryDirectory() as directory:
        out = Path(directory) / "sample"
        start = time.perf_counter()
        result = subprocess.run([exe, examples / (job+".job"), "task="+task,
                                 "out="+str(out), "precision=17", *args],
                                stderr=subprocess.PIPE if fail else None)
        if fail:
            assert result.returncode == 1, result.stderr
            if isinstance(fail, str):
                assert fail.encode() in result.stderr, result.stderr
            return
        result.check_returncode()
        with open(f"{out}_{task}.csv", newline="") as stream:
            rows = [{key: float(value) for key, value in row.items()}
                    for row in csv.DictReader(stream)]
        print(job, task, "wall seconds", time.perf_counter()-start, rows[0], flush=True)
        return rows


def parity(job, dim, nvars, *args):
    rows = run(job, "lyapclass"+dim, *args)
    ls = run(job, "ls"+dim, *args)
    assert len(rows) == len(ls)
    for cell, baseline in zip(rows, ls):
        for j in range(1, nvars+1):
            # At 17 significant digits the FP64 values round-trip, including signed zero.
            assert math.isfinite(cell[f"lambda_{j}"]), cell
            assert cell[f"lambda_{j}"].hex() == baseline[f"LE{j}"].hex(), (cell, baseline)
        if cell["class"] == -1 or cell["p"] == 0:
            # A CLV breakdown keeps the spectrum (checked above) and drops the diagnostics;
            # with p = 0 (no expanding volume) the E^cu statistics are undefined.
            assert math.isnan(cell["frac_vol_nonexp_1"]), cell
            continue
        for key in ("frac_vol_nonexp_1", "frac_vol_nonexp_4", "frac_vol_nonexp_16",
                    "frac_angle_below"):
            assert 0 <= cell[key] <= 1
    return rows[0]


lorenz = "lorenz_lyapclass2d"
rossler = "rossler_lyapclass1d"
henon = "henon_lyapclass1d"
l = parity(lorenz, "2d", 3, "n=2", "tmax=10000")
r = parity(rossler, "1d", 3, "n=1", "range=5.7,5.7", "tmax=10000")
h = parity(henon, "1d", 2)
assert l["rho"] == 28 and l["sigma"] == 10 and l["p"] == 2
assert l["class"] == 2 and l["min_angle_pseudo"] > .02
assert list(l)[-1] == "min_speed_ratio"
assert 0 < l["min_speed_ratio"] < 1, l
angle_off = ("n=2", "tmax=10000", "lc_angle=0")
filtered = run(lorenz, "lyapclass2d", *angle_off)[0]
unfiltered = run(lorenz, "lyapclass2d", *angle_off, "lc_angle_hyp=0")[0]
speed_filter = run(lorenz, "lyapclass2d", *angle_off, "lc_angle_hyp=0", "lc_speed=1")[0]
assert speed_filter["class"] == 2, speed_filter
# The ordinary angle threshold still sets a lower bound for both hyperbolicity angles.
assert run(lorenz, "lyapclass2d", "n=2", "tmax=10000", "lc_angle_hyp=0")[0]["class"] == 2
assert filtered["class"] == 2, filtered
assert unfiltered["class"] == 3, unfiltered
assert filtered["min_speed_ratio"] == unfiltered["min_speed_ratio"] == l["min_speed_ratio"]

# One integration step per block makes the next point an independent speed reference.
short = ("nt=0.01", "tmax=10", "lc_window=31", "lc_backtrans=50")
orbit = run(lorenz, "lyapclass_point", *short)
summary = run(lorenz, "lyapclass1d", *short, "n=1", "range=28,28")[0]
assert len(orbit) == 950 and list(orbit[0])[-1] == "speed"
for a, b in zip(orbit, orbit[1:]):
    distance = math.sqrt(sum((a[key]-b[key])**2 for key in ("x_1", "x_2", "x_3")))
    assert math.isclose(a["speed"], distance/.01, rel_tol=1e-10, abs_tol=1e-10), a
speeds = [row["speed"] for row in orbit]
assert math.isclose(summary["min_speed_ratio"], min(speeds)/(sum(speeds)/len(speeds)),
                    rel_tol=1e-12)
assert r["class"] == 1 or r["min_angle_pseudo"] < .01
assert math.isnan(h["min_speed_ratio"])
assert h["class"] == 1 and math.isnan(h["min_angle_hyp_q1"])
args = ("tmax=813", "lc_window=31", "lc_backtrans=50", "lc_p=1")
point = run(henon, "lyapclass_point", *args)
cell = run(henon, "lyapclass1d", *args)[0]
assert len(point) == 763
for i, row in enumerate(point):
    assert math.isnan(row["speed"])
    assert row["block"] == i+1
    assert math.isclose(math.hypot(row["ess_1_1"], row["ess_1_2"]), 1., abs_tol=1e-12)
    if i:
        prev = point[i-1]
        assert math.isclose(row["x_2"], .3*prev["x_1"], abs_tol=1e-12)
# The first B = 50 forward blocks give CLVs but no statistics (the tangent basis converges).
assert min(row["angle_pseudo"] for row in point[50:]) == cell["min_angle_pseudo"]
assert run(henon, "lyapclass1d", *args, "lc_gap=100")[0]["class"] == 4
assert run(henon, "lyapclass1d", *args, "lc_zero=10")[0]["class"] == 0
assert run(henon, "lyapclass1d", *args, "lc_angle=0", "lc_angle_hyp=0")[0]["class"] == 3
# lc_angle_hyp applies to autonomous flows only: a map is not affected by it.
assert run(henon, "lyapclass1d", *args, "lc_angle=0", "lc_angle_hyp=pi/2")[0]["class"] == 3
assert run(henon, "lyapclass1d", *args, "max_value=0.01")[0]["class"] == -1
for threshold in ("-1", "1.5707963267948968"):
    run(henon, "lyapclass1d", "lc_angle_hyp="+threshold, fail="invalid lyapclass threshold")
run(henon, "lyapclass1d", "lc_speed=-0.1", fail=True)
run(henon, "lyapclass1d", "lc_speed=1e999", fail=True)
run(henon, "lyapclass1d", "lc_window=0", fail=True)
run(henon, "lyapclass1d", "lc_p=2", fail=True)
run(henon, "lyapclass1d", "lc_backtrans=100000", fail=True)

# Shimizu-Morioka at alpha = 0.4 (arXiv:2512.14919): quasiattractor below l_{A=0} ~ 0.769,
# Lorenz attractor up to lambda_LA ~ 1.1967, stable limit cycle above it. The cycle has
# lambda_1 ~ +3e-4 from the flow direction and must be regular, not "hyperbolic".
sm = "shimizu_morioka_lyapclass1d"
for lam, expected in ((0.70, 1), (0.90, 2), (1.00, 2), (1.21, 0)):
    cell = run(sm, "lyapclass1d", "n=1", f"range={lam},{lam}")[0]
    assert cell["class"] == expected, (lam, cell)

# Explicit time t (Kuptsov-Kuznetsov-Sataev amplitude equations, hyperbolic Smale-Williams
# attractor): no exponent is the flow direction, so lambda_1 ~ ln2/T counts as chaos and only
# the q split is checked, as for a map.
kks = "kuptsov_kuznetsov_sataev_lyapclass1d"
cell = run(kks, "lyapclass1d", "n=1", "range=3,3", "tmax=2000")[0]
assert abs(cell["lambda_1"]*5 - .691) < .02 and abs(cell["lambda_2"]*5 + 4.06) < .2, cell
assert cell["p"] == 1 and cell["class"] == 3, cell
# lc_angle_hyp applies to autonomous flows only: with explicit t the minimal angle (~0.05 here)
# is compared with lc_angle, so even a large lc_angle_hyp keeps the proven hyperbolic attractor.
cell = run(kks, "lyapclass1d", "n=1", "range=3,3", "tmax=2000", "lc_angle_hyp=1.5")[0]
assert cell["class"] == 3, cell
assert math.isnan(cell["min_angle_hyp_q1"]), cell

# Chen, CD, near-degenerate orbits: the CLV window may break down there, which must drop
# only the classification. The spectrum must stay bit-identical to plain LS.
parity("chen_lyapclass1d", "1d", 3)
# Limit cycles have lambda_1 = +-1e-3 from finite time. With the flow exponent zeroed in the
# p sum, every regular cell has p = 0 (no noisy p = 1 with meaningless volume fractions).
for cell in run("chen_lyapclass1d", "lyapclass1d"):
    if cell["class"] == 0:
        assert cell["p"] == 0 and math.isnan(cell["frac_vol_nonexp_1"]), cell
# An inverted spectrum (lambda_2 > lambda_1 beyond the tolerance) has not converged: the
# leading directions are not separated, so the class is "undecided", never a quasiattractor.
for cell in run("chen_lyapclass1d", "lyapclass1d", "values=40,11.795275590551181,28",
                "range=45.27559055118110,45.27559055118110", "n=1"):
    if cell["lambda_2"] > cell["lambda_1"] + 1e-3:
        assert cell["class"] == 4, cell
    if cell["class"] == 0:
        assert math.isnan(cell["min_angle_hyp_q1"]), cell

# Chen with NT = 1 at a = 46.06, b = 11.99: the strongest contraction (lambda_3 ~ -30) falls
# below the clone resolution and LS gives 0.43, 0.73, -6.3 (NT = 0.1: 0.32, 0, -30.4). The flow
# exponent far from zero marks the spectrum as not converged: class 4, not a quasiattractor.
cell = run("chen_lyapclass1d", "lyapclass1d", "values=40,11.988188976377953,28",
           "range=46.06299212598425,46.06299212598425", "n=1")[0]
assert abs(cell["lambda_2"]) > .1 and cell["class"] == 4, cell
