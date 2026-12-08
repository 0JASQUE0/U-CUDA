"""Analog-friendly observers for Lorenz from x only, no bank.
Methods:
  PC   - Pecora-Carroll (y,z driven by x_m), forward only
  BFN  - back-and-forth nudging, constant gain vector K (fwd), Kb (bwd)
  EKF  - back-and-forth with Riccati gain (forward EKF, backward EKF in reversed time)
  TWO  - two-filter: backward EKF from inflated P, fused at t=0 with prior
Metric: error of estimate at t=0 after each back pass; hardware time = 2T per pass.
"""
import sys, json
import numpy as np

S, R, B = 10.0, 28.0, 8.0/3.0
h = 0.001
KLOG = None
import os
OBS = int(os.environ.get("OBS", "0"))

def f(X):
    x, y, z = X[..., 0], X[..., 1], X[..., 2]
    return np.stack([S*(y-x), x*(R-z)-y, x*y-B*z], -1)

def jac(X):
    x, y, z = X[..., 0], X[..., 1], X[..., 2]
    J = np.zeros(X.shape[:-1]+(3, 3))
    J[..., 0, 0] = -S; J[..., 0, 1] = S
    J[..., 1, 0] = R-z; J[..., 1, 1] = -1; J[..., 1, 2] = -x
    J[..., 2, 0] = y; J[..., 2, 1] = x; J[..., 2, 2] = -B
    return J

def master(T, seed=0):
    rng = np.random.default_rng(seed)
    X = np.array([1.0, 1.0, 20.0]) + rng.normal(size=3)
    for _ in range(int(30/h)):
        k1 = f(X); k2 = f(X+h/2*k1); k3 = f(X+h/2*k2); k4 = f(X+h*k3)
        X = X + h/6*(k1+2*k2+2*k3+k4)
    n = int(round(T/h))
    traj = np.zeros((2*n+1, 3)); traj[0] = X  # half-step grid
    hh = h/2
    for i in range(2*n):
        Y = traj[i]
        k1 = f(Y); k2 = f(Y+hh/2*k1); k3 = f(Y+hh/2*k2); k4 = f(Y+hh*k3)
        traj[i+1] = Y + hh/6*(k1+2*k2+2*k3+k4)
    return traj, n

# ---------- generic augmented RK4 pass ----------
def run_pass(X, P, obs, n, direction, K=None, Q=0.0, r=1.0, riccati=False):
    """obs: half-step samples on [0,T]. direction +1 fwd (t:0->T), -1 bwd (t:T->0, reversed model)."""
    sgn = 1.0 if direction > 0 else -1.0
    def rhs(X, P, m):
        e = m[OBS] - X[..., OBS]
        dX = sgn*f(X)
        if riccati:
            Kg = P[..., :, OBS]/r
            if KLOG is not None:
                KLOG[direction].append(np.median(Kg, axis=0))
            dX = dX + Kg*e[..., None]
            J = sgn*jac(X)
            dP = J@P + P@np.swapaxes(J, -1, -2) - np.einsum('...i,...j->...ij', P[..., :, OBS], P[..., OBS, :])/r + Q*np.eye(3)
            return dX, dP
        dX = dX + K*e[..., None]
        return dX, None
    for i in range(n):
        if direction > 0:
            m0, m1, m2 = obs[2*i], obs[2*i+1], obs[2*i+2]
        else:
            m0, m1, m2 = obs[2*n-2*i], obs[2*n-2*i-1], obs[2*n-2*i-2]
        if riccati:
            a1, b1 = rhs(X, P, m0)
            a2, b2 = rhs(X+h/2*a1, P+h/2*b1, m1)
            a3, b3 = rhs(X+h/2*a2, P+h/2*b2, m1)
            a4, b4 = rhs(X+h*a3, P+h*b3, m2)
            X = X + h/6*(a1+2*a2+2*a3+a4)
            P = P + h/6*(b1+2*b2+2*b3+b4)
            P = 0.5*(P+np.swapaxes(P, -1, -2))
        else:
            a1, _ = rhs(X, None, m0)
            a2, _ = rhs(X+h/2*a1, None, m1)
            a3, _ = rhs(X+h/2*a2, None, m1)
            a4, _ = rhs(X+h*a3, None, m2)
            X = X + h/6*(a1+2*a2+2*a3+a4)
        X = np.clip(np.nan_to_num(X, nan=1e3), -1e3, 1e3)
    return X, P

def starts(N, seed=1):
    rng = np.random.default_rng(seed)
    return np.stack([rng.uniform(-20, 20, N), rng.uniform(-25, 25, N), rng.uniform(5, 45, N)], -1)

def err0(X, x0):
    e = np.linalg.norm(X - x0, axis=-1)
    if os.environ.get("MIRROR") == "1":   # (x,y,z) ~ (-x,-y,z) indistinguishable from z
        e = np.minimum(e, np.linalg.norm(X - x0*np.array([-1, -1, 1]), axis=-1))
    return e

def run_bfn(traj, n, X0, npass, K, Kb):
    X = X0.copy(); x0 = X_TRUE; hist = []
    for p in range(npass):
        X, _ = run_pass(X, None, traj, n, +1, K=K)
        X, _ = run_pass(X, None, traj, n, -1, K=Kb)
        hist.append(err0(X, x0))
    return np.array(hist)

def run_ekf(traj, n, X0, npass, P0=100.0, Q=1.0, r=1.0, two=False, Pinf=1e3):
    N = X0.shape[0]; X = X0.copy(); x0 = X_TRUE; hist = []
    P = np.tile(np.eye(3)*P0, (N, 1, 1))
    Xprior, Pprior = X.copy(), P.copy()
    for p in range(npass):
        Xf, Pf = run_pass(X, P, traj, n, +1, Q=Q, r=r, riccati=True)
        if two:
            Pb0 = np.tile(np.eye(3)*Pinf, (N, 1, 1))
            Xb, Pb = run_pass(Xf, Pb0, traj, n, -1, Q=Q, r=r, riccati=True)
            Ia = np.linalg.inv(Pprior); Ib = np.linalg.inv(Pb)
            Pn = np.linalg.inv(Ia+Ib)
            X = np.einsum('nij,nj->ni', Pn, np.einsum('nij,nj->ni', Ia, Xprior)+np.einsum('nij,nj->ni', Ib, Xb))
            P = Pn + Q*np.eye(3)*n*h*0.1
            Xprior, Pprior = X.copy(), P.copy()
        else:
            X, P = run_pass(Xf, Pf, traj, n, -1, Q=Q, r=r, riccati=True)
        X = np.clip(np.nan_to_num(X, nan=1e3), -1e3, 1e3)
        P = np.nan_to_num(P, nan=1e3)
        hist.append(err0(X, x0))
    return np.array(hist)

def summarize(name, hist, T, tol=1e-6):
    npass, N = hist.shape
    conv = hist <= tol
    first = np.where(conv.any(0), conv.argmax(0)+1, np.inf)
    ok = np.isfinite(first)
    med = np.median(first[ok]) if ok.any() else np.inf
    print(f"{name:34s} conv {100*ok.mean():5.1f}%  passes med {med:5.1f}  hw-time med {med*2*T:6.1f}  final med err {np.median(hist[-1]):.2e}", flush=True)
    return dict(name=name, conv=float(ok.mean()), med_pass=float(med), final=float(np.median(hist[-1])))

if __name__ == "__main__":
    mode = sys.argv[1]
    T = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    N = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    npass = int(sys.argv[4]) if len(sys.argv) > 4 else 20
    noise = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
    traj, n = master(T)
    x0 = traj[0].copy(); X_TRUE = x0
    obs = traj.copy()
    if noise > 0:
        obs[:, OBS] += np.random.default_rng(7).normal(scale=noise, size=obs.shape[0])
    X0 = starts(N)
    tag = f"T={T} noise={noise}"
    if mode == "pos":
        q = float(sys.argv[6]); M = int(sys.argv[7])
        Xt = np.tile(x0, (4, 1)) + 1e-3
        run_ekf(obs, n, Xt, 3, Q=q)
        KLOG = {1: [], -1: []}
        run_ekf(obs, n, Xt, 2, Q=q)
        Kf = 2*np.mean(KLOG[1], 0); Kb = 2*np.mean(KLOG[-1], 0); KLOG = None
        print(f"OBS={OBS} Kf={np.round(Kf,1)} Kb={np.round(Kb,1)}", flush=True)
        def stat(hist):
            conv = hist <= 1e-6
            first = np.where(conv.any(0), conv.argmax(0)+1, np.inf)
            ok = np.isfinite(first)
            return ok.mean(), (np.median(first[ok]) if ok.any() else np.inf)
        rows = []
        for sd in range(1, M+1):
            traj, n = master(T, 1000+sd); X_TRUE = traj[0].copy()
            xm = traj[::2, OBS]
            ce, pe = stat(run_ekf(traj, n, X0, npass, Q=q))
            ca, pa = stat(run_bfn(traj, n, X0, npass, Kf, Kb))
            sw = int(np.sum(np.diff(np.sign(traj[::2, 0])) != 0))
            rows.append((ce, ca))
            print(f"pos {sd:3d} x0=({X_TRUE[0]:6.1f},{X_TRUE[1]:6.1f},{X_TRUE[2]:5.1f}) lobe-switch {sw}  EKF {100*ce:5.1f}% {pe:4.1f}p   constK {100*ca:5.1f}% {pa:4.1f}p", flush=True)
        rows = np.array(rows)
        print(f"SUMMARY OBS={OBS}: EKF mean conv {100*rows[:,0].mean():.1f}%, windows<100%: {np.sum(rows[:,0]<1)}/{M};  constK mean conv {100*rows[:,1].mean():.1f}%, windows<100%: {np.sum(rows[:,1]<1)}/{M}", flush=True)
    elif mode == "bfn":
        for k in [float(v) for v in sys.argv[6].split(",")]:
            K = np.array([k, 0, 0])
            hist = run_bfn(obs, n, X0, npass, K, K)
            summarize(f"BFN Kx={k} {tag}", hist, T)
    elif mode == "ekf":
        for q in [float(v) for v in sys.argv[6].split(",")]:
            hist = run_ekf(obs, n, X0, npass, Q=q)
            summarize(f"EKF-BFN Q={q} {tag}", hist, T)
    elif mode == "avg":
        q = float(sys.argv[6])
        # learn mean Riccati gain on the true state, then use it as constant BFN gain
        Xt = np.tile(x0, (4, 1)) + 1e-3
        run_ekf(obs, n, Xt, 3, Q=q)
        KLOG = {1: [], -1: []}
        run_ekf(obs, n, Xt, 2, Q=q)
        Kf = np.mean(KLOG[1], 0); Kb = np.mean(KLOG[-1], 0); KLOG = None
        print("Kf", np.round(Kf, 2), "Kb", np.round(Kb, 2), flush=True)
        import os
        ts = int(os.environ.get("TEST_SEED", "0"))
        if ts:
            traj, n = master(T, ts); X_TRUE = traj[0].copy(); x0 = X_TRUE
            obs = traj.copy()
            if noise > 0:
                obs[:, OBS] += np.random.default_rng(7).normal(scale=noise, size=obs.shape[0])
            tag += f" test_seed={ts}"
        for s in [0.5, 1.0, 2.0]:
            hist = run_bfn(obs, n, X0, npass, s*Kf, s*Kb)
            summarize(f"BFN avgK x{s} Q={q} {tag}", hist, T)
    elif mode == "two":
        for q in [float(v) for v in sys.argv[6].split(",")]:
            hist = run_ekf(obs, n, X0, npass, Q=q, two=True)
            summarize(f"TWO Q={q} {tag}", hist, T)
