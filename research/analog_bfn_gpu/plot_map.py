import sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = sys.argv[1]; out = sys.argv[2]; title = sys.argv[3]
names = ["x", "y", "z (up to mirror)"]
fig, axes = plt.subplots(3, 3, figsize=(16, 14), sharex=True, sharey=True)
for j in range(3):
    fn = os.path.join(d, f"m{j}.csv")
    if not os.path.exists(fn):
        continue
    a = np.genfromtxt(fn, delimiter=",", skip_header=1)
    x, z = a[:, 0], a[:, 2]
    for i, (col, lab) in enumerate([(3, "EKF (Riccati gain)"), (5, "constant K")]):
        ax = axes[i, j]; v = a[:, col]
        o = np.argsort(v)  # draw failures last? draw successes first so failures stay visible
        sc = ax.scatter(x[o], z[o], c=v[o], cmap="viridis", vmin=0, vmax=100, s=7, linewidths=0)
        ax.set_title(f"observed {names[j]}: {lab}\nmean {v.mean():.0f}%, points at 100%: {100*np.mean(v >= 100):.0f}%", fontsize=11)
    ax = axes[2, j]; med = a[:, 4]; ok = med > 0
    ax.scatter(x[~ok], z[~ok], c="0.75", s=7, linewidths=0, label="EKF: no start converged")
    sc2 = ax.scatter(x[ok], z[ok], c=med[ok], cmap="magma_r", vmin=0, vmax=200, s=7, linewidths=0)
    ax.set_title(f"observed {names[j]}: EKF median passes to 1e-6\n(grey = none of 20 starts converged)", fontsize=11)
    ax.set_xlabel("x(t0) of window")
for i in range(3):
    axes[i, 0].set_ylabel("z(t0) of window")
for ax in axes.flat:
    ax.grid(alpha=0.25)
fig.suptitle(title, fontsize=13)
fig.colorbar(sc, ax=axes[:2, :], shrink=0.85, pad=0.015).set_label("starts converged, %")
fig.colorbar(sc2, ax=axes[2, :], shrink=0.85, pad=0.015).set_label("median passes")
fig.savefig(out, dpi=110, bbox_inches="tight")
print("saved", out)
