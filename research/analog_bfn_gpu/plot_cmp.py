import sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = sys.argv[1]; out = sys.argv[2]
names = ["x", "y", "z (up to mirror)"]
fig, axes = plt.subplots(3, 3, figsize=(16, 14), sharex=True, sharey=True)
for j in range(3):
    m = np.genfromtxt(os.path.join(d, f"m{j}.csv"), delimiter=",", names=True)
    t = np.genfromtxt(os.path.join(d, f"t{j}.csv"), delimiter=",", names=True)
    convs = [c for c in t.dtype.names if c.startswith("conv_k")]
    best = max(convs, key=lambda c: t[c].mean())
    kbest = best.replace("conv_k", "")
    cols = [(t[best], f"our TRS, K={kbest} into {names[j][0]} only"),
            (m["convK"], "BFN, constant 3-vector K"),
            (m["convE"], "BFN, Riccati gain")]
    for i, (v, lab) in enumerate(cols):
        ax = axes[i, j]
        sc = ax.scatter(m["x0"], m["z0"], c=v, cmap="viridis", vmin=0, vmax=100, s=7, linewidths=0)
        ax.set_title(f"observed {names[j]}: {lab}\nmean {v.mean():.0f}%, points at 100%: {100*np.mean(v >= 100):.0f}%", fontsize=10.5)
        ax.grid(alpha=0.25)
    axes[2, j].set_xlabel("x(t0) of window")
for i in range(3):
    axes[i, 0].set_ylabel("z(t0) of window")
fig.suptitle("Lorenz, sync from ONE observed variable, window T = 0.15, up to 200 back-and-forth passes\n"
             "3000 window starts x 20 random slave starts; colour = share converged to 1e-6 at t0", fontsize=13)
fig.colorbar(sc, ax=axes, shrink=0.6, pad=0.015).set_label("starts converged, %")
fig.savefig(out, dpi=110, bbox_inches="tight")
print("saved", out)
