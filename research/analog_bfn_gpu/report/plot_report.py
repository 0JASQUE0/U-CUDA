"""Цветные аттракторы для отчёта: 3x3 (строки — метод, столбцы — наблюдаемая).
python plot_report.py <dir> — читает map_m{M}_o{O}.csv, пишет fig_e2.png и fig_rho.png."""
import sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

d = sys.argv[1]
cyc = sys.argv[2] if len(sys.argv) > 2 else "100"
lg_target = -10.0 / float(cyc)
methods = [(0, "PID_TRS"), (3, "TRS_Riccati")]
obs = ["x", "y", "z"]
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11, "mathtext.fontset": "stix"})


def load(m, o):
    a = np.genfromtxt(os.path.join(d, f"map_m{m}_o{o}.csv"), delimiter=",", names=True)
    return a


def panel(ax, a, key, cmap, norm):
    pts = np.column_stack([a["x"], a["z"]])
    seg = np.stack([pts[:-1], pts[1:]], axis=1)
    v = np.nan_to_num(a[key][:-1], nan=norm.vmax, posinf=norm.vmax)
    lc = LineCollection(seg, cmap=cmap, norm=norm, linewidths=0.5, alpha=0.8)
    lc.set_array(v)
    ax.add_collection(lc)
    ax.set_xlim(-22, 22); ax.set_ylim(0, 52)
    ax.set_xticks([-20, 0, 20]); ax.set_yticks([0, 25, 50])
    return lc


def fig(key, cmap, norm, label, out, stat):
    f, axs = plt.subplots(2, 3, figsize=(10.5, 5.6), sharex=True, sharey=True, constrained_layout=True)
    for i, (m, mn) in enumerate(methods):
        for j, on in enumerate(obs):
            ax = axs[i, j]
            a = load(m, j)
            lc = panel(ax, a, key, cmap, norm)
            ax.set_title(f"{mn}, наблюдаемая ${on}$: {stat(a):.0f} %", fontsize=11)
            if i == len(methods) - 1: ax.set_xlabel("$x$")
            if j == 0: ax.set_ylabel("$z$")
    cb = f.colorbar(lc, ax=axs, shrink=0.8, pad=0.01, extend=("both" if key == "rho7" else "neither"))
    cb.set_label(label)
    f.savefig(out, dpi=200)
    plt.close(f)


fig("e2", plt.get_cmap("turbo"), matplotlib.colors.Normalize(-12, 2),
    r"$\log_{10}\|e\|$ после " + cyc + " циклов", os.path.join(d, "fig_e2.png"),
    lambda a: 100.0 * np.mean(a["e2"] <= -12 + 1e-9))
fig("rho7", plt.get_cmap("RdBu_r"), matplotlib.colors.Normalize(-0.05, 0.05),
    r"$\log_{10}\rho$ за цикл", os.path.join(d, "fig_rho.png"),
    lambda a: 100.0 * np.mean(np.nan_to_num(a["rho7"], nan=9) < lg_target))
print("ok")
