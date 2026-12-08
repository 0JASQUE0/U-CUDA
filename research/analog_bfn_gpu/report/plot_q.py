"""Доля окон с log10 rho < -0.1 против lg Q (TRS_Riccati, сетка подбора, P0 = 100)."""
import os, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 12, "mathtext.fontset": "stix"})
f, ax = plt.subplots(figsize=(6.5, 3.6), constrained_layout=True)
colors = ["#2a6fdb", "#d1495b", "#2e9e5b"]
for o, (name, c) in enumerate(zip("xyz", colors)):
    pts = []
    for line in open(os.path.join(d, f"opt_m3_o{o}.log")):
        m = re.match(r"grid f \S+ share (\S+) med \S+\s+p (\S+) (\S+)", line)
        if m and abs(float(m.group(3)) - 2.0) < 1e-9:
            pts.append((float(m.group(2)), 100 * float(m.group(1))))
    pts.sort()
    ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", ms=4, lw=2, color=c, label=f"наблюдаемая ${name}$")
ax.set_xlabel(r"$\lg Q$"); ax.set_ylabel("доля окон, %")
ax.grid(alpha=0.3); ax.set_ylim(0, 100); ax.legend(frameon=False, loc="lower right")
f.savefig(os.path.join(d, "fig_q.png"), dpi=200)
print("ok")
