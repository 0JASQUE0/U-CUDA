import numpy as np, sys
for d, cyc in ((".", 100), ("w1", 20)):
    for m in (0, 3):
        for o in range(3):
            a = np.genfromtxt(f"{d}/map_m{m}_o{o}.csv", delimiter=",", names=True)
            r = np.nan_to_num(a["rho7"], nan=9)
            print(d, m, "xyz"[o], f"sync {100*np.mean(a['e2']<=-12+1e-9):.1f}  rho {100*np.mean(r < -10/cyc):.1f}  med {np.median(r):.3f}  e2med {np.median(a['e2']):.1f}")
