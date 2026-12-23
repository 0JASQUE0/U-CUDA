"""Render U-CUDA exports off screen. No desktop, GUI backend or pyplot state."""
from io import BytesIO
from math import isqrt

from matplotlib import colormaps
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
import numpy as np


PRECISION = "i,j,x,y,value,aux,class,third"
COLORS = ("#086c91", "#d05b24", "#138574", "#804897", "#ce9b22", "#435688")


def table(path, skip=0, columns=None):
    with path.open(encoding="utf-8-sig") as src:
        data = np.loadtxt(src, delimiter=",", skiprows=skip, usecols=columns, ndmin=2, comments=None)
    if not data.size:
        raise ValueError("No samples in the result")
    return data


def square(values):
    n = isqrt(values.size)
    if n * n != values.size:
        raise ValueError("Incomplete square grid")
    return values.reshape(n, n)


def heatmap(ax, data, label, x=None, y=None, axes=("i", "j"), classes=False, labels=None):
    if not np.isfinite(data).any():
        raise ValueError("No finite values for this map")
    options = dict(cmap="viridis")
    ticks = None
    if classes:
        codes = np.unique(data[np.isfinite(data)])
        if len(codes) <= 16:
            ticks = np.arange(len(codes))
            data = np.where(np.isfinite(data), np.searchsorted(codes, data), np.nan)
            if labels:
                if any(code not in labels for code in codes):
                    raise ValueError("Unexpected basin class")
                palette = [labels[code][1] for code in codes]
                names = [labels[code][0] for code in codes]
            else:
                names = [f"{code:g}" for code in codes]
                palette = (COLORS if len(codes) <= len(COLORS) else colormaps["tab20"].colors)[:len(codes)]
            options = dict(cmap=ListedColormap(palette), vmin=-.5, vmax=len(codes)-.5)
    artist = ax.imshow(data, origin="lower", interpolation="nearest", aspect="auto", **options)
    bar = ax.figure.colorbar(artist, ax=ax, pad=.025, label=label)
    if ticks is not None:
        bar.set_ticks(ticks, labels=names)
    ax.set(xlabel=axes[0], ylabel=axes[1])
    # Pixel centres correspond to the sampled coordinates, including reversed axes.
    for axis, coords in ((ax.xaxis, x), (ax.yaxis, y)):
        if coords is not None:
            at = np.linspace(0, len(coords)-1, min(len(coords), 5))
            if axis is ax.yaxis and axes[1] == "Node":
                at = at.round()
            ticks = np.interp(at, np.arange(len(coords)), coords)
            axis.set_ticks(at, labels=[f"{v:.6g}" for v in ticks])


def curves(ax, x, values, xlabel, ylabel, scatter=False):
    if not (np.isfinite(x) & np.isfinite(values).reshape(len(x), -1).any(axis=1)).any():
        raise ValueError("No finite points for this plot")
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(color="#dde6ed", linewidth=.8)
    ax.set_axisbelow(True)
    if scatter:
        ax.scatter(x, values, s=12 if len(x) < 500 else 1, color=COLORS[0], linewidths=0)
    else:
        lines = ax.plot(x, values, linewidth=1.6, marker="o" if len(x) < 40 else None, markersize=4)
        if 1 < len(lines) <= 12:
            ax.legend(lines, [f"λ{i+1}" for i in range(len(lines))], ncols=min(5, len(lines)))
    ax.margins(x=.025)


def precision_plot(ax, path, method, mode, grid, view, rows):
    data = table(path, 1)
    if data.shape[1] != 8 or (rows is not None and len(data) != rows):
        raise ValueError("Unexpected precision result shape")
    i, j, x, y, value, aux, cls, third = data.T
    compare = mode == "compare"
    if view == "auto":
        if method == "phase":
            return curves(ax, value, aux, "Δx" if compare else "x", "Δy" if compare else "y")
        if method in ("ls", "ls_1d") and not grid:
            return curves(ax, x, data[:, [4, 5, 7]], "Parameter", "Δλ" if compare else "λ")
        view = "classes" if method in ("basins", "rqa", "lyapclass_1d", "lyapclass_2d") else "value"
    z = {"value": value, "aux": aux, "classes": cls, "third": third}[view]
    label = ("Δ " if compare and view != "classes" else "") + view
    if mode is None and method in ("network", "neural"):
        return node_map(ax, x, j, z, label)
    if grid or method.endswith("_2d") or method in ("basins", "stability", "rqa"):
        nx = int(i.max()) + 1
        if not 0 < nx <= len(i) or len(i) % nx or not (
                (i.reshape(-1, nx) == np.arange(nx)).all()
                and (j.reshape(-1, nx) == np.arange(len(i)//nx)[:, None]).all()):
            raise ValueError("Inconsistent grid indices")
        if mode and (nx < 2 or nx == len(i)):
            raise ValueError("Incomplete TL grid")
        labels = None
        if method == "basins" and mode and view == "classes":
            labels = ({-1: ("Undetermined", "#c5ced5"), 0: ("Same", "#14697e"), 1: ("Different", "#e76a2a")}
                      if compare else
                      {-1: ("Left", "#14697e"), 0: ("Undetermined", "#c5ced5"), 1: ("Right", "#e76a2a")})
        axes = ("Parameter", "Frequency") if method == "dft" else ("x", "y")
        return heatmap(ax, z.reshape(-1, nx), label, x[:nx], y[::nx], axes, view == "classes", labels)
    if method == "fastsync" and mode is None:
        return curves(ax, third, z, "Time", "Sync error" if view == "value" else label)
    xlabel = {"trajectory": "Time", "dft": "Frequency", "order": "Step", "performance": "Step"}.get(method, "x")
    curves(ax, x, z, xlabel, label, method.startswith("bifurcation") or view == "classes")


def node_map(ax, time, node, value, label):
    # Time-major records. A neural recording may contain nonconsecutive node IDs.
    nodes = node[time == time[0]]
    n = len(nodes)
    if (not n or len(node) % n or not (node.reshape(-1, n) == nodes).all()
            or not (time.reshape(-1, n) == time[::n, None]).all()):
        raise ValueError("Incomplete node series")
    heatmap(ax, value.reshape(-1, n).T, label, time[::n], nodes, ("Time", "Node"))


def native_plot(ax, files, method, grid, header, view):
    path = files.get("result.csv")
    if method != "basins" and view != "auto":
        raise ValueError("Use auto for this native result")
    if method == "dft":
        a, b = files["result_AkCOS.csv"], files["result_BkSIN.csv"]
        cosine, sine = table(a, 2), table(b, 2)
        if cosine.shape != sine.shape:
            raise ValueError("Mismatched DFT components")
        return heatmap(ax, np.hypot(cosine, sine).T, "Magnitude", axes=("Parameter index", "Frequency index"))
    if header.startswith("i,j,x,y,v0"):
        data = table(path, 1)
        if method in ("network", "neural"):
            return node_map(ax, data[:, 2], data[:, 1], data[:, 4], "v0")
        if method == "fastsync":
            return curves(ax, data[:, 2], data[:, 3], "Time", "Sync error")
        if method == "ls":
            if grid:
                return heatmap(ax, square(data[:, 4]), "λ1")
            return curves(ax, data[:, 2], data[:, 4:], "Parameter", "Lyapunov exponent")
    if method in ("basins", "fastsync"):
        if header.endswith(",sync_error"):
            error = table(path, 1, [-1])[:, 0]
            return curves(ax, np.arange(len(error)), error, "Sample", "Sync error")
        classes = method == "basins" and view in ("auto", "classes")
        label = "Class" if classes else "Sync error"
        if method == "basins" and not classes:
            slot, label = {"value": (1, "Feature 1"), "aux": (2, "Feature 2"), "third": (3, "Regime")}[view]
            path = files[f"result.csv_{slot}.csv"]
        xr, yr = table_ranges(path)
        data = table(path, 2)
        config = files.get("result.csv_config.csv")
        if config and "symlog" in config.read_text(encoding="utf-8"):
            return heatmap(ax, data, label, classes=classes)
        return heatmap(ax, data, label,
                       np.linspace(*xr, data.shape[1]), np.linspace(*yr, data.shape[0]),
                       ("x", "y"), classes=classes)
    if header == "time,node,variable,value":
        data = table(path, 1)
        var = data[0, 2]
        t, node, _, z = data[data[:, 2] == var].T
        return node_map(ax, t, node, z, f"Variable {var:g}")
    if header == "step,time,node":
        _, t, node = table(path, 1).T
        return curves(ax, t, node, "Time", "Node", scatter=True)
    if method == "metrics":
        if header == "metric,point,value":
            data = table(path, 1)
            metric, x, z = data[data[:, 0] == data[0, 0]].T
            label = "Max" if metric[0] == 0 else f"Metric {metric[0]:g}"
        elif header.startswith("i,j,x,y,max,min,"):
            x, z = table(path, 1, [2, 4]).T
            label = "Max"
        else:
            raise ValueError("Unknown metric table")
        if grid:
            return heatmap(ax, square(z), label)
        return curves(ax, x, z, "Point" if header.startswith("metric,") else "x", label)
    if method not in ("lle", "ls", "bifurcation"):
        raise ValueError("Unsupported native result table")
    if method == "ls" and ",lambda_1," in header:
        columns = header.split(",")
        x, cls = table(path, 1, [0, columns.index("class")]).T
        if grid:
            return heatmap(ax, square(cls), "Class", classes=True)
        return curves(ax, x, cls, "Parameter", "Class", scatter=True)
    data = table(path)
    if grid:
        if method == "ls":
            data = square(data[:, 0])
        if method in ("lle", "ls"):
            data[np.abs(data) == 999] = np.nan
        label = {"ls": "λ1", "lle": "LLE", "bifurcation": "Clusters"}[method]
        return heatmap(ax, data, label)
    if method == "bifurcation":
        # (parameter, 0, 0/-1) is a status row, not a measured peak.
        peaks = data[(data[:, 1] != 0) | (data[:, 2] > 0)]
        if not len(peaks):
            ax.set(xlabel="Parameter", ylabel="Peak", yticks=[])
            ax.update_datalim(data[:, :2])
            ax.autoscale_view()
            ax.text(.5, .5, "No peaks recorded", ha="center", transform=ax.transAxes)
            return
        return curves(ax, peaks[:, 0], peaks[:, 1], "Parameter", "Peak", scatter=True)
    values = data[:, 1:]
    if method == "ls":
        values[np.abs(values) == 999] = np.nan
    curves(ax, data[:, 0], values, "Parameter", "Lyapunov exponent")


def table_ranges(path):
    with path.open(encoding="utf-8-sig") as src:
        return [tuple(map(float, src.readline().replace(",", " ").split())) for _ in range(2)]


def render(files, method, *, grid=False, mode=None, view="auto", rows=None):
    if sum(p.stat().st_size for p in files.values()) > 256 * 1024**2:
        raise ValueError("Result exceeds the 256 MiB preview limit")
    header = ""
    if "result.csv" in files:
        with files["result.csv"].open(encoding="utf-8-sig") as src:
            header = src.readline(4096).strip()
    fig = Figure(figsize=(10, 5.8), dpi=112, layout="constrained")
    canvas = FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.set_prop_cycle(color=COLORS)
    title = method.replace("_", " ").upper()
    if mode:
        title += "   /   " + ("comparison" if mode == "compare" else mode)
    ax.set_title(title, loc="left", fontsize=14, fontweight="bold", color="#16344a", pad=14)
    ax.tick_params(colors="#455969")
    ax.spines[:].set_color("#bccbd7")
    if header == PRECISION:
        precision_plot(ax, files["result.csv"], method, mode, grid, view, rows)
    elif mode:
        raise ValueError("Expected a precision CSV for this job")
    else:
        native_plot(ax, files, method, grid, header, view)
    png = BytesIO()
    canvas.print_png(png)
    return png.getvalue()
