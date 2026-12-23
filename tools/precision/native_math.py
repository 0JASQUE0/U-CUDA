"""Numerics for the native tabs. All MPFR operations use the worker's IEEE context."""
from contextlib import ExitStack
import csv

import gmpy2 as g

F = g.mpfr
ODE_ORDER = {0: 4, 1: 1, 2: 2, 5: 1, 6: 5, 7: 6}


def _check(progress, percent):
    if not progress(percent):
        raise RuntimeError("Cancelled")


def peak_stream(values, dt, job, raw_capacity=None, include_first=False):
    """Same plateau walk and first-peak anchor as the fixed-step PeakStream."""
    tol = F(job.get("peak_delta", "1e-14"))
    threshold = F(job.get("peak_threshold", "-1e25"))
    interval = F(job.get("peak_interval", "0"))
    # Phase needs every peak (including the anchor) for continuation.
    limit = len(values) if include_first else int(job.get("peak_limit", "2500"))
    interpolate = job.get("peak_interp", "1") == "1"
    if not all(map(g.is_finite, (tol, threshold, interval))) or min(tol, interval) < 0 or limit < 1:
        raise ValueError("Invalid peak settings")
    anchor = None
    j, end = 2, len(values) - 2
    while j < end:
        if not (values[j] - values[j-1] > tol and values[j] > threshold and values[j] >= values[j+1]):
            j += 1
            continue
        while j < end and 0 <= values[j] - values[j+1] <= tol:
            j += 1
        if j < end and values[j] > values[j+1]:
            left, value, right = values[j-1:j+2]
            t = F(j-1)
            if interpolate:
                den = left - 2 * value + right
                if abs(den) > F("1e-12"):
                    shift = (left - right) / 2 / den
                    value -= (left - right) / 4 * shift
                    t += shift
            if anchor is None:
                anchor = t
                if include_first:
                    yield value, F(0), (t + 1) * dt
            else:
                delta = (t - anchor) * dt
                if delta >= interval:
                    yield value, delta, (t + 1) * dt if include_first else t * dt
                    anchor = t
                    limit -= 1
                    if not limit:
                        return
            # A bounded native PeakStream consumes one slot per raw peak,
            # including its initial anchor and rejected short intervals.
            if raw_capacity is not None:
                raw_capacity -= 1
                if raw_capacity <= 0:
                    return
        j += 2


def cluster(features, eps, progress=lambda _: 1, strict=False):
    """Connected components at distance <= eps, fixed-point labels first."""
    if not g.is_finite(eps) or eps <= 0:
        raise ValueError("DBSCAN epsilon must be positive")
    # All points in an eps/2 square are neighbours. Exact binning avoids
    # losing a narrow gap when both coordinates are far from the origin.
    cells = {}
    parent = list(range(len(features)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    inverse = 2 / g.mpq(eps)
    for i, (x, y, regime) in enumerate(features):
        if i % 1024 == 0:
            _check(progress, 25 * i // len(features))
        if not regime:
            continue
        if not (g.is_finite(x) and g.is_finite(y)):
            raise ValueError("Nonfinite basin feature")
        key = (int(g.mpq(x) * inverse // 1), int(g.mpq(y) * inverse // 1))
        members = cells.setdefault(key, [])
        if members:
            parent[i] = members[0]
            # Entire regions may have converged to one identical attractor.
            if features[members[0]][:2] == (x, y):
                continue
        members.append(i)

    eps2 = eps * eps
    def near(dx, dy):
        if not eps2 or not g.is_finite(eps2):
            distance = g.hypot(dx, dy)
            return distance < eps if strict else distance <= eps
        square = dx * dx + dy * dy
        return square < eps2 if strict else square <= eps2

    def connected(group, other, percent):
        # A pair of adjacent cells can contain thousands of nearly identical
        # points. Reject separated boxes before comparing individual pairs.
        if len(group)*len(other) > 1024:
            gap = []
            for axis in (0, 1):
                low = max(min(features[i][axis] for i in cell) for cell in (group, other))
                high = min(max(features[i][axis] for i in cell) for cell in (group, other))
                gap.append(max(F(0), low-high))
            if not near(*gap):
                return False
        comparisons = 0
        for i in group:
            x, y, _ = features[i]
            for j in other:
                if near(x-features[j][0], y-features[j][1]):
                    return True
                comparisons += 1
                if comparisons % 4096 == 0:
                    _check(progress, percent)
        return False

    for index, ((x, y), group) in enumerate(cells.items()):
        percent = 25 + 70 * index // len(cells)
        if index % 256 == 0:
            _check(progress, percent)
        for dx in range(4):
            for dy in range(-3 if dx else 1, 4):
                other = cells.get((x+dx, y+dy))
                if not other:
                    continue
                a, b = root(group[0]), root(other[0])
                if a != b and connected(group, other, percent):
                    parent[b] = a

    labels = {}
    for sign in (-1, 1):
        label = 0
        for i, (_, _, regime) in enumerate(features):
            if regime == sign and root(i) not in labels:
                label += sign
                labels[root(i)] = label
    return [labels.get(root(i), 0) for i in range(len(features))]


def _feature(index, stats):
    x = stats[index % 6]
    if index < 6:
        return x
    if index == 12:
        floor = F("1e-12")
        return g.sign(x) * g.log10(abs(x) / floor) if abs(x) > floor else F(0)
    if index <= 7:
        return g.sign(x) * g.log10(abs(x)) if x else F(0)
    return g.log10(x) if x > 0 else F(-999)


def _features(data, pb, f1, f2, tolerance):
    # The last two samples are the states before and after the final regime probe.
    d, a = pb.dims, pb.a
    if a["maximum"] and any(sum(map(abs, data[i:i+d]), F(0)) > a["maximum"]
                            for i in range(0, len(data), d)):
        return F(999), F(999), 0
    samples = pb.selected(data[:-2*d])
    if sum((abs(data[j] - data[j-d]) for j in range(-d, 0)), F(0)) < tolerance:
        return samples[-1], F(-1), -1
    return basin_features(a, f1, f2, peak_stream(samples, a["h"] * pb.stride, pb.job))


def basin_features(a, f1, f2, peaks):
    count = 0
    sp = si = sp2 = si2 = F(0)
    for p, interval, _ in peaks:
        sp += p
        si += interval
        sp2 += p * p
        si2 += interval * interval
        count += 1
    return basin_moments(a, f1, f2, count, sp, si, sp2, si2)


def basin_moments(a, f1, f2, count, sp, si, sp2, si2):
    if not count:
        return F(-999), F(-1), 1
    inv = F(1) / count
    mp, mi = sp * inv, si * inv
    pp, ii = sp2 * inv, si2 * inv
    stats = (mp, mi, g.sqrt(pp), g.sqrt(ii),
             g.sqrt(max(F(0), pp - mp*mp)), g.sqrt(max(F(0), ii - mi*mi)))
    return a["mult1"] * _feature(f1, stats), a["mult2"] * _feature(f2, stats), 1


def _basins(pb, progress):
    f1, f2 = int(pb.job.get("feature1", 0)), int(pb.job.get("feature2", 1))
    tolerance = F(pb.job.get("fp_eps", "1e-6"))
    if not (0 <= f1 <= 12 and 0 <= f2 <= 12 and -1 <= pb.column < pb.dims):
        raise ValueError("Invalid basin feature or column")
    if not g.is_finite(tolerance) or tolerance < 0:
        raise ValueError("Invalid fixed-point threshold")
    # Like the native transient + peak loops, sample after one stride
    # and reserve two more samples for the fixed point test.
    pb.steps = (pb.steps // pb.stride + 2) * pb.stride
    pb.width = pb.steps // pb.stride * pb.dims
    if pb.steps > 16777216 or pb.width > 1572864:
        raise ValueError("Too many basin samples. Increase the decimator or shorten the trajectory.")
    batch = max(1, min(4096, 8388608 // (pb.width * (pb.bits // 8))))
    features = []
    for start in range(0, pb.count, batch):
        size = min(batch, pb.count - start)
        raw = pb.gpu([pb.seed(i) for i in range(start, start+size)],
                     lambda p: progress((start*100 + size*p)*9 // (10*pb.count)))
        for i in range(size):
            if i % 64 == 0:
                _check(progress, (start+i)*90 // pb.count)
            try:
                data = pb.unpack(raw, size, i)
            except ArithmeticError:  # diverged trajectory
                features.append((F(999), F(999), 0))
                continue
            features.append(_features(data, pb, f1, f2, tolerance))
    labels = cluster(features, pb.a["eps"], lambda p: progress(90+p//10))
    for i, (x, y, regime) in enumerate(features):
        yield i % pb.n, i // pb.n, *pb.coords(i), x, y, labels[i], F(regime)


def _norm(a, b, c, d):
    return g.hypot((a+d)/2, (c-b)/2) + g.hypot((a-d)/2, (c+b)/2)


def _stability(pb, progress):
    k, r, h = (pb.a[key] for key in ("k", "r", "h"))
    if k == -1 or r >= 0 or pb.dims != 2 or pb.scheme not in ODE_ORDER:
        raise ValueError("Dahlquist 2D requires k != -1, r < 0 and an explicit ODE scheme")
    # p=d and q=c in the native linear system. The two basis vectors
    # give columns of the transition matrix in the selected precision.
    for start in range(0, pb.count, 4096):
        seeds = []
        size = min(4096, pb.count-start)
        for i in range(start, start+size):
            sigma, omega = pb.coords(i)
            d = 2*sigma / (k+1)
            c = -g.sqrt(-(F(1)/r) * (sigma*sigma*(k-1)*(k-1)/((k+1)*(k+1)) + omega*omega))
            seeds.extend(((F(1), F(0), F(0), d, h, c), (F(0), F(1), F(0), d, h, c)))
        raw = pb.gpu(seeds, lambda p: progress((start*100+size*p)//pb.count))
        for j in range(size):
            i = start+j
            if not j % 128:
                _check(progress, i*100//pb.count)
            sigma, omega = pb.coords(i)
            try:
                a00, a10 = pb.unpack(raw, len(seeds), j*2)
                a01, a11 = pb.unpack(raw, len(seeds), j*2+1)
            except ArithmeticError:
                yield i % pb.n, i // pb.n, sigma, omega, F(0), F(0), 1, F(0)
                continue
            d, _, c = seeds[j*2][3:]
            rho, err = stability_error(k, r, h, sigma, omega, d, c, a00, a10, a01, a11)
            yield i % pb.n, i // pb.n, sigma, omega, rho, err, 0, F(int(rho <= 1))


def stability_error(k, r, h, sigma, omega, d, c, a00, a10, a01, a11):
    half = (a00+a11)/2
    det = a00*a11 - a01*a10
    disc = half*half - det
    rho = abs(half)+g.sqrt(disc) if disc >= 0 else g.sqrt(det)
    # Cayley-Hamilton form of exp(h*A), including the repeated-root case.
    sine, cosine = g.sin_cos(h*omega)
    sc = sine/omega if omega else h
    scale = g.exp(h*sigma)
    e00, e11 = (scale*(cosine + sc*(diag-sigma)) for diag in (k*d, d))
    e01, e10 = scale*(sc*(r*c)), scale*(sc*c)
    ne = _norm(e00, e01, e10, e11)
    if not ne or not g.is_finite(ne):
        raise ValueError("Dahlquist reference exponential is outside the selected range")
    err = _norm(e00-a00, e01-a01, e10-a10, e11-a11) / ne
    return rho, err


def _step(duration, h, snap):
    if h <= 0 or duration <= 0:
        raise ValueError("Order requires positive h and duration")
    n = duration / h
    if not g.is_finite(n) or n > 16777216:
        raise ValueError("Too many steps for this h")
    steps = max(1, int(g.floor(n + F("0.5") if snap else n)))
    return steps, duration / steps if snap else h


def _solve(pb, seeds, steps, factor, scheme, endpoint, progress):
    # Emit only coincident coarse-grid nodes, irrespective of refinement.
    if steps * factor > 16777216:
        raise ValueError("Too many integration steps at the finest resolution")
    pb.steps = steps * factor
    pb.stride = pb.steps if endpoint else factor
    pb.width = pb.dims * (1 if endpoint else steps)
    if pb.width > 1572864:
        raise ValueError("Too many trajectory samples. Use Endpoint only or a shorter interval.")
    pb.scheme = scheme
    batch = []
    for x, y, z, p, h, q in seeds:
        dh = h/factor
        if not dh:
            raise ValueError("Substep underflow. Increase h or choose a wider precision.")
        batch.append((x, y, z, p, dh, q))
    return pb.gpu(batch, progress)


def _estimate(series, n):
    coarse, middle, fine = series[:3]
    e1 = max(abs(x-y) for x, y in zip(coarse, middle))
    e2 = max(abs(y-z) for y, z in zip(middle, fine))
    ref = max(abs(x-w) for x, w in zip(coarse, series[3])) if len(series) == 4 else F(0)
    scale = max(map(abs, fine)) or F(1)
    tiny = g.mul_2exp(F(1), 2-g.get_context().precision) * scale * g.sqrt(F(4*n))
    status = 2 if min(e1, e2) <= tiny else 3 if e2 >= e1 else 0
    order = g.log2(e1/e2) if e1 and e2 else F(0)
    return order, e1, e2, ref, status


def _timing(pb, seed, n, scheme, progress):
    repeats = int(pb.job.get("repeats", "20"))
    warmup = int(pb.job.get("warmup", "2"))
    replicas = int(pb.job.get("replicas", "1"))
    if repeats < 1 or warmup < 0 or warmup+repeats > 10000 or not 1 <= replicas <= 1048576:
        raise ValueError("Check repetitions, warmup and replicas")
    measured = []
    for index in range(warmup+repeats):
        _solve(pb, [seed]*replicas, n, 1, scheme, True, progress)
        if index >= warmup:
            # CUDA event elapsed time is reported by the DLL in milliseconds.
            measured.append(F(pb.ms[-1]) * 1000)
    return min(measured), sum(measured, F(0))/repeats, max(measured)


def _reference(pb):
    name = pb.job.get("refscheme")
    if not name:
        return None
    names = {"rk4": 0, "euler": 1, "midpoint": 2, "euler_cromer": 5, "rk45": 6, "rk6": 7}
    factor = int(pb.job.get("substeps", "4"))
    if name not in names or factor < 1 or (names[name] == pb.scheme and factor == 1):
        raise ValueError("Choose a supported reference scheme and finer substeps")
    return factor, names[name]


def _order(pb, progress, steps_file):
    perf = pb.method == "performance"
    endpoint = pb.job.get("endpoint", "0") == "1"
    snap = pb.job.get("snap", "1") == "1"
    scheme = pb.scheme
    levels = [(1, scheme), (2, scheme), (4, scheme)]
    ref = _reference(pb) if perf else None
    if ref:
        levels.append(ref)
    # Grouping equal step counts preserves the row-major export while
    # avoiding a separate GPU launch for every point of a parameter grid.
    done = 0
    for start in range(0, pb.count, 4096):
        groups = {}
        output = [None] * min(4096, pb.count-start)
        for i in range(start, start+len(output)):
            seed = list(pb.seed(i))
            n, seed[4] = _step(pb.a["duration"], seed[4], snap)
            groups.setdefault(n, []).append((i, seed))
        for n, group in groups.items():
            width = pb.dims * (1 if endpoint else n)
            batch = max(1, 8388608 // (width * (pb.bits // 8)))
            for base in range(0, len(group), batch):
                chunk = group[base:base+batch]
                seeds = [seed for _, seed in chunk]
                def update(_):
                    return progress(done*100//pb.count)
                raw = [_solve(pb, seeds, n, factor, sc, endpoint, update) for factor, sc in levels]
                for j, (i, seed) in enumerate(chunk):
                    _check(progress, done*100//pb.count)
                    tmin = tavg = tmax = F(0)
                    try:
                        series = [pb.unpack(buf, len(chunk), j) for buf in raw]
                        order, e1, e2, eref, status = _estimate(series, n)
                    except ArithmeticError:
                        order = e1 = e2 = eref = F(0)
                        status = 1
                    if perf and status != 1:
                        tmin, tavg, tmax = _timing(pb, seed, n, scheme, update)
                        pb.width = width
                    x, y = pb.coords(i)
                    ix, iy = i % pb.n, i // pb.n
                    row = (ix, iy, x, tmin if perf else y, tavg if perf else order,
                           e1, status, eref if perf else e2)
                    output[i-start] = row, (ix, iy, n, seed[4], e2, tmax, order)
                    done += 1
        for row, info in output:
            if steps_file:
                steps_file.writerow(info)
            yield row


def _error_time(pb, progress, steps_file, errors_file, summary_file):
    n, h = _step(pb.a["duration"], pb.a["h"], pb.job.get("snap", "1") == "1")
    seed = tuple(pb.a[key] for key in ("x0", "y0", "z0", "p")) + (h, pb.a["q"])
    norm = int(pb.job.get("errnorm", "0"))
    if norm not in (0, 1):
        raise ValueError("Invalid error norm")
    ref = _reference(pb)
    order = int(pb.job.get("errorder") or 0)
    order = 0 if ref else min(60, order) if order > 0 else ODE_ORDER[pb.scheme]
    factor = F(2**order) / (2**order-1) if order else F(0)
    if steps_file:
        steps_file.writerow((0, 0, n, h, 0, 0, order))
    main = _solve(pb, [seed], n, 1, pb.scheme, False, lambda p: progress(p//3))
    fine = _solve(pb, [seed], n, *(ref or (2, pb.scheme)), False, lambda p: progress(33+p//3))
    x = pb.unpack(main, 1, 0)
    y = pb.unpack(fine, 1, 0)
    yield from error_statistics(pb, progress, errors_file, summary_file, n, h, norm, factor, x, y, 3)


def error_statistics(pb, progress, errors_file, summary_file, n, h, norm, factor, x, y, columns):
    # Preserve the selected IEEE precision in summary statistics as well.
    peak = peak_time = F(0)
    maxima = [F(0)] * (pb.dims+2)
    norms = [F(0)] * (pb.dims+2)
    for i in range(n):
        if not i % 1024:
            _check(progress, 66+33*i//n)
        pos = i*pb.dims
        err = [abs(x[pos+j] - y[pos+j]) for j in range(pb.dims)]
        value = g.sqrt(sum((e*e for e in err), F(0))) if norm else max(err)
        if value > peak:
            peak, peak_time = value, (i+1)*h
        rich = value*factor
        for k, sample in enumerate([value, rich, *err]):
            maxima[k] = max(maxima[k], sample)
            norms[k] = g.hypot(norms[k], sample)
        if errors_file:
            errors_file.writerow([i] + err + [0]*(columns-pb.dims))
        yield i, 0, (i+1)*h, F(0), value, rich, 0, peak
    if summary_file:
        scale = g.sqrt(F(n))
        for k, (maximum, norm) in enumerate(zip(maxima, norms)):
            summary_file.writerow([k-2, maximum, norm/scale, peak_time if not k else 0])


def rows(pb, progress):
    _check(progress, 0)
    settings = pb.steps, pb.width, pb.stride, pb.scheme
    try:
        if pb.method == "basins":
            yield from _basins(pb, progress)
        elif pb.method == "stability":
            yield from _stability(pb, progress)
        elif pb.method in ("order", "order_2d", "performance", "error_time"):
            if pb.scheme not in ODE_ORDER:
                raise ValueError("Select an explicit ODE scheme")
            with ExitStack() as stack:
                def table(name, header):
                    if getattr(pb, "folder", None) is None:
                        return None
                    stream = stack.enter_context((pb.folder/name).open("x", encoding="ascii", newline=""))
                    writer = csv.writer(stream, lineterminator="\n")
                    writer.writerow(header.split(","))
                    return writer
                steps_file = table("steps.csv", "i,j,steps,h,e2,tmax,order")
                if pb.method == "error_time":
                    errors_file = table("errors.csv", "i,e0,e1,e2")
                    summary_file = table("error_summary.csv", "component,maximum,rms,t_at_max_norm")
                    yield from _error_time(pb, progress, steps_file, errors_file, summary_file)
                else:
                    yield from _order(pb, progress, steps_file)
        else:
            raise ValueError("Unknown native analysis")
    finally:
        pb.steps, pb.width, pb.stride, pb.scheme = settings
