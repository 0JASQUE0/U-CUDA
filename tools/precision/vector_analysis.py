"""Analysis of arbitrary-dimensional trajectories from the native KRS solver.

result.csv keeps the desktop's eight-column schema. vectors.csv contains every
state component or Lyapunov exponent, including those outside the preview.
"""
import csv
from contextlib import ExitStack
from itertools import chain
from time import perf_counter_ns

import gmpy2 as g

import native_math as math
import native_metrics as metrics
import native_network
import native_sync

F = g.mpfr


def _flat(states):
    return list(chain.from_iterable(states))


def _vertex(t, y, dy, i, mode, sign):
    """Extremum between nodes i-1 and i, as in ucudaAdNodeVertex."""
    left, right = sign*y[i-1], sign*y[i]
    h = t[i]-t[i-1]
    if mode == 1 and i >= 2:
        prev = t[i-1]-t[i-2]
        a = (left-sign*y[i-2])/prev
        b = (right-left)/h
        c = (b-a)/(prev+h)
        if c < 0:
            slope = (a*h+b*prev)/(prev+h)
            s = min(h, max(-prev, -slope/(2*c)))
            return sign*(left+s*(slope+c*s)), t[i-1]+s
    elif mode == 2:
        # Find the maximum of the cubic Hermite interpolant. The conjugate
        # root avoids subtracting two nearly equal square roots.
        dl, dr = sign*dy[i-1], sign*dy[i]
        c1 = h*dl
        c2 = 3*(right-left)-h*(2*dl+dr)
        c3 = h*(dl+dr)-2*(right-left)
        a, b = 3*c3, 2*c2
        roots = ()
        if abs(a) <= F("1e-14")*(abs(b)+abs(c1)):
            if b:
                roots = (-c1/b,)
        else:
            disc = b*b-4*a*c1
            if disc >= 0:
                q = -(b + (g.sqrt(disc) if b >= 0 else -g.sqrt(disc)))/2
                roots = (q/a, c1/q) if q else (q/a,)
        for s in roots:
            if 0 <= s <= 1 and b+2*a*s < 0:
                return sign*(left+s*(c1+s*(c2+s*c3))), t[i-1]+s*h
    return (y[i], t[i]) if right > left else (y[i-1], t[i-1])


def _node_peaks(t, y, dy, job, first=False):
    mode = int(job.get("ad_peak_interp", "2"))
    tol = F(job.get("peak_delta", "1e-14"))
    floor = F(job.get("peak_threshold", "-1e25"))
    minimum = F(job.get("peak_interval", "0"))
    capacity = len(t) if first else int(job.get("peak_limit", "2500")) + 1
    if mode not in (0, 1, 2) or min(tol, minimum) < 0 or capacity < 1:
        raise ValueError("Invalid adaptive peak settings")
    anchor, low = None, y[0]
    for i in range(1, len(t)):
        if dy[i-1] > 0 >= dy[i]:
            value, time = _vertex(t, y, dy, i, mode, 1)
            if value-low >= tol and value > floor:
                if anchor is None:
                    anchor = time
                    if first:
                        yield value, F(0), time
                elif time-anchor >= minimum:
                    yield value, time-anchor, time
                    anchor = time
                low = y[i]
                capacity -= 1
                if not capacity:
                    return
        low = min(low, y[i])


def _node_extrema(t, y, dy, mode):
    hi, lo = max(y), min(y)
    if mode:
        for i in range(1, len(t)):
            if dy[i-1] > 0 >= dy[i]:
                hi = max(hi, _vertex(t, y, dy, i, mode, 1)[0])
            elif dy[i-1] < 0 <= dy[i]:
                lo = min(lo, _vertex(t, y, dy, i, mode, -1)[0])
    return hi, lo


def _node_metrics(pb, t, data, derivatives, fixed):
    """Time-weighted Hermite quadrature on accepted adaptive nodes."""
    y = pb.selected(data)
    if fixed:
        return metrics.equilibrium(y[-1]), -1
    dy = pb.selected(derivatives)
    mode = int(pb.job.get("ad_peak_interp", "2"))
    result = [F("nan")]*len(metrics.HEAD)
    hi, lo = _node_extrema(t, y, dy, mode)
    result[:3] = hi, lo, hi-lo
    s1 = s2 = span = F(0)
    for i in range(1, len(t)):
        h = t[i]-t[i-1]
        a, b = y[i-1]-y[0], y[i]-y[0]
        s1 += h/2*(a+b)+h*h*(dy[i-1]-dy[i])/12
        s2 += h/2*(a*a+b*b)+h*h*(a*dy[i-1]-b*dy[i])/6
        span += h
    mean = s1/span if span else F(0)
    result[3] = y[0]+mean
    result[6] = max(F(0), s2/span-mean*mean) if span else F(0)
    result[13] = F(1)
    for k in range(pb.dims):
        hi, lo = _node_extrema(t, data[k::pb.dims], derivatives[k::pb.dims], 2 if mode else 0)
        result[13] *= hi-lo
    if pb.job.get("peaks", "1") == "1":
        metrics.intervals_into(result, [v for _, v, _ in _node_peaks(t, y, dy, pb.job)])
    return result, 1


def _ceil_steps(pb, span, h):
    n = pb.ratio(span, h)
    if span-n*h > g.mul_2exp(span, 3-g.get_context().precision):
        n += 1
    return n


def _sample_window(pb, h, probe):
    duration, discard = pb.a["duration"], pb.a["discard"]
    if not pb.raw_nodes and pb.method != "trajectory":
        if pb.method in ("basins", "dft"):
            count = pb.ratio(duration, h)//pb.stride
        else:
            count = (_ceil_steps(pb, duration, h)+pb.stride-1)//pb.stride
            if not pb.adaptive and "h" in pb.axes:
                discard = _ceil_steps(pb, discard, h)*h
        duration = h*pb.stride*(count+2*int(probe))
    return duration, discard


def _sample(pb, seed, probe=False):
    state, params, h = seed
    duration, discard = _sample_window(pb,h,probe)
    # Adaptive dense output begins at the end of discard. Fixed-step sweep
    # kernels advance one additional stride during their transient probe.
    initial = pb.adaptive or pb.method == "trajectory"
    samples = pb.samples(state, params, h, duration, discard, pb.stride, include_initial=initial)
    if pb.carry and samples:
        # The two extra samples only test stationarity and do not advance the sweep.
        pb.initial = samples[-3 if probe and not pb.raw_nodes else -1][1]
    return _sample_data(pb, samples, params, probe)


def _sample_data(pb, samples, params, probe):
    if samples is None:
        raise ArithmeticError("Divergent trajectory")
    if not samples or (probe and not pb.raw_nodes and len(samples) <= 2):
        raise ValueError("No recorded samples. Check duration and decimation.")
    times, states = zip(*samples)
    data = _flat(states)
    derivatives = None
    if pb.raw_nodes:
        if any(b <= a for a, b in zip(times, times[1:])):
            raise ValueError("Adaptive sample times must be increasing")
        if pb.method != "dft" and not (pb.method=="trajectory" and pb.job.get("peaks")=="0"):
            t0 = pb.start_time+pb.a["discard"]
            derivatives = _flat(pb.rhs_batch(samples, params, t0) if pb.cuda else
                                (pb.rhs(x, params, t0+t) for t, x in samples))
    return times, data, derivatives


def _compact_basins(pb):
    return (pb.cuda and pb.bits in (128,256) and pb.count>1 and not pb.carry and "h" not in pb.axes)


def _moment(raw,i,bits):
    from runner import decoded
    width=bits//8
    data=raw[i*width:(i+1)*width]
    # Accumulated squares and the stationarity norm can overflow even
    # when all samples and both selected features are finite.
    return decoded(data,bits,allow_nonfinite=True)


def _basin_result(pb, raw, f1, f2, tolerance):
    if raw is None:
        return F(999), F(999), 0
    def field(i):
        return _moment(raw,i,pb.bits)
    if field(1)<tolerance:
        return field(0), F(-1), -1
    return math.basin_moments(pb.a,f1,f2,int(field(2)),field(3),field(4),field(5),field(6))


def _grid_batch(pb, probe):
    # A variable step axis or raw adaptive nodes change the trajectory length.
    # These grids use the individual CUDA entry point for each trajectory.
    if pb.cuda and pb.count>1 and not pb.carry and not pb.raw_nodes and "h" not in pb.axes:
        return pb.sample_batches(*_sample_window(pb, pb.a["h"], probe))


def _grid_sample(pb, index, probe, batch):
    if batch is not None:
        return pb.a["h"], _sample_data(pb, next(batch), None, probe)
    seed = pb.seed(index)
    if pb.cuda and hasattr(pb.progress,"report"):
        pb._interval(pb._kernel(),index*pb._grid_scale(),(index+1)*pb._grid_scale())
    return seed[2], _sample(pb, seed, probe)


def _local_maxima(times, values):
    previous = 0
    for i in range(1,len(times)-1):
        if values[i-1]<values[i]>=values[i+1]:
            yield previous,i
            previous = i


def _trajectory(pb, progress, vectors, peaks):
    h = pb.a["h"]
    times, data, derivatives = _sample(pb, (pb.initial, pb.params, h))
    base = pb.start_time+(pb.a["discard"] if pb.adaptive else pb.transient*h)
    obs = [native_network._formula(pb.job[f"obs{k}"],pb.dims+pb.nparams+1,pb.scalar)
           for k in range(pb.observables)]
    series = [[] for _ in obs]
    for i, t in enumerate(times):
        if not i % 256:
            math._check(progress, 70+i*10//len(times))
        state = data[i*pb.dims:(i+1)*pb.dims]
        x, y, z = (state+[F(0), F(0)])[:3]
        if obs:
            args = (*state,*pb.params,base+t)
            for column,fn in zip(series,obs):
                value = fn(args,(),0)
                if not g.is_finite(value): raise ArithmeticError("Nonfinite phase observable")
                column.append(value)
        vectors.writerow((i, 0, t, y, *state,*(column[-1] for column in series)))
        yield i, 0, t, y, x, y, 0, z
    if pb.job.get("continuation")=="1":
        with (pb.folder/"state.csv").open("x",encoding="ascii",newline="") as out:
            writer = csv.writer(out,lineterminator="\n")
            writer.writerow(["time"]+[f"x{k}" for k in range(pb.dims)])
            writer.writerow([pb.fmt(base+times[-1]), *map(pb.fmt,state)])
    if pb.job.get("peaks", "1") != "0":
        width = pb.dims+len(series)
        for k in range(width+1):
            math._check(progress, 80+19*k//(width+1))
            axis = k if k < pb.dims else -1
            extra = pb.dims<=k<width
            y = series[k-pb.dims] if extra else pb.selected(data,axis)
            if extra and pb.raw_nodes:
                stream = ((y[j],times[j]-times[prev],times[j]) for prev,j in _local_maxima(times,y))
            else:
                stride = int(pb.job.get("peak_stride","1"))
                stream = (_node_peaks(times, y, pb.selected(derivatives, axis), pb.job, True)
                          if pb.raw_nodes else math.peak_stream(y[::stride], h*pb.stride*stride, pb.job, include_first=True))
            for value, interval, t in stream:
                peaks.writerow((k, t, value, interval))


def _bifurcation(pb, index, times, values, stream, fixed, enabled):
    i, j = index % pb.n, index // pb.n
    u, v = pb.coords(index)
    zero = F(0)
    if pb.method == "bifurcation_1d":
        if not enabled:
            for k, (t, value) in enumerate(zip(times, values)):
                yield i, k, u, t, value, zero, 0, zero
        else:
            count = 0
            for value, interval, t in stream:
                yield i, count, u, t, value, interval, 0, zero
                count += 1
            if not count:
                yield i, 0, u, times[-1], values[-1], zero, -1, zero
        return
    if enabled and fixed:
        yield i, j, u, v, F(-1), values[-1], -1, zero
        return
    a = pb.a
    eps = a["eps_dbscan"]
    if eps <= 0:
        raise ValueError("DBSCAN epsilon must be positive")
    features = ([(a["mult1"]*y, a["mult2"]*dt, 1) for y, dt, _ in stream] if enabled
                else [(a["mult1"]*y, zero, 1) for y in values])
    if not enabled or not a["mult1"] or not a["mult2"]:
        axis = int(enabled and a["mult2"] != 0)
        ordered = sorted(row[axis] for row in features)
        count = int(bool(ordered)) + sum(y-x >= eps for x, y in zip(ordered, ordered[1:]))
    else:
        count = max(math.cluster(features, eps, strict=True), default=0)
    yield i, j, u, v, F(count), values[-1], count, zero


def _compact_signals(pb):
    # On a partial warp the extra wide reductions can outweigh the saved
    # transfer. Raw nodes otherwise need a separate solve and RHS per point.
    if pb.adaptive and not pb.raw_nodes and pb.count*(pb.steps//pb.stride)<4096:
        return False
    return _compact_basins(pb) and (pb.raw_nodes or pb.count >= 32)


def _signal_bifurcation(pb, index, field, samples, fixed, enabled):
    def time(i):
        return (i+1-int(pb.adaptive))*pb.stride*pb.a["h"]
    n = int(field(2))
    if enabled:
        stream = ((field(k),field(k+1),field(k+2)) for k in range(4,4+3*n,3))
        times = [field(3) if pb.raw_nodes else time(samples-1)]
        values = [field(0)]
    else:
        stream = ()
        width = 2 if pb.raw_nodes else 1
        values = [field(4+i*width) for i in range(n)]
        times = (field(5+2*i) if pb.raw_nodes else time(i) for i in range(n))
    yield from _bifurcation(pb, index, times, values, stream, fixed, enabled)


def _sweep(pb, progress, table=None, full=None):
    job = pb.job
    basins = pb.method == "basins"
    enabled = job.get("peaks", "0" if pb.method == "bifurcation_1d" else "1") == "1"
    probe = basins or table is not None or (enabled and pb.method == "bifurcation_2d")
    tolerance = pb.scalar(job.get("fp_eps", "1e-6"))
    if tolerance < 0:
        raise ValueError("Negative equilibrium tolerance")
    if basins:
        features = []
        if job.get("checkpoint")=="1":
            from basin_checkpoint import BasinCheckpoint
            if not pb.cuda:
                raise ValueError("Resumable grids require CUDA")
            pb.checkpoint = BasinCheckpoint(pb)
            features = pb.checkpoint.restore()
            pb.recovered = len(features)
        f1, f2 = int(job.get("feature1", 0)), int(job.get("feature2", 1))
        if not (0 <= f1 <= 12 and 0 <= f2 <= 12):
            raise ValueError("Invalid basin feature")
    compact = basins and _compact_basins(pb)
    signal = not basins and _compact_signals(pb)
    if signal:
        duration, discard = _sample_window(pb,pb.a["h"],probe)
        steps = pb.ratio(duration,pb.a["h"])
        samples = (steps+int(pb.adaptive)*(pb.stride-1))//pb.stride-2*int(probe)
        # (fixed header, words per record). Dense unfiltered output has a
        # known length, so reserve the selected column in the first pass.
        if table is not None:
            layout = (14,int(enabled))
        elif enabled:
            layout = (4,3)
        else:
            layout = (4,2) if pb.raw_nodes else (4+samples,0)
        batch = pb.basin_batches(duration, discard, layout)
    else:
        batch = (pb.basin_batches(*_sample_window(pb,pb.a["h"],True)) if compact else _grid_batch(pb, probe))
    for index in range(pb.recovered,pb.count):
        if pb.checkpoint: pb.checkpoint.save(features)
        math._check(progress, index*(90 if basins else 100)//pb.count)
        if compact:
            features.append(_basin_result(pb,next(batch),f1,f2,tolerance))
            continue
        i, j = index % pb.n, index // pb.n
        u, v = pb.coords(index)
        try:
            if signal:
                raw = next(batch)
                if raw is None:
                    raise ArithmeticError("Divergent trajectory")
                def field(k):
                    return _moment(raw,k,pb.bits)
            else:
                h, (times, data, derivatives) = _grid_sample(pb, index, probe, batch)
        except ArithmeticError:
            if basins:
                features.append((F(999), F(999), 0))
                continue
            if table is None:
                yield i, j, u, v, F(0), F(0), 0, F(0)
                continue
            result, flag = [F("nan")]*len(metrics.HEAD), 0
        else:
            d = pb.dims
            fixed = False
            if probe and (not signal or table is None):
                delta = (field(1) if signal else
                         sum(map(abs, derivatives[-d:]), F(0)) if pb.raw_nodes else
                         sum((abs(data[k]-data[k-d]) for k in range(-d, 0)), F(0)))
                fixed = delta < tolerance
            if signal:
                if table is None:
                    yield from _signal_bifurcation(pb,index,field,samples,fixed,enabled)
                    continue
                result, flag = metrics.from_summary(pb,field,samples,tolerance)
            elif table is not None:
                if pb.raw_nodes:
                    result, flag = _node_metrics(pb, times, data, derivatives, fixed)
                else:
                    result, flag = metrics.calculate(pb, data, h, len(times)-2)
            else:
                if probe and not pb.raw_nodes:
                    data, times = data[:-2*d], times[:-2]
                values = pb.selected(data)
                stream = (_node_peaks(times, values, pb.selected(derivatives), job) if pb.raw_nodes
                          else math.peak_stream(values, h*pb.stride, job))
                if basins:
                    features.append((values[-1], F(-1), -1) if fixed
                                    else math.basin_features(pb.a, f1, f2, stream))
                else:
                    yield from _bifurcation(pb, index, times, values, stream, fixed, enabled)
                continue
        table.writerow(result)
        full.writerow((i, j, u, v, *result))
        mean, lo, hi = (result[3], result[1], result[0]) if flag else (F(0),)*3
        yield i, j, u, v, mean, lo, flag, hi
    if basins:
        if pb.checkpoint: pb.checkpoint.save(features)
        pb._report(90,"clustering")
        labels = math.cluster(features, pb.a["eps"], lambda p: progress(90+p*0.08))
        pb._report(98,"saving")
        for i, (x, y, regime) in enumerate(features):
            yield i % pb.n, i // pb.n, *pb.coords(i), x, y, labels[i], F(regime)


def _windowed(y, mode):
    coefficients = ("1 0 0 0", ".5 .5 0 0", ".53836 .46164 0 0", ".42 .5 .08 0",
                    ".35875 .48829 .14128 .01168")
    if not 0 <= mode < len(coefficients) or len(y) < 3:
        raise ValueError("Check DFT window and sample count")
    if not mode:
        return y
    a, b, c, d = map(F, coefficients[mode].split())
    gamma = 2*g.const_pi()/(len(y)-1)
    weights = []
    for i in range(len(y)):
        x = g.cos(gamma*i)
        weights.append(a-b*x+c*(2*x*x-1)-d*((4*x*x-3)*x))
    mean = sum(weights, F(0))/len(y)
    if mean <= 0:
        raise ValueError("Invalid DFT window normalization")
    return [v*(w/mean) for v, w in zip(y, weights)]


def _wide_dft(pb):
    return (pb.cuda and pb.bits>=128 and not pb.raw_nodes and "h" not in pb.axes
            and pb.n*pb.nfreq>=64 and pb.n*pb.nfreq*(pb.steps//pb.stride)>=65536
            and (pb.steps//pb.stride//1000+1)*2*pb.nfreq*(pb.bits//8)<=32<<20)


def _dft_mpfr(pb, progress, signals):
    for i,(h,times,values) in enumerate(signals):
        spectrum = []
        for j, freq in enumerate(pb.frequencies):
            ds, dc = g.sin_cos(2*g.const_pi()*(h*pb.stride)*freq)
            real = imag = s = F(0)
            c = F(1)
            for k, y in enumerate(values):
                if not k % 1000:
                    math._check(progress, (i*95+95*j//len(pb.frequencies))//pb.n)
                if pb.raw_nodes:
                    s, c = g.sin_cos(2*g.const_pi()*(times[k]-times[0])*freq)
                elif k and not k % 1000:
                    s, c = g.sin_cos(2*g.const_pi()*(h*pb.stride)*freq*k)
                real += y*c
                imag += y*s
                c, s = c*dc-s*ds, s*dc+c*ds
            spectrum.append((real/len(values), imag/len(values)))
        yield spectrum


def _dft(pb, progress):
    batch = _grid_batch(pb, False)
    def signals():
        for i in range(pb.n):
            math._check(progress, i*95//pb.n)
            h, (times, data, _) = _grid_sample(pb, i, False, batch)
            yield h,times,_windowed(pb.selected(data), pb.window)
    if _wide_dft(pb):
        from cuda_dft import spectra
        matrix = spectra(pb,(values for _,_,values in signals()))
    else:
        matrix = list(_dft_mpfr(pb,progress,signals()))
    # The desktop consumes one complete parameter row per frequency.
    for j, f in enumerate(pb.frequencies):
        math._check(progress, 95+5*j//len(pb.frequencies))
        for i, spectrum in enumerate(matrix):
            real, imag = spectrum[j]
            yield i, j, pb.coords(i)[0], f, g.hypot(real, imag), real, 0, imag


def _dot(u, v):
    return sum((x*y for x, y in zip(u, v)), F(0))


def _directions(vectors):
    # Modified Gram-Schmidt retains orthogonality when contracting directions
    # are nearly parallel. No external linear algebra converts vectors to f64.
    basis, lengths = [], []
    for v in vectors:
        for q in basis:
            projection = _dot(v, q)
            v = tuple(x-projection*u for x, u in zip(v, q))
        length = g.sqrt(_dot(v, v))
        if not length or not g.is_finite(length):
            raise ArithmeticError("Degenerate Lyapunov direction. Check perturbation and precision.")
        lengths.append(length)
        basis.append(tuple(x/length for x in v))
    return basis, lengths


def _wide_cuda(pb):
    return pb.cuda and pb.bits in (128, 256) and not pb.carry


def _fixed_spectra(pb, progress, index, size, batch):
    # One row per grid point. Keep the centre and all its perturbations
    # adjacent so the local MPFR orthogonalization sees the original order.
    states, params, values = [], [], []
    for i in range(index, index+size):
        state, p, h = pb.seed(i)
        states.append(state)
        params.append(p)
        if batch:
            values.append(pb._values(p))
    a = pb.a
    period, eps = a["period"], a["eps"]
    interval = int(g.floor(period/h+F(".5")))
    transient = int(g.floor(a["discard"]/h+F(".5")))
    blocks = pb.ratio(a["duration"], period)
    warm = pb.ratio(a["vtr"], period)
    if interval < 1 or blocks < 1 or blocks+warm > 16777216:
        raise ValueError("Check Lyapunov block count and renormalization interval")
    d = pb.lyap_dim
    count = 1 if pb.method.startswith("lle") else d

    def advance(rows, step, t, steps):
        if not batch:
            return [[pb.series(x, params[0], step, steps, stride=steps, t=t)[-1]
                     if step else pb.step(x, params[0], step, t=t) for x in rows[0]]]
        seeds = [(x, v, step, t, a["maximum"]) for row, v in zip(rows, values) for x in row]
        results = pb._kernel().series_batch(seeds, steps, stride=steps)
        if len(results) != len(seeds) or any(row is None for row in results):
            raise ArithmeticError("Integration diverged or the step cannot advance in this precision")
        width = len(rows[0])
        return [[row[-1] for row in results[i:i+width]] for i in range(0, len(results), width)]

    def centres(step, t, steps):
        return [row[0] for row in advance([[x] for x in states], step, t, steps)]

    if transient:
        states = centres(h, F(0), transient)
    time = transient*h
    if pb.dae_nx >= 0:
        states = centres(F(0), time, 1)
    # Seed locally so the answer is independent of CPU scheduling. Generate
    # the initial perturbations in the same precision as the subsequent QR.
    bases = []
    for i in range(index, index+size):
        rng = g.random_state(1234567891+i)
        bases.append(_directions([tuple(g.mpfr_random(rng)-F(".5") for _ in range(d))
                                  for _ in range(count)])[0])
    sums = [[F(0)]*count for _ in states]
    clv = []
    if pb.job.get("classify")=="1":
        from vector_clv import Classification
        clv = [Classification(pb,blocks,interval*h) for _ in states]
    for block in range(warm+blocks):
        if not block % 16:
            math._check(progress, (index*100+100*size*block//(warm+blocks))//pb.count)
        perturbed = [[tuple(x+eps*u for x, u in zip(state, direction)) + tuple(state[d:])
                      for direction in basis] for state, basis in zip(states, bases)]
        if pb.dae_nx >= 0:
            perturbed = advance(perturbed, F(0), time, 1)
        ends = advance([[x, *row] for x, row in zip(states, perturbed)], h, time, interval)
        states = [row[0] for row in ends]
        future = None
        if batch and clv and not clv[0].is_map and warm <= block < warm+blocks-clv[0].burn:
            future = centres(h, time+interval*h, 1)
        for i, (end, *others) in enumerate(ends):
            differences = [tuple(other[k]-end[k] for k in range(d)) for other in others]
            bases[i], lengths = _directions(differences)
            if block >= warm:
                if clv:
                    clv[i].push(end, params[i], time+interval*h, h, bases[i], differences,
                                lengths, eps, future[i] if future else None)
                for k, norm in enumerate(lengths):
                    sums[i][k] += g.log(norm/eps)
        time = (transient+(block+1)*interval)*h
    if pb.carry: pb.initial = states[0]
    for i, total in enumerate(sums):
        spectrum = tuple(value/(blocks*interval*h) for value in total)
        if clv: pb.classification.writerow(clv[i].finish(spectrum))
        yield spectrum


def _spectra(pb, progress):
    batch = _wide_cuda(pb)
    if pb.adaptive and (not batch or pb.count == 1):
        for i in range(pb.count):
            math._check(progress, i*100//pb.count)
            yield pb.lyapunov(*pb.seed(i), i)
        return
    size = pb._batch_size(1) if batch else 1
    a = pb.a
    if pb.adaptive:
        period = a["period"]
        blocks, warm = pb.ratio(a["duration"], period), pb.ratio(a["vtr"], period)
        if blocks < 1 or blocks+warm > 16777216:
            raise ValueError("Invalid Lyapunov interval")
    else:
        count = 1 if pb.method.startswith("lle") else pb.lyap_dim
        size = max(1, size//(count+1)) if "h" not in pb.axes else 1
        if batch and pb.job.get("classify") == "1":
            # Each CLV window retains a triangular MPFR matrix per block.
            window = int(pb.job["lc_back"])+int(pb.job["lc_window"])
            size = min(size, max(1, 262144//max(1, window*count*count)))
    for start in range(0, pb.count, size):
        math._check(progress, start*100//pb.count)
        stop = min(start+size, pb.count)
        if not pb.adaptive:
            yield from _fixed_spectra(pb, progress, start, stop-start, batch)
            continue
        rows = []
        for i in range(start, stop):
            state, params, h = pb.seed(i)
            row, npar, axis0, axis1 = pb._adaptive_inputs(state, params, 0, a["duration"], a["discard"], h)
            rows.append(row+(period, a["eps"], a["maximum"]))
        results = pb._kernel().adaptive_batch(rows, npar, 3, 1, 1, 0, axis0, axis1, start,
                                               blocks, warm, int(pb.job.get("lyap_renorm", 0)), 1)
        if len(results) != len(rows):
            raise ValueError("Incomplete CUDA Lyapunov batch")
        for result in results:
            if result is None:
                raise ArithmeticError("Integration diverged or the step cannot advance in this precision")
            yield pb._cuda_adaptive_output(result, 3, 1, 1)[0][1]


def _lyapunov(pb, progress, vectors):
    period, vtr = pb.a["period"], pb.a["vtr"]
    if period <= 0 or pb.a["eps"] <= 0 or vtr < 0:
        raise ValueError("Check Lyapunov renormalization interval, warmup and perturbation")
    if abs(vtr-pb.ratio(vtr, period)*period) > g.mul_2exp(vtr, 3-g.get_context().precision):
        raise ValueError("Vector warmup must be a multiple of the renormalization period")
    for index, spectrum in enumerate(_spectra(pb, progress)):
        i, j = index % pb.n, index // pb.n
        u, v = pb.coords(index)
        if len(spectrum) != (pb.lyap_dim if vectors else 1):
            raise ValueError("Incomplete Lyapunov spectrum")
        if vectors:
            vectors.writerow((i, j, u, v, *spectrum))
        x, y, z = (tuple(spectrum)+(F(0), F(0)))[:3]
        yield i, j, u, v, x, y, 0, z


def _stability(pb, progress):
    k, r, h = (pb.a[name] for name in ("k", "r", "h"))
    slots = [int(pb.job["stab_idx_"+key])-1 for key in "abcd"]
    if (k == -1 or r >= 0 or pb.dims != 2 or len(set(slots)) != 4
            or min(slots) < 0 or max(slots) >= len(pb.params)):
        raise ValueError("Check the two-dimensional Dahlquist system and four matrix parameters")

    def matrix(i):
        sigma, omega = pb.coords(i)
        d = 2*sigma/(k+1)
        c = -g.sqrt(-(F(1)/r)*(sigma*sigma*(k-1)*(k-1)/((k+1)*(k+1))+omega*omega))
        params = list(pb.params)
        for slot, value in zip(slots, (k*d, r*c, c, d)):
            params[slot] = value
        return sigma, omega, d, c, tuple(params)

    batch = _wide_cuda(pb) and not pb.adaptive
    size = max(1, pb._batch_size(1)//2) if batch else 1
    columns = ((F(1), F(0)), (F(0), F(1)))
    for start in range(0, pb.count, size):
        math._check(progress, start*100//pb.count)
        matrices = [matrix(i) for i in range(start, min(start+size, pb.count))]
        if batch:
            seeds = [(x, pb._values(p), h, F(0), pb.a["maximum"])
                     for *_, p in matrices for x in columns]
            results = pb._kernel().series_batch(seeds, 1)
            if len(results) != len(seeds):
                raise ValueError("Incomplete CUDA stability batch")
        for lane, (sigma, omega, d, c, params) in enumerate(matrices):
            i = start+lane
            try:
                if batch:
                    pair = results[2*lane:2*lane+2]
                    if None in pair:
                        raise ArithmeticError
                    first, second = (row[0] for row in pair)
                else:
                    first, second = (pb.step(x, params, h) for x in columns)
                rho, err = math.stability_error(k, r, h, sigma, omega, d, c, *first, *second)
            except ArithmeticError:
                yield i % pb.n, i // pb.n, sigma, omega, F(0), F(0), 1, F(0)
                continue
            yield i % pb.n, i // pb.n, sigma, omega, rho, err, 0, F(int(rho <= 1))


def _solve(pb, state, params, h, n, factor=1, reference=False, endpoint=False):
    if factor < 1 or n*factor > 16777216 or not h/factor:
        raise ValueError("Check integration step and refinement count")
    values = pb.series(state, params, h/factor, n*factor,
                       stride=n*factor if endpoint else factor, reference=reference)
    if len(values) != (1 if endpoint else n):
        raise ValueError("Solver missed a requested output point")
    return _flat(values)


def _reference(pb):
    if not pb.job.get("refscheme"):
        return None
    factor = int(pb.job.get("substeps", "4"))
    if factor < 1 or (factor == 1 and pb.scheme == pb.job["refscheme"] and not pb.adaptive):
        raise ValueError("Choose a finer step or a different reference scheme")
    return factor


def _timing(pb, state, params, h, n, progress, percent):
    repeats = int(pb.job.get("repeats", "20"))
    warmup = int(pb.job.get("warmup", "2"))
    replicas = int(pb.job.get("replicas", "1"))
    if repeats < 1 or warmup < 0 or warmup+repeats > 10000 or not 1 <= replicas <= 1048576:
        raise ValueError("Check repetitions, warmup and replicas")
    timings = []
    for k in range(repeats+warmup):
        math._check(progress, percent)
        if pb.cuda:
            # CUDA events exclude Python argument packing and result transfers.
            elapsed = pb.cuda_time(state, params, h, n, replicas)
        else:
            start = perf_counter_ns()
            for _ in range(replicas):
                pb.series(state, params, h, n, stride=n)
            elapsed = F(perf_counter_ns()-start)/1000
        if k >= warmup:
            timings.append(elapsed)
    return min(timings), sum(timings, F(0))/repeats, max(timings)


def _adaptive_performance(pb, progress, steps, counters):
    # Tolerance is the sweep axis. A denser output grid would not refine the
    # internal integration steps and cannot be used to estimate the order.
    ref = _reference(pb)
    duration = pb.a["duration"]
    for i in range(pb.count):
        percent = i*100//pb.count
        math._check(progress, percent)
        state, params, _ = pb.seed(i)
        status = n = rhs = rejected = 0
        h = tmin = tavg = tmax = eref = F(0)
        try:
            end = _solve(pb, state, params, duration, 1)
            n, h = int(F(pb.last_stats[0])), F(pb.last_stats[6])
            rhs, rejected = int(F(pb.last_stats[3])), int(F(pb.last_stats[1]))
            if not n or not h:
                raise ArithmeticError("No accepted steps")
            tmin, tavg, tmax = _timing(pb, state, params, duration, 1, progress, percent)
            if ref:
                exact = _solve(pb, state, params, duration/n, n, ref, True, True)
                eref = max(abs(x-y) for x, y in zip(end, exact))
        except ArithmeticError:
            status = 1
        counters.writerow((i, rhs, rejected))
        steps.writerow((i, 0, n, h, "nan", tmax, "nan"))
        yield i, 0, pb.coords(i)[0], tmin, tavg, F(0), status, eref


def _order_batches(pb, progress, endpoint, ref):
    # Group equal step counts even when h is the horizontal grid axis.
    # Bound the three (or four) full series retained for each estimate.
    factors = [1, 2, 4]+([ref] if ref else [])
    capacity = pb._batch_size(1)
    sample_limit = 262144//(pb.dims*len(factors))
    start = 0
    while start < pb.count:
        groups, series = {}, []
        samples = 0
        while start+len(series) < pb.count:
            i = start+len(series)
            state, params, h = pb.seed(i)
            n, h = math._step(pb.a["duration"], h, pb.job.get("snap", "1") == "1")
            count = 1 if endpoint else n
            if len(series) >= capacity or samples+count > sample_limit:
                # A single oversized series still uses the scalar solver's
                # bounded chunks and early exit on divergence.
                if not series:
                    series.append(NotImplemented)
                break
            groups.setdefault(n, []).append((len(series), state, pb._values(params), h))
            samples += count
            series.append([])
        for n, lanes in groups.items():
            math._check(progress, start*100//pb.count)
            for level, factor in enumerate(factors):
                if level:
                    lanes = [lane for lane in lanes if series[lane[0]] is not None]
                    if not lanes:
                        break
                if factor < 1 or n*factor > 16777216 or any(not h/factor for _, _, _, h in lanes):
                    raise ValueError("Check integration step and refinement count")
                seeds = [(x, values, h/factor, F(0), pb.a["maximum"]) for _, x, values, h in lanes]
                result = pb._kernel(level == 3).series_batch(seeds, n*factor, n*factor if endpoint else factor)
                if len(result) != len(lanes):
                    raise ValueError("Incomplete CUDA order batch")
                for (i, *_), row in zip(lanes, result):
                    if row is None:
                        series[i] = None
                    elif len(row) != (1 if endpoint else n):
                        raise ValueError("Solver missed a requested output point")
                    else:
                        series[i].append(_flat(row))
                del result, row
        yield from series
        start += len(series)


def _order(pb, progress, steps):
    performance = pb.method == "performance"
    endpoint = pb.job.get("endpoint", "0") == "1"
    ref = _reference(pb) if performance else None
    batches = None
    if _wide_cuda(pb) and pb.count > 1 and not pb.adaptive and pb.job.get("ref_adaptive") != "1":
        batches = _order_batches(pb, progress, endpoint, ref)
    for index in range(pb.count):
        percent = index*100//pb.count
        math._check(progress, percent)
        # Restore this point's symmetry before the individually timed repeats.
        series = next(batches) if batches else NotImplemented
        state, params, h = pb.seed(index)
        n, h = math._step(pb.a["duration"], h, pb.job.get("snap", "1") == "1")
        tmin = tavg = tmax = F(0)
        try:
            if series is NotImplemented:
                series = [_solve(pb, state, params, h, n, factor, endpoint=endpoint) for factor in (1, 2, 4)]
                if ref:
                    series.append(_solve(pb, state, params, h, n, ref, True, endpoint))
            if series is None:
                raise ArithmeticError
            order, e1, e2, eref, status = math._estimate(series, n)
            if performance:
                tmin, tavg, tmax = _timing(pb, state, params, h, n, progress, percent)
        except ArithmeticError:
            order = e1 = e2 = eref = F(0)
            status = 1
        i, j = index % pb.n, index // pb.n
        x, y = pb.coords(index)
        steps.writerow((i, j, n, h, e2, tmax, order))
        yield (i, j, x, tmin if performance else y, tavg if performance else order,
               e1, status, eref if performance else e2)


def _error_time(pb, progress, steps, errors, summary):
    n, h = math._step(pb.a["duration"], pb.a["h"], pb.job.get("snap", "1") == "1")
    norm = int(pb.job.get("errnorm", 0))
    if norm not in (0, 1):
        raise ValueError("Invalid error norm")
    ref = _reference(pb)
    order = int(pb.job.get("errorder") or 0)
    order = 0 if ref else min(60, order if order > 0 else max(0, pb.order))
    factor = F(2**order)/(2**order-1) if order else F(0)
    steps.writerow((0, 0, n, h, 0, 0, order))
    x = _solve(pb, pb.initial, pb.params, h, n)
    math._check(progress, 33)
    y = _solve(pb, pb.initial, pb.params, h, n, ref or 2, bool(ref))
    yield from math.error_statistics(pb, progress, errors, summary, n, h, norm, factor, x, y, pb.dims)


def rows(pb, progress):
    """Run one vector task inside the arithmetic context selected by runner."""
    if pb.io != pb.bits or g.get_context().precision != g.ieee(pb.bits).precision:
        raise ValueError("Vector analysis requires the selected IEEE precision throughout")
    math._check(progress, 0)
    m = pb.method
    with ExitStack() as stack:
        def table(name, header):
            stream = stack.enter_context((pb.folder/(name+".csv")).open("x", encoding="ascii", newline=""))
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(header)
            return writer

        axes = ["i", "j", "x", "y"]
        vectors = None
        if m in ("trajectory", "network", "native_fastsync", "ls_1d", "ls_2d"):
            d = pb.lyap_dim if m.startswith("ls") else pb.dims+pb.observables
            vectors = table("vectors", axes+["v"+str(k) for k in range(d)])
        if m == "trajectory":
            peaks = table("peaks", ("column", "time", "peak", "interval"))
            yield from _trajectory(pb, progress, vectors, peaks)
        elif m == "network":
            if "neural_schedule" in pb.job:
                import neural_graph
                yield from neural_graph.rows(pb,progress,vectors)
            else:
                yield from native_network.rows(pb, progress, pb.scalar, vectors)
        elif m == "native_fastsync":
            if "trace_point" in pb.job:
                pb.trace = table("trace",("iteration","direction","index","error","v"))
            yield from native_sync.rows(pb, progress, vectors)
        elif m in ("lle_1d", "lle_2d", "ls_1d", "ls_2d"):
            if pb.job.get("classify")=="1":
                from vector_clv import PLANES
                pb.classification = table("classification", PLANES)
            yield from _lyapunov(pb, progress, vectors)
        elif m in ("bifurcation_1d", "bifurcation_2d", "basins"):
            yield from _sweep(pb, progress)
        elif m in ("metrics", "metrics_2d"):
            yield from _sweep(pb, progress, table("metrics", metrics.HEAD),
                              table("metrics_full", axes+metrics.HEAD))
        elif m == "dft":
            yield from _dft(pb, progress)
        elif m == "stability":
            yield from _stability(pb, progress)
        elif m in ("order", "order_2d", "performance", "error_time"):
            steps = table("steps", ("i", "j", "steps", "h", "e2", "tmax", "order"))
            if m == "error_time":
                errors = table("errors", ["i"]+["e"+str(k) for k in range(pb.dims)])
                summary = table("error_summary", ("component", "maximum", "rms", "t_at_max_norm"))
                yield from _error_time(pb, progress, steps, errors, summary)
            elif m == "performance" and pb.adaptive and pb.job.get("bdf_fixed") != "1":
                counters = table("adaptive_performance", ("i", "n_rhs", "n_rej"))
                yield from _adaptive_performance(pb, progress, steps, counters)
            else:
                yield from _order(pb, progress, steps)
        else:
            raise ValueError("Unsupported vector analysis: "+m)
