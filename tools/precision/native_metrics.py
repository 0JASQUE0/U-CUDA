"""SignalMetrics in the IEEE context chosen for this native job."""
import gmpy2 as g
from native_math import peak_stream

F = g.mpfr
HEAD = ["max", "min", "range", "mean", "mean_freq", "median_freq", "variance",
        "mobility", "complexity", "interval_max", "interval_min", "interval_range",
        "interval_mean", "volume"]


def _variance(total, squares, n):
    if not n:
        return F(0)
    inv = F(1) / n
    value = (squares - total*total*inv)*inv
    return F(0) if value < 0 else value


def _extrema(y, interpolate):
    hi, lo = max(y), min(y)
    if interpolate:
        threshold = F("1e-12")
        for i in range(1, len(y)-1):
            left, value, right = y[i-1], y[i], y[i+1]
            top = value >= left and value >= right
            if not (top or value <= left and value <= right):
                continue
            den = left - 2*value + right
            if abs(den) > threshold:
                delta = (left-right)/2/den
                value -= (left-right)/4*delta
                if top:
                    hi = max(hi, value)
                else:
                    lo = min(lo, value)
    return hi, lo


def _moments(y, dt, result):
    # Match MetricsAccum. Shift only the raw sequence, then accumulate both
    # finite differences in their original order without extra arrays.
    s1 = s2 = sd = sd2 = sdd = sdd2 = prev = F(0)
    for i, value in enumerate(y):
        x = value - y[0]
        s1 += x
        s2 += x*x
        if i:
            d = value - y[i-1]
            sd += d
            sd2 += d*d
            if i > 1:
                dd = d - prev
                sdd += dd
                sdd2 += dd*dd
            prev = d
    _finish_moments(result, dt, len(y), y[0], s1, s2, sd, sd2, sdd, sdd2)


def _finish_moments(result, dt, n, first, s1, s2, sd, sd2, sdd, sdd2):
    result[3] = first + s1/n
    result[6] = _variance(s1, s2, n)
    v1 = _variance(sd, sd2, n-1)
    if result[6] > 0 and v1 > 0:
        v2 = _variance(sdd, sdd2, n-2)
        raw = g.sqrt(v1/result[6])
        result[7:9] = raw/dt, g.sqrt(v2/v1)/raw


def equilibrium(value):
    result = [F("nan")] * len(HEAD)
    result[:7] = value, value, F(0), value, F(0), F(0), F(0)
    result[13] = F(0)
    return result


def intervals_into(result, intervals):
    n = len(intervals)
    if n:
        result[4] = sum((1/t for t in intervals if t > 0), F(0))/n
        result[12] = sum(intervals, F(0))/n
        intervals.sort()
        median = intervals[n//2] if n % 2 else (intervals[n//2-1] + intervals[n//2])/2
        if median > 0:
            result[5] = 1/median
        result[9:12] = intervals[-1], intervals[0], intervals[-1]-intervals[0]


def _settings(j):
    tolerance = F(j.get("fp_eps", "1e-6"))
    if not g.is_finite(tolerance) or tolerance < 0:
        raise ValueError("Invalid fixed-point threshold")
    if any(j.get(key, "0") not in ("0", "1") for key in ("minmax_interp_fixed", "peaks")):
        raise ValueError("Invalid extrema or peak setting")
    return tolerance


def from_summary(pb, field, samples, tolerance):
    """Finish the ordered GPU sums using the same MPFR operations as calculate."""
    result = [F("nan")] * len(HEAD)
    delta = field(1)
    if not pb.raw_nodes:
        tolerance = _settings(pb.job)
        if field(13) or not g.is_finite(delta):
            return result, 0
    if delta < tolerance:
        return equilibrium(field(0)), -1
    hi, lo = field(3), field(4)
    result[:3] = hi, lo, hi-lo
    if pb.raw_nodes:
        first, s1, s2, span = map(field, range(5, 9))
        mean = s1/span if span else F(0)
        result[3] = first+mean
        result[6] = max(F(0), s2/span-mean*mean) if span else F(0)
    else:
        _finish_moments(result, pb.a["h"]*pb.stride, samples, *map(field, range(5, 12)))
        if pb.adaptive:
            result[7:9] = F("nan"), F("nan")
    result[13] = field(12)
    intervals_into(result, [field(14+i) for i in range(int(field(2)))])
    return result, 1


def calculate(pb, data, h, samples=None):
    d, j = pb.dims, pb.job
    tolerance = _settings(j)
    if samples is None:
        samples = pb.samples
    if len(data) != (samples+2)*d or not samples or not -1 <= pb.column < d:
        raise ValueError("Invalid metrics trajectory or variable")
    dt = h * pb.stride
    result = [F("nan")] * len(HEAD)
    # The last two states are the endpoints of the native fixed-point
    # probe. Neither participates in the statistics of the observation window.
    delta = sum((abs(data[k]-data[k-d]) for k in range(-d, 0)), F(0))
    y = pb.selected(data[:-2*d])
    if not g.is_finite(delta) or not all(map(g.is_finite, y)):
        return result, 0
    if delta < tolerance:
        return equilibrium(y[-1]), -1
    adaptive = getattr(pb, "adaptive", False)
    hi, lo = _extrema(y, adaptive or j.get("minmax_interp_fixed") == "1")
    result[:3] = hi, lo, hi-lo
    _moments(y, dt, result)
    if adaptive:
        result[7:9] = F("nan"), F("nan")
    volume = F(1)
    for k in range(d):
        axis = data[k:-2*d:d]
        volume *= max(axis) - min(axis)
    result[13] = volume
    if j.get("peaks", "1") == "1":
        capacity = int(j.get("peak_limit", "2500")) + 1
        intervals = [v for _, v, _ in peak_stream(y, dt, j, raw_capacity=capacity)]
        intervals_into(result, intervals)
    return result, 1
