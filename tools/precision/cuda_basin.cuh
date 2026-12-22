// One zero-initialized accumulator per lane, retained across kernel slices.
// The host finishes the feature transforms and clustering from these moments.
struct BasinAccumulator {
    numb last, left, anchor, sum_p, sum_i, sum_p2, sum_i2;
    numb probe[BASIN_DIMS];
    numb low, last_t, left_t, last_dy;
    int seen, peaks;
    bool plateau, skip;
#if SIGNAL_METRICS || SIGNAL_BIF
    numb* sink;
    int capacity;
#endif
#if SIGNAL_METRICS
    numb first, hi, lo, maxima[BASIN_DIMS], minima[BASIN_DIMS];
    numb s1, s2, sd, sd2, sdd, sdd2;
    bool bad;
#if SIGNAL_RAW
    numb previous[BASIN_DIMS];
#endif
#endif

    __device__ void attach(numb* out, int pitch) {
#if SIGNAL_METRICS || SIGNAL_BIF
        sink = out;
        capacity = pitch;
#endif
    }

    __device__ static numb selected(const numb* x) {
#if BASIN_COLUMN >= 0
        return x[BASIN_COLUMN];
#else
        numb y = numb{} + x[0];
        if constexpr (BASIN_DIMS > 1) y += UCUDA_PI * x[1];
        if constexpr (BASIN_DIMS > 2) y += UCUDA_EULER * x[2];
        return y;
#endif
    }

    __device__ void peak(numb value, numb t, numb dt) {
        if (!seen++) {
            anchor = t;
            return;
        }
        const numb interval = (t - anchor) * dt;
        if (!(interval >= BASIN_INTERVAL)) return;
        anchor = t;
        ++peaks;
#if SIGNAL_METRICS
        if (13 + peaks < capacity) sink[13 + peaks] = interval;
#elif SIGNAL_BIF
        const int offset = 4 + 3 * (peaks - 1);
        if (offset + 2 < capacity) {
            sink[offset] = value;
            sink[offset+1] = interval;
            sink[offset+2] = t * dt;
        }
#else
        sum_p += value;
        sum_i += interval;
        sum_p2 += value * value;
        sum_i2 += interval * interval;
#endif
    }

#if SIGNAL_METRICS
    __device__ void bounds(const numb* x, numb y, int i) {
        if (!i) first = hi = lo = y;
        if (y > hi) hi = y;
        if (y < lo) lo = y;
        for (int k = 0; k < BASIN_DIMS; ++k) {
            if (!i || x[k] > maxima[k]) maxima[k] = x[k];
            if (!i || x[k] < minima[k]) minima[k] = x[k];
        }
    }
#endif

    __device__ void sample(const numb* x, int i, int count, numb dt) {
        // The two stationarity probes must never enter the peak stream.
        if (i >= count - BASIN_PROBES) {
            for (int k = 0; k < BASIN_DIMS; ++k)
                probe[k] = i == count - 2 ? x[k] : x[k] - probe[k];
            return;
        }
        const numb y = selected(x);
#if SIGNAL_ALL
        if (4 + i < capacity) sink[4+i] = y;
        peaks = i+1;
        last = y;
        return;
#elif SIGNAL_METRICS
        bounds(x,y,i);
        if (!isfinite(y)) bad = true;
        const numb z = y - first;
        s1 += z;
        s2 += z*z;
        if (i) {
            const numb d = y - last;
            sd += d;
            sd2 += d*d;
            if (i > 1) {
                const numb dd = d - (last - left);
                sdd += dd;
                sdd2 += dd*dd;
#if SIGNAL_EXTREMA
                const bool top = last >= left && last >= y;
                if (top || (last <= left && last <= y)) {
                    const numb den = left - 2*last + y;
                    if (fabs(den) > BASIN_DEN_EPS) {
                        const numb shift = (left-y)/2/den;
                        const numb value = last - (left-y)/4*shift;
                        if (top && value > hi) hi = value;
                        if (!top && value < lo) lo = value;
                    }
                }
#endif
            }
        }
#endif
        // With y as the right neighbour, peak_stream's candidate j is i-1.
        if (skip) skip = false;
        else if (i >= 3 && i < count - BASIN_PROBES - 1 && peaks < BASIN_LIMIT &&
                 (!SIGNAL_METRICS || seen <= BASIN_LIMIT) &&
                 (plateau || (last >= y && last > left && last > BASIN_THRESHOLD &&
                              last - left > BASIN_PEAK_DELTA))) {
            const numb drop = last - y;
            plateau = drop >= numb{} && drop <= BASIN_PEAK_DELTA;
            if (!plateau) {
                skip = true; // j += 2, even if a plateau ended on an upslope.
                if (last > y) {
                    numb value = last, t = numb(i - 2);
#if BASIN_INTERP
                    const numb den = left - 2 * value + y;
                    if (fabs(den) > BASIN_DEN_EPS) {
                        const numb shift = (left - y) / 2 / den;
                        value -= (left - y) / 4 * shift;
                        t += shift;
                    }
#endif
                    peak(value, t, dt);
                }
            }
        }
        left = last;
        last = y;
    }

    // Interpolate the maximum at a positive-to-nonpositive slope crossing.
    __device__ void vertex(numb y, numb dy, numb t, int i, numb& value, numb& time,
                           numb left, numb last, numb last_dy, int mode) const {
        const numb h = t - last_t;
        if (mode == 1 && i >= 2) {
            const numb prev = last_t - left_t;
            const numb a = (last - left) / prev, b = (y - last) / h;
            const numb c = (b - a) / (prev + h);
            if (c < numb{}) {
                const numb slope = (a * h + b * prev) / (prev + h);
                const numb s = min(h, max(-prev, -slope / (2 * c)));
                value = last + s * (slope + c * s);
                time = last_t + s;
                return;
            }
        }
        if (mode == 2) {
            const numb c1 = h * last_dy;
            const numb c2 = 3 * (y - last) - h * (2 * last_dy + dy);
            const numb c3 = h * (last_dy + dy) - 2 * (y - last);
            const numb a = 3 * c3, b = 2 * c2;
            auto maximum = [&](numb s) {
                if (!(s >= numb{} && s <= 1 && b + 2 * a * s < numb{})) return false;
                value = last + s * (c1 + s * (c2 + s * c3));
                time = last_t + s * h;
                return true;
            };
            if (fabs(a) <= BASIN_VERTEX_EPS * (fabs(b) + fabs(c1))) {
                if (b && maximum(-c1 / b)) return;
            } else {
                const numb disc = b * b - 4 * a * c1;
                if (disc >= numb{}) {
                    const numb q = -(b + (b >= numb{} ? sqrt(disc) : -sqrt(disc))) / 2;
                    if (maximum(q / a) || (q && maximum(c1 / q))) return;
                }
            }
        }
        value = y > last ? y : last;
        time = y > last ? t : last_t;
    }

    __device__ void node(const numb* x, const numb* dx, numb t, int i) {
        const numb y = selected(x), dy = selected(dx);
#if SIGNAL_ALL
        if (5 + 2*i < capacity) {
            sink[4+2*i] = y;
            sink[5+2*i] = t;
        }
        peaks = i+1;
        last = y;
        last_t = t;
        return;
#elif SIGNAL_METRICS && SIGNAL_RAW
        bounds(x,y,i);
        if (i) {
            const numb h = t-last_t, a = last-first, b = y-first;
            s1 += h/2*(a+b)+h*h*(last_dy-dy)/12;
            s2 += h/2*(a*a+b*b)+h*h*(a*last_dy-b*dy)/6;
            sd += h;
#if BASIN_AD_INTERP
            if (last_dy < numb{} && dy >= numb{}) {
                numb value,time;
                vertex(-y,-dy,t,i,value,time,-left,-last,-last_dy,BASIN_AD_INTERP);
                if (-value < lo) lo = -value;
            }
            // Volume always uses cubic Hermite extrema on the physical axes.
            for (int k = 0; k < BASIN_DIMS; ++k) {
                numb value,time;
                if (probe[k] > numb{} && dx[k] <= numb{}) {
                    vertex(x[k],dx[k],t,i,value,time,numb{},previous[k],probe[k],2);
                    if (value > maxima[k]) maxima[k] = value;
                } else if (probe[k] < numb{} && dx[k] >= numb{}) {
                    vertex(-x[k],-dx[k],t,i,value,time,numb{},-previous[k],-probe[k],2);
                    if (-value < minima[k]) minima[k] = -value;
                }
            }
#endif
        }
        for (int k = 0; k < BASIN_DIMS; ++k) previous[k] = x[k];
#endif
        // On raw nodes even rejected short intervals consume a peak slot.
        if (i && (SIGNAL_METRICS || seen <= BASIN_LIMIT) && last_dy > numb{} && dy <= numb{}) {
            numb value, time;
            vertex(y, dy, t, i, value, time, left, last, last_dy, BASIN_AD_INTERP);
#if SIGNAL_METRICS && BASIN_AD_INTERP
            if (value > hi) hi = value;
#endif
            if (seen <= BASIN_LIMIT && value - low >= BASIN_PEAK_DELTA && value > BASIN_THRESHOLD) {
                peak(value, time, numb(1));
                low = y;
            }
        }
        if (!i || y < low) low = y;
        left = last;
        left_t = last_t;
        last = y;
        last_t = t;
        last_dy = dy;
        for (int k = 0; k < BASIN_DIMS; ++k) probe[k] = dx[k];
    }

    __device__ void finish(numb* out) const {
        numb delta{};
        for (int k = 0; k < BASIN_DIMS; ++k) delta += fabs(probe[k]);
        out[0] = last;
        out[1] = delta;
        out[2] = numb(peaks);
#if SIGNAL_METRICS
        out[3] = hi; out[4] = lo; out[5] = first;
        out[6] = s1; out[7] = s2; out[8] = sd;
        out[9] = sd2; out[10] = sdd; out[11] = sdd2;
        numb volume(1);
        for (int k = 0; k < BASIN_DIMS; ++k) volume *= maxima[k] - minima[k];
        out[12] = volume;
        out[13] = numb(int(bad));
#elif SIGNAL_BIF
        out[3] = last_t;
#else
        out[3] = sum_p;
        out[4] = sum_i;
        out[5] = sum_p2;
        out[6] = sum_i2;
#endif
    }
};
