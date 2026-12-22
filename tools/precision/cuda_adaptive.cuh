// Appended to the generated KRS module. Each lane owns its solver history,
// dense output and (when enabled) Lyapunov clones in device global memory.
struct AdaptiveWorkspace {
    UcudaAdaptParams params;
    UcudaAdaptState state;
    int started, done, rows, remaining;
#ifdef BASIN_DIMS
    BasinAccumulator basin;
    numb previous_time;
    int node_error;
#endif
#ifdef VECTOR_LYAP_COUNT
    static_assert(UCUDA_LYAP_SLICE > 0, "Invalid Lyapunov step budget");
    UcudaLyapClones<VECTOR_LYAP_COUNT> clones;
#endif
};

// The runtime zeroes workspace once per batch. A lane returning -6 is
// resumed in-place on the next launch, with the original BDF or dense
// output history. The caller may override the budget for heavier systems.
#ifndef KRS_AD_STEP_BUDGET
#define KRS_AD_STEP_BUDGET (KRS_BITS<=64 ? 1024 : KRS_BITS==128 ? 64 : 32)
#endif
static_assert(KRS_AD_STEP_BUDGET > 0, "Invalid adaptive step budget");

extern "C" {
__device__ __constant__ unsigned long long adaptive_bytes = sizeof(AdaptiveWorkspace);
}

// The layout and validation mirror vector_driver.hpp. Any error invalidates
// the entire lane, including any rows written before divergence.
__device__ int adaptive_lane(const numb* initial, int npar, int kind, int samples, int stride,
    int include_initial, int axis0, int axis1, int index, int blocks, int warm, int renorm,
    int capacity, numb* output, numb* stats, AdaptiveWorkspace& work) {
    constexpr int n = AMOUNTOFX;
    constexpr int width = n + 1;
    const numb* a = initial + n;
    const numb* args = a + npar;
    const numb t0 = args[0], duration = args[1], discard = args[2], h = args[3];
    const numb start = t0 + discard, end = start + duration, limit_value = args[6];
    auto& P = work.params;
    if (!work.started) {
        P = UcudaAdaptParams{};
        configure_adaptive(P);
        P.span = discard + duration;
#ifdef UCUDA_BDF_FIXED
        P.h0 = P.hmax = h;
#endif
        const numb ratio = P.rtol > 0 ? P.atol[0] / P.rtol : numb(1);
        ucuda_ad_apply_axis(axis0, args[4], ratio, n, P);
        ucuda_ad_apply_axis(axis1, args[5], ratio, n, P);
        if (!isfinite(P.rtol) || P.rtol < 0 || !isfinite(P.h0) || P.h0 < 0 ||
            !isfinite(P.hmin) || P.hmin < 0 || !isfinite(P.hmax) || P.hmax <= 0 ||
            P.hmin > P.hmax || stride <= 0) return -4;
        bool tolerance = P.rtol > 0;
        for (int i=0; i<n; ++i) {
            if (!isfinite(P.atol[i]) || P.atol[i] < 0) return -4;
            tolerance |= P.atol[i] > 0;
        }
        if (!tolerance) return -4;
        for (const auto& coefficient : P.c) if (!isfinite(coefficient)) return -4;
    }

    const UcudaKrsFns K{};
#ifdef BASIN_DIMS
    static_assert(BASIN_DIMS > 0 && BASIN_DIMS <= n, "Invalid basin dimension");
    if (kind != 0 && kind != 1) return -4;
#else
    if (kind == 2) {
        if (capacity < 1) return -5;
        output[0] = t0;
        K.rhs(initial, UCUDA_TA(t0) a, output + 1);
        for (int i=1; i<=n; ++i) if (!isfinite(output[i])) return -2;
        for (int i=0; i<7; ++i) stats[i] = 0;
        return 1;
    }
#endif

    auto& S = work.state;
    if (!work.started) {
        ucuda_ad_init(S, K, n, initial, t0, a, P);
        work.started = 1;
        work.remaining = stride;
    }
    auto valid = [&]() {
        if (S.diverged || !isfinite(S.t)) return false;
        for (int i=0; i<n; ++i)
            if (!isfinite(S.X[i]) || (limit_value > 0 && fabs(S.X[i]) > limit_value)) return false;
        return true;
    };
    if (!valid()) return -2;
    int& rows = work.rows;
    if (kind == 3) {
#ifdef VECTOR_LYAP_COUNT
        if (capacity < 1) return -5;
        constexpr int count = VECTOR_LYAP_COUNT;
        static_assert(count > 0 && count <= n, "Invalid Lyapunov frame size");
        int rc = ucuda_lyap_point<count>(S, K, a, P, work.clones, false, discard, args[7],
            blocks, warm, args[8], renorm, args[9], index, output + 1, nullptr);
        if (rc == -6) return -6;
        if (rc != 1) return -2;
        output[0] = S.t;
        for (int i=1; i<=count; ++i) if (!isfinite(output[i])) return -2;
        for (int i=count+1; i<=n; ++i) output[i] = 0;
        rows = 1;
        if (samples==2 && capacity>=2) {
            output[width] = S.t;
            for (int i=0;i<n;++i) output[width+i+1] = S.X[i];
            rows = 2;
        }
#else
        return -4;
#endif
    } else {
        int budget = KRS_AD_STEP_BUDGET;
        auto advance = [&](numb target, numb limit) {
            while (S.t < target) {
                if (!budget--) return -6;
                const numb previous = S.t;
                ucuda_ad_step(S, K, a, P, limit);
                if (!valid() || !(S.t > previous)) return -2;
            }
            return 0;
        };
        if (kind == 1) {
            if (int rc = advance(start, start)) return rc;
            auto emit = [&]() {
                if (rows >= capacity) return false;
#ifdef BASIN_DIMS
                const numb relative = S.t - start;
                if (rows && relative <= work.previous_time) work.node_error = -8;
                work.previous_time = relative;
                // Match rhs_batch: only physical coordinates survive the round trip,
                // and the RHS time is reconstructed from the relative timestamp.
                if (!work.node_error) {
                    numb state[n]{}, derivative[n];
                    for (int i=0; i<BASIN_DIMS; ++i) state[i] = S.X[i];
                    K.rhs(state, UCUDA_TA(start + relative) a, derivative);
                    for (int i=0; i<n; ++i) if (!isfinite(derivative[i])) work.node_error = -7;
                    if (!work.node_error) work.basin.node(state, derivative, relative, rows);
                }
                ++rows;
#else
                numb* row = output + (unsigned long long)rows++ * width;
                row[0] = S.t - start;
                for (int i=0; i<n; ++i) row[1+i] = S.X[i];
#endif
                return true;
            };
            if (include_initial && !rows && !emit()) return -5;
            while (S.t < end) {
                if (!budget--) return -6;
                const numb previous = S.t;
                ucuda_ad_step(S, K, a, P, end);
                if (!valid() || !(S.t > previous)) return -2;
                if (--work.remaining == 0 || !(S.t < end)) {
                    if (!emit()) return -5;
                    work.remaining = stride;
                }
            }
        } else if (kind == 0) {
            if (samples > capacity) return -5;
#ifdef BASIN_DIMS
            // A single accepted step may contain many dense output samples.
            int sample_budget = 256;
            const numb dt = h * stride;
#endif
            while (rows < samples) {
#ifdef BASIN_DIMS
                if (!sample_budget--) return -6;
#endif
                const numb relative = numb((rows + 1LL - include_initial) * stride) * h;
                const numb target = start + relative;
                if (int rc = advance(target, end < target ? target : end)) return rc;
#ifdef BASIN_DIMS
                numb state[n];
                ucuda_ad_eval(S, K, a, P, target, state);
                for (int i=0; i<n; ++i) if (!isfinite(state[i])) return -2;
                work.basin.sample(state, rows++, samples, dt);
#else
                numb* row = output + (unsigned long long)rows++ * width;
                row[0] = relative;
                ucuda_ad_eval(S, K, a, P, target, row + 1);
                for (int i=1; i<=n; ++i) if (!isfinite(row[i])) return -2;
#endif
            }
        } else return -4;
    }
    const auto& st = S.st;
    stats[0] = numb(st.nacc);
    stats[1] = numb(st.nrej);
    stats[2] = numb(st.nforced);
    stats[3] = numb(st.nrhs);
    stats[4] = st.hmin;
    stats[5] = st.hmax;
    stats[6] = st.nacc ? st.hsum / numb(st.nacc) : numb(0);
#ifdef BASIN_DIMS
    // As with the separate RHS pass, bad derivatives do not erase solver stats.
    if (work.node_error) return work.node_error;
    work.basin.finish(output);
#endif
    return rows;
}

extern "C" __global__ void adaptive_run(const numb* inputs, int npar, int kind, int samples,
    int stride, int include_initial, int axis0, int axis1, int index, int blocks, int warm,
    int renorm, int capacity,
#ifdef BASIN_DIMS
    int pitch,
#endif
    numb* output, numb* stats, int* result, unsigned char* workspace,
    int lanes) {
    const unsigned long long lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= lanes) return;
    auto& work = reinterpret_cast<AdaptiveWorkspace*>(workspace)[lane];
    if (work.done) return;
    const int input_width = AMOUNTOFX + npar + 7 + (kind == 3 ? 3 : 0);
#ifdef BASIN_DIMS
    work.basin.attach(output+lane*pitch,pitch);
#else
    const unsigned long long pitch = (unsigned long long)capacity * (AMOUNTOFX + 1);
#endif
    const int status = adaptive_lane(inputs + lane * input_width, npar, kind, samples, stride,
        include_initial, axis0, axis1, index + (int)lane, blocks, warm, renorm, capacity,
        output + lane * pitch, stats + lane * 7, work);
    result[lane] = status;
    work.done = status != -6;
    int part = work.done ? 1000000 : 0;
    if (!work.done && kind != 3) {
        const auto* args = inputs + lane * input_width + AMOUNTOFX + npar;
        const numb span = args[1] + args[2];
        if (span > 0) {
            const numb ratio = (work.state.t - args[0]) / span;
            // Keep the intermediate in range even in single precision.
            if (ratio > 0) part = ratio >= 1 ? 999999 : int(ratio * numb(1000000));
        }
    }
    result[lanes + lane] = part;
}
