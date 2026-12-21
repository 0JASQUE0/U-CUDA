// Appended to a generated KRS module. The same driver and dense output as
// the stock solver operate on numb. No double ABI for states or tolerances.
using Emit = int (*)(const char*, const char*, int);
extern "C" __declspec(dllexport) int adaptive_run(
    const char* const* values, int npar, int kind, int samples, int stride, int include_initial,
    int axis0, int axis1, int index, int blocks, int warm, int renorm, Emit emit) {
    precision_scope guard;
    try {
        constexpr int n = AMOUNTOFX;
        auto get = [&]() { return from_text(*values++); };
        std::vector<numb> initial(n), parameters(npar), y(n);
        for (auto& x : initial) x = get();
        for (auto& x : parameters) x = get();
        const auto* a = parameters.data();
        const numb t0 = get(), duration = get(), discard = get(), h = get();
        const numb u = get(), v = get(), limit_value = get();
        const numb start = t0 + discard, end = start + duration;
        UcudaAdaptParams P{};
        configure_adaptive(P);
        P.span = discard + duration;
#ifdef UCUDA_BDF_FIXED
        P.h0 = P.hmax = h;
#endif
        const numb ratio = P.rtol > 0 ? P.atol[0] / P.rtol : numb(1);
        ucuda_ad_apply_axis(axis0, u, ratio, n, P);
        ucuda_ad_apply_axis(axis1, v, ratio, n, P);
        if (!isfinite(P.rtol) || P.rtol < 0 || !isfinite(P.h0) || P.h0 < 0 ||
            !isfinite(P.hmin) || P.hmin < 0 || !isfinite(P.hmax) || P.hmax <= 0 ||
            P.hmin > P.hmax) return -4;
        bool tolerance = P.rtol > 0;
        for (int i=0; i<n; ++i) {
            if (!isfinite(P.atol[i]) || P.atol[i] < 0) return -4;
            tolerance |= P.atol[i] > 0;
        }
        if (!tolerance) return -4;
        for (const auto& coefficient : P.c) if (!isfinite(coefficient)) return -4;
        const UcudaKrsFns K{};
        std::vector<char> buf(128 * (n + 8));
        auto send = [&](numb time, const numb* row, int length) {
            char t[128];
            to_text(time, t);
            for (int i=0; i<length; ++i) to_text(row[i], buf.data()+128*i);
            return emit(t, buf.data(), length) != 0;
        };
        if (kind==2) {
            K.rhs(initial.data(), UCUDA_TA(t0) a, y.data());
            return send(t0, y.data(), n) ? 0 : -1;
        }
        auto state = std::make_unique<UcudaAdaptState>();
        auto& S = *state;
        ucuda_ad_init(S, K, n, initial.data(), t0, a, P);
        auto valid = [&]() {
            if (S.diverged) return false;
            for (int i=0;i<n;++i)
                if (!isfinite(S.X[i]) || (limit_value>0 && fabs(S.X[i])>limit_value)) return false;
            return true;
        };
        if (!valid()) return -2;
#ifdef VECTOR_LYAP_COUNT
        if (kind==3) {
            constexpr int count = VECTOR_LYAP_COUNT;
            auto clones = std::make_unique<UcudaLyapClones<count>>();
            const numb period = get(), eps = get(), maximum = get();
            const int rc = ucuda_lyap_point<count>(S, K, a, P, *clones, false, discard, period,
                blocks, warm, eps, renorm, maximum, index, y.data(), nullptr);
            if (rc!=1) return -2;
            if (!send(S.t, y.data(), count)) return -1;
            if (samples==2 && !send(S.t, S.X, n)) return -1;
        } else
#endif
        {
            auto advance = [&](numb target, numb limit) {
                while (S.t < target && !S.diverged) {
                    const numb previous = S.t;
                    ucuda_ad_step(S, K, a, P, limit);
                    if (!valid() || !(S.t > previous)) return false;
                    if ((S.st.nacc & 255ULL)==0 && !emit(nullptr,nullptr,0)) return false;
                }
                return !S.diverged;
            };
            if (kind==1) {
                if (!advance(start, start)) return -2;
                if (include_initial && !send(S.t-start,S.X,n)) return -1;
                int taken=0;
                while (S.t < end) {
                    const numb previous = S.t;
                    ucuda_ad_step(S,K,a,P,end);
                    if (!valid() || !(S.t>previous)) return -2;
                    if ((++taken % stride == 0 || !(S.t < end)) && !send(S.t-start,S.X,n)) return -1;
                    if ((taken & 255)==0 && !emit(nullptr,nullptr,0)) return -1;
                }
            } else {
                for (int i=0; i<samples; ++i) {
                    const numb relative = numb((i+1-include_initial)*stride)*h;
                    const numb target = start + relative;
                    if (!advance(target, end < target ? target : end)) return -2;
                    ucuda_ad_eval(S,K,a,P,target,y.data());
                    if (!send(relative,y.data(),n)) return -1;
                }
            }
        }
        const auto& st = S.st;
        const numb stats[] = {numb(st.nacc),numb(st.nrej),numb(st.nforced),numb(st.nrhs),
                              st.hmin,st.hmax,st.nacc ? st.hsum/numb(st.nacc) : numb(0)};
        for (int i=0; i<7; ++i) to_text(stats[i],buf.data()+128*i);
        return emit(nullptr,buf.data(),7) ? 0 : -1;
    } catch (...) {
        return -3;
    }
}
