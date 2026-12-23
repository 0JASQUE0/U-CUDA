// Runtime-compiled KRS arithmetic. MPFR comes from the same x64 gmpy2 wheel
// that parses the job and decodes the trace, including its import library.
#pragma once
#if !defined(_M_X64) || _MSC_VER < 1950 || _MSC_VER >= 2000
#error U-CUDA requires Visual Studio 2026 x64
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>
#define MPFR_USE_INTMAX_T
#include <mpfr.h>

#define UC_EXPORT __declspec(dllexport)
#define UCUDA_NUMB_TYPE real
#define UCUDA_PI from_pi()
#define UCUDA_EULER exp(numb(1))
#define UCUDA_AD_EXACT_CTL 1
#define UCUDA_NUMB_EPS power_of_two(1 - KRS_PREC)

namespace krs {
constexpr auto nearest = MPFR_RNDN;

// MPFR exponent limits and status flags are thread-local and are shared
// with Python. Each exported entry point must scope the change.
struct precision_scope {
    mpfr_exp_t lo = mpfr_get_emin(), hi = mpfr_get_emax();
    mpfr_flags_t flags = mpfr_flags_save();
    precision_scope() { mpfr_set_emin(KRS_EMIN); mpfr_set_emax(KRS_EMAX); }
    ~precision_scope() {
        mpfr_set_emin(lo); mpfr_set_emax(hi);
        mpfr_flags_restore(flags, MPFR_FLAGS_ALL);
    }
};

// Fixed storage. No heap allocation for arithmetic temporaries. Every copy
// must point to its own significand, including copies of solver workspaces.
struct real {
    mpfr_t v;
    mp_limb_t data[(KRS_PREC + GMP_NUMB_BITS - 1) / GMP_NUMB_BITS]{};

    real() { mpfr_custom_init_set(v, MPFR_ZERO_KIND, 0, KRS_PREC, data); }
    real(const real& x) { *this = x; }
    real& operator=(const real& x) {
        if (this != &x) {
            v[0] = x.v[0];
            memcpy(data, x.data, sizeof data);
            mpfr_custom_move(v, data);
        }
        return *this;
    }
    void finish(int ternary) {
        if (mpfr_regular_p(v) && mpfr_get_exp(v) < KRS_EMIN + KRS_PREC)
            mpfr_subnormalize(v, ternary, nearest);
    }
    template<class T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
    real(T x) : real() {
        // Only native constants such as NAN/INFINITY and the engine's exact
        // 24-bit random samples use this branch. Literals use from_text.
        if constexpr (std::is_floating_point_v<T>) finish(mpfr_set_d(v, x, nearest));
        else if constexpr (std::is_signed_v<T>) finish(mpfr_set_sj(v, x, nearest));
        else finish(mpfr_set_uj(v, x, nearest));
    }
    explicit operator bool() const { return !mpfr_zero_p(v); }
    template<class T, std::enable_if_t<std::is_integral_v<T>, int> = 0>
    explicit operator T() const {
        if constexpr (std::is_signed_v<T>) return T(mpfr_get_sj(v, MPFR_RNDZ));
        else return T(mpfr_get_uj(v, MPFR_RNDZ));
    }
    real operator+() const { return *this; }
    real& operator++() { return *this += 1; }
    real& operator--() { return *this -= 1; }
    real operator++(int) { real x = *this; ++*this; return x; }
    real operator--(int) { real x = *this; --*this; return x; }
#define KRS_OP(op, fn) \
    real& operator op##=(const real& r) { finish(mpfr_##fn(v, v, r.v, nearest)); return *this; } \
    friend real operator op(real l, const real& r) { l op##= r; return l; }
    KRS_OP(+, add)
    KRS_OP(-, sub)
    KRS_OP(*, mul)
    KRS_OP(/, div)
#undef KRS_OP
};

using numb = real;

inline numb from_text(const char* s) {
    numb x;
    char* end;
    int t = mpfr_strtofr(x.v, s, &end, 0, nearest);
    if (end == s || *end) mpfr_set_nan(x.v);
    else x.finish(t);
    return x;
}
inline void to_text(const numb& x, char* out) {
    mpfr_snprintf(out, 128, "%.*Rg", KRS_DIGITS, x.v);
}
inline numb from_pi() {
    numb r;
    mpfr_const_pi(r.v, nearest);
    return r;
}
inline numb power_of_two(long e) {
    numb r;
    r.finish(mpfr_set_ui_2exp(r.v, 1, e, nearest));
    return r;
}
inline bool operator==(const numb& x, const numb& y) { return mpfr_equal_p(x.v, y.v); }
inline bool operator!=(const numb& x, const numb& y) { return !(x == y); }
inline bool operator<(const numb& x, const numb& y) { return mpfr_less_p(x.v, y.v); }
inline bool operator>(const numb& x, const numb& y) { return y < x; }
inline bool operator<=(const numb& x, const numb& y) { return mpfr_lessequal_p(x.v, y.v); }
inline bool operator>=(const numb& x, const numb& y) { return y <= x; }
inline bool isnan(const numb& x) { return mpfr_nan_p(x.v); }
inline bool isinf(const numb& x) { return mpfr_inf_p(x.v); }
inline bool isfinite(const numb& x) { return mpfr_number_p(x.v); }
inline bool signbit(const numb& x) { return mpfr_signbit(x.v); }
inline numb min(const numb& x, const numb& y) { return x < y ? x : y; }
inline numb max(const numb& x, const numb& y) { return x > y ? x : y; }

#define KRS_UNARY(fn, impl) \
    inline numb fn(const numb& x) { numb r; r.finish(mpfr_##impl(r.v, x.v, nearest)); return r; }
KRS_UNARY(operator-, neg)
KRS_UNARY(fabs, abs)
KRS_UNARY(abs, abs)
KRS_UNARY(sqrt, sqrt)
KRS_UNARY(cbrt, cbrt)
KRS_UNARY(sin, sin)
KRS_UNARY(cos, cos)
KRS_UNARY(tan, tan)
KRS_UNARY(asin, asin)
KRS_UNARY(acos, acos)
KRS_UNARY(atan, atan)
KRS_UNARY(sinh, sinh)
KRS_UNARY(cosh, cosh)
KRS_UNARY(tanh, tanh)
KRS_UNARY(asinh, asinh)
KRS_UNARY(acosh, acosh)
KRS_UNARY(atanh, atanh)
KRS_UNARY(exp, exp)
KRS_UNARY(exp2, exp2)
KRS_UNARY(exp10, exp10)
KRS_UNARY(expm1, expm1)
KRS_UNARY(log, log)
KRS_UNARY(log2, log2)
KRS_UNARY(log10, log10)
KRS_UNARY(log1p, log1p)
KRS_UNARY(erf, erf)
KRS_UNARY(erfc, erfc)
KRS_UNARY(tgamma, gamma)
KRS_UNARY(rint, rint)
#undef KRS_UNARY
#define KRS_BINARY(fn, impl) \
    inline numb fn(const numb& x, const numb& y) { \
        numb r; r.finish(mpfr_##impl(r.v, x.v, y.v, nearest)); return r; }
KRS_BINARY(pow, pow)
KRS_BINARY(hypot, hypot)
KRS_BINARY(atan2, atan2)
KRS_BINARY(fmin, min)
KRS_BINARY(fmax, max)
KRS_BINARY(fmod, fmod)
KRS_BINARY(remainder, remainder)
KRS_BINARY(copysign, copysign)
KRS_BINARY(fdim, dim)
#undef KRS_BINARY
inline numb floor(const numb& x) { numb r; mpfr_floor(r.v, x.v); return r; }
inline numb ceil(const numb& x) { numb r; mpfr_ceil(r.v, x.v); return r; }
inline numb trunc(const numb& x) { numb r; mpfr_trunc(r.v, x.v); return r; }
inline numb round(const numb& x) { numb r; mpfr_round(r.v, x.v); return r; }
inline numb lgamma(const numb& x) {
    numb r; int sign;
    r.finish(mpfr_lgamma(r.v, &sign, x.v, nearest)); return r;
}
inline numb fma(const numb& x, const numb& y, const numb& z) {
    numb r; r.finish(mpfr_fma(r.v, x.v, y.v, z.v, nearest)); return r;
}
inline numb ldexp(const numb& x, int n) {
    numb r; r.finish(mpfr_mul_2si(r.v, x.v, n, nearest)); return r;
}
inline numb frexp(const numb& x, int* e) {
    numb r; mpfr_exp_t exp;
    mpfr_frexp(&exp, r.v, x.v, nearest); *e = int(exp); return r;
}
inline numb nextafter(numb x, const numb& y) {
    if (x == y) return y;
    if (isnan(x) || isnan(y)) return x + y;
    if (mpfr_zero_p(x.v) || (isfinite(x) && mpfr_get_exp(x.v) < KRS_EMIN + KRS_PREC)) {
        const numb unit = power_of_two(KRS_EMIN - 1);
        numb r = x < y ? x + unit : x - unit;
        return r == 0 ? copysign(r, x) : r;
    }
    mpfr_nexttoward(x.v, y.v);
    return x;
}
} // namespace krs

// The custom solver API permits numeric_limits<numb> in convergence tests.
namespace std {
template<> struct numeric_limits<krs::numb> {
    static constexpr bool is_specialized = true;
    static constexpr int digits = KRS_PREC, max_digits10 = KRS_DIGITS;
    static constexpr int min_exponent = KRS_EMIN + KRS_PREC - 1, max_exponent = KRS_EMAX;
    static krs::numb epsilon() { return krs::power_of_two(1 - digits); }
    static krs::numb denorm_min() { return krs::power_of_two(KRS_EMIN - 1); }
    static krs::numb min() { return krs::power_of_two(min_exponent - 1); }
    static krs::numb infinity() { return INFINITY; }
    static krs::numb quiet_NaN() { return NAN; }
    static krs::numb max() { return krs::nextafter(infinity(), 0); }
    static krs::numb lowest() { return -max(); }
};
}
