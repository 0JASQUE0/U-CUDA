// Precompile the TLFloat arithmetic once. NVRTC links this code into each
// generated integrator without needing MSVC or C++20 headers at run time.
#include <bit>
#include <cuda_runtime.h>
#define TLFLOAT_NO_LIBSTDCXX
#include <tlfloat/tlfloat.hpp>

using T = std::conditional_t<KRS_BITS == 128, tlfloat::Quad, tlfloat::Octuple>;
struct Raw { unsigned long long data[KRS_BITS/64]; };
static_assert(sizeof(T)==sizeof(Raw) && std::is_trivially_copyable_v<T>);
__device__ static T get(Raw v) { return std::bit_cast<T>(v); }
__device__ static Raw put(T v) { return std::bit_cast<Raw>(v); }

extern "C" {
__device__ Raw wide_int(long long a) { return put(T(a)); }
__device__ Raw wide_uint(unsigned long long a) { return put(T(a)); }
__device__ Raw wide_float(float a) { return put(T(a)); }
__device__ long long wide_integer(Raw a) { return (long long)get(a); }
__device__ Raw wide_add(Raw a, Raw b) { return put(get(a)+get(b)); }
__device__ Raw wide_sub(Raw a, Raw b) { return put(get(a)-get(b)); }
__device__ Raw wide_mul(Raw a, Raw b) { return put(get(a)*get(b)); }
__device__ Raw wide_div(Raw a, Raw b) { return put(get(a)/get(b)); }
__device__ Raw wide_fma(Raw a, Raw b, Raw c) { return put(fma(get(a),get(b),get(c))); }
__device__ Raw wide_frexp(Raw a, int* e) { return put(frexp(get(a),e)); }
__device__ Raw wide_ldexp(Raw a, int e) { return put(ldexp(get(a),e)); }
__device__ Raw wide_nextafter(Raw a, Raw b) { return put(nextafter(get(a),get(b))); }
__device__ Raw wide_hypot(Raw a, Raw b) { return put(hypot(get(a),get(b))); }
#define UNARY(fn) __device__ Raw wide_##fn(Raw a) { return put(fn(get(a))); }
UNARY(sqrt)
UNARY(round)
UNARY(rint)
UNARY(floor)
UNARY(ceil)
UNARY(trunc)
}
