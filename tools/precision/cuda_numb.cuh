// Device arithmetic for NVRTC. Raw has the same 8-byte alignment and
// little-endian IEEE layout as the separate nvcc device library.
struct Raw { unsigned long long data[KRS_BITS/64]; };
extern "C" {
__device__ Raw wide_int(long long);
__device__ Raw wide_uint(unsigned long long);
__device__ Raw wide_float(float);
__device__ long long wide_integer(Raw);
__device__ Raw wide_add(Raw,Raw);
__device__ Raw wide_sub(Raw,Raw);
__device__ Raw wide_mul(Raw,Raw);
__device__ Raw wide_div(Raw,Raw);
__device__ Raw wide_fma(Raw,Raw,Raw);
__device__ Raw wide_ldexp(Raw,int);
__device__ Raw wide_frexp(Raw,int*);
__device__ Raw wide_nextafter(Raw,Raw);
__device__ Raw wide_hypot(Raw,Raw);
}

constexpr int top = KRS_BITS/64 - 1;
constexpr unsigned long long sign_mask = 1ULL << 63;
constexpr unsigned long long exp_mask = KRS_BITS==128 ? 0x7fff000000000000ULL : 0x7ffff00000000000ULL;

struct numb {
    Raw v;
    numb() = default;
    numb(Raw a):v(a) {}
    numb(float a):v(wide_float(a)) {}
    numb(long long a):v(wide_int(a)) {}
    numb(unsigned long long a):v(wide_uint(a)) {}
    numb(int a):v(wide_int(a)) {}
    numb(unsigned a):v(wide_uint(a)) {}
    numb(long a):v(wide_int(a)) {}
    numb(unsigned long a):v(wide_uint(a)) {}
    explicit operator int() const { return (int)wide_integer(v); }
    explicit operator long long() const { return wide_integer(v); }
    explicit operator bool() const {
        auto z=v.data[top] & ~sign_mask;
        for (int i=0;i<top;++i) z |= v.data[i];
        return z!=0;
    }
    numb operator+() const { return *this; }
    numb operator-() const { numb r=*this; r.v.data[top]^=sign_mask; return r; }
    numb& operator++() { return *this+=1; }
    numb& operator--() { return *this-=1; }
    numb operator++(int) { numb a=*this; ++*this; return a; }
    numb operator--(int) { numb a=*this; --*this; return a; }
#define ARITH(op,fn) \
    numb& operator op##=(numb b) { v=wide_##fn(v,b.v); return *this; } \
    friend numb operator op(numb a,numb b) { return wide_##fn(a.v,b.v); }
    ARITH(+,add)
    ARITH(-,sub)
    ARITH(*,mul)
    ARITH(/,div)
#undef ARITH
};
static_assert(sizeof(numb)*8==KRS_BITS, "Unexpected scalar layout");
inline bool signbit(numb x){ return x.v.data[top] >> 63; }
inline bool isfinite(numb x){ return (x.v.data[top] & exp_mask)!=exp_mask; }
inline bool isnan(numb x){ if(isfinite(x)) return false; x.v.data[top]&=~exp_mask; return bool(x); }
inline bool isinf(numb x){ return !isfinite(x) && !isnan(x); }
inline numb fabs(numb x){ x.v.data[top]&=~sign_mask; return x; }
inline numb abs(numb x){ return fabs(x); }
inline numb copysign(numb x,numb y){ return signbit(x)==signbit(y)?x:-x; }
inline bool operator==(numb x,numb y) {
    if(isnan(x)||isnan(y)) return false;
    if(!x && !y) return true;
    for(int i=top;i>=0;--i) if(x.v.data[i]!=y.v.data[i]) return false;
    return true;
}
inline bool operator!=(numb x,numb y) { return !(x==y); }
inline bool operator<(numb x,numb y) {
    if(isnan(x)||isnan(y)) return false;
    if(signbit(x)!=signbit(y)) return signbit(x) && (x||y);
    for(int i=top;i>=0;--i) if(x.v.data[i]!=y.v.data[i])
        return (x.v.data[i]<y.v.data[i])!=signbit(x);
    return false;
}
inline bool operator>(numb x,numb y){ return y<x; }
inline bool operator<=(numb x,numb y){ return !isnan(x)&&!isnan(y)&&!(y<x); }
inline bool operator>=(numb x,numb y){ return y<=x; }
inline numb min(numb x,numb y){ return x<y?x:y; }
inline numb max(numb x,numb y){ return x>y?x:y; }
inline numb fmin(numb x,numb y){ return isnan(y)?x:min(x,y); }
inline numb fmax(numb x,numb y){ return isnan(y)?x:max(x,y); }
inline numb fdim(numb x,numb y){ return x<=y?numb(0):x-y; }
inline numb hypot(numb x,numb y){ return wide_hypot(x.v,y.v); }
inline numb fma(numb x,numb y,numb z){ return wide_fma(x.v,y.v,z.v); }
inline numb ldexp(numb x,int e){ return wide_ldexp(x.v,e); }
inline numb frexp(numb x,int* e){ return wide_frexp(x.v,e); }
inline numb nextafter(numb x,numb y){ return wide_nextafter(x.v,y.v); }
#define UNARY(fn) extern "C" __device__ Raw wide_##fn(Raw); \
    inline numb fn(numb x){ return wide_##fn(x.v); }
UNARY(sqrt)
UNARY(round)
UNARY(rint)
UNARY(floor)
UNARY(ceil)
UNARY(trunc)
#undef UNARY
// Reduce to |x| < |y| without overflowing the quotient.
__device__ __noinline__ numb fmod(numb x,numb y) {
    if (!isfinite(x) || isnan(y) || !y) return NAN;
    numb r=fabs(x);
    y=fabs(y);
    while(r>=y) {
        int a,b;
        numb m=frexp(r,&a), n=frexp(y,&b);
        r-=ldexp(y,a-b-int(m<n));
    }
    return copysign(r,x);
}
inline numb remainder(numb x,numb y) {
    y=fabs(y);
    numb r=fmod(fabs(x),y+y);
    if (r>y+y/2) r-=y+y;
    else if(r>y/2) r-=y;
    return signbit(x)?-r:r;
}
#define UCUDA_NUMB_TYPE numb
