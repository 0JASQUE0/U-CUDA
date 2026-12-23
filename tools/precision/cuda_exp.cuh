// Range reduction and Horner evaluation in the selected format. The host
// supplies rounded factorial reciprocals, odd reciprocals and split log(2).
__device__ __noinline__ numb expm1_small(numb x) {
    numb r=inv_fact[EXP_TERMS-1];
    for(int k=EXP_TERMS-2;k>=0;--k) r=fma(x,r,inv_fact[k]);
    return r*x;
}
__device__ __noinline__ numb exp(numb x) {
    if(isnan(x)) return x;
    if(x>KRS_EMAX) return INFINITY;
    if(x<KRS_EMIN) return 0;
    numb n=round(x/log_two);
    numb r=fma(-n,log_two,x)-n*log_two_tail;
    return ldexp(1+expm1_small(r),(int)n);
}
inline numb expm1(numb x) { return fabs(x)<1?expm1_small(x):exp(x)-1; }
inline numb exp2(numb x) {
    if(!isfinite(x)||x>KRS_EMAX||x<KRS_EMIN) return exp(x);
    numb n=round(x);
    return ldexp(exp((x-n)*log_two),(int)n);
}
inline numb exp10(numb x) { return exp(x*log_ten); }
__device__ __noinline__ numb log_ratio(numb z) {
    const numb z2=z*z;
    numb r=inv_odd[LOG_TERMS-1];
    for(int k=LOG_TERMS-2;k>=0;--k) r=fma(z2,r,inv_odd[k]);
    return (z+z)*r;
}
__device__ __noinline__ numb log(numb x) {
    if(x<0) return NAN;
    if(!x) return -INFINITY;
    if(!isfinite(x)) return x;
    int e;
    numb m=frexp(x,&e);
    if(m<from_text("0.707106781186547524400844362104849039284835937688474036588339868995366239231054")) {
        --e; m+=m;
    }
    return fma(numb(e),log_two,log_ratio((m-1)/(m+1))+e*log_two_tail);
}
inline numb log2(numb x) { return log(x)/log_two; }
inline numb log10(numb x) { return log(x)/log_ten; }
inline numb log1p(numb x) { return fabs(x)<from_text("0.25") ? log_ratio(x/(2+x)) : log(1+x); }
__device__ __noinline__ numb pow(numb x,numb y) {
    if(!y||x==1) return 1;
    if(y==from_text("0.5")) return sqrt(x);
    if(y==from_text("1.5")) return x*sqrt(x);
    if(fabs(y)<2147483647 && y==trunc(y)) {
        int n=(int)fabs(y);
        numb p=1;
        if(y<0) x=1/x;
        while(n) { if(n&1) p*=x; n>>=1; if(n) x*=x; }
        return p;
    }
    if(!x) return y<0?numb(INFINITY):numb(0);
    if(x<0 && trunc(y)!=y) return NAN;
    numb r=exp(y*log(fabs(x)));
    return x<0 && fmod(y,2)!=0 ? -r:r;
}
inline numb cbrt(numb x) {
    if(!isfinite(x)||!x) return x;
    numb y=exp(log(fabs(x))/3);
    return copysign((2*y+fabs(x)/(y*y))/3,x);
}
