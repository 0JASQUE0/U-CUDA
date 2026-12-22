#ifdef BASIN_DIMS
extern "C" {
__device__ __constant__ unsigned long long basin_bytes = sizeof(BasinAccumulator);
}
#endif

// The absolute integer offset is shared across chunks so time-dependent
// equations are evaluated on the same grid as the native CPU integrator.
extern "C" __global__ void fixed_run(numb* seeds, int npar, long long offset,
        int samples, int stride,
#ifdef BASIN_DIMS
        int pitch,
#endif
        int begin, int end, numb* out, int* result,
#ifdef BASIN_DIMS
        BasinAccumulator* accumulators,
#endif
        int lanes) {
    const unsigned long long lane=blockIdx.x*blockDim.x+threadIdx.x;
    if(lane>=lanes || (begin && result[lane]==-2)) return;
    constexpr int n=AMOUNTOFX;
    auto* src=seeds+lane*(n+npar+3);
    const auto* a=src+n;
    const numb h=a[npar], maximum=a[npar+2];
    numb X[n];
    for(int k=0;k<n;++k) X[k]=src[k];
#ifdef BASIN_DIMS
    // The old two launches restart the step counter at the end of discard.
    // Keep that rounding order, even when a slice crosses the boundary.
    const int skip=int(offset);
    auto& basin=accumulators[lane];
    out+=lane*pitch;
    basin.attach(out,pitch);
    const numb dt=h*stride;
#else
    const int skip=0;
    const numb t=a[npar+1];
    out+=(lane*samples+begin/stride)*n;
    offset+=begin;
#endif
    int j=begin;
    while(j<end) {
        int next=j<skip ? skip : skip+((j-skip)/stride+1)*stride;
#ifdef BASIN_DIMS
        offset=j<skip ? j : j-skip;
        const numb t=j<skip ? numb{} : a[npar+1];
#endif
        for(;j<next && j<end;++j,++offset) {
            fixed_step(X,a,h,offset==0?t:t+numb(offset)*h);
            for(int k=0;k<n;++k)
                if(!isfinite(X[k]) || (maximum>0 && fabs(X[k])>maximum)) {
                    result[lane]=-2;
                    return;
                }
        }
#ifdef BASIN_DIMS
        if(j==next && j>skip) basin.sample(X,(j-skip)/stride-1,samples,dt);
#else
        if(j==next) for(int k=0;k<n;++k) *out++=X[k];
#endif
    }
    if(end<skip+samples*stride) for(int k=0;k<n;++k) src[k]=X[k];
#ifdef BASIN_DIMS
    else basin.finish(out);
#endif
    result[lane]=samples;
}
