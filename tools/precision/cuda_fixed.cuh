// The absolute integer offset is shared across chunks so time-dependent
// equations are evaluated on the same grid as the native CPU integrator.
extern "C" __global__ void fixed_run(numb* seeds, int npar, long long offset,
        int samples, int stride, int begin, int end, numb* out, int* result, int lanes) {
    const unsigned long long lane=blockIdx.x*blockDim.x+threadIdx.x;
    if(lane>=lanes || (begin && result[lane]==-2)) return;
    constexpr int n=AMOUNTOFX;
    auto* src=seeds+lane*(n+npar+3);
    const auto* a=src+n;
    const numb h=a[npar], t=a[npar+1], maximum=a[npar+2];
    numb X[n];
    for(int k=0;k<n;++k) X[k]=src[k];
    out+=(lane*samples+begin/stride)*n;
    offset+=begin;
    int j=begin;
    while(j<end) {
        int next=(j/stride+1)*stride;
        for(;j<next && j<end;++j,++offset) {
            fixed_step(X,a,h,offset==0?t:t+numb(offset)*h);
            for(int k=0;k<n;++k)
                if(!isfinite(X[k]) || (maximum>0 && fabs(X[k])>maximum)) {
                    result[lane]=-2;
                    return;
                }
        }
        if(j==next) for(int k=0;k<n;++k) *out++=X[k];
    }
    if(end<samples*stride) for(int k=0;k<n;++k) src[k]=X[k];
    result[lane]=samples;
}
