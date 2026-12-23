// One launch per stage is the grid-wide barrier between reads of neighbours.
// The input, including self-links, stays immutable for the entire stage.
extern "C" __global__ void network_run(
        const numb* start, const numb* current, numb* next, numb* sums,
        const numb* params, const int* offsets, const int* sources, const int* laws,
        const numb* weights, const numb* constants, int* failed, numb* samples,
        int nodes, long long offset, int step, int phase, int sample) {
    constexpr int n=AMOUNTOFX;
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=nodes) return;
    const auto base=(unsigned long long)i*n;
    const auto* a=params+(unsigned long long)i*NET_PARAMS;
    const auto* v=current+base;
    const numb h=constants[0], maximum=constants[1];
    // Keep the first error in (step, phase, input / local / bound) order.
    const int stamp=step*16+phase*4;
    numb t=numb(offset)*h;
    numb c[n]={};
    for(int e=offsets[i];e<offsets[i+1];++e) {
        const auto* u=current+(unsigned long long)sources[e]*n;
        const auto* b=params+(unsigned long long)sources[e]*NET_PARAMS;
        const numb w=weights[e];
        switch(laws[e]) {
            NET_LAWS
        }
    }

    numb X[n];
    for(int k=0;k<n;++k) {
#if NET_SCHEDULE == 1
        X[k]=v[k]+h*c[k];
#elif NET_SCHEDULE == 2
        if(!phase) next[base+k]=v[k]+h*c[k];
        else X[k]=(start[base+k]+v[k])/2+(h/2)*c[k];
#else
        X[k]=v[k];
#endif
    }
#if NET_SCHEDULE == 2
    if(!phase) return;
#elif NET_SCHEDULE == 3
    if(phase) t+=phase==3?h:h/2;
#endif
#if NET_SCHEDULE > 0
    for(int k=0;k<n;++k) if(!isfinite(X[k])) {
        atomicMin(failed,stamp);
        X[k]=numb{};
    }
#endif
    fixed_step(X,a,h,t);
    numb norm{};
    for(int k=0;k<n;++k) {
        const auto j=base+k;
        numb x=X[k];
        if(!isfinite(x) || (NET_SCHEDULE<0 && maximum && fabs(x)>maximum)) {
            atomicMin(failed,stamp+1);
#if NET_SCHEDULE < 0
            if(failed[1+i]>step) failed[1+i]=step;
#endif
        }
#if NET_SCHEDULE == 3
        const numb rate=x+c[k];
        if(!phase) sums[j]=rate;
        else sums[j]+=phase==3?rate:2*rate;
        if(phase!=3) {
            next[j]=start[j]+(phase==2?h:h/2)*rate;
            continue;
        }
        x=start[j]+(h/6)*sums[j];
#elif NET_SCHEDULE <= 0
        x+=h*c[k];
#endif
#if NET_SCHEDULE < 0
        norm+=fabs(x);
#else
        if(!isfinite(x) || (maximum && fabs(x)>maximum)) atomicMin(failed,stamp+2);
#endif
        next[j]=x;
        if(sample>=0) samples[(unsigned long long)sample*nodes*n+j]=x;
    }
#if NET_SCHEDULE < 0
    if(!isfinite(norm) || (maximum && norm>maximum)) {
        atomicMin(failed,stamp+2);
        if(failed[1+i]>step) failed[1+i]=step;
    }
#endif
}
