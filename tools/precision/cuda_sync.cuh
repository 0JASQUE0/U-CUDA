// One independent observation window per lane. Grid windows are built once
// on device. On the attractor adjacent lanes share an immutable master path.
namespace sync_detail {
constexpr int N=AMOUNTOFX;

inline numb error2(const numb* x,const numb* y,int component) {
    numb sum{};
    for(int j=0;j<N;++j) if(component<0 || j==component) {
        numb e=x[j]-y[j];
        sum+=e*e;
    }
    return sum;
}

__device__ __noinline__ bool advance(numb* state,const numb* a,int np,long long step,
        bool back=false,const numb* ref=nullptr,int obs=-1,numb* pid=nullptr,bool reset=false) {
    numb h=a[np], bound=a[np+1], next[N];
    for(int j=0;j<N;++j) next[j]=state[j];
    fixed_step(next,a,back?-h:h,h*numb(step));
    const numb* k=a+np+3+int(back)*N;
    for(int j=0;j<N;++j) {
        if(!isfinite(next[j]) || (bound>0 && fabs(next[j])>bound)) return false;
        if(ref) {
            numb e=ref[j]-state[j];
            numb ctrl=k[j]*(obs<0?e:ref[obs]-state[obs]);
            if(pid) {
                if(reset) { pid[j]=numb{}; pid[N+j]=e; }
                pid[j]+=h*e;
                ctrl+=k[2*N+j]*pid[j];
                ctrl+=k[4*N+j]*((e-pid[N+j])/h);
                pid[N+j]=e;
            }
            next[j]+=h*ctrl;
            if(!isfinite(next[j]) || (bound>0 && fabs(next[j])>bound)) return false;
        }
    }
    for(int j=0;j<N;++j) state[j]=next[j];
    return true;
}
}

extern "C" __global__ void wide_sync(const numb* a,int np,int length,int cycles,
        int skip,int slave_skip,int stride,long long base,int shift,int bidir,
        int pid,int obs,int estimator,int component,int begin,int end,
        numb* out,int* status,numb* work,int lanes) {
    using namespace sync_detail;
    const int lane=blockDim.x*blockIdx.x+threadIdx.x;
    if(lane>=lanes || (begin && status[lane]!=0)) return;
    const bool grid=stride==0;
    const int span=length-1, warm=grid?skip+slave_skip:0;
    const int first=grid?warm+span:0;
    const long long start=base+(long long)lane*stride;
    const numb* inputs=a+np+3+6*N;
    const numb* seed=inputs+3*N*lane;
    numb* m=work+(long long)lane*N*(6+(grid?length:0));
    numb* s=m+N;
    numb* window=m+6*N;
    const numb* refs=grid?window:inputs+(3LL*lanes+(long long)lane*stride)*N;
    const numb threshold=a[np+2];
    out+=lane*2;
    if(!begin) {
        out[0]=out[1]=numb{};
        for(int j=0;j<N;++j) { m[j]=grid?seed[j]:refs[j]; s[j]=seed[N+j]; }
    }
    status[lane]=-2; // Early exit from a divergent step.
    for(int k=begin;k<end;++k) {
        if(k<warm) {
            if(!advance(k<skip?m:s,a,np,k<skip?k:k-skip)) return;
            continue;
        }
        if(k==warm) {
            for(int j=0;j<N;++j) {
                if(shift==1) s[j]=m[j]+seed[2*N+j];
                if(shift==2) m[j]=s[j]+seed[2*N+j];
                if(grid) window[j]=m[j];
            }
            if(estimator>=4) out[1]=error2(m,s,component);
        }
        if(k<first) {
            numb* next=window+(k-warm+1)*N;
            for(int j=0;j<N;++j) next[j]=next[j-N];
            if(!advance(next,a,np,start+k-warm)) return;
            continue;
        }
        int pass=(k-first)/span, i=(k-first)%span;
        bool back=pass%2;
        int index=back?span-i:i;
        const numb* ref=bidir?m:refs+index*N;
        if(!back) {
            if(estimator==0 && pass/2==cycles-1) out[0]+=error2(ref,s,component);
            if((estimator==1 || estimator==2) && i==span-1) out[0]=error2(ref,s,component);
            if(estimator==3 && sqrt(error2(ref,s,component))<=threshold) {
                out[0]=numb(i+1)*a[np]; status[lane]=1; return;
            }
        }
        numb old[N];
        if(bidir) for(int j=0;j<N;++j) old[j]=s[j];
        if(!advance(s,a,np,start+index,back,ref,obs,pid?m+2*N:nullptr,!i)) return;
        if(bidir && !advance(m,a,np,start+index,back,old,obs,pid?m+4*N:nullptr,!i)) return;
        if(estimator==1 && !back && i==span-1 && sqrt(out[0])<=threshold) {
            out[0]=numb(pass/2+1); status[lane]=1; return;
        }
    }
    if(end==first+2*cycles*span) {
        if(estimator==1) out[0]=numb(cycles);
        if(estimator==3) out[0]=numb(length)*a[np];
        if(estimator>=4) out[0]=error2(bidir?m:refs,s,component);
    }
    status[lane]=0;
}
