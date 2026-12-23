// Isolated CUDA C++20 plug-in. Host and device exchange binary formats, never text or pointers in a job.
#include <bit>
#include <algorithm>
#include <type_traits>
#include <cstdio>
#include <stdexcept>
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <nvrtc.h>
#define TLFLOAT_NO_LIBSTDCXX
#include <tlfloat/tlfloat.hpp>

using Q = tlfloat::Quad;
using O = tlfloat::Octuple;
static_assert(sizeof(Q)==16 && sizeof(O)==32 && std::endian::native==std::endian::little);
static_assert(std::is_trivially_copyable_v<Q> && std::is_trivially_copyable_v<O>);

// Wide functions are kept out of line: expanding them repeatedly in RK4 bloats the cubin.
#define FN __device__ __noinline__
template<class T> FN T add(T a,T b){return a+b;}
template<class T> FN T sub(T a,T b){return a-b;}
template<class T> FN T mul(T a,T b){return a*b;}
template<class T> FN T divr(T a,T b){return a/b;}
template<class T> FN T root(T a){return sqrt(a);}
// Native controls use direct instructions, with the same expression order.
#define NATIVE(T) \
template<> __device__ __forceinline__ T add(T a,T b){return a+b;} \
template<> __device__ __forceinline__ T sub(T a,T b){return a-b;} \
template<> __device__ __forceinline__ T mul(T a,T b){return a*b;} \
template<> __device__ __forceinline__ T divr(T a,T b){return a/b;}
NATIVE(float)
NATIVE(double)
#undef NATIVE
template<class T> struct Vec { T e[3]; };
struct Task {
    int model, scheme, dims, steps, transient, output, vectors, interval;
    int ops[3][96];
};
// The original solve() wire format stays unchanged. Native jobs use a sixth
// seed (q), an absolute state bound in c[3], and explicit sampling options.
struct Sampling {
    int stride=1, column=-1, nfreq=0, classify=0, first=0, lle=0, combination=0;
};
template<class T> struct State {
    Vec<T> v[4];
    T t;
};

// Small postfix program, built only from the allowed arithmetic expressions.
template<class T> FN T eval(const int* code,const Vec<T>& v,T p,T t,const T* c,T second) {
    T s[16]; int i=0;
    for(int k=0;k<96;++k) {
        int op=code[k];
        if(!op) break;
        if(op==-1) s[i++]=second;
        else if(op==-2) s[i-1]=root(s[i-1]);
        else if(op==-3) { if(s[i-1]<T(0)) s[i-1]=sub(T(0),s[i-1]); }
        else if(op>=10) s[i++]=c[op-10];
        else if(op<=3) s[i++]=v.e[op-1];
        else if(op==4) s[i++]=p;
        else if(op==5) s[i++]=t;
        else {
            --i;
            T a=s[i-1],b=s[i];
            s[i-1]=op==6?add(a,b):op==7?sub(a,b):op==8?mul(a,b):divr(a,b);
        }
    }
    return s[0];
}

template<class T> FN Vec<T> rhs(const Task& q, Vec<T> v,T p,T t,const T* c,T second) {
    T x=v.e[0],y=v.e[1],z=v.e[2],zero=T(0),one=T(1);
    Vec<T> r={{zero,zero,zero}};
    switch(q.model) {
    case 0:
        r.e[0]=sub(zero,mul(p,x)); r.e[1]=sub(zero,mul(add(p,p),y)); break;
    case 1:
        r.e[0]=y; r.e[1]=sub(sub(x,mul(mul(x,x),x)),mul(p,y)); break;
    case 2:
        r.e[0]=mul(mul(p,x),sub(one,x)); break;
    case 3:
        r.e[0]=mul(T(10),sub(y,x)); r.e[1]=sub(mul(x,sub(p,z)),y);
        r.e[2]=sub(mul(x,y),mul(divr(T(8),T(3)),z)); break;
    case 4: case 8:
        for(int i=0;i<q.dims;++i) r.e[i]=eval(q.ops[i],v,p,t,c,second);
        break;
    case 5: { // a pair with diffusive coupling
        T d=mul(c[1],sub(y,x));
        r.e[0]=sub(d,mul(p,x)); r.e[1]=sub(sub(zero,d),mul(p,y));break;
    }
    case 6: { // two leaky neurons with softsign activation
        T ax=x<zero?sub(zero,x):x,ay=y<zero?sub(zero,y):y;
        r.e[0]=sub(mul(c[1],divr(y,add(one,ay))),mul(p,x));
        r.e[1]=sub(mul(c[1],divr(x,add(one,ax))),mul(p,y));break;
    }
    case 7: // z stores the imaginary coefficient. Complex test equation z'=(p+i*b)z
        r.e[0]=sub(mul(p,x),mul(z,y)); r.e[1]=add(mul(z,x),mul(p,y));break;
    }
    return r;
}

template<class T> FN Vec<T> shift(Vec<T> v,Vec<T> d,T s,int dims){
    for(int i=0;i<dims;++i) v.e[i]=add(v.e[i],mul(s,d.e[i]));
    return v;
}
// Fixed-step explicit RK table, rounded from rational coefficients by MPFR.
// Each row contains the stage time, then all weights up to the current stage.
template<class T> FN Vec<T> erk(const Task& q,Vec<T> v,T p,T t,T h,const T* c,T second){
    const T* row=c+(q.scheme==6?4:31);
    int stages=q.scheme==6?6:7;
    Vec<T> k[7],point=v;
    T time=t;
    for(int i=0;i<stages;++i) {
        k[i]=rhs(q,point,p,time,c,second);
        time=add(t,mul(h,*row++));
        Vec<T> sum={{T(0),T(0),T(0)}};
        for(int j=0;j<=i;++j){
            T a=*row++;
            if(a!=T(0))for(int l=0;l<q.dims;++l)
                sum.e[l]=add(sum.e[l],mul(a,k[j].e[l]));
        }
        point=shift(v,sum,h,q.dims);
    }
    return point;
}
template<class T> FN Vec<T> step(const Task& q,Vec<T> v,T p,T t,T h,const T* c,T second){
    if(q.scheme==5){
        for(int i=0;i<q.dims;++i)
            v.e[i]=add(v.e[i],mul(h,eval(q.ops[i],v,p,t,c,second)));
        return v;
    }
    if(q.scheme==6||q.scheme==7)return erk(q,v,p,t,h,c,second);
    auto a=rhs(q,v,p,t,c,second);
    if(q.scheme==3) return a;
    if(q.scheme==4) { // Semi-implicit Duffing step
        v.e[1]=add(v.e[1],mul(h,a.e[1]));
        v.e[0]=add(v.e[0],mul(h,v.e[1]));
        return v;
    }
    if(q.scheme==1) return shift(v,a,h,q.dims);
    T half=mul(h,T(0.5)), mid=add(t,half);
    auto b=rhs(q,shift(v,a,half,q.dims),p,mid,c,second);
    if(q.scheme==2) return shift(v,b,h,q.dims);
    auto d=rhs(q,shift(v,b,half,q.dims),p,mid,c,second);
    auto e=rhs(q,shift(v,d,h,q.dims),p,add(t,h),c,second);
    if(q.model==8) {
        // Match scheme_rk4. The lab historically groups its stages differently.
        T sixth=divr(T(1),T(6));
        for(int i=0;i<q.dims;++i){
            T s=add(a.e[i],add(b.e[i],b.e[i]));
            s=add(add(s,add(d.e[i],d.e[i])),e.e[i]);
            v.e[i]=add(v.e[i],mul(mul(h,s),sixth));
        }
        return v;
    }
    T sixth=divr(h,T(6));
    for(int i=0;i<q.dims;++i){
        T s=add(b.e[i],d.e[i]);
        v.e[i]=add(v.e[i],mul(sixth,add(add(a.e[i],e.e[i]),add(s,s))));
    }
    return v;
}
template<class T> FN T dot(Vec<T> a,Vec<T> b,int dims){
    T d=T(0);
    for(int i=0;i<dims;++i)d=add(d,mul(a.e[i],b.e[i]));
    return d;
}
template<class T> FN void gram(const Task& q,State<T>& st,T eps,T* norms){
    auto& x=st.v[0];
    for(int i=1;i<=q.vectors;++i){
        auto& u=st.v[i];
        for(int d=0;d<q.dims;++d) u.e[d]=sub(u.e[d],x.e[d]);
        for(int j=1;j<i;++j){
            auto& w=st.v[j];
            T proj=dot(u,w,q.dims);
            for(int d=0;d<q.dims;++d)u.e[d]=sub(u.e[d],mul(proj,w.e[d]));
        }
        T len=root(dot(u,u,q.dims));
        norms[i-1]=divr(len,eps);
        for(int d=0;d<q.dims;++d)u.e[d]=divr(u.e[d],len);
    }
    for(int i=1;i<=q.vectors;++i) st.v[i]=shift(x,st.v[i],eps,q.dims);
}

// Native LS uses classical Gram-Schmidt. Projections use the original
// vector and the prior unnormalised basis, as in ucudaGramSchmidtN.
template<class T> FN void native_basis(const Task& q,State<T>& st,T eps,T* norms) {
    auto& x=st.v[0];
    for(int i=1;i<=q.vectors;++i) {
        auto& u=st.v[i];
        if(norms)for(int d=0;d<q.dims;++d)u.e[d]=sub(u.e[d],x.e[d]);
        const auto initial=u;
        for(int j=1;j<i;++j){
            const auto& w=st.v[j];
            T proj=divr(dot(initial,w,q.dims),dot(w,w,q.dims));
            for(int d=0;d<q.dims;++d)u.e[d]=sub(u.e[d],mul(proj,w.e[d]));
        }
    }
    for(int i=1;i<=q.vectors;++i) {
        auto& u=st.v[i];
        T len=root(dot(u,u,q.dims));
        if(norms)norms[i-1]=divr(len,eps);
        for(int d=0;d<q.dims;++d)u.e[d]=divr(u.e[d],len);
        u=shift(x,u,eps,q.dims);
    }
}
template<class T> FN void native_directions(const Task& q,State<T>& st,T eps,int index,bool lle) {
    curandState_t rng;
    curand_init(1234567891ULL,static_cast<unsigned long long>(index),0,&rng);
    for(int i=1;i<=q.vectors;++i){
        auto& u=st.v[i];
        for(int d=0;d<q.dims;++d)u.e[d]=sub(T(curand_uniform(&rng)),T(0.5));
        T len=root(dot(u,u,q.dims));
        for(int d=0;d<q.dims;++d)u.e[d]=divr(u.e[d],len);
    }
    if(lle)st.v[1]=shift(st.v[0],st.v[1],eps,q.dims);
    else native_basis<T>(q,st,eps,nullptr);
}
template<class T> FN void native_lle(const Task& q,State<T>& st,T eps,T* norm) {
    const auto& x=st.v[0];
    auto& y=st.v[1];
    T inverse=divr(T(1),eps),sum=T(0);
    for(int d=0;d<q.dims;++d){
        T scaled=mul(inverse,sub(x.e[d],y.e[d]));
        sum=add(sum,mul(scaled,scaled));
    }
    *norm=root(sum);
    T scale=divr(T(1),*norm);
    for(int d=0;d<q.dims;++d)y.e[d]=sub(x.e[d],mul(sub(x.e[d],y.e[d]),scale));
}

template<class T> __global__ void evolve(const Task* task,int count,int start,int stop,
                const T* in,const T* c,State<T>* state,T* out,Sampling sampling,int* failed){
    int id=int(blockIdx.x*blockDim.x+threadIdx.x);
    if(id>=count)return;
    if(sampling.classify&&failed[id+1])return;
    const auto& q=*task;
    bool native=q.model==8;
    auto seed=in+size_t(id)*(native?6:5);
    T p=seed[3],h=seed[4],second=native?seed[5]:T(0);
    State<T> st{};
    if(!start) {
        st.t=T(0);
        for(int i=0;i<3;++i)st.v[0].e[i]=seed[i];
    } else st=state[id];
    for(int k=start;k<stop;++k){
        int obs=k-q.transient;
        if(obs>=0 && q.output==2 && obs%sampling.stride==0){
            size_t pos=(size_t(obs/sampling.stride)*count+id)*q.dims;
            for(int d=0;d<q.dims;++d)out[pos+d]=st.v[0].e[d];
        }
        if(native&&obs==0&&q.vectors)
            native_directions(q,st,c[0],sampling.first+id,sampling.lle!=0);
        if(!native&&obs==0) for(int j=1;j<=q.vectors;++j){
            st.v[j]=st.v[0];
            if(q.vectors==1 && q.dims>1 && q.model!=0) {
                T d=divr(c[0],root(T(q.dims)));
                for(int l=0;l<q.dims;++l) st.v[j].e[l]=add(st.v[j].e[l],d);
            } else {
                int axis=j-1;
                if(q.model==0 && q.vectors==1) {
                    // A coarse step can amplify the faster-decaying component.
                    // Select by the two discrete gains, not the continuous exponents.
                    if(p<T(0)) axis=1;
                    else if(mul(p,h)>T(0.5)) {
                        Vec<T> unit={{T(1),T(1),T(0)}};
                        auto gain=step(q,unit,p,st.t,h,c,second);
                        T a=gain.e[0], b=gain.e[1];
                        if((b<T(0)?sub(T(0),b):b)>(a<T(0)?sub(T(0),a):a)) axis=1;
                    }
                }
                st.v[j].e[axis]=add(st.v[j].e[axis],c[0]);
            }
        }
        if(native)st.t=mul(T(k),h);
        for(int j=0;j<=(obs<0?0:q.vectors);++j) st.v[j]=step(q,st.v[j],p,st.t,h,c,second);
        if(native){
            T norm=T(0);
            for(int d=0;d<q.dims;++d){
                T x=st.v[0].e[d];
                norm=add(norm,x<T(0)?sub(T(0),x):x);
            }
            if(isnan(norm)||isinf(norm)||(c[3]>T(0)&&norm>c[3])){
                if(sampling.classify){
                    // mark only this trajectory. Its consumer assigns the
                    // unbound/error status before attempting any reduction.
                    failed[id+1]=1;
                    out[size_t(id)*q.dims]=divr(T(0),T(0));
                }else atomicExch(failed,1);
                return;
            }
        }
        if(!native)st.t=add(st.t,h);
        if(obs<0)continue;
        if(q.vectors) {
            if((obs+1)%q.interval==0||obs+1==q.steps){
                T* ratios=out+(size_t(obs/q.interval)*count+id)*q.vectors;
                if(!native)gram(q,st,c[0],ratios);
                else if(sampling.lle)native_lle(q,st,c[0],ratios);
                else native_basis(q,st,c[0],ratios);
            }
        } else if(q.output==1?(obs+1)%sampling.stride==0:q.output==0&&obs+1==q.steps) {
            int row=q.output?(obs+1)/sampling.stride-1:0;
            auto pos=size_t(row)*count+id;
            if(sampling.combination){
                auto& v=st.v[0];
                T x=v.e[0];
                for(int d=1;d<q.dims;++d)x=add(x,mul(c[sampling.combination+d-1],v.e[d]));
                out[pos]=x;
            }else if(sampling.column>=0)out[pos]=st.v[0].e[sampling.column];
            else for(int d=0;d<q.dims;++d)out[pos*q.dims+d]=st.v[0].e[d];
        }
    }
    if(stop<q.steps+q.transient)state[id]=st;
}

// Each block restarts the phase using MPFR coefficients in the selected
// format. Amplitudes retain the positive sine convention of cpu_dft_block.
constexpr int kReset=1000;
template<class T> __global__ void spectrum(int count,int samples,int nf,int begin,
                const T* data,const T* window,const T* phase,T* output) {
    int id=int(blockIdx.x*blockDim.x+threadIdx.x);
    if(id>=nf*count)return;
    int f=id/count, i=id%count;
    T dc=phase[2*f],ds=phase[2*f+1];
    size_t off=2*(size_t(begin/kReset)*nf+f);
    T c=begin?phase[off]:T(1),s=begin?phase[off+1]:T(0);
    T a=begin?output[2*id]:T(0),b=begin?output[2*id+1]:T(0);
    int end=min(samples,begin+kReset);
    for(int k=begin;k<end;++k){
        T w=mul(data[size_t(k)*count+i],window[k]);
        a=add(a,mul(w,c)); b=add(b,mul(w,s));
        T next=sub(mul(c,dc),mul(s,ds));
        s=add(mul(s,dc),mul(c,ds)); c=next;
    }
    if(end==samples){a=divr(a,T(samples));b=divr(b,T(samples));}
    output[2*id]=a;
    output[2*id+1]=b;
}

static void check(cudaError_t s){
    if(s!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(s));
}
template<class T> struct Buf {
    T* ptr=nullptr;
    explicit Buf(size_t n) { check(cudaMalloc(&ptr,n*sizeof(T))); }
    Buf(const Buf&)=delete;
    ~Buf(){if(ptr)cudaFree(ptr);}
};
struct Event {
    cudaEvent_t e{};
    Event(){check(cudaEventCreate(&e));}
    ~Event(){cudaEventDestroy(e);}
};
using Progress=int(*)(int);
template<class T> void run(const Task& q,int n,const void* seeds,const void* coeff,int nc,
                            void* output,size_t length,Progress progress,double& elapsed,Sampling sampling) {
    const int samples=q.output==2?1+(q.steps-1)/sampling.stride:q.steps/sampling.stride,nf=sampling.nfreq;
    const int columns=sampling.column<0?q.dims:1;
    size_t cells=size_t(n)*(q.vectors?q.vectors*((q.steps+q.interval-1)/q.interval):
                                     columns*(q.output?samples:1));
    if(length!=(nf?size_t(n)*nf*2:cells)*sizeof(T))throw std::runtime_error("output size mismatch");
    const size_t inputs=size_t(n)*(q.model==8?6:5);
    Buf<T> in(inputs),c(nc),out(cells);
    Buf<Task> task(1);
    Buf<State<T>> state(n);
    Buf<int> failed(n+1);
    check(cudaMemset(failed.ptr,0,sizeof(int)*(n+1)));
    if(sampling.classify)check(cudaMemset(out.ptr,0,cells*sizeof(T)));
    check(cudaMemcpy(task.ptr,&q,sizeof(q),cudaMemcpyHostToDevice));
    check(cudaMemcpy(in.ptr,seeds,inputs*sizeof(T),cudaMemcpyHostToDevice));
    check(cudaMemcpy(c.ptr,coeff,nc*sizeof(T),cudaMemcpyHostToDevice));
    Event a,b;
    int total=q.steps+q.transient;
    int chunk=sizeof(T)==32?128:512;
    if(q.vectors)chunk/=4;
    if(q.model==4||q.model==8)chunk/=4;
    elapsed=0;
    for(int k=0;k<total;k+=chunk){
        int end=std::min(total,k+chunk);
        if(progress && !progress(int(1LL*k*(nf?50:100)/total)))throw std::runtime_error("Cancelled");
        check(cudaEventRecord(a.e));
        evolve<T><<<(n+63)/64,64>>>(task.ptr,n,k,end,in.ptr,c.ptr,state.ptr,out.ptr,sampling,failed.ptr);
        check(cudaGetLastError());
        check(cudaEventRecord(b.e));
        check(cudaEventSynchronize(b.e));
        float ms=0;
        check(cudaEventElapsedTime(&ms,a.e,b.e));
        elapsed+=ms;
        if(q.model==8&&!sampling.classify) {
            int bad=0;
            check(cudaMemcpy(&bad,failed.ptr,sizeof(int),cudaMemcpyDeviceToHost));
            if(bad)throw std::runtime_error("Trajectory exceeded maximum or produced a nonfinite state");
        }
    }
    if(nf){
        Buf<T> result(size_t(n)*nf*2);
        const T* phase=c.ptr+nc-2*nf*((samples+kReset-1)/kReset);
        for(int k=0;k<samples;k+=kReset){
            if(progress && !progress(50+k*50/samples))throw std::runtime_error("Cancelled");
            check(cudaEventRecord(a.e));
            spectrum<T><<<(n*nf+63)/64,64>>>(n,samples,nf,k,out.ptr,phase-samples,phase,result.ptr);
            check(cudaGetLastError());
            check(cudaEventRecord(b.e));
            check(cudaEventSynchronize(b.e));
            float ms=0;
            check(cudaEventElapsedTime(&ms,a.e,b.e));
            elapsed+=ms;
        }
        check(cudaMemcpy(output,result.ptr,length,cudaMemcpyDeviceToHost));
    }else check(cudaMemcpy(output,out.ptr,length,cudaMemcpyDeviceToHost));
}
#define API extern "C" __declspec(dllexport)
API int probe(char* text,int size) {
    int major=0,minor=0,driver=0,rt=0,device=0;
    cudaDeviceProp p{};
    if(nvrtcVersion(&major,&minor)!=NVRTC_SUCCESS || cudaGetDevice(&device)!=cudaSuccess ||
       cudaGetDeviceProperties(&p,device)!=cudaSuccess || cudaRuntimeGetVersion(&rt)!=cudaSuccess ||
       cudaDriverGetVersion(&driver)!=cudaSuccess)return -1;
    std::snprintf(text,size,"%s; sm_%d%d; MSVC %d; NVCC %d.%d.%d; NVRTC %d.%d; CUDART %d; driver API %d",
        p.name,p.major,p.minor,_MSC_FULL_VER,__CUDACC_VER_MAJOR__,__CUDACC_VER_MINOR__,__CUDACC_VER_BUILD__,
        major,minor,rt,driver);
    return major==13 && minor==5 && rt==13050 && _MSC_VER>=1950 &&
        __CUDACC_VER_MAJOR__==13 && __CUDACC_VER_MINOR__==5 && __CUDACC_VER_BUILD__==79 ? 0:-2;
}
static int solve_task(int bits,const Task* task,int n,const void* seeds,const void* coeff,int nc,
              void* output,size_t length,Progress progress,double* elapsed,char* error,int cap,const Sampling* opt) {
    try {
        const auto& q=*task;
        const Sampling sampling=opt?*opt:Sampling{};
        const int limit=opt?16777216:65536;
        if(n<1||n>1048576||q.dims<1||q.dims>3||q.steps<1||q.steps>limit||
           q.transient<0||q.transient>limit||q.interval<1||q.interval>limit||
           q.vectors<0||q.vectors>q.dims||q.output<0||q.output>(opt?2:1)||nc<(opt?4:3)||
           (opt?q.model!=8:q.model==8)||sampling.stride<1||(q.output!=2&&sampling.stride>q.steps)||
           q.scheme<0||q.scheme>(opt?7:4)||(opt&&q.scheme==4)||(q.scheme>=6&&nc<66)||
           sampling.column<-1||sampling.column>=q.dims||(q.output==2&&sampling.column!=-1)||
           (sampling.classify&&(sampling.column!=-1||q.vectors||q.output!=1))||
           sampling.first<0||sampling.first>8388608||(sampling.lle&&q.vectors!=1)||
           (sampling.combination&&(sampling.column<0||sampling.combination<4||sampling.combination>nc-2)))
            throw std::invalid_argument("Invalid GPU dimensions");
        int samples=q.steps/sampling.stride,nf=sampling.nfreq;
        if(nf<0 || (nf&&(size_t(nf)*n>8388608 || sampling.column<0 || q.output!=1 || q.vectors ||
            samples+2LL*nf*((samples+kReset-1)/kReset)+4>nc)))
            throw std::invalid_argument("Invalid DFT dimensions");
        for(int i=0;(q.model==4||q.model==8)&&i<q.dims;++i){
            int depth=0;
            for(int op:q.ops[i]){
                if(!op) break;
                if(op<(opt?-3:1)||op>=10+nc)throw std::invalid_argument("Bad opcode");
                if(op==-2||op==-3){if(depth<1)throw std::invalid_argument("Stack underflow");}
                else if(op>=6&&op<=9){ if(--depth<1)throw std::invalid_argument("Stack underflow"); }
                else if(++depth>16)throw std::invalid_argument("Stack overflow");
            }
            if(depth!=1)throw std::invalid_argument("Bad equation");
        }
#define RUN(T) run<T>(q,n,seeds,coeff,nc,output,length,progress,*elapsed,sampling)
        switch(bits){
            case 32: RUN(float); break;
            case 64: RUN(double); break;
            case 128: RUN(Q); break;
            case 256: RUN(O); break;
            default: throw std::invalid_argument("Invalid precision");
        }
#undef RUN
        return 0;
    } catch(const std::exception& e){std::snprintf(error,cap,"%s",e.what());return 1;}
}
API int solve(int bits,const Task* task,int n,const void* seeds,const void* coeff,int nc,
              void* output,size_t length,Progress progress,double* elapsed,char* error,int cap) {
    return solve_task(bits,task,n,seeds,coeff,nc,output,length,progress,elapsed,error,cap,nullptr);
}
API int solve_native_v2(int bits,const Task* task,int n,const void* seeds,const void* coeff,int nc,
              void* output,size_t length,Progress progress,double* elapsed,char* error,int cap,const Sampling* opt) {
    return solve_task(bits,task,n,seeds,coeff,nc,output,length,progress,elapsed,error,cap,opt);
}
