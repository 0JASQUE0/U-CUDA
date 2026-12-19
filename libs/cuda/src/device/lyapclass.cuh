#ifdef UCUDA_LYAPCLASS
namespace lyapclass {
// The ring is element-major across the trajectories of a launch: element e of slot s of
// trajectory idx is ring[(s*stride + e)*count + idx], so a warp writes and reads it coalesced.
// Q is kept only in point mode, where the CLVs are written out; angles need R alone.
// Statistics accumulate in the thread's own memory and are written by flush().
template<int N> struct Window {
    static constexpr int rsize = N*(N+1)/2;
    numb *ring, *rows, *gstats;
    numb stats[6*N];
    size_t count, idx;
    int length, burn, stride, qsize;
    numb threshold;
    numb rates[N][16], sums[N][2];

    __device__ numb& at(int slot, int e) { return ring[((size_t)slot*stride + e)*count + idx]; }

    __device__ void init(numb* memory, int idx_, int count_, int S, int B, numb angle, bool point) {
        length = S+B;
        burn = B;
        threshold = angle;
        count = count_;
        idx = idx_;
        qsize = point ? N*N : 0;
        stride = qsize + rsize;
        gstats = memory + (size_t)idx_*stats_size(N);
        ring = memory + (size_t)count_*stats_size(N);
        rows = point ? ring + (size_t)length*stride*count_ : nullptr;
        for (int p=0; p<N; ++p) {
            for (int j=0; j<6; ++j) stats[p*6+j] = 0;
            stats[p*6] = 2;
            stats[p*6+5] = 1e308;
            sums[p][0] = sums[p][1] = 0;
        }
    }

    // Must run on every exit after init: the host reads the statistics from gstats.
    __device__ void flush() {
        for (int i=0; i<6*N; ++i) gstats[i] = stats[i];
    }

    __device__ void sample_speed(int k, const numb* x, UCUDA_TP(numb time)
                                 const numb* values, numb h, bool map) {
        numb speed = nan("");
        if (!map) {
            numb next[N];
            for (int j=0; j<N; ++j) next[j] = x[j];
            calculateDiscreteModel(next, UCUDA_TA(time) values, h);
            numb norm2 = 0;
            for (int j=0; j<N; ++j) {
                numb dx = next[j]-x[j];
                norm2 += dx*dx;
            }
            speed = sqrt(norm2)/h;
            stats[speed_min] = k==0 ? speed : fmin(stats[speed_min],speed);
            stats[speed_sum] += speed;
        }
        if (rows) rows[(size_t)(k+1)*row_size(N)-1] = speed;
    }

    __device__ bool push(int k, int total, const numb* x, const numb* w, const numb* q,
                         const numb* diag, const numb* logd, numb eps, numb nt,
                         const volatile int* cancel) {
        const int slot = k%length;
        numb r[rsize];
        for (int i=0; i<qsize; ++i) at(slot,i) = q[i];
        numb volume = 0;
        constexpr int width = row_size(N);
        for (int j=0; j<N; ++j) {
            for (int i=0; i<j; ++i) {
                numb dot = 0;
                for (int l=0; l<N; ++l) dot += q[i*N+l]*w[j*N+l];
                r[tri(j)+i] = dot/eps;
            }
            numb d = diag[j]/eps;
            if (!(d>0 && d<1e308)) return false;
            r[tri(j)+j] = d;
            numb rate = logd[j]/nt;   // logd[j] = log(diag[j]/eps), shared with the LS sum
            if (rows && k<total-burn) {
                rows[(size_t)k*width+j] = x[j];
                rows[(size_t)k*width+N+j] = rate;
            }
            volume += rate;
            int p = j+1;
            if (p==N) break;
            numb* a = stats+6*p;
            a[5] = fmin(a[5],volume);
            a[2] += volume<=0;
            for (int h=0; h<2; ++h) {
                int span = h ? 16 : 4;
                if (k>=span) sums[p][h] -= rates[p][(k-span)%16];
                sums[p][h] += volume;
                if (k+1>=span) a[3+h] += sums[p][h]<=0;
            }
            rates[p][k%16] = volume;
        }
        for (int i=0; i<rsize; ++i) at(slot,qsize+i) = r[i];
        int samples = k+1-burn, step = length-burn;
        if (samples<=0 || (samples%step && k+1!=total)) return true;
        int first = ((samples-1)/step)*step;
        numb c[N*N], theta[N];
        seed<N>(c);
        for (int t=k; t>=first; --t) {
            // The flag is in mapped host memory: every read crosses PCIe. Once per 64 frames
            // is enough for Stop and made the whole classification about twice faster at NT=0.1.
            if (cancel && ((k-t)&63)==0 && *cancel) return false;
            numb f[N*N + rsize];
            const int ts = t%length;
            for (int i=0; i<qsize; ++i) f[i] = at(ts,i);
            for (int i=0; i<rsize; ++i) f[N*N+i] = at(ts,qsize+i);
            // Evaluate C_t before solving R_t C_(t-1) = C_t.
            if (t<samples) {
                // The forward basis Q starts random and needs about B blocks to converge
                // (vector_transient may be 0): the first B forward blocks give no angle statistics.
                const bool counted = t>=burn;
                const bool ok = angles<N>(c,theta);
                if (!ok && counted) return false;
                if (!ok) for (int j=0; j<N; ++j) theta[j] = nan("");
                if (counted) for (int p=1; p<N; ++p) {
                    stats[6*p] = fmin(stats[6*p],theta[p]);
                    stats[6*p+1] += theta[p]<threshold;
                }
                if (rows) {
                    numb* out = rows+(size_t)t*width+2*N;
                    out[0] = nan("");
                    for (int j=1; j<N; ++j) out[j] = theta[j];
                    for (int j=0; j<N; ++j) {
                        numb* v = out+N+j*N;
                        for (int i=0; i<N; ++i) {
                            v[i] = 0;
                            for (int l=0; l<=j; ++l) v[i] += f[l*N+i]*c[j*N+l];
                        }
                        if (!normalize(v,N)) return false;
                    }
                }
            }
            if (t>first && !backward<N>(f+N*N,c)) return false;
        }
        return true;
    }
};
}
#endif
