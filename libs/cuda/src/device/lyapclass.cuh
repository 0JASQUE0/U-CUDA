#ifdef UCUDA_LYAPCLASS
namespace lyapclass {
template<int N> struct Window {
    static constexpr int stride = frame_size(N);
    numb *ring, *rows, *stats;
    int length, burn;
    numb threshold;
    numb rates[N][16], sums[N][2];

    __device__ void init(numb* memory, int idx, int count, int S, int B, numb angle, bool point) {
        length = S+B;
        burn = B;
        threshold = angle;
        stats = memory + (size_t)idx*stats_size(N);
        ring = memory + (size_t)count*stats_size(N) + (size_t)idx*length*stride;
        rows = point ? ring + (size_t)length*stride : nullptr;
        for (int p=0; p<N; ++p) {
            for (int j=0; j<6; ++j) stats[p*6+j] = 0;
            stats[p*6] = 2;
            stats[p*6+5] = 1e308;
            sums[p][0] = sums[p][1] = 0;
        }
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
                         const numb* diag, numb eps, numb nt, const volatile int* cancel) {
        numb* frame = ring + (size_t)(k%length)*stride;
        numb* r = frame + N*N;
        for (int i=0; i<N*N; ++i) frame[i] = q[i];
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
            numb rate = log(d)/nt;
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
        int samples = k+1-burn, step = length-burn;
        if (samples<=0 || (samples%step && k+1!=total)) return true;
        int first = ((samples-1)/step)*step;
        numb c[N*N], theta[N];
        seed<N>(c);
        for (int t=k; t>=first; --t) {
            if (cancel && *cancel) return false;
            const numb* f = ring + (size_t)(t%length)*stride;
            // Evaluate C_t before solving R_t C_(t-1) = C_t.
            if (t<samples) {
                if (!angles<N>(c,theta)) return false;
                for (int p=1; p<N; ++p) {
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
