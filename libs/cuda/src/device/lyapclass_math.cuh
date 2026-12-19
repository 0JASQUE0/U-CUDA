// Column-major CLVs and packed upper triangles. Also exercised by the CPU test.
namespace lyapclass {
#ifdef __CUDACC__
#define LC_FN __host__ __device__ inline
#else
#define LC_FN inline
#endif
LC_FN int tri(int j) { return j*(j+1)/2; }

// Scaled by the largest component: squares of 1e-170 or 1e+170 must not under- or overflow.
LC_FN bool normalize(numb* a, int n) {
    numb m = 0;
    for (int i=0; i<n; ++i) {
        const numb v = fabs(a[i]);
        if (!(v<=1e308)) return false;   // inf or NaN
        if (v>m) m = v;
    }
    if (!(m>0)) return false;
    numb d = 0;
    for (int i=0; i<n; ++i) { a[i] /= m; d += a[i]*a[i]; }
    d = sqrt(d);
    for (int i=0; i<n; ++i) a[i] /= d;
    return true;
}

template<int N> LC_FN void seed(numb* c) {
    unsigned state = 12345;
    for (int j=0; j<N; ++j) {
        for (int i=0; i<N; ++i) {
            state = state*1664525u + 1013904223u;
            c[j*N+i] = i>j ? 0 : i==j ? 1 : (state>>8)/16777216.0 - 0.5;
        }
        normalize(c+j*N,N);
    }
}

template<int N> LC_FN bool backward(const numb* r, numb* c) {
    for (int j=0; j<N; ++j) {
        numb* v = c+j*N;
        for (int i=j; i>=0; --i) {
            for (int k=i+1; k<=j; ++k) v[i] -= r[tri(k)+i]*v[k];
            v[i] /= r[tri(i)+i];
        }
        if (!normalize(v,j+1)) return false;
    }
    return true;
}

// Q is an isometry. Work in Q coordinates, where the leading subspace
// consists of the first p coordinate axes. Extend the tail basis in reverse.
template<int N> LC_FN bool angles(const numb* c, numb* theta) {
    numb b[N*N];
    for (int p=N-1; p>0; --p) {
        numb* v = b+p*N;
        for (int i=0; i<N; ++i) v[i] = c[p*N+i];
        for (int pass=0; pass<2; ++pass)
            for (int j=p+1; j<N; ++j) {
                numb d = 0;
                for (int i=0; i<N; ++i) d += v[i]*b[j*N+i];
                for (int i=0; i<N; ++i) v[i] -= d*b[j*N+i];
            }
        // The unit CLV lies (numerically) in the span of the later ones: the tail basis is
        // rank-deficient and the angle is unknown. Do not report it as zero.
        numb rest = 0;
        for (int i=0; i<N; ++i) rest = fmax(rest,fabs(v[i]));
        if (!(rest>1e-12) || !normalize(v,N)) return false;
        // Smaller Gram matrix of the top p rows of the tail basis.
        const int m = p<N-p ? p : N-p;
        numb g[N*N];
        for (int i=0; i<m; ++i)
            for (int j=i; j<m; ++j) {
                numb d = 0;
                if (m==p) {
                    for (int k=p; k<N; ++k) d += b[k*N+i]*b[k*N+j];
                } else {
                    for (int k=0; k<p; ++k) d += b[(p+i)*N+k]*b[(p+j)*N+k];
                }
                g[i*N+j] = g[j*N+i] = d;
            }
        // Symmetric Jacobi. For a line versus a subspace m=1.
        for (int sweep=0; m>1 && sweep<24; ++sweep) {
            bool done = true;
            for (int i=0; i<m; ++i)
                for (int j=i+1; j<m; ++j) {
                    numb a = g[i*N+j];
                    if (fabs(a)<1e-16) continue;
                    done = false;
                    numb t = (g[j*N+j]-g[i*N+i])/(2*a);
                    t = copysign(1.0,t)/(fabs(t)+sqrt(1+t*t));
                    numb u = 1/sqrt(1+t*t);
                    g[i*N+i] -= t*a;
                    g[j*N+j] += t*a;
                    g[i*N+j] = g[j*N+i] = 0;
                    for (int k=0; k<m; ++k) if (k!=i && k!=j) {
                        numb x = g[k*N+i], y = g[k*N+j];
                        g[k*N+i] = g[i*N+k] = u*(x-t*y);
                        g[k*N+j] = g[j*N+k] = u*(y+t*x);
                    }
                }
            if (done) break;
        }
        numb d = 0;
        for (int i=0; i<m; ++i) d = fmax(d,g[i*N+i]);
        theta[p] = acos(sqrt(fmin(1.0,d)));
    }
    return true;
}
#undef LC_FN
}
