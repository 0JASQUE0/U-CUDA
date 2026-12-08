// Back-and-forth observer map for Lorenz on GPU.
// One thread = (window position, slave start, method). method 0: EKF (Riccati gain), 1: constant K.
// Same scheme as analog_obs.py: RK4 step h, master samples on h/2 grid, P carried across passes,
// error checked at t=0 after each backward pass.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <string>
#include <algorithm>

#define S_ 10.0
#define R_ 28.0
#define B_ (8.0/3.0)

struct Cfg { int n; int obs; double Q; double r; double h; double P0; int npass; double tol; int mirror; };

__host__ __device__ inline void lor(const double* X, double* d) {
    d[0] = S_*(X[1]-X[0]); d[1] = X[0]*(R_-X[2])-X[1]; d[2] = X[0]*X[1]-B_*X[2];
}

__device__ inline void rhs(const double* X, const double* P, double m, double sgn, const Cfg& c,
                           bool ric, const double* K, double* dX, double* dP) {
    lor(X, dX);
    double e = m - X[c.obs];
    if (ric) {
        double J[9] = {-S_, S_, 0, R_-X[2], -1, -X[0], X[1], X[0], -B_};
        for (int i = 0; i < 9; ++i) J[i] *= sgn;
        for (int i = 0; i < 3; ++i) dX[i] = sgn*dX[i] + P[i*3+c.obs]/c.r*e;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                double s = 0;
                for (int k = 0; k < 3; ++k) s += J[i*3+k]*P[k*3+j] + P[i*3+k]*J[j*3+k];
                s -= P[i*3+c.obs]*P[c.obs*3+j]/c.r;
                if (i == j) s += c.Q;
                dP[i*3+j] = s;
            }
    } else {
        for (int i = 0; i < 3; ++i) dX[i] = sgn*dX[i] + K[i]*e;
    }
}

__device__ inline double clampx(double v) { if (!isfinite(v)) return 1e3; return fmin(1e3, fmax(-1e3, v)); }

// one pass; returns false if P blew up
__device__ bool pass(double* X, double* P, const double* ob, int dir, const Cfg& c, bool ric, const double* K,
                     double* ksum) {
    const int n = c.n; const double h = c.h; const double sgn = dir > 0 ? 1.0 : -1.0;
    for (int i = 0; i < n; ++i) {
        double m0, m1, m2;
        if (dir > 0) { m0 = ob[(2*i)*3+c.obs]; m1 = ob[(2*i+1)*3+c.obs]; m2 = ob[(2*i+2)*3+c.obs]; }
        else { m0 = ob[(2*n-2*i)*3+c.obs]; m1 = ob[(2*n-2*i-1)*3+c.obs]; m2 = ob[(2*n-2*i-2)*3+c.obs]; }
        double a1[3], a2[3], a3[3], a4[3], b1[9], b2[9], b3[9], b4[9], Xt[3], Pt[9];
        rhs(X, P, m0, sgn, c, ric, K, a1, b1);
        if (ksum && ric) for (int j = 0; j < 3; ++j) ksum[j] += P[j*3+c.obs]/c.r;
        for (int j = 0; j < 3; ++j) Xt[j] = X[j] + h/2*a1[j];
        if (ric) for (int j = 0; j < 9; ++j) Pt[j] = P[j] + h/2*b1[j];
        rhs(Xt, Pt, m1, sgn, c, ric, K, a2, b2);
        for (int j = 0; j < 3; ++j) Xt[j] = X[j] + h/2*a2[j];
        if (ric) for (int j = 0; j < 9; ++j) Pt[j] = P[j] + h/2*b2[j];
        rhs(Xt, Pt, m1, sgn, c, ric, K, a3, b3);
        for (int j = 0; j < 3; ++j) Xt[j] = X[j] + h*a3[j];
        if (ric) for (int j = 0; j < 9; ++j) Pt[j] = P[j] + h*b3[j];
        rhs(Xt, Pt, m2, sgn, c, ric, K, a4, b4);
        for (int j = 0; j < 3; ++j) X[j] = clampx(X[j] + h/6*(a1[j]+2*a2[j]+2*a3[j]+a4[j]));
        if (ric) {
            for (int j = 0; j < 9; ++j) P[j] = P[j] + h/6*(b1[j]+2*b2[j]+2*b3[j]+b4[j]);
            for (int a = 0; a < 3; ++a) for (int b = a+1; b < 3; ++b) { double s = 0.5*(P[a*3+b]+P[b*3+a]); P[a*3+b] = s; P[b*3+a] = s; }
            for (int j = 0; j < 9; ++j) if (!isfinite(P[j])) return false;
        }
    }
    return true;
}

__device__ double err0(const double* X, const double* x0, int mirror) {
    double e = sqrt((X[0]-x0[0])*(X[0]-x0[0]) + (X[1]-x0[1])*(X[1]-x0[1]) + (X[2]-x0[2])*(X[2]-x0[2]));
    if (mirror) {
        double em = sqrt((X[0]+x0[0])*(X[0]+x0[0]) + (X[1]+x0[1])*(X[1]+x0[1]) + (X[2]-x0[2])*(X[2]-x0[2]));
        e = fmin(e, em);
    }
    return e;
}

__global__ void kWindows(const double* x0s, double* obs, int npos, int n, double h) {
    int p = blockIdx.x*blockDim.x + threadIdx.x; if (p >= npos) return;
    double X[3] = {x0s[p*3], x0s[p*3+1], x0s[p*3+2]};
    double* o = obs + (size_t)p*(2*n+1)*3;
    o[0] = X[0]; o[1] = X[1]; o[2] = X[2];
    double hh = h/2;
    for (int i = 0; i < 2*n; ++i) {
        double k1[3], k2[3], k3[3], k4[3], Y[3];
        lor(X, k1); for (int j = 0; j < 3; ++j) Y[j] = X[j]+hh/2*k1[j];
        lor(Y, k2); for (int j = 0; j < 3; ++j) Y[j] = X[j]+hh/2*k2[j];
        lor(Y, k3); for (int j = 0; j < 3; ++j) Y[j] = X[j]+hh*k3[j];
        lor(Y, k4); for (int j = 0; j < 3; ++j) X[j] = X[j]+hh/6*(k1[j]+2*k2[j]+2*k3[j]+k4[j]);
        o[(i+1)*3] = X[0]; o[(i+1)*3+1] = X[1]; o[(i+1)*3+2] = X[2];
    }
}

// learn mean Riccati gain per window: start near truth, 3 warm passes, then 2 passes logged
__global__ void kLearn(const double* obs, int npos, Cfg c, double* kf, double* kb) {
    int p = blockIdx.x*blockDim.x + threadIdx.x; if (p >= npos) return;
    const double* ob = obs + (size_t)p*(2*c.n+1)*3;
    double X[3] = {ob[0]+1e-3, ob[1]+1e-3, ob[2]+1e-3};
    double P[9] = {c.P0,0,0, 0,c.P0,0, 0,0,c.P0};
    double sf[3] = {0,0,0}, sb[3] = {0,0,0};
    bool ok = true;
    for (int it = 0; it < 5 && ok; ++it) {
        ok = pass(X, P, ob, +1, c, true, nullptr, it >= 3 ? sf : nullptr);
        if (ok) ok = pass(X, P, ob, -1, c, true, nullptr, it >= 3 ? sb : nullptr);
    }
    double w = ok ? 1.0/(2.0*c.n) : nan("");
    for (int j = 0; j < 3; ++j) { kf[p*3+j] = sf[j]*w; kb[p*3+j] = sb[j]*w; }
}

__global__ void kObserve(const double* obs, const double* starts, int npos, int nst, Cfg c,
                         double kf0, double kf1, double kf2, double kb0, double kb1, double kb2, int* out,
                         int t0, int tcount) {
    int tl = blockIdx.x*blockDim.x + threadIdx.x; if (tl >= tcount) return;
    int t = t0 + tl;
    int method = t % 2; int s = (t/2) % nst; int p = t/(2*nst);
    const double* ob = obs + (size_t)p*(2*c.n+1)*3;
    double x0[3] = {ob[0], ob[1], ob[2]};
    double X[3] = {starts[s*3], starts[s*3+1], starts[s*3+2]};
    double P[9] = {c.P0,0,0, 0,c.P0,0, 0,0,c.P0};
    double Kf[3] = {kf0,kf1,kf2}, Kb[3] = {kb0,kb1,kb2};
    bool ric = method == 0;
    int res = 0;
    for (int it = 1; it <= c.npass; ++it) {
        if (!pass(X, P, ob, +1, c, ric, Kf, nullptr)) break;
        if (!pass(X, P, ob, -1, c, ric, Kb, nullptr)) break;
        if (err0(X, x0, c.mirror) <= c.tol) { res = it; break; }
    }
    out[t] = res;
}

// U-CUDA FastSync (PID_TRS, P only, unidirectional) restricted to one observed variable:
// per step N = K (Xm_i - Xs) on the observed component only, Xs = Phi_{+-h}(Xs), Xs += h N.
// Forward i = 0..n-1, backward i = n..1, master at full-step grid (obs[2i]).
__device__ void trsStep(double* X, double m, double sgn, double k, int ob, double h) {
    double N = k*(m - X[ob]);
    double k1[3], k2[3], k3[3], k4[3], Y[3]; double hh = sgn*h;
    lor(X, k1); for (int j = 0; j < 3; ++j) Y[j] = X[j]+hh/2*k1[j];
    lor(Y, k2); for (int j = 0; j < 3; ++j) Y[j] = X[j]+hh/2*k2[j];
    lor(Y, k3); for (int j = 0; j < 3; ++j) Y[j] = X[j]+hh*k3[j];
    lor(Y, k4); for (int j = 0; j < 3; ++j) X[j] = X[j]+hh/6*(k1[j]+2*k2[j]+2*k3[j]+k4[j]);
    X[ob] += h*N;
    for (int j = 0; j < 3; ++j) X[j] = clampx(X[j]);
}

__global__ void kTRS(const double* obs, const double* starts, int npos, int nst, Cfg c,
                     const double* ks, int nk, int* out, int t0, int tcount) {
    int tl = blockIdx.x*blockDim.x + threadIdx.x; if (tl >= tcount) return;
    int t = t0 + tl;
    int ki = t % nk; int s = (t/nk) % nst; int p = t/(nk*nst);
    const double* ob = obs + (size_t)p*(2*c.n+1)*3;
    double x0[3] = {ob[0], ob[1], ob[2]};
    double X[3] = {starts[s*3], starts[s*3+1], starts[s*3+2]};
    double k = ks[ki]; int res = 0;
    for (int it = 1; it <= c.npass; ++it) {
        for (int i = 0; i < c.n; ++i) trsStep(X, ob[(2*i)*3+c.obs], 1.0, k, c.obs, c.h);
        for (int i = c.n; i > 0; --i) trsStep(X, ob[(2*i)*3+c.obs], -1.0, k, c.obs, c.h);
        if (err0(X, x0, c.mirror) <= c.tol) { res = it; break; }
    }
    out[t] = res;
}

static void lorh(const double* X, double* d) { lor(X, d); }
static void rk4h(double* X, double h) {
    double k1[3], k2[3], k3[3], k4[3], Y[3];
    lorh(X, k1); for (int j = 0; j < 3; ++j) Y[j] = X[j]+h/2*k1[j];
    lorh(Y, k2); for (int j = 0; j < 3; ++j) Y[j] = X[j]+h/2*k2[j];
    lorh(Y, k3); for (int j = 0; j < 3; ++j) Y[j] = X[j]+h*k3[j];
    lorh(Y, k4); for (int j = 0; j < 3; ++j) X[j] += h/6*(k1[j]+2*k2[j]+2*k3[j]+k4[j]);
}

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s at %d\n", cudaGetErrorString(e_), __LINE__); exit(1);} } while (0)

int main(int argc, char** argv) {
    if (argc < 9) { printf("usage: obs_map obs Q T npos nstarts npass mirror out.csv [Kscale]\n"); return 1; }
    Cfg c; c.obs = atoi(argv[1]); c.Q = atof(argv[2]); double T = atof(argv[3]);
    int npos = atoi(argv[4]), nst = atoi(argv[5]); c.npass = atoi(argv[6]); c.mirror = atoi(argv[7]);
    std::string outp = argv[8]; double kscale = argc > 9 ? atof(argv[9]) : 2.0;
    c.h = 1e-3; c.n = (int)llround(T/c.h); c.r = 1.0; c.P0 = 100.0; c.tol = 1e-6;

    // window starts along one long master trajectory
    std::vector<double> x0s(npos*3);
    double X[3] = {1.0, 1.0, 20.0};
    for (int i = 0; i < 30000; ++i) rk4h(X, 1e-3);
    for (int p = 0; p < npos; ++p) {
        for (int i = 0; i < 373; ++i) rk4h(X, 1e-3);   // 0.373 time units between windows
        x0s[p*3] = X[0]; x0s[p*3+1] = X[1]; x0s[p*3+2] = X[2];
    }
    // slave starts: same boxes as the Python prototype
    std::mt19937_64 g(12345);
    std::uniform_real_distribution<double> ux(-20, 20), uy(-25, 25), uz(5, 45);
    std::vector<double> st(nst*3);
    for (int s = 0; s < nst; ++s) { st[s*3] = ux(g); st[s*3+1] = uy(g); st[s*3+2] = uz(g); }

    double *d_x0, *d_obs, *d_st, *d_kf, *d_kb; int* d_out;
    size_t nobs = (size_t)npos*(2*c.n+1)*3;
    CK(cudaMalloc(&d_x0, npos*3*sizeof(double))); CK(cudaMalloc(&d_obs, nobs*sizeof(double)));
    CK(cudaMalloc(&d_st, nst*3*sizeof(double))); CK(cudaMalloc(&d_kf, npos*3*sizeof(double)));
    CK(cudaMalloc(&d_kb, npos*3*sizeof(double))); CK(cudaMalloc(&d_out, (size_t)npos*nst*2*sizeof(int)));
    CK(cudaMemcpy(d_x0, x0s.data(), npos*3*sizeof(double), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_st, st.data(), nst*3*sizeof(double), cudaMemcpyHostToDevice));
    int bs = 64;
    kWindows<<<(npos+bs-1)/bs, bs>>>(d_x0, d_obs, npos, c.n, c.h); CK(cudaDeviceSynchronize());
    if (argc > 10 && std::string(argv[9]) == "trs") {
        std::vector<double> ks; { std::string s = argv[10]; size_t a = 0;
            while (a < s.size()) { size_t b = s.find(',', a); if (b == std::string::npos) b = s.size(); ks.push_back(atof(s.substr(a, b-a).c_str())); a = b+1; } }
        int nk = (int)ks.size(); double* d_ks; CK(cudaMalloc(&d_ks, nk*sizeof(double)));
        CK(cudaMemcpy(d_ks, ks.data(), nk*sizeof(double), cudaMemcpyHostToDevice));
        int total = npos*nst*nk; int* d_o; CK(cudaMalloc(&d_o, (size_t)total*sizeof(int)));
        for (int off = 0; off < total; off += 8192) {
            int cc = std::min(8192, total-off);
            kTRS<<<(cc+bs-1)/bs, bs>>>(d_obs, d_st, npos, nst, c, d_ks, nk, d_o, off, cc);
            CK(cudaDeviceSynchronize());
        }
        std::vector<int> o(total); CK(cudaMemcpy(o.data(), d_o, total*sizeof(int), cudaMemcpyDeviceToHost));
        FILE* fo = fopen(outp.c_str(), "w");
        fprintf(fo, "x0,y0,z0"); for (double k : ks) fprintf(fo, ",conv_k%g,med_k%g", k, k); fprintf(fo, "\n");
        std::vector<double> mean(nk, 0);
        for (int p = 0; p < npos; ++p) {
            fprintf(fo, "%.15g,%.15g,%.15g", x0s[p*3], x0s[p*3+1], x0s[p*3+2]);
            for (int ki = 0; ki < nk; ++ki) {
                std::vector<int> v;
                for (int s = 0; s < nst; ++s) { int r = o[(p*nst+s)*nk+ki]; if (r > 0) v.push_back(r); }
                double cv = 100.0*v.size()/nst, md = -1;
                if (!v.empty()) { std::sort(v.begin(), v.end()); md = v.size()%2 ? v[v.size()/2] : 0.5*(v[v.size()/2-1]+v[v.size()/2]); }
                mean[ki] += cv/npos;
                fprintf(fo, ",%.1f,%.1f", cv, md);
            }
            fprintf(fo, "\n");
        }
        fclose(fo);
        printf("TRS obs=%d T=%g:", c.obs, T); for (int ki = 0; ki < nk; ++ki) printf("  K=%g: %.1f%%", ks[ki], mean[ki]); printf("\n");
        return 0;
    }
    kLearn<<<(npos+bs-1)/bs, bs>>>(d_obs, npos, c, d_kf, d_kb); CK(cudaDeviceSynchronize());
    std::vector<double> kf(npos*3), kb(npos*3);
    CK(cudaMemcpy(kf.data(), d_kf, npos*3*sizeof(double), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(kb.data(), d_kb, npos*3*sizeof(double), cudaMemcpyDeviceToHost));
    double Kf[3] = {0,0,0}, Kb[3] = {0,0,0}; int cnt = 0;
    for (int p = 0; p < npos; ++p) if (std::isfinite(kf[p*3]) && std::isfinite(kb[p*3])) {
        for (int j = 0; j < 3; ++j) { Kf[j] += kf[p*3+j]; Kb[j] += kb[p*3+j]; } ++cnt; }
    for (int j = 0; j < 3; ++j) { Kf[j] *= kscale/cnt; Kb[j] *= kscale/cnt; }
    printf("obs=%d Q=%g T=%g npos=%d nst=%d  constK (x%.1f of attractor mean): Kf=(%.2f %.2f %.2f) Kb=(%.2f %.2f %.2f)\n",
           c.obs, c.Q, T, npos, nst, kscale, Kf[0], Kf[1], Kf[2], Kb[0], Kb[1], Kb[2]);

    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventRecord(e0);
    int total = npos*nst*2;
    // launch in chunks to stay under the WDDM watchdog
    const int chunk = 2048;
    std::vector<int> out(total);
    for (int off = 0; off < total; off += chunk) {
        int cntc = std::min(chunk, total-off);
        kObserve<<<(cntc+bs-1)/bs, bs>>>(d_obs, d_st, npos, nst, c, Kf[0], Kf[1], Kf[2], Kb[0], Kb[1], Kb[2], d_out, off, cntc);
        CK(cudaDeviceSynchronize());
    }
    cudaEventRecord(e1); cudaEventSynchronize(e1); float ms; cudaEventElapsedTime(&ms, e0, e1);
    CK(cudaMemcpy(out.data(), d_out, total*sizeof(int), cudaMemcpyDeviceToHost));

    FILE* fo = fopen(outp.c_str(), "w");
    fprintf(fo, "x0,y0,z0,convE,medE,convK,medK\n");
    double sE = 0, sK = 0;
    for (int p = 0; p < npos; ++p) {
        double cv[2], md[2];
        for (int m = 0; m < 2; ++m) {
            std::vector<int> v;
            for (int s = 0; s < nst; ++s) { int r = out[(p*nst+s)*2+m]; if (r > 0) v.push_back(r); }
            cv[m] = 100.0*v.size()/nst;
            if (v.empty()) md[m] = -1; else { std::sort(v.begin(), v.end()); md[m] = v.size()%2 ? v[v.size()/2] : 0.5*(v[v.size()/2-1]+v[v.size()/2]); }
        }
        sE += cv[0]; sK += cv[1];
        fprintf(fo, "%.15g,%.15g,%.15g,%.1f,%.1f,%.1f,%.1f\n", x0s[p*3], x0s[p*3+1], x0s[p*3+2], cv[0], md[0], cv[1], md[1]);
    }
    fclose(fo);
    fo = fopen((outp + ".starts").c_str(), "w");
    for (int s = 0; s < nst; ++s) fprintf(fo, "%.17g %.17g %.17g\n", st[s*3], st[s*3+1], st[s*3+2]);
    fclose(fo);
    fo = fopen((outp + ".raw").c_str(), "w");
    for (int p = 0; p < std::min(npos, 5); ++p) {
        fprintf(fo, "%.17g %.17g %.17g |", x0s[p*3], x0s[p*3+1], x0s[p*3+2]);
        for (int m = 0; m < 2; ++m) { for (int s = 0; s < nst; ++s) fprintf(fo, " %d", out[(p*nst+s)*2+m]); fprintf(fo, " |"); }
        fprintf(fo, "\n");
    }
    fclose(fo);
    printf("mean conv: EKF %.1f%%  constK %.1f%%   kernel %.1f s\n", sE/npos, sK/npos, ms/1000);
    return 0;
}
