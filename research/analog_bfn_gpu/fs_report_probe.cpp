// Пробник для отчёта PID_TRS / BFN_vecK / TRS_Riccati на Лоренце (окно 0.15).
//   opt <method 0|2|3> <obs 0..2> <evals> <seed>   — подбор по ρ цикла (оценщик 7)
//   map <method> <obs> <out.csv> p1 p2 ...          — карты на аттракторе: оценщик 2
//                                                     (100 циклов) и оценщик 7
// Параметры:
//   method 0 (ПИД, связь только в уравнение obs): Kp_f Kp_b Ki_f Ki_b Kd_f Kd_b
//   method 2 (вектор K):                          Kf0 Kf1 Kf2 Kb0 Kb1 Kb2
//   method 3 (Риккати):                           lgQ lgP0
// Цель подбора: доля окон с log10 ρ < -0.1 (за 100 циклов ошибка 1e-2 падает до 1e-12).
#include "ucuda/cuda/parametric_engine.h"
#include "ucuda/cuda/runtime_settings.h"
#include "ucuda/platform/platform_paths.h"
#include <cuda.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

std::string exe_dir() { return platform::executable_dir(); }

namespace {
const char* kLorenzCD = R"(
    numb h1 = h * a[0];
    numb h2 = h * (1 - a[0]);
    X[0] = X[0] + h1 * (a[1] * (X[1] - X[0]));
    X[1] = X[1] + h1 * (X[0] * (a[2] - X[2]) - X[1]);
    X[2] = X[2] + h1 * (X[0] * X[1] - a[3] * X[2]);
    X[2] = (X[2] + h2 * X[0] * X[1]) / (1 + h2 * a[3]);
    X[1] = (X[1] + h2 * X[0] * (a[2] - X[2])) / (1 + h2);
    X[0] = (X[0] + h2 * a[1] * X[1]) / (1 + h2 * a[1]);
)";

static double envd(const char* n, double d) { const char* v = std::getenv(n); return v ? std::atof(v) : d; }
// FS_WINDOW — окно, FS_CYCLES — циклов в карте оценщика 2; порог ρ: ошибка 1e-2 -> 1e-12 за FS_CYCLES.
const double kWindow = envd("FS_WINDOW", 0.15);
const int    kCycles = (int)envd("FS_CYCLES", 100);
const double kLgTarget = -10.0 / kCycles;
// PROBE_MUL — маска компонент K vecK, умножаемых на x слейва (K_i·x_s·e).
const int    kMul = (int)envd("PROBE_MUL", 0);

FastSyncRequest base(int method, int obs, const std::vector<double>& p) {
    FastSyncRequest q;
    q.krs_body = kLorenzCD; q.amountOfX = 3;
    q.values = { 0.5, 10.0, 28.0, 8.0 / 3.0 };
    q.mode = 0; q.h = 0.0025; q.pre_scaller = 4; q.max_value = 1e6;
    q.ic_master = { 0.2, 35.0, 15.0 }; q.ic_slave = { 0.01, 0.01, 15.0 };
    q.transient_time = 200.0; q.window = (numb)kWindow; q.t_max = 500.0;
    q.type_of_synch = 0; q.fs_error_trs = 1e-12; q.anderson_m = 0;
    q.method = method; q.gn_obs = obs; q.gn_fd = 1e-7;
    q.err_var = (obs == 2) ? 2 : -1;   // по z знаки x, y не определены
    q.k_forward = { 0, 0, 0 }; q.k_backward = { 0, 0, 0 };
    if (method == 0) {
        q.pid = true;
        q.ki_forward = { 0, 0, 0 }; q.ki_backward = { 0, 0, 0 };
        q.kd_forward = { 0, 0, 0 }; q.kd_backward = { 0, 0, 0 };
        q.k_forward[obs] = p[0]; q.k_backward[obs] = p[1];
        q.ki_forward[obs] = p[2]; q.ki_backward[obs] = p[3];
        q.kd_forward[obs] = p[4]; q.kd_backward[obs] = p[5];
    } else if (method == 2) {
        q.k_forward = { p[0], p[1], p[2] }; q.k_backward = { p[3], p[4], p[5] };
    } else {
        q.rc_q = std::pow(10.0, p[0]); q.rc_p0 = std::pow(10.0, p[1]);
    }
    return q;
}

struct Score { double share = 0, med = NAN, f = -1; };

Score rho_score(ParametricEngine& e, int method, int obs, const std::vector<double>& p) {
    FastSyncRequest q = base(method, obs, p);
    q.t_max = 100.0; q.pre_scaller = 20;           // 2000 окон
    q.error_estim = 7; q.iter_of_synchr = 25; q.gs_warmup = 5; q.ic_eps = 1e-6;
    auto r = e.run_fastsync(q);
    Score s;
    if (!r.ok || r.sync_error.empty()) return s;
    std::vector<double> v;
    int good = 0;
    for (double x : r.sync_error) {
        double y = std::isfinite(x) ? x : 10.0;    // разлёт = худший случай
        v.push_back(y);
        good += (y < kLgTarget);
    }
    std::sort(v.begin(), v.end());
    s.share = (double)good / v.size();
    s.med = v[v.size() / 2];
    s.f = s.share + 0.02 * std::clamp(-s.med, -5.0, 1.0);   // при нулевой доле тянет вниз медиану
    return s;
}

void clampp(int method, std::vector<double>& p) {
    if (method == 0) {
        for (int i = 0; i < 4; ++i) p[i] = std::clamp(p[i], -100.0, 400.0);
        p[4] = std::clamp(p[4], 0.0, 0.95); p[5] = std::clamp(p[5], 0.0, 0.95);
    } else if (method == 2) {
        for (double& x : p) x = std::clamp(x, -400.0, 400.0);
    } else {
        p[0] = std::clamp(p[0], -1.0, 7.0); p[1] = std::clamp(p[1], -3.0, 5.0);
    }
}

void print_p(const char* tag, const std::vector<double>& p, const Score& s) {
    std::printf("%s f %.4f share %.3f med %.3f  p", tag, s.f, s.share, s.med);
    for (double x : p) std::printf(" %.4g", x);
    std::printf("\n");
    std::fflush(stdout);
}

int opt(int method, int obs, int evals, unsigned seed) {
    ParametricEngine e;
    std::mt19937 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<std::vector<double>> starts;
    std::vector<double> scale;
    if (method == 0) {
        starts = { {50, 50, 0, 0, 0, 0}, {150, 150, 0, 0, 0, 0}, {20, 20, 0, 0, 0, 0} };
        scale = { 40, 40, 40, 40, 0.15, 0.15 };
    } else if (method == 2) {
        if (obs == 0) starts = { {66.5, 61.6, 0, 100.7, -75, 0} };
        else if (obs == 1) starts = { {17.6, 78.5, 0, -73.3, 93.5, 0.25} };
        else starts = { {0.17, 0.03, 76.6, -0.49, -0.01, 87.9} };
        std::vector<double> d(6, 0.0); d[obs] = 50; d[3 + obs] = 50;
        starts.push_back(d);
        scale = { 30, 30, 30, 30, 30, 30 };
        for (int i = 0; i < 3; ++i) if ((kMul >> i) & 1) { scale[i] = 3; scale[3 + i] = 3; }
    } else {
        // Риккати: два параметра — сетка, потом уточнение.
        Score best; std::vector<double> bp;
        for (double lq = 0; lq <= 6.01; lq += 0.5)
            for (double lp = -2; lp <= 4.01; lp += 1.0) {
                std::vector<double> p = { lq, lp };
                Score s = rho_score(e, method, obs, p);
                print_p("grid", p, s);
                if (s.f > best.f) { best = s; bp = p; }
            }
        starts = { bp };
        scale = { 0.25, 0.5 };
    }
    if (const char* st = std::getenv("PROBE_START")) {   // старт поиска из заданной точки
        std::vector<double> x; double v; int n = 0; const char* c = st;
        while (std::sscanf(c, "%lf%n", &v, &n) == 1) { x.push_back(v); c += n; }
        starts = { x };
    }
    const int per = evals / (int)starts.size();
    Score gbest; std::vector<double> gp;
    for (auto x : starts) {
        clampp(method, x);
        Score fx = rho_score(e, method, obs, x);
        print_p("start", x, fx);
        double sig = 1.0;
        for (int k = 0; k < per; ++k) {
            std::vector<double> y = x;
            for (size_t i = 0; i < y.size(); ++i) y[i] += sig * scale[i] * nd(rng);
            clampp(method, y);
            Score fy = rho_score(e, method, obs, y);
            if (fy.f >= fx.f) { x = y; fx = fy; sig *= 1.3; print_p("acc", x, fx); }
            else sig *= 0.93;
            sig = std::clamp(sig, 0.05, 3.0);
        }
        print_p("end", x, fx);
        if (fx.f > gbest.f) { gbest = fx; gp = x; }
    }
    print_p("BEST", gp, gbest);
    return 0;
}

int map(int method, int obs, const char* out, const std::vector<double>& p) {
    ParametricEngine e;
    FastSyncRequest q2 = base(method, obs, p);
    q2.error_estim = 2; q2.iter_of_synchr = kCycles;
    q2.ic_random_offset = true; q2.ic_eps = 1e-2; q2.ic_seed = 7;
    const auto t0 = std::chrono::steady_clock::now();
    auto r2 = e.run_fastsync(q2);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    FastSyncRequest q7 = base(method, obs, p);
    q7.error_estim = 7; q7.iter_of_synchr = 25; q7.gs_warmup = 5; q7.ic_eps = 1e-6;
    auto r7 = e.run_fastsync(q7);
    if (!r2.ok || !r7.ok) { std::fprintf(stderr, "run failed: %s %s\n", r2.error.c_str(), r7.error.c_str()); return 1; }
    FILE* f = std::fopen(out, "w");
    if (!f) return 1;
    std::fprintf(f, "x,y,z,e2,rho7\n");
    int n = r2.n_pts_traj, hit = 0, rgood = 0;
    for (int i = 0; i < n; ++i) {
        const double* X = &r2.traj_full[(size_t)i * r2.amountOfX_traj];
        std::fprintf(f, "%.6g,%.6g,%.6g,%.6g,%.6g\n", X[0], X[1], X[2], r2.sync_error[i], r7.sync_error[i]);
        hit += (r2.sync_error[i] <= -12.0 + 1e-9);
        rgood += (r7.sync_error[i] < kLgTarget);
    }
    std::fclose(f);
    std::printf("map m%d o%d: %d windows, e2<=1e-12 %.1f%%, lg rho<-0.1 %.1f%%, e2 run %.0f ms\n",
                method, obs, n, 100.0 * hit / n, 100.0 * rgood / n, ms);
    return 0;
}
}

int main(int argc, char** argv) {
    if (cuInit(0) != CUDA_SUCCESS) { std::printf("no CUDA\n"); return 77; }
    if (argc >= 6 && std::string(argv[1]) == "opt")
        return opt(std::atoi(argv[2]), std::atoi(argv[3]), std::atoi(argv[4]), (unsigned)std::atoi(argv[5]));
    if (argc >= 5 && std::string(argv[1]) == "map") {
        std::vector<double> p;
        for (int i = 5; i < argc; ++i) p.push_back(std::atof(argv[i]));
        return map(std::atoi(argv[2]), std::atoi(argv[3]), argv[4], p);
    }
    std::printf("usage: opt M O evals seed | map M O out.csv params...\n");
    return 2;
}
