// TRS_Riccati (FastSync, метод 3): время расчёта On Attractor и дамп карт для сверки.
// Системы — Негладкий Лоренц–Кулон (sign(y) в правой части) и Чен; схемы RK4 и CD,
// тела шагов — из кодогена U-CUDA, как у приложения.
//   fastsync_riccati_test            — прогон-проверка: всё конечно, есть сошедшиеся точки;
//   fastsync_riccati_test --time [T] — время (минимум из трёх прогонов после прогрева), T = t_max;
//   fastsync_riccati_test --dump F   — все оценщики 0..7, %.17g, для сверки двух наборов kernels\.
#include "ucuda/cuda/parametric_engine.h"
#include "ucuda/equations/codegen.hpp"
#include "ucuda/platform/platform_paths.h"
#include <cuda.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

std::string exe_dir() { return platform::executable_dir(); }

namespace {
struct Case {
    const char* name;
    System sys;
    std::vector<double> params;
    std::vector<double> ic;
    Scheme scheme;
};

std::vector<Case> cases() {
    System lc;
    lc.vars = { "x", "y", "z" };
    lc.params = { "sigma", "rho", "beta", "mu" };
    lc.rhs = { "sigma*(y - x)",
               "x*(rho - z) - y + mu*copysign(1, y)*ceil(fmin(abs(y), 1))",
               "x*y - beta*z" };
    System ch;
    ch.vars = { "x", "y", "z" };
    ch.params = { "a", "b", "c" };
    ch.rhs = { "a*(y - x)", "(c - a)*x - x*z + c*y", "x*y - b*z" };
    const std::vector<double> plc = { 10.0, 28.0, 8.0 / 3.0, 0.5 }, pch = { 35.0, 3.0, 28.0 };
    return { { "LorenzCoulomb RK4", lc, plc, { 0.2, 0.2, 0.2 }, Scheme::RK4 },
             { "LorenzCoulomb CD",  lc, plc, { 0.2, 0.2, 0.2 }, Scheme::CD },
             { "Chen RK4",          ch, pch, { 0.1, 0.2, 0.3 }, Scheme::RK4 },
             { "Chen CD",           ch, pch, { 0.1, 0.2, 0.3 }, Scheme::CD } };
}

FastSyncRequest request(const Case& c) {
    FastSyncRequest q;
    q.krs_body = codegen_scheme(c.sys, c.scheme);
    q.amountOfX = (int)c.sys.vars.size();
    q.values.push_back(0.5);                                   // a[0] = s (CD)
    q.values.insert(q.values.end(), c.params.begin(), c.params.end());
    scheme_append_tail(q.values, "1", NewtonSettings{});
    q.method = 3; q.mode = 0; q.gn_obs = 0;
    q.h = 0.005; q.pre_scaller = 1; q.max_value = 1e6;
    q.ic_master = c.ic; q.ic_slave = c.ic;
    q.k_forward.assign(c.ic.size(), 0.0); q.k_backward.assign(c.ic.size(), 0.0);
    q.transient_time = 50.0; q.t_max = 10.0; q.window = (numb)1.0; q.iter_of_synchr = 30;
    q.ic_random_offset = true; q.ic_eps = 1e-3; q.ic_seed = 12345;
    q.type_of_synch = 0; q.error_estim = 2; q.fs_error_trs = 1e-12;
    q.gn_fd = 1e-7; q.rc_q = 1000.0; q.rc_p0 = 100.0;
    return q;
}

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
}

static int timing(double t_max) {
    ParametricEngine e;
    for (const Case& c : cases()) {
        FastSyncRequest q = request(c);
        q.t_max = t_max;
        auto w = e.run_fastsync(q);                            // прогрев и компиляция модуля
        if (!w.ok) { std::cerr << c.name << ": " << w.error << '\n'; return 1; }
        double best = 1e300;
        for (int k = 0; k < 3; ++k) {
            const auto t0 = std::chrono::steady_clock::now();
            auto r = e.run_fastsync(q);
            if (!r.ok) { std::cerr << c.name << ": " << r.error << '\n'; return 1; }
            best = std::min(best, ms_since(t0));
        }
        std::printf("%-20s %6zu points  %9.1f ms\n", c.name, w.sync_error.size(), best);
    }
    return 0;
}

static int dump(const char* path) {
    ParametricEngine e;
    FILE* f = std::fopen(path, "w");
    if (!f) return 1;
    for (const Case& c : cases())
        for (int estim = 0; estim <= 7; ++estim) {
            FastSyncRequest q = request(c);
            q.error_estim = estim; q.t_max = 2.0; q.gs_warmup = 5;
            auto r = e.run_fastsync(q);
            std::fprintf(f, "%s estim %d ok %d\n", c.name, estim, (int)r.ok);
            for (double x : r.sync_error) std::fprintf(f, "%.17g\n", x);
        }
    std::fclose(f);
    return 0;
}

int main(int argc, char** argv) {
    if (cuInit(0) != CUDA_SUCCESS) { std::cout << "No CUDA device available; skipping GPU test\n"; return 77; }
    // --time [t_max]: длина отрезка мастера, по умолчанию 10 (2000 точек при h = 0.005).
    if (argc >= 2 && std::strcmp(argv[1], "--time") == 0) return timing(argc >= 3 ? std::atof(argv[2]) : 10.0);
    if (argc == 3 && std::strcmp(argv[1], "--dump") == 0) return dump(argv[2]);
    ParametricEngine e;
    int fails = 0;
    for (const Case& c : cases()) {
        FastSyncRequest q = request(c);
        q.t_max = 2.0;
        auto r = e.run_fastsync(q);
        if (!r.ok) { std::cerr << "FAIL: " << c.name << ": " << r.error << '\n'; ++fails; continue; }
        int bad = 0, hit = 0;
        for (double x : r.sync_error) { bad += !std::isfinite(x); hit += (x <= -6.0); }
        std::printf("%-20s %zu points, log10 err <= -6: %d, non-finite: %d\n", c.name, r.sync_error.size(), hit, bad);
        if (bad) { std::cerr << "FAIL: " << c.name << ": non-finite map values\n"; ++fails; }
        if (hit == 0) { std::cerr << "FAIL: " << c.name << ": no point synchronised to 1e-6\n"; ++fails; }
    }
    return fails ? 1 : 0;
}
