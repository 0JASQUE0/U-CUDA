// Fast Synchro с ускорением Андерсона: Лоренц, CD (s = 0.5), окно 0.15, K_y = 40.
// Тот же расчёт, что у прототипа 2026-12-08 (research: fs_anderson.py): на 1000 окнах
// обычный FS доходит до 1e-12 в ~8 % окон, Андерсон m = 2 — в ~20 %.
// Тест проверяет, что ускорение реально включается в обоих режимах (On Attractor,
// On Grid), даёт больше сошедшихся окон и меньше циклов и ничего не роняет в NaN.
#include "ucuda/cuda/parametric_engine.h"
#include "ucuda/cuda/runtime_settings.h"
#include "ucuda/platform/platform_paths.h"
#include <cuda.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>

std::string exe_dir() { return platform::executable_dir(); }

namespace {
// Тело шага CD для Лоренца — то же, что даёт кодоген U-CUDA: явная половина x, y, z,
// затем неявная z, y, x (каждое уравнение линейно по своей переменной).
// a[0] = s, a[1] = sigma, a[2] = rho, a[3] = beta.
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

FastSyncRequest base_request() {
    FastSyncRequest q;
    q.krs_body = kLorenzCD; q.amountOfX = 3;
    q.values = { 0.5, 10.0, 28.0, 8.0 / 3.0 };
    q.mode = 0;
    q.h = 0.002; q.iter_of_synchr = 100; q.pre_scaller = 1; q.max_value = 1e6;
    q.ic_master = { 0.2, 35.0, 15.0 }; q.ic_slave = { 0.01, 0.01, 15.0 };
    q.k_forward = { 0.0, 40.0, 0.0 }; q.k_backward = { 0.0, 40.0, 0.0 };
    q.t_max = 20.0; q.transient_time = 200.0; q.window = (numb)0.15;
    q.type_of_synch = 0; q.error_estim = 2; q.fs_error_trs = 1e-12;
    return q;
}

struct Stat { int n = 0, hit = 0, nonfinite = 0; double mean = 0, ms = 0; };

Stat run(ParametricEngine& e, FastSyncRequest q, int estim, bool& ok) {
    q.error_estim = estim;
    const auto t0 = std::chrono::steady_clock::now();
    auto r = e.run_fastsync(q);
    Stat s;
    s.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!r.ok) { std::cerr << "run_fastsync: " << r.error << '\n'; ok = false; return s; }
    const auto& v = (q.mode == 0) ? r.sync_error : r.heatmap;
    for (double x : v) {
        ++s.n;
        if (!std::isfinite(x)) { ++s.nonfinite; continue; }
        s.mean += x;
        if (estim == 2 && x <= -12.0 + 1e-9) ++s.hit;
    }
    if (s.n > s.nonfinite) s.mean /= (s.n - s.nonfinite);
    return s;
}
}

// --dump <file>: только обычный FS (без ускорения), все оценщики 0..7 в обоих
// режимах, %.17g. Для сверки бит-в-бит двух наборов kernels\ одним и тем же exe.
static int dump(const char* path) {
    ParametricEngine e;
    FILE* f = std::fopen(path, "w");
    if (!f) return 1;
    for (int mode = 0; mode < 2; ++mode)
        for (int estim = 0; estim <= 7; ++estim)
            for (int tos = 0; tos < 2; ++tos) {
                FastSyncRequest q = base_request();
                q.mode = mode; q.error_estim = estim; q.type_of_synch = tos;
                q.t_max = 2.0; q.n_pts = 24; q.transient_time = mode ? 5.0 : 200.0;
                q.axis_x_lo = -20; q.axis_x_hi = 20; q.axis_y_lo = -25; q.axis_y_hi = 25;
                auto r = e.run_fastsync(q);
                std::fprintf(f, "mode %d estim %d tos %d ok %d\n", mode, estim, tos, (int)r.ok);
                for (double x : (mode == 0 ? r.sync_error : r.heatmap)) std::fprintf(f, "%.17g\n", x);
            }
    std::fclose(f);
    return 0;
}

// --rho <file> [lg]: по строке на набор коэффициентов ПИД — метка и 18 чисел
// Kp_f[3] Ki_f[3] Kd_f[3] Kp_b[3] Ki_b[3] Kd_b[3] (Лоренц, x y z). Печатает долю окон
// с ρ < 1 и медиану log10 ρ (оценщик 7), долю окон с log10 ||e|| <= lg (оценщик 2)
// без ускорения и с Андерсоном m = 2. Для подбора коэффициентов, не для ctest.
static int rho_table(const char* path, double lg_trs) {
    FILE* f = std::fopen(path, "r");
    if (!f) return 1;
    ParametricEngine e;
    char label[128];
    std::printf("%-22s %8s %10s %9s %9s\n", "gains", "rho<1", "med lg rho", "hit", "hit AA");
    while (std::fscanf(f, "%127s", label) == 1) {
        double g[18];
        for (double& x : g) if (std::fscanf(f, "%lf", &x) != 1) { std::fclose(f); return 1; }
        FastSyncRequest q = base_request();
        q.pid = true;
        q.k_forward.assign(g, g + 3);  q.ki_forward.assign(g + 3, g + 6);   q.kd_forward.assign(g + 6, g + 9);
        q.k_backward.assign(g + 9, g + 12); q.ki_backward.assign(g + 12, g + 15); q.kd_backward.assign(g + 15, g + 18);
        q.t_max = 10.0; q.ic_eps = 1e-6; q.gs_warmup = 10; q.iter_of_synchr = 100;
        FastSyncRequest r7 = q; r7.error_estim = 7;
        auto a = e.run_fastsync(r7);
        std::vector<double> lr;
        for (double x : a.sync_error) if (std::isfinite(x)) lr.push_back(x);
        int below = 0; for (double x : lr) below += (x < 0);
        std::sort(lr.begin(), lr.end());
        const double med = lr.empty() ? NAN : lr[lr.size() / 2];
        FastSyncRequest r2 = q; r2.error_estim = 2;
        auto b = e.run_fastsync(r2);
        r2.anderson_m = 2;
        auto c = e.run_fastsync(r2);
        int hb = 0, hc = 0;
        for (double x : b.sync_error) hb += (x <= lg_trs + 1e-9);
        for (double x : c.sync_error) hc += (x <= lg_trs + 1e-9);
        const double n = (double)a.sync_error.size();
        std::printf("%-22s %7.1f%% %10.3f %8.1f%% %8.1f%%%s\n", label, 100.0 * below / n, med,
                    100.0 * hb / n, 100.0 * hc / n, (a.ok && b.ok && c.ok) ? "" : "  (run failed)");
    }
    std::fclose(f);
    return 0;
}

int main(int argc, char** argv) {
    if (cuInit(0) != CUDA_SUCCESS) { std::cout << "No CUDA device available; skipping GPU test\n"; return 77; }
    if (argc == 3 && std::string(argv[1]) == "--dump") return dump(argv[2]);
    // --rho <file> [log10 порога, по умолчанию -12]
    if (argc >= 3 && std::string(argv[1]) == "--rho")
        return rho_table(argv[2], argc >= 4 ? std::atof(argv[3]) : -12.0);
    ParametricEngine e;
    bool ok = true;
    int fails = 0;
    auto check = [&](bool c, const char* what) { if (!c) { std::cerr << "FAIL: " << what << '\n'; ++fails; } };

    FastSyncRequest plain = base_request();
    FastSyncRequest aa = base_request();
    aa.anderson_m = 2; aa.anderson_beta = 1.0; aa.anderson_tau = 1.0;

    // On Attractor, оценщик 2: доля окон с ||e|| <= 1e-12 после 100 циклов.
    const Stat p2 = run(e, plain, 2, ok), a2 = run(e, aa, 2, ok);
    // Оценщик 1: число циклов до порога (100, если не дошли).
    const Stat p1 = run(e, plain, 1, ok), a1 = run(e, aa, 1, ok);
    std::printf("On Attractor, %d windows\n", p2.n);
    std::printf("  estim 2  reached 1e-12: plain %5d  anderson %5d   (%.0f ms / %.0f ms)\n", p2.hit, a2.hit, p2.ms, a2.ms);
    std::printf("  estim 1  mean cycles:   plain %6.2f anderson %6.2f (%.0f ms / %.0f ms)\n", p1.mean, a1.mean, p1.ms, a1.ms);
    std::printf("  non-finite cells:       plain %5d  anderson %5d\n", p2.nonfinite, a2.nonfinite);
    check(ok, "run_fastsync failed");
    check(p2.hit > 0, "plain FS reached the threshold nowhere");
    check(a2.hit >= p2.hit * 3 / 2, "Anderson did not raise the share of synchronised windows by 1.5x");
    check(a1.mean < p1.mean, "Anderson did not lower the mean number of cycles");
    check(a2.nonfinite == p2.nonfinite, "Anderson changed the number of non-finite cells");

    // Bidirectional и оценщик 7: движок обязан выключить ускорение — результат бит-в-бит.
    {
        FastSyncRequest pb = plain, ab = aa;
        pb.type_of_synch = ab.type_of_synch = 1; pb.t_max = ab.t_max = 2.0;
        auto rp = e.run_fastsync(pb), ra = e.run_fastsync(ab);
        check(rp.ok && ra.ok, "bidirectional run failed");
        bool same = rp.sync_error.size() == ra.sync_error.size();
        for (size_t i = 0; same && i < rp.sync_error.size(); ++i)
            same = (std::isnan(rp.sync_error[i]) && std::isnan(ra.sync_error[i])) || rp.sync_error[i] == ra.sync_error[i];
        check(same, "bidirectional result changed with anderson_m > 0");
        check(ra.snapshot.anderson_m == 0, "snapshot reports Anderson on for bidirectional");
    }

    // On Grid: свип по (x, y) мастера, тот же цикл в другом ядре.
    {
        FastSyncRequest pg = plain, ag = aa;
        pg.mode = ag.mode = 1; pg.n_pts = ag.n_pts = 48;
        pg.axis_x_var = ag.axis_x_var = 0; pg.axis_y_var = ag.axis_y_var = 1;
        pg.axis_x_lo = ag.axis_x_lo = -20; pg.axis_x_hi = ag.axis_x_hi = 20;
        pg.axis_y_lo = ag.axis_y_lo = -25; pg.axis_y_hi = ag.axis_y_hi = 25;
        pg.transient_time = ag.transient_time = 5.0;
        pg.ic_random_offset = ag.ic_random_offset = true; pg.ic_eps = ag.ic_eps = 1e-3;
        const Stat pgs = run(e, pg, 2, ok), ags = run(e, ag, 2, ok);
        std::printf("On Grid, %d cells: reached 1e-12 plain %d, anderson %d; non-finite %d / %d\n",
                    pgs.n, pgs.hit, ags.hit, pgs.nonfinite, ags.nonfinite);
        check(ok, "grid run failed");
        check(ags.hit > pgs.hit, "Anderson did not raise the share of synchronised grid cells");
        check(ags.nonfinite <= pgs.nonfinite, "Anderson added diverged grid cells");
    }

    // m, β, τ идут в модуль при запуске, а не через #define: смена не пересобирает модуль,
    // но результат меняет, а возврат к прежним числам даёт прежний результат бит-в-бит.
    {
        FastSyncRequest q = aa; q.t_max = 4.0;
        auto r1 = e.run_fastsync(q);
        FastSyncRequest q3 = q; q3.anderson_m = 4; q3.anderson_beta = 0.5; q3.anderson_tau = 0.1;
        const auto t0 = std::chrono::steady_clock::now();
        auto r3 = e.run_fastsync(q3);
        const double ms3 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        auto r1b = e.run_fastsync(q);
        check(r1.ok && r3.ok && r1b.ok, "parameter-change runs failed");
        check(r1.sync_error != r3.sync_error, "changing m/beta/tau had no effect");
        bool same = r1.sync_error.size() == r1b.sync_error.size();
        for (size_t i = 0; same && i < r1.sync_error.size(); ++i)
            same = (std::isnan(r1.sync_error[i]) && std::isnan(r1b.sync_error[i])) || r1.sync_error[i] == r1b.sync_error[i];
        check(same, "returning to the first m/beta/tau did not reproduce the first result");
        std::printf("Parameter change without recompilation: %.0f ms\n", ms3);
    }

    // Раздельная компиляция (rdc), как в приложении по умолчанию: переменные g_fsAa*
    // должны находиться в слинкованном модуле.
    {
        set_nvrtc_rdc(true);
        ParametricEngine er;
        FastSyncRequest q = aa; q.t_max = 4.0;
        auto ra = er.run_fastsync(q);
        auto rb = e.run_fastsync(q);
        check(ra.ok, "rdc run failed");
        int ha = 0, hb = 0;
        for (double x : ra.sync_error) ha += (x <= -12.0 + 1e-9);
        for (double x : rb.sync_error) hb += (x <= -12.0 + 1e-9);
        std::printf("rdc on/off reached 1e-12: %d / %d\n", ha, hb);
        check(ha > 0 && ha == hb, "rdc result differs from the non-rdc result");
        set_nvrtc_rdc(false);
    }

    // ПИД-связь: с нулевыми Ki, Kd результат равен П-связи бит-в-бит (тот же Kp,
    // поправка — та же сумма), с ненулевыми — другой, конечный, и оценщик 7 считается.
    {
        FastSyncRequest p0 = plain; p0.t_max = 4.0;
        FastSyncRequest pz = p0; pz.pid = true;          // Ki = Kd = 0 (пустые векторы)
        FastSyncRequest pp = p0; pp.pid = true;
        pp.ki_forward = { 0, 20, 0 }; pp.ki_backward = { 0, 20, 0 };
        pp.kd_forward = { 0, 0.3, 0 }; pp.kd_backward = { 0, 0.3, 0 };
        auto r0 = e.run_fastsync(p0), rz = e.run_fastsync(pz), rp = e.run_fastsync(pp);
        check(r0.ok && rz.ok && rp.ok, "PID runs failed");
        int finite = 0;
        for (double x : rp.sync_error) finite += std::isfinite(x);
        double maxdiff = 0;
        for (size_t i = 0; i < r0.sync_error.size() && i < rz.sync_error.size(); ++i)
            maxdiff = std::max(maxdiff, std::fabs(r0.sync_error[i] - rz.sync_error[i]));
        std::printf("PID: Ki=Kd=0 vs P max |diff| = %.3g; PID finite cells %d/%zu\n",
                    maxdiff, finite, rp.sync_error.size());
        check(maxdiff <= 1e-9, "PID with Ki = Kd = 0 differs from P coupling");
        check(rp.sync_error != r0.sync_error, "Ki/Kd had no effect");
        check(finite == (int)rp.sync_error.size(), "PID produced non-finite cells");
        FastSyncRequest p7 = pp; p7.error_estim = 7; p7.ic_eps = 1e-6;
        auto r7 = e.run_fastsync(p7);
        int f7 = 0; for (double x : r7.sync_error) f7 += std::isfinite(x);
        check(r7.ok && f7 > 0, "estimator 7 with PID gave no finite cells");
        check(rp.snapshot.pid && rp.snapshot.ki_forward.size() == 3, "snapshot lacks PID gains");
    }

    if (fails) { std::cerr << fails << " check(s) failed\n"; return 1; }
    std::cout << "OK\n";
    return 0;
}
