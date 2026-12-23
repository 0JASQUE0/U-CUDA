#include "support/artifacts.h"
#include "support/analysis_workloads.h"
#include "support/builtin_cases.h"
#include "support/solver_workloads.h"
#include "ucuda/cuda/nvrtc_engine.h"
#include "ucuda/equations/codegen.hpp"
#include "ucuda/numerics/integrator.h"
#include "ucuda/numerics/krs_cpu.h"
#include "ucuda/platform/platform_paths.h"
#include "ucuda/storage/session_io.h"
#include "ucuda/analysis/network_session.h"
#include "ucuda/analysis/neural_session.h"
#include <gtest/gtest.h>
#include <cuda.h>
#include <cmath>
#include <future>
#include <type_traits>
#include <utility>
#include <regex>
#include <set>

std::string exe_dir() { return platform::executable_dir(); }
namespace {
using regression::Json;
std::vector<double> parameters() { return {.5, 4, 1e-12, 25, 0}; }
void compile(KrsCpuStep& step, const std::string& body) {
    std::vector<KrsCpuDiag> diags;
    if (!step.compile(body, 2, (int)parameters().size(), diags)) {
        std::string message;
        for (const auto& d : diags) message += d.message + '\n';
        throw std::runtime_error(message);
    }
}
void fixed_case(int method, bool gpu) {
    const Scheme scheme = (Scheme)method;
    System system; system.vars = {"x", "y"};
    system.rhs = scheme == Scheme::Map ? std::vector<std::string>{"x+0.125", "y-0.25"}
                                      : std::vector<std::string>{"-x", "-2*y"};
    const bool rk6 = scheme == Scheme::RK6;
    if (rk6) system.rhs = {"-x*x", "-2*y*y"};
    const auto body = codegen_scheme(system, scheme);
    ASSERT_FALSE(body.empty());
    KrsCpuStep step; ASSERT_NO_THROW(compile(step, body));
    const auto a = parameters(); const double ic[] = {1, 1};
    constexpr double h = .001;
    const int count = scheme == Scheme::Map ? 9 : 101;
    std::vector<std::vector<double>> cpu;
    ASSERT_TRUE(computePhasePortraitCPU_custom(step.fn(), ic, 2, a.data(), (int)a.size(), h, count, 0, cpu));
    ASSERT_EQ(cpu.size(), count);
    if (rk6 && !gpu) {
        SystemEvaluator evaluator(system);
        const auto interpreted_scheme = int_scheme_from_string("RK6");
        ASSERT_EQ(interpreted_scheme, IntScheme::RK6);
        std::vector<std::vector<double>> interpreted;
        ASSERT_TRUE(computePhasePortraitCPU(evaluator, interpreted_scheme, ic, 2, a.data(),
                                           (int)a.size(), h, count, 0, interpreted));
        ASSERT_EQ(interpreted.size(), cpu.size());
        for (size_t i = 0; i < cpu.size(); ++i) {
            ASSERT_EQ(interpreted[i].size(), cpu[i].size());
            for (size_t j = 0; j < cpu[i].size(); ++j)
                EXPECT_NEAR(interpreted[i][j], cpu[i][j], 1e-12);
        }
    }
    std::vector<std::vector<double>> actual = cpu;
    NvrtcEngine engine;
    if (gpu) {
        ASSERT_EQ(cuInit(0), CUDA_SUCCESS) << "GPU coverage requires a real CUDA device";
        ASSERT_TRUE(engine.compile(body, 2)) << engine.error();
        std::vector<std::vector<std::vector<double>>> out;
        ASSERT_TRUE(engine.run_phase_portraits({1, 1}, 1, a, h, count, 0, out)) << engine.error();
        ASSERT_EQ(out.size(), 1); ASSERT_EQ(out[0].size(), count); actual = out[0];
    }
    std::vector<double> values;
    for (int i = 0; i < count; ++i) {
        ASSERT_EQ(actual[i].size(), 2);
        for (int k = 0; k < 2; ++k) {
            ASSERT_TRUE(std::isfinite(actual[i][k]));
            const double expected = rk6 ? 1.0 / (1 + (k + 1) * i * h)
                : scheme == Scheme::Map ? 1 + i * (k ? -.25 : .125) : std::exp(-(k + 1) * i * h);
            ASSERT_NEAR(actual[i][k], expected, scheme == Scheme::Map ? 0 : 2e-4) << "point " << i;
            ASSERT_NEAR(actual[i][k], cpu[i][k], 1e-10);
            values.push_back(actual[i][k]);
        }
    }
    Json inputs = {{"method", method}, {"rhs", system.rhs}, {"initial", {1, 1}}, {"parameters", a}, {"h", h}, {"count", count}};
    const bool new_cd = scheme == Scheme::CDFast || scheme == Scheme::CDFP || scheme == Scheme::CDFastFP;
    if (new_cd || rk6) {
        std::vector<double> errors;
        const std::vector<int> step_counts = rk6 ? std::vector<int>{8, 16, 32}
                                                 : std::vector<int>{10, 20, 40};
        for (int n : step_counts) {
            std::vector<std::vector<double>> trajectory;
            if (gpu) {
                std::vector<std::vector<std::vector<double>>> result;
                ASSERT_TRUE(engine.run_phase_portraits({1, 1}, 1, a, 1.0 / n, n + 1, 0, result)) << engine.error();
                trajectory = result.at(0);
            } else {
                ASSERT_TRUE(computePhasePortraitCPU_custom(step.fn(), ic, 2, a.data(), (int)a.size(), 1.0 / n, n + 1, 0, trajectory));
            }
            errors.push_back(std::fabs(trajectory.back()[0] - (rk6 ? 0.5 : std::exp(-1.0))));
        }
        for (size_t i = 1; i < errors.size(); ++i) {
            const double order = std::log2(errors[i - 1] / errors[i]);
            ASSERT_GT(order, rk6 ? 5.5 : 1.8);
            ASSERT_LT(order, rk6 ? 6.5 : 2.2);
        }
        inputs["convergence_steps"] = step_counts;
        values.insert(values.end(), errors.begin(), errors.end());
    }
    regression::snapshot("fixed." + std::string(gpu ? "gpu." : "cpu.") + std::to_string(method), inputs, values, new_cd ? 2 : 1);
}
class FixedMethods : public ::testing::TestWithParam<std::pair<int, bool>> {};
TEST_P(FixedMethods, AnalyticTrajectoryAndBackendAgreement) { fixed_case(GetParam().first, GetParam().second); }
std::vector<std::pair<int, bool>> methods() {
    std::vector<std::pair<int, bool>> result;
    for (const auto& c : regression::builtin_cases())
        for (bool gpu : {false, true}) result.emplace_back((int)c.scheme, gpu);
    return result;
}
INSTANTIATE_TEST_SUITE_P(AllBuiltins, FixedMethods, ::testing::ValuesIn(methods()), [](const auto& info) {
    return std::string(info.param.second ? "gpu_" : "cpu_") + regression::builtin_case_name(info.param.first);
});
TEST(SmokeCpu, RK4) { fixed_case((int)Scheme::RK4, false); }
TEST(SmokeGpu, RK4) { fixed_case((int)Scheme::RK4, true); }
class SolverMethods : public ::testing::TestWithParam<std::pair<std::string, bool>> {};
TEST_P(SolverMethods, AnalyticSolutionOrConstraintAndBackendAgreement) {
    const auto& [name, gpu] = GetParam();
    if (gpu) ASSERT_EQ(cuInit(0), CUDA_SUCCESS);
    regression::SolverWorkload solver(name, gpu);
    std::vector<std::vector<double>> result;
    ASSERT_NO_THROW(result = solver.run());
    ASSERT_NO_THROW(solver.verify(result));
    if (gpu) {
        regression::SolverWorkload reference(name, false);
        const auto cpu = reference.run(); reference.verify(cpu);
        ASSERT_EQ(result.size(), cpu.size());
        for (size_t i = 0; i < result.size(); ++i) for (size_t j = 0; j < result[i].size(); ++j)
            ASSERT_NEAR(result[i][j], cpu[i][j], 1e-8) << name << " point " << i;
    }
    std::vector<double> values;
    for (const auto& point : result) values.insert(values.end(), point.begin(), point.end());
    regression::snapshot("solver." + std::string(gpu ? "gpu." : "cpu.") + regression::solver_case_id(name),
        {{"method", name}, {"workload_version", 1}, {"h", .001}, {"count", 101}}, values);
}
std::vector<std::pair<std::string, bool>> solvers() {
    std::vector<std::pair<std::string, bool>> result;
    for (const auto& name : regression::solver_cases()) for (bool gpu : {false, true}) result.emplace_back(name, gpu);
    return result;
}
INSTANTIATE_TEST_SUITE_P(AllSolvers, SolverMethods, ::testing::ValuesIn(solvers()), [](const auto& info) {
    return std::string(info.param.second ? "gpu_" : "cpu_") + regression::solver_case_id(info.param.first);
});
TEST(ConvergenceCpu, EulerAndRK4RetainOrder) {
    System sys; sys.vars = {"x", "y"}; sys.rhs = {"-x", "-2*y"};
    const auto a = parameters(); const double ic[] = {1, 1};
    for (Scheme scheme : {Scheme::Euler, Scheme::RK4}) {
        KrsCpuStep step; ASSERT_NO_THROW(compile(step, codegen_scheme(sys, scheme)));
        std::vector<double> errors;
        for (int n : {50, 100, 200}) {
            std::vector<std::vector<double>> out;
            ASSERT_TRUE(computePhasePortraitCPU_custom(step.fn(), ic, 2, a.data(), (int)a.size(), 1.0 / n, n + 1, 0, out));
            errors.push_back(std::fabs(out.back()[0] - std::exp(-1.0)));
        }
        const double order = std::log2(errors[0] / errors[1]);
        EXPECT_GT(order, scheme == Scheme::Euler ? .95 : 3.8);
        EXPECT_LT(order, scheme == Scheme::Euler ? 1.1 : 4.2);
        EXPECT_LT(errors[2], errors[1]);
        regression::snapshot("convergence.cpu." + std::to_string((int)scheme),
            {{"method", (int)scheme}, {"steps", {50, 100, 200}}}, errors);
    }
}
TEST(CompilerCpu, RejectsOutOfRangeAndSupportsMove) {
    KrsCpuStep step; std::vector<KrsCpuDiag> diags;
    EXPECT_FALSE(step.compile("X[2] += h;", 2, 5, diags)); EXPECT_FALSE(diags.empty());
    ASSERT_TRUE(step.compile("X[0] += h;", 2, 5, diags));
    KrsCpuStep moved(std::move(step)); EXPECT_NE(moved.fn(), nullptr); EXPECT_EQ(step.fn(), nullptr);
    step = std::move(moved); EXPECT_NE(step.fn(), nullptr); EXPECT_EQ(moved.fn(), nullptr);
}
TEST(CompilerCpu, ExtendedPrecisionsRetainSubDoubleIncrementsAcrossTheModuleBoundary) {
    const double delta = std::ldexp(1., -80);
    for (const auto precision : {KrsCpuPrec::DD, KrsCpuPrec::QD}) {
        KrsCpuStep step; std::vector<KrsCpuDiag> diags;
        ASSERT_TRUE(step.compile("X[0] += a[0];", 1, 1, precision, diags));
        EXPECT_EQ(step.fn(), nullptr);
        double difference = 0;
        if (precision == KrsCpuPrec::DD) {
            ASSERT_NE(step.fn_dd(), nullptr); EXPECT_EQ(step.fn_qd(), nullptr);
            ucuda::dd x[1] = {1.}, a[1] = {delta}, h(.1);
            for (int i = 0; i < 16; ++i) step.fn_dd()(x, a, &h);
            difference = (double)(x[0] - ucuda::dd(1.));
        } else {
            ASSERT_NE(step.fn_qd(), nullptr); EXPECT_EQ(step.fn_dd(), nullptr);
            ucuda::qd x[1] = {1.}, a[1] = {delta}, h(.1);
            for (int i = 0; i < 16; ++i) step.fn_qd()(x, a, &h);
            difference = (double)(x[0] - ucuda::qd(1.));
        }
        EXPECT_EQ(difference, 16 * delta);
        regression::snapshot("precision.cpu." + std::to_string((int)precision),
            {{"precision", (int)precision}, {"increment", delta}, {"repetitions", 16}}, {difference});
    }
}
TEST(SerializationCpu, LegacyFixturesPreserveValuesAndNewNewtonOptionsRoundTrip) {
    const auto root = std::filesystem::path(UCUDA_TEST_SOURCE) / "tests/fixtures/library/Dahlquist 2D/sessions";
    auto read = [&](const char* name) { std::ifstream in(root / name); if (!in) throw std::runtime_error("Missing session fixture");
        return std::string(std::istreambuf_iterator<char>(in), {}); };
    PhaseAnalysisSession phase;
    phase.numeric_precision = "quad_full";
    ASSERT_TRUE(session_from_json(read("legacy-phase.json"), phase));
    EXPECT_EQ(phase.numeric_precision, "double");
    EXPECT_EQ(session_to_json(phase).find("\"numeric_precision\""), std::string::npos);
    EXPECT_EQ(phase.step_h, "0.02"); EXPECT_EQ(phase.sim_time, "12"); EXPECT_EQ(phase.projections.size(), 1u);
    OrderAnalysisSession order; ASSERT_TRUE(session_from_json_order(read("_last_order.json"), order));
    ASSERT_EQ(order.configs.size(), 1u); EXPECT_EQ(order.configs[0].label, "legacy order");
    EXPECT_EQ(order.configs[0].numeric_precision, "double");
    EXPECT_EQ(order.configs[0].axis_x_n_text, "6"); EXPECT_FALSE(order.configs[0].use_gpu);
    order.configs[0].newton.tol = "3e-13"; order.configs[0].newton.max_iters = "31"; order.configs[0].newton.full = false;
    const auto saved = session_to_json_order(order);
    OrderAnalysisSession loaded; ASSERT_TRUE(session_from_json_order(saved, loaded));
    EXPECT_EQ(loaded.configs[0].newton.tol, "3e-13"); EXPECT_EQ(loaded.configs[0].newton.max_iters, "31");
    EXPECT_FALSE(loaded.configs[0].newton.full); EXPECT_EQ(session_to_json_order(loaded), saved);
    NetworkSession network; ASSERT_TRUE(session_from_json_network(read("_last_network.json"), network));
    ASSERT_EQ(network.configs.size(), 1u); EXPECT_EQ(network.configs[0].h_text, "0.025");
    EXPECT_EQ(network.configs[0].nodes.size(), 2u); EXPECT_EQ(network.configs[0].nodes[1].label, "B");
    const auto net = session_to_json_network(network);
    NetworkSession netLoaded; ASSERT_TRUE(session_from_json_network(net, netLoaded));
    EXPECT_EQ(session_to_json_network(netLoaded), net);
}

template<class State, class Config, class Save, class Load>
void check_numeric_precision(std::vector<Config> State::* member, Save save, Load load) {
    State original, restored;
    auto& configs = original.*member;
    configs.emplace_back();
    EXPECT_EQ(configs.front().numeric_precision, "double");
    EXPECT_EQ(save(original).find("\"numeric_precision\""), std::string::npos);
    // Keep an unrecognised format intact so a run can reject it explicitly.
    for (const char* mode : {"float", "quad_full", "octuple_full", "future_format"})
        configs.emplace_back().numeric_precision = mode;
    const auto json = save(original);
    ASSERT_TRUE(load(json, restored));
    const auto& loaded = restored.*member;
    ASSERT_EQ(loaded.size(), configs.size());
    for (size_t i = 0; i < configs.size(); ++i)
        EXPECT_EQ(loaded[i].numeric_precision, configs[i].numeric_precision) << "config " << i;
}

TEST(SerializationCpu, NumericPrecisionRoundTripsPerConfiguration) {
    PhaseAnalysisState phase, restored;
    ASSERT_TRUE(session_from_json(R"({"numeric_precision":"quad_full"})", restored));
    EXPECT_EQ(restored.numeric_precision, "quad_full");
    EXPECT_FALSE(session_from_json(R"({"numeric_precision":128})", restored));
    EXPECT_EQ(restored.numeric_precision, "quad_full");
    for (const char* mode : {"float", "quad_full", "octuple_full", "future_format", "double"}) {
        phase.numeric_precision = mode;
        ASSERT_TRUE(session_from_json(session_to_json(phase), restored));
        EXPECT_EQ(restored.numeric_precision, mode);
    }
    check_numeric_precision(&BifurcationAnalysisState::diagrams, session_to_json_parametric, session_from_json_parametric);
    check_numeric_precision(&LLEAnalysisState::curves, session_to_json_lle, session_from_json_lle);
    check_numeric_precision(&LyapunovSpectrumAnalysisState::curves, session_to_json_ls, session_from_json_ls);
    check_numeric_precision(&SignalMetricsAnalysisState::configs, session_to_json_metrics, session_from_json_metrics);
    check_numeric_precision(&Dft1DAnalysisState::configs, session_to_json_dft1d, session_from_json_dft1d);
    check_numeric_precision(&OrderAnalysisState::configs, session_to_json_order, session_from_json_order);
    check_numeric_precision(&FastSyncAnalysisState::configs, session_to_json_fastsync, session_from_json_fastsync);
    check_numeric_precision(&BasinsAnalysisState::configs,
        [](const BasinsAnalysisState& s) { return basins_state_to_json(s, {}); },
        [](const std::string& json, BasinsAnalysisState& s) {
            std::vector<std::vector<Projection>> projections;
            BasinsSlotsAfterLoad slots;
            return basins_state_from_json(json, s, projections, slots);
        });
}

// Error(t) вкладки Order: RK4 на Лоренце (t_max = 1, до развития хаоса).
// При h -> h/2 ошибка против h/2 должна падать в 2^4 = 16 раз, против DOP853 — тоже;
// оценка Ричардсона по h/2 обязана совпасть с ошибкой против DOP853.
ErrTimeRequest lorenz_errt(double h, bool half) {
    System sys; sys.vars = {"x", "y", "z"}; sys.params = {"sigma", "r", "b"};
    sys.rhs = {"sigma*(y-x)", "x*(r-z)-y", "x*y-b*z"};
    ErrTimeRequest req;
    req.krs_body = codegen_scheme(sys, Scheme::RK4);
    req.amountOfX = 3;
    req.initial_conditions = {1.0, 1.0, 1.0};
    req.values.assign(4 + kSchemeTailSlots, 0.0);
    req.values[0] = .5; req.values[1] = 10; req.values[2] = 28; req.values[3] = 8.0 / 3.0;
    scheme_fill_tail(req.values.data() + 4, "4", NewtonSettings{});
    req.h = h; req.t_max = 1.0;
    req.ref_is_half = half;
    req.ref_substeps = half ? 2 : 4;
    if (!half) req.ref_krs_body = codegen_scheme(sys, Scheme::DOP853);
    req.order_p = 4;
    req.max_points = 64;
    return req;
}
TEST(ErrTimeCpu, Rk4LorenzConvergesWithFourthOrderAgainstHalfStepAndDop853) {
    std::vector<double> half, ref;
    for (double h : {0.01, 0.005, 0.0025}) {
        const ErrTimeResult a = run_order_error_time(lorenz_errt(h, true));
        ASSERT_TRUE(a.ok) << a.error;
        const ErrTimeResult b = run_order_error_time(lorenz_errt(h, false));
        ASSERT_TRUE(b.ok) << b.error;
        EXPECT_FALSE(a.diverged); EXPECT_FALSE(b.diverged);
        EXPECT_EQ(a.n_steps, (long long)std::llround(1.0 / h));
        EXPECT_LE(a.t.size(), 64u + 1u); EXPECT_DOUBLE_EQ(a.t.back(), 1.0);
        ASSERT_EQ(a.e_var.size(), 3u); ASSERT_EQ(a.e_rich.size(), a.t.size());
        EXPECT_GE(a.max_norm, a.rms_norm);
        // Ричардсон по h/2 — оценка той же ошибки, что даёт эталон DOP853.
        EXPECT_NEAR(a.max_rich / b.max_norm, 1.0, 0.1) << "h = " << h;
        half.push_back(a.max_norm); ref.push_back(b.max_norm);
    }
    for (size_t i = 1; i < half.size(); ++i) {
        EXPECT_GT(half[i - 1] / half[i], 14.0); EXPECT_LT(half[i - 1] / half[i], 18.0);
        EXPECT_GT(ref[i - 1] / ref[i], 14.0);  EXPECT_LT(ref[i - 1] / ref[i], 18.0);
    }
}
TEST(SerializationCpu, OrderErrTimeFieldsRoundTripAndLegacyDefaults) {
    const auto root = std::filesystem::path(UCUDA_TEST_SOURCE) / "tests/fixtures/library/Dahlquist 2D/sessions";
    std::ifstream in(root / "_last_order.json"); ASSERT_TRUE(in.good());
    const std::string legacy((std::istreambuf_iterator<char>(in)), {});
    OrderAnalysisSession order; ASSERT_TRUE(session_from_json_order(legacy, order));
    ASSERT_EQ(order.configs.size(), 1u);
    const OrderConfig def;
    EXPECT_EQ(order.configs[0].errt_ref, def.errt_ref);
    EXPECT_EQ(order.configs[0].errt_ref_scheme, def.errt_ref_scheme);
    EXPECT_EQ(order.configs[0].errt_norm, def.errt_norm);
    OrderConfig& c = order.configs[0];
    c.calc_kind = kOrderCalcErrT; c.errt_ref = kErrTimeRefScheme; c.errt_ref_scheme = "DOPRI78";
    c.errt_ref_substeps_text = "8"; c.errt_order_text = "4"; c.errt_norm = kErrTimeNormL2;
    const auto saved = session_to_json_order(order);
    OrderAnalysisSession loaded; ASSERT_TRUE(session_from_json_order(saved, loaded));
    const OrderConfig& l = loaded.configs[0];
    EXPECT_EQ(l.calc_kind, kOrderCalcErrT); EXPECT_EQ(l.errt_ref, kErrTimeRefScheme);
    EXPECT_EQ(l.errt_ref_scheme, "DOPRI78"); EXPECT_EQ(l.errt_ref_substeps_text, "8");
    EXPECT_EQ(l.errt_order_text, "4"); EXPECT_EQ(l.errt_norm, kErrTimeNormL2);
    EXPECT_EQ(session_to_json_order(loaded), saved);
    std::vector<OrderPlotWindow> wins(1); wins[0].kind = OrderPlotWindow::Kind::ErrT; wins[0].errt_show_vars = true;
    std::vector<OrderPlotWindow> wl;
    ASSERT_TRUE(session_from_json_order_windows(session_to_json_order_windows(wins), wl));
    ASSERT_EQ(wl.size(), 1u); EXPECT_EQ(wl[0].kind, OrderPlotWindow::Kind::ErrT); EXPECT_TRUE(wl[0].errt_show_vars);
}
void cancelled_sweep_recovers(bool gpu) {
    System sys; sys.vars = {"x", "y"}; sys.params = {"p"}; sys.rhs = {"-p*x", "-2*p*y"};
    ParametricEngine engine;
    Bifurcation1DRequest request; regression::sweep_request(request, codegen_scheme(sys, Scheme::RK4));
    request.use_cpu = !gpu; request.emit_all_samples = true;
    request.cancel = std::make_shared<std::atomic<bool>>(true);
    const auto stopped = engine.run_bifurcation_1d(request);
    EXPECT_TRUE(stopped.cancelled); EXPECT_FALSE(stopped.ok);
    request.cancel->store(false);
    const auto recovered = engine.run_bifurcation_1d(request);
    ASSERT_TRUE(recovered.ok) << recovered.error; EXPECT_FALSE(recovered.cancelled);
    EXPECT_EQ(recovered.bifurcation_points.size(), 4u);
}
TEST(CancellationCpu, CancelledSweepReleasesResourcesAndEngineCanRunAgain) { cancelled_sweep_recovers(false); }

template<class Session>
void failed_worker() {
    Session s;
    s.configs.emplace_back();
    s.running_config_index = 0;
    s.in_flight = true;
    s.last_run_succeeded = true;
    s.compute_start_time = std::chrono::steady_clock::now();
    using Result = decltype(s.run_future.get());
    std::promise<Result> worker;
    s.run_future = worker.get_future();
    Result failed;
    if constexpr (std::is_same_v<Result, NeuralOutcome>) failed.result.error = "worker failed";
    else failed.error = "worker failed";
    worker.set_value(std::move(failed));
    ASSERT_TRUE(s.poll());
    EXPECT_FALSE(s.in_flight);
    EXPECT_FALSE(s.last_run_succeeded);
    EXPECT_FALSE(s.configs.front().last_run_ok);
    EXPECT_EQ(s.configs.front().last_error, "worker failed");
}

TEST(CancellationCpu, WorkerErrorsAreNotSuccessfulRuns) {
    failed_worker<Dft1DAnalysisSession>();
    failed_worker<SignalMetricsAnalysisSession>();
    failed_worker<FastSyncAnalysisSession>();
    failed_worker<OrderAnalysisSession>();
    failed_worker<NetworkSession>();
    failed_worker<NeuralSession>();
}

TEST(CancellationGpu, CancelledSweepReleasesResourcesAndEngineCanRunAgain) {
    ASSERT_EQ(cuInit(0), CUDA_SUCCESS); cancelled_sweep_recovers(true);
}
TEST(CacheGpu, SwitchingModulesAndCompileFailurePreserveCachedResults) {
    ASSERT_EQ(cuInit(0), CUDA_SUCCESS);
    NvrtcEngine engine;
    auto run = [&](const char* body) {
        if (!engine.compile(body, 1)) throw std::runtime_error(engine.error());
        std::vector<std::vector<std::vector<double>>> out;
        if (!engine.run_phase_portraits({1}, 1, {.5}, .125, 9, 0, out)) throw std::runtime_error(engine.error());
        return out;
    };
    const auto initial = run("X[0] += h;");
    const auto other = run("X[0] -= h;"); EXPECT_NE(initial, other);
    EXPECT_FALSE(engine.compile("this is invalid CUDA;", 1));
    EXPECT_EQ(run("X[0] += h;"), initial);
}
void explicit_time_trajectory(bool gpu, Scheme scheme = Scheme::RK4) {
    System sys; sys.vars = {"x"}; sys.rhs = {"t"};
    const auto body = codegen_scheme(sys, scheme);
    const std::vector<double> a = parameters();
    std::vector<std::vector<double>> result;
    if (gpu) {
        NvrtcEngine engine; ASSERT_TRUE(engine.compile(body, 1)) << engine.error();
        for (int repeat = 0; repeat < 2; ++repeat) {
            std::vector<std::vector<std::vector<double>>> out;
            ASSERT_TRUE(engine.run_phase_portraits({0}, 1, a, .01, 101, 20, out)) << engine.error();
            result = out.at(0);
            for (size_t i = 0; i < result.size(); ++i) EXPECT_NEAR(result[i][0], .5 * std::pow(.2 + .01*i, 2), 1e-12);
        }
    } else {
        KrsCpuStep step; std::vector<KrsCpuDiag> diags;
        ASSERT_TRUE(step.compile(body, 1, (int)a.size(), diags)); ASSERT_TRUE(step.has_time());
        const double ic = 0;
        for (int repeat = 0; repeat < 2; ++repeat) {
            step.step_index(0);
            ASSERT_TRUE(computePhasePortraitCPU_custom(step.fn(), &ic, 1, a.data(), (int)a.size(), .01, 101, 20, result));
            for (size_t i = 0; i < result.size(); ++i) EXPECT_NEAR(result[i][0], .5 * std::pow(.2 + .01*i, 2), 1e-12);
        }
    }
    ASSERT_EQ(result.size(), 101u);
    const auto id = std::string("time.") + (gpu ? "gpu" : "cpu")
        + (scheme == Scheme::RK6 ? ".rk6" : "");
    regression::snapshot(id, {{"rhs", "t"}, {"h", .01}, {"skip", 20}, {"count", 101}}, {result.front()[0], result.back()[0]});
    EXPECT_THROW(codegen_scheme(sys, Scheme::ComplexCD), std::runtime_error);
}
TEST(TimeCpu, NonAutonomousStagesTransientAndRepeatedRunStartAtTheCorrectTime) { explicit_time_trajectory(false); }
TEST(TimeGpu, NonAutonomousStagesTransientAndRepeatedRunStartAtTheCorrectTime) {
    ASSERT_EQ(cuInit(0), CUDA_SUCCESS); explicit_time_trajectory(true);
}
TEST(TimeCpu, RK6UsesStageTimes) { explicit_time_trajectory(false, Scheme::RK6); }
TEST(TimeGpu, RK6UsesStageTimes) {
    ASSERT_EQ(cuInit(0), CUDA_SUCCESS);
    explicit_time_trajectory(true, Scheme::RK6);
}
TEST(MatrixCpu, EveryBuiltinEnumIsEnumerated) {
    EXPECT_EQ(methods().size(), 2u * regression::builtin_cases().size());
    EXPECT_EQ((int)Scheme::Euler, 0);
#ifdef UCUDA_TEST_REFERENCE
    const std::filesystem::path file = std::filesystem::path(UCUDA_TEST_REFERENCE) / "codegen.hpp";
#else
    const std::filesystem::path file = std::filesystem::path(UCUDA_TEST_SOURCE) / "libs/equations/include/ucuda/equations/codegen.hpp";
#endif
    std::ifstream in(file); ASSERT_TRUE(in.good());
    const std::string source{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    const auto begin = source.find("enum class Scheme {"); ASSERT_NE(begin, std::string::npos);
    const auto end = source.find("};", begin); ASSERT_NE(end, std::string::npos);
    std::istringstream names(source.substr(begin + 19, end - begin - 19));
    size_t count = 0;
    std::set<std::string> declared, covered;
    for (std::string name; std::getline(names, name, ',');)
        if (name.find_first_not_of(" \r\n\t") != std::string::npos) {
            name.erase(0, name.find_first_not_of(" \r\n\t"));
            name.erase(name.find_last_not_of(" \r\n\t") + 1);
            declared.insert(name); ++count;
        }
    for (const auto& c : regression::builtin_cases()) {
        EXPECT_TRUE(covered.insert(c.name).second);
        const auto display = regression::builtin_display_name(c.scheme);
        EXPECT_EQ(scheme_from_name(display), c.scheme);
        if (c.scheme != Scheme::Map) {
            int order = 0; bool symmetric = false;
            EXPECT_TRUE(builtin_scheme_traits(display, &order, &symmetric)); EXPECT_GT(order, 0);
        }
    }
    EXPECT_EQ(declared, covered);
    EXPECT_EQ(count, regression::builtin_cases().size()) << "New enum values need explicit test matrix coverage";
}
TEST(MatrixCpu, EveryAnalysisFacadeHasAWorkload) {
#ifdef UCUDA_TEST_REFERENCE
    const auto path = std::filesystem::path(UCUDA_TEST_REFERENCE) / "parametric_engine.h";
#else
    const auto path = std::filesystem::path(UCUDA_TEST_SOURCE) / "libs/cuda/include/ucuda/cuda/parametric_engine.h";
#endif
    std::ifstream in(path); ASSERT_TRUE(in.good());
    const std::string source{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    std::set<std::string> declared, covered;
    const std::regex method("\\b\\w+Result\\s+(run_\\w+)\\s*\\(");
    for (auto i = std::sregex_iterator(source.begin(), source.end(), method); i != std::sregex_iterator(); ++i)
        declared.insert((*i)[1].str());
    for (const auto& c : regression::analysis_cases()) {
        std::string name = c.name;
        covered.insert(name == "dft" ? "run_dft_1d" : name == "metrics" ? "run_signal_metrics" : "run_" + name);
        EXPECT_TRUE(c.cpu || c.gpu);
    }
    EXPECT_EQ(declared, covered) << "New analysis APIs need a test and benchmark scenario";
}
class MethodAnalysisMatrix : public ::testing::TestWithParam<std::pair<int, bool>> {};
TEST_P(MethodAnalysisMatrix, SupportedAnalysisPaths) {
    const auto [value, gpu] = GetParam();
    const auto method = (Scheme)value;
    ParametricEngine engine;
    for (const auto& family : regression::analysis_cases()) {
        if (!(gpu ? family.gpu : family.cpu)) continue;
        const std::string name = family.name;
        SCOPED_TRACE(regression::builtin_display_name(method) + "/" + name);
        std::vector<double> values;
        ASSERT_NO_THROW(values = regression::analysis_workload(engine, name, gpu, nullptr, true, method, true));
        regression::snapshot("matrix." + std::string(gpu ? "gpu." : "cpu.") + std::to_string(value) + "." + name,
            {{"method", regression::builtin_display_name(method)}, {"analysis", name}, {"workload_version", 1}}, values);
    }
}
std::vector<std::pair<int, bool>> analysis_matrix_methods() {
    auto values = methods();
    values.erase(std::remove_if(values.begin(), values.end(), [](const auto& v) { return v.first == (int)Scheme::Map; }), values.end());
    return values;
}
INSTANTIATE_TEST_SUITE_P(FullMatrix, MethodAnalysisMatrix, ::testing::ValuesIn(analysis_matrix_methods()), [](const auto& info) {
    return std::string(info.param.second ? "gpu_" : "cpu_") + regression::builtin_case_name(info.param.first);
});
TEST(ValidationCpu, RejectsUnsupportedInitialConditionLyapunovSweeps) {
    System sys; sys.vars = {"x", "y"}; sys.params = {"p"}; sys.rhs = {"-p*x", "-2*p*y"};
    ParametricEngine engine;
    LLE1DRequest lle; regression::sweep_request(lle, codegen_scheme(sys, Scheme::RK4)); lle.use_cpu = true;
    const auto lr = engine.run_lle_1d(lle); EXPECT_FALSE(lr.ok); EXPECT_FALSE(lr.error.empty());
    LS1DRequest ls; regression::sweep_request(ls, codegen_scheme(sys, Scheme::RK4)); ls.use_cpu = true;
    const auto sr = engine.run_ls_1d(ls); EXPECT_FALSE(sr.ok); EXPECT_FALSE(sr.error.empty());
}
class AnalysisFamilies : public ::testing::TestWithParam<std::pair<std::string, bool>> {};
TEST_P(AnalysisFamilies, ReferenceWorkload) {
    const auto& [name, gpu] = GetParam();
    if (gpu) ASSERT_EQ(cuInit(0), CUDA_SUCCESS);
    ParametricEngine engine;
    std::vector<double> values;
    ASSERT_NO_THROW(values = regression::analysis_workload(engine, name, gpu));
    regression::snapshot("analysis." + std::string(gpu ? "gpu." : "cpu.") + name,
        {{"workload", name}, {"workload_version", 1}, {"model", "linear_decay_p1"}, {"backend", gpu ? "gpu" : "cpu"}}, values);
}
std::vector<std::pair<std::string, bool>> families() {
    std::vector<std::pair<std::string, bool>> result;
    for (const auto& c : regression::analysis_cases()) {
        if (c.cpu) result.emplace_back(c.name, false);
        if (c.gpu) result.emplace_back(c.name, true);
    }
    return result;
}
INSTANTIATE_TEST_SUITE_P(AllAnalyses, AnalysisFamilies, ::testing::ValuesIn(families()), [](const auto& info) {
    return std::string(info.param.second ? "gpu_" : "cpu_") + info.param.first;
});
}
