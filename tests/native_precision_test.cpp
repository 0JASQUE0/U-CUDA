// End-to-end test of the normal tab sessions and the packaged precision worker.
#include "ucuda/analysis/analysis_session.h"
#include "ucuda/analysis/network_session.h"
#include "ucuda/analysis/neural_session.h"
#include "ucuda/analysis/order_session.h"
#include "ucuda/cuda/parametric_engine.h"
#include "ucuda/equations/codegen.hpp"
#include "ucuda/platform/platform_paths.h"
#include "ucuda/platform/precision_worker.h"
#include "ucuda/storage/data_export.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <type_traits>

std::string exe_dir() { return platform::executable_dir(); }

#ifdef _WIN32
namespace {
namespace fs = std::filesystem;

void check(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

void check_close(double actual, double expected, const char* name) {
    check(std::abs(actual-expected) < 1e-12, std::string(name) + " got " + std::to_string(actual)
          + ", expected " + std::to_string(expected));
}

template<class Session>
void finish(Session& s) {
    check(s.in_flight, "Session did not start");
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(90);
    while (s.in_flight) {
        if (std::chrono::steady_clock::now() > deadline) {
            s.request_cancel();
            throw std::runtime_error("Timed out waiting for the session");
        }
        s.poll();
        if (s.in_flight) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    check(!s.cancel_token, "Session did not release its cancellation token");
}

std::ifstream csv(const PrecisionOutput& out, const std::string& mode, bool metrics = false) {
    check(out.cuda, "Expected CUDA integration");
    check(out.mode == mode, "Wrong precision recorded for " + mode);
    std::ifstream input(fs::u8path(out.csv));
    std::string line;
    const char* header = metrics ?
        "i,j,x,y,max,min,range,mean,mean_freq,median_freq,variance,mobility,complexity,"
        "interval_max,interval_min,interval_range,interval_mean,volume" :
        "i,j,x,y,value,aux,class,third";
    check(std::getline(input, line) && line == header, "Missing or invalid CSV " + out.csv);
    check(input.peek() != std::char_traits<char>::eof(), "Empty CSV " + out.csv);
    return input;
}

void check_csv_copy(const fs::path& source, const fs::path& exported) {
    std::ifstream src(source, std::ios::binary);
    std::ifstream copy(exported, std::ios::binary);
    using Bytes = std::istreambuf_iterator<char>;
    check(src && copy && std::equal(Bytes(src), Bytes(), Bytes(copy), Bytes()),
          "Missing or modified CSV: " + exported.u8string());
}

void phase(const fs::path& dir) {
    PhaseAnalysisSession s;
    s.sys.vars = s.vars = {"x", "y", "z"};
    s.sys.rhs = {"-1", "-1", "-1"};
    s.step_h = "1";
    s.skip_time = "0";
    s.sim_time = "4";
    s.ic_sets.resize(1);
    auto& ic = s.ic_sets[0].values;
    ic["x"] = "1.00000001";
    ic["y"] = "1." + std::string(19, '0') + "1";
    ic["z"] = "1." + std::string(39, '0') + "1";
    // One Euler step subtracts 1. Each wider type resolves one further increment.
    const double delta[] = {1e-8, 1e-20, 1e-40};
    int retained = 0;
    for (const std::string mode : {"float", "double", "quad_full", "octuple_full"}) {
        s.numeric_precision = mode;
        check(s.recompute_async(), "Phase launch " + mode);
        finish(s);
        check(s.result.ok, "Phase " + mode + " " + s.result.error);
        const auto& point = s.result.trajectories.at(0).at(1);
        for (int j = 0; j < 3; ++j)
            check(j < retained ? std::abs(point.at(j)/delta[j]-1) < 1e-7 : point.at(j) == 0,
                  "Phase " + mode + " lost or invented a digit in " + s.vars[j]);
        if (mode != "double") {
            auto input = csv(s.result.precision_output, mode);
            if (retained >= 2) {
                const auto dest = dir / ("phase-" + mode + ".csv");
                check(data_export::export_phase(s.result, s.result.snapshot, dest.u8string()), "Phase export failed");
                check_csv_copy(fs::u8path(s.result.precision_output.csv), dest);
            }
            std::string line, cell;
            std::getline(input, line);
            std::istringstream first(line);
            for (int i = 0; i < 8; ++i) {
                check(bool(std::getline(first, cell, ',')), "Truncated Phase CSV");
                if ((i == 5 && retained >= 2) || (i == 7 && retained == 3))
                    check(cell.size() > 18 && std::stod(cell) == 1 && cell.find_first_of("123456789", 2) != std::string::npos,
                          "Phase export was rounded to the plot's double");
            }
        }
        ++retained;
    }

    // Literals inside the equation and parameters must reach the solver as text.
    s.sys.rhs[0] = "1.0000000000000000000000000000000000000001-1";
    s.sys.params = s.params = {"rate"};
    s.sys.rhs[1] = "rate-1";
    s.param_values["rate"] = "1.0000000000000000000000000000000000000001";
    ic["x"] = ic["y"] = "0";
    s.ic_sets.push_back(s.ic_sets.front());
    s.ic_sets.back().values["x"] = "1";
    check(s.recompute_async(), "Multi-IC Phase launch");
    finish(s);
    check(s.result.ok && s.result.trajectories.size() == 2, "Multi-IC Phase " + s.result.error);
    check_close(s.result.trajectories.at(0).at(1).at(0)/1e-40, 1, "Octuple expression literal");
    check_close(s.result.trajectories.at(0).at(1).at(1)/1e-40, 1, "Octuple parameter");
    check(data_export::export_phase(s.result, s.result.snapshot, (dir/"merged.csv").u8string()),
          "Multi-IC Phase export");
    std::ifstream merged(dir/"merged.csv");
    std::string header;
    check(std::getline(merged, header) && header == "ic,i,j,x,y,value,aux,class,third" &&
          fs::is_regular_file(dir/"merged_trajectory_peaks.csv"), "Multi-IC Phase CSV");
    check(s.result.additional_ic_dirs.size()==1, "Missing second trajectory input");
    const auto first_dir = fs::u8path(s.result.precision_output.csv).parent_path();
    const auto second_dir = fs::u8path(s.result.additional_ic_dirs.front());
    for (const char* name : {"job.txt","meta.json"}) {
        check_csv_copy(first_dir/name, dir/(std::string("merged_")+name));
        check_csv_copy(second_dir/name, dir/(std::string("merged_ic1_")+name));
    }
    check(fs::is_regular_file(dir/"merged_ic1_config.csv"), "Missing second trajectory configuration");

    const auto old_csv = s.result.precision_output.csv;
    const auto generation = s.data_generation;
    s.sim_time = "100000";
    check(s.recompute_async(), "Phase cancel launch");
    s.request_cancel();
    finish(s);
    check(s.result.ok && !s.result.error.empty() && s.data_generation == generation &&
          s.result.precision_output.csv == old_csv, "Cancellation replaced the previous Phase result");
    s.sim_time = "4";
    s.numeric_precision = "future_format";
    check(s.recompute_async(), "Phase invalid-format launch");
    finish(s);
    check(!s.result.ok && !s.result.error.empty(), "Unknown precision silently accepted");
}

void continuation_phase() {
    PhaseAnalysisSession s;
    s.sys.vars=s.vars={"x","y"};
    s.sys.rhs={"t","0"};
    s.numeric_precision="octuple_full";
    s.scheme="Euler"; s.step_h="1"; s.skip_time="0"; s.sim_time="3"; s.decimation="1";
    s.use_gpu = true;
    s.regenerate_krs();
    check(!s.prewarm_future.valid(), "Worker Phase scheduled a native double prewarm");
    s.obs_exprs={"y-1","t+x"};
    s.ic_sets.resize(1);
    s.ic_sets[0].values={{"x","0"},{"y","1.0000000000000000000000000000000000000001"}};
    s.continuation_active=s.continuation_mode=s.continuation_first_frame=true;
    for (int frame=0;frame<2;++frame) {
        check(s.recompute_async(),"Continuation launch");
        finish(s);
        check(s.result.ok,"Continuation "+s.result.error);
        const auto& row=s.result.trajectories.at(0).back();
        check_close(row.at(0),frame?6:1,"Time across frames");
        check_close(row.at(2)/1e-40,1,"Observable lost Octuple state");
        check_close(row.at(3),frame?10:3,"Timed observable");
    }
    s.continuation_active=s.continuation_mode=false;
    s.sim_time="64"; s.decimation="4";
    auto& plot=s.projections.emplace_back();
    plot.type=ProjType::RecurrencePlot;
    plot.rqa_source=rqa::Source::StateVector;
    plot.rqa_ic=0;
    plot.rqa_points_text="64";
    check(s.recompute_async(),"RQA launch");
    finish(s);
    check(s.result.ok && s.result.rqa_out.size()==1,"RQA "+s.result.error);
    const auto& matrix=s.result.rqa_out.front().res;
    check(matrix.ok && matrix.n==64 && s.result.trajectories.at(0).size()==16,
          "RQA used decimated grid "+matrix.error);
}

void nonlinear_phase() {
    PhaseAnalysisSession s;
    s.sys.vars = s.vars = {"x","y","z","w"};
    s.ic_sets.resize(1);
    s.step_h = ".01";
    s.skip_time = "0";
    s.sim_time = ".1";
    s.decimation = "1";
    s.adaptive.rtol = "1e-6";
    s.adaptive.atol = "1e-8";
    for (const std::string mode : {"float","double","quad_full","octuple_full"}) {
        s.numeric_precision = mode;
        for (const std::string scheme : {"DOP853","Implicit Midpoint","DAE RK4"}) {
            const bool dae = scheme=="DAE RK4";
            s.sys.dae_nx = dae ? 3 : -1;
            s.scheme = scheme;
            s.adaptive.enabled = scheme=="DOP853";
            s.ic_sets.front().values = {{"x","3"},{"y","2"},{"z","1"},{"w","1"}};
            s.sys.rhs = {"-x*w","-2*y*w","-3*z*w",dae ? "w-x/3" : "-w*w"};
            check(s.recompute_async(), "Nonlinear 4D launch");
            finish(s);
            const auto context = scheme+" "+mode;
            check(s.result.ok,context+" "+s.result.error);
            const auto& data = s.result.trajectories.at(0);
            check(data.size()==10,"Nonlinear time grid "+context);
            for (size_t i=0;i<data.size();++i) {
                const double w=1/(1+.01*i);
                const double exact[]={3*w,2*w*w,w*w*w,w};
                for (int j=0;j<4;++j)
                    check(std::abs(data[i].at(j)-exact[j]) < (scheme=="Implicit Midpoint" ? 5e-5 : 4e-6),
                          "Nonlinear solution "+context+" component "+std::to_string(j));
                if (dae) check(std::abs(data[i][3]-data[i][0]/3)<2e-6,"Algebraic constraint "+context);
            }
        }
    }
}

void vector_phase(const fs::path& dir) {
    PhaseAnalysisSession s;
    s.sys.vars = s.vars = {"x", "y", "z", "w"};
    s.sys.rhs = {"w", "-y", "-z", "-w"};
    s.step_h = ".01";
    s.skip_time = "0";
    s.sim_time = ".1";
    s.decimation = "1";
    s.ic_sets.resize(1);
    auto& ic = s.ic_sets[0].values;
    ic = {{"x","0"},{"y","2"},{"z","3"},{"w","1"}};
    auto& user = s.custom_schemes.emplace_back();
    user.name = "UserEuler";
    user.order = 1;
    user.body = "X[0] += h*X[3]; for(int i=1;i<AMOUNTOFX;++i) X[i] -= h*X[i];";
    s.adaptive.enabled = true;
    s.adaptive.rtol = "1e-5";
    s.adaptive.atol = "1e-7";
    s.adaptive.h0 = ".1";
    for (const std::string mode : {"float","double","quad_full","octuple_full"}) {
        s.numeric_precision = mode;
        for (const std::string scheme : {"RK45","UserEuler"}) {
            s.scheme = scheme;
            s.adaptive.raw_nodes = scheme == "UserEuler";
            check(s.recompute_async(), "4D adaptive Phase launch");
            finish(s);
            const auto& r = s.result;
            check(r.ok && r.adaptive, scheme + " " + mode + " " + r.error);
            const auto& trajectory = r.trajectories.at(0);
            const auto& last = trajectory.back();
            check(last.size()==4, "Missing 4th component");
            double t = .09;
            if (s.adaptive.raw_nodes) {
                const auto& times = r.times.at(0);
                t = .1;
                check(times.size()==trajectory.size() && times.front()==0 && std::abs(times.back()-t)<1e-7,
                      "Incorrect raw endpoint");
                check(std::adjacent_find(times.begin(),times.end(),std::greater_equal<double>())==times.end(),
                      "Non-increasing step times");
                check(r.step_stats.at(0).nacc>0 && r.step_stats.at(0).nrej>0,"Step rejections lost");
            } else check(trajectory.size()==10,"Wrong uniform grid");
            check(std::abs(last.at(3)-std::exp(-t)) < (scheme=="UserEuler" ? 3e-4 : 1e-5) &&
                  std::abs(last.at(0)+last.at(3)-1) < 3e-6,"4D coupled solution "+mode+" "+scheme);
            if (mode=="double" && scheme=="RK45") continue;
            const auto dest = dir / ("4d-" + mode + scheme + ".csv");
            check(r.precision_output.cuda && r.precision_output.compiled && r.precision_output.mode==mode &&
                  data_export::export_phase(r,r.snapshot,dest.u8string()), "4D export");
            std::ifstream input(dest);
            std::string line;
            check(std::getline(input,line) && line=="i,j,x,y,v0,v1,v2,v3","Missing 4D export columns");
        }
    }

    // Subtract 1 from an exact equation literal beyond Quad precision.
    s.adaptive.enabled = false;
    s.scheme = "Euler";
    s.step_h = "1";
    s.sim_time = "3";
    s.sys.rhs[3] = "1.0000000000000000000000000000000000000001-1";
    ic["w"] = "0";
    check(s.recompute_async(), "4D literal launch");
    finish(s);
    check(s.result.ok,s.result.error);
    check_close(s.result.trajectories.at(0).at(1).at(3)/1e-40,1,"Fourth coordinate literal");

    // A standalone Phase run can opt out of GPU while retaining Octuple.
    s.use_gpu=false;
    check(s.recompute_async(), "Explicit CPU launch");
    finish(s);
    check(s.result.ok && !s.result.precision_output.cuda && s.result.precision_output.compiled,
          "CPU selection did not use MPFR");
    check_close(s.result.trajectories.at(0).at(1).at(3)/1e-40,1,"CPU fourth coordinate literal");
    s.use_gpu=true;

    // Exercise the generated driver beyond the former adaptive array size.
    for (int i=4; i<40; ++i) {
        const auto key = "x" + std::to_string(i);
        s.sys.vars.push_back(key);
        s.sys.rhs.push_back("-"+key);
        ic[key] = std::to_string(i);
    }
    s.vars = s.sys.vars;
    s.sys.rhs[3] = "-w";
    s.scheme = "RK45";
    s.step_h = ".01";
    s.sim_time = ".1";
    s.adaptive.enabled = true;
    s.adaptive.raw_nodes = false;
    for (const std::string mode : {"float","double","quad_full","octuple_full"}) {
        s.numeric_precision = mode;
        check(s.recompute_async(), "40D adaptive launch");
        finish(s);
        check(s.result.ok && s.result.precision_output.cuda,"40D "+mode+" "+s.result.error);
        const auto& last = s.result.trajectories.at(0).back();
        check(last.size()==40 && std::abs(last.at(39)/39-std::exp(-.09))<1e-5,"40D last component");
    }
}

template<class Session, class Config>
void run(ParametricEngine& engine, Session& s, Config& c) {
    if (!s.run_async(engine, 0)) throw std::runtime_error(c.label + " launch " + c.last_error);
    finish(s);
    check(s.last_run_succeeded && c.last_run_ok && c.result.ok, c.label + " " + c.last_error + " " + c.result.error);
    csv(c.result.precision_output, c.numeric_precision, std::is_same_v<Config, SignalMetricsConfig>);
}

template<class Session, class Config>
Config& sweep(Session& s, std::vector<Config>& configs) {
    s.sys.vars = s.vars = {"x"};
    s.sys.params = s.params = {"rate"};
    s.sys.rhs = {"-rate*x"};
    auto& c = configs.emplace_back();
    c.numeric_precision = "quad_full";
    c.initial_conditions["x"] = "1";
    c.param_lo_text = "1";
    c.param_hi_text = "2";
    c.n_pts_text = "2";
    c.h_text = ".125";
    c.t_max_text = "1";
    c.transient_text = "0";
    return c;
}

void sweeps(ParametricEngine& engine, const fs::path& dir) {
    BifurcationAnalysisSession bd;
    auto& b = sweep(bd, bd.diagrams);
    check(!bd.prewarm_task(0), "Worker sweep scheduled a native double prewarm");
    b.plot_all_iterates = true;
    b.csv_save_enabled = true;
    b.csv_output_path = (dir/"missing"/"result.csv").u8string();
    run(engine, bd, b);
    check(b.result.error.empty() && !b.result.precision_output.save_error.empty(), "Lost CSV warning");
    check(data_export::export_bif1d(b.result, (dir/"retry.csv").string()), "Retry after failed autosave");
    check_csv_copy(fs::u8path(b.result.precision_output.csv), dir/"retry.csv");
    b.csv_save_enabled = false;
    check(b.result.record_steps == 8, "Bifurcation samples");
    check_close(b.result.bifurcation_points.at(0).at(0), .875, "Bifurcation first");
    check_close(b.result.bifurcation_points.at(1).at(7), std::pow(.75, 8), "Bifurcation last");

    b.continuation=true;
    b.continuation_reverse=true;
    run(engine,bd,b);
    check(b.result.precision_output.save_error.empty(), "Stale CSV warning");
    check(b.result.continuation_reverse,"Reverse continuation flag");
    check_close(b.result.bifurcation_points.at(1).front(),std::pow(.75,8)*.875,"Reverse sweep state");

    LLEAnalysisSession lle;
    auto& l = sweep(lle, lle.curves);
    check(!lle.prewarm_task(0), "Worker LLE scheduled a native double prewarm");
    l.nt_text = ".25";
    run(engine, lle, l);
    check_close(l.result.lyapunov.at(0), 8*std::log(.875), "LLE");

    LyapunovSpectrumAnalysisSession ls;
    auto& spectrum = sweep(ls, ls.curves);
    check(!ls.prewarm_task(0), "Worker LS scheduled a native double prewarm");
    ls.sys.vars = ls.vars = {"x", "y"};
    ls.sys.rhs.push_back("-2*rate*y");
    spectrum.initial_conditions["y"] = "1";
    spectrum.nt_text = ".25";
    run(engine, ls, spectrum);
    // The sum is log |det| per unit time for any orthonormal starting frame.
    const auto& exponents = spectrum.result.spectrum.at(1);
    check_close(exponents.at(0) + exponents.at(1), 8*(std::log(.75) + std::log(.5)), "LS sum");

    spectrum.classify=true;
    spectrum.lc.window=2; spectrum.lc.backtrans=1;
    spectrum.csv_save_enabled=true;
    spectrum.csv_output_path=(dir/"auto.csv").u8string();
    check(ls.run_async(engine,0),"CLV launch");
    finish(ls);
    check(spectrum.result.ok && spectrum.result.classification.size()==2*size_t(LSPlane::Count)
          && spectrum.result.classification.front()==0,"CLV classification "+spectrum.last_error);
    const auto source = fs::u8path(spectrum.result.precision_output.csv);
    const auto dest = dir / "spectrum.csv";
    check(data_export::export_ls1d(spectrum.result, dest.u8string()), "LS export failed");
    check_csv_copy(source, dest);
    check_csv_copy(source.parent_path() / "classification.csv", dir / "spectrum_classification.csv");
    check(spectrum.result.precision_output.save_error.empty(), "LS autosave failed");
    for (const char* suffix : {".csv","_classification.csv","_config.csv","_job.txt","_meta.json"})
        check_csv_copy(dir/(std::string("spectrum")+suffix),dir/(std::string("auto")+suffix));
    spectrum.csv_save_enabled=false;
    spectrum.classify=false;
    ls.sys.vars = ls.vars = {"x","y","z","w"};
    ls.sys.rhs = {"-rate*x","-rate*y","-rate*z","-rate*w"};
    spectrum.scheme = "RK45";
    spectrum.adaptive.enabled = true;
    spectrum.adaptive.rtol = "1e-11";
    spectrum.adaptive.atol = "1e-13";
    spectrum.initial_conditions["z"] = spectrum.initial_conditions["w"] = "1";
    spectrum.eps_text = "1e-5";
    check(ls.run_async(engine,0),"4D LS launch");
    finish(ls);
    check(spectrum.result.ok && spectrum.result.n_exponents==4, "4D LS " + spectrum.last_error);
    for (double value : spectrum.result.spectrum.at(1))
        check(std::abs(value+2)<2e-5,"4D LS exponent");

    SignalMetricsAnalysisSession metrics;
    auto& m = sweep(metrics, metrics.configs);
    check(!metrics.prewarm_task(0), "Worker metrics scheduled a native double prewarm");
    run(engine, metrics, m);
    check_close(m.result.values[SIGM_MAX].at(0), .875, "Metric maximum");
    const double mean = .75*(1-std::pow(.75, 8))/(1-.75)/8;
    check_close(m.result.values[SIGM_MEAN].at(1), mean, "Metric mean");

    Dft1DAnalysisSession dft;
    auto& d = sweep(dft, dft.configs);
    d.n_freq_text = "1+2";
    d.freq_hi_text = "2";
    d.window_type = 0;
    run(engine, dft, d);
    check(d.result.n_freq == 3 && d.result.ak_cos.size() == 6, "DFT shape");
    check_close(d.result.ak_cos.at(3), mean, "DFT zero frequency");
    check_close(d.result.bk_sin.at(3), 0, "DFT sine at zero frequency");

    // BDF needs one history per trajectory, including in the fixed-step DFT.
    dft.sys.vars = dft.vars = {"x","y","z","w"};
    dft.sys.rhs = {"-rate*x","z","w","w+y"};
    dft.sys.dae_nx = 3;
    d.scheme = kBdfSchemeDae;
    d.h_text = ".01";
    d.t_max_text = ".1";
    d.numeric_precision = "double";
    run(engine,dft,d);
    double dc = 0;
    for (int i=0;i<10;++i) dc += std::exp(-.01*i)/10;
    check(std::abs(d.result.ak_cos.at(0)-dc)<1e-5,"DAE BDF zero frequency");
}

void basins(ParametricEngine& engine) {
    BasinsAnalysisSession s;
    s.sys.vars = s.vars = {"x", "y"};
    s.sys.rhs = {"0", "0"};
    auto& c = s.configs.emplace_back();
    c.numeric_precision = "quad_full";
    c.axis_x_hi_text = "1.00000000000000000001";
    c.n_pts_text = "2";
    c.h_text = ".125";
    c.t_max_text = "1";
    c.transient_text = "0";
    run(engine, s, c);
    const auto& ids = c.result.basin_idx;
    check(ids.size() == 4 && ids[0] < 0 && ids[1] < 0 && ids[0] != ids[1] &&
          ids[0] == ids[2] && ids[1] == ids[3], "Basins fixed-point labels or grid order");
    const auto original = c.result.precision_output.csv;
    c.eps_dbscan_text = ".25";
    check(s.run_recluster_async(engine, 0), "Basins recluster failed to start");
    finish(s);
    check(s.last_run_succeeded && c.result.precision_output.csv != original, "Basins reused rounded features");
    csv(c.result.precision_output, c.numeric_precision);
    c.pp_t_max_text = ".25";
    c.pp_transient_text = "0";
    c.pp_use_gpu = false;
    s.request_phase_run(0);
    check(s.start_next_phase(), "Basins Phase failed to start");
    auto& ph = s.phase_slot(0).phase;
    finish(ph);
    check(ph.result.ok && ph.result.precision_output.cuda && ph.result.precision_output.mode == c.numeric_precision, "Basins Phase lost precision");
    const auto& exact = c.result.axis_x_text.at(1);
    check(std::stod(exact) == 1 && exact.size() > 18 && exact.find_first_of("123456789", 2) != std::string::npos,
          "Basins grid coordinate was rounded");
    check(std::any_of(ph.ic_sets.begin(), ph.ic_sets.end(), [&](const auto& ic) {
        return ic.values.at("x") == exact;
    }), "Basins Phase used a rounded grid coordinate");

    // Exercise the non-worker path with an incomplete second CUDA batch.
    c.numeric_precision="double";
    c.n_pts_text="183";
    c.axis_x_hi_text="1";
    c.axis_x_lo_text="-1";
    c.eps_dbscan_text=".0001";
    s.sys.params=s.params={"rate"};
    s.sys.rhs={"rate","rate"};
    c.param_values["rate"]="0";
    check(s.run_async(engine,0),"Native basin launch "+c.last_error);
    finish(s);
    check(c.result.ok && c.result.precision_output.csv.empty(),"Native basin run "+c.result.error);
    const auto& labels=c.result.basin_idx;
    check(labels.size()==183*183 && labels.front()<0 && labels.front()!=labels[182],
          "Invalid native basin shape or labels");
    for (size_t i=32768;i<labels.size();++i)
        check(labels[i]==labels[i%183],"Final CUDA batch lost its grid offset");
}

void fastsync(ParametricEngine& engine) {
    FastSyncAnalysisSession s;
    s.sys.vars = s.vars = {"x", "y", "z"};
    s.sys.rhs = {"1", "-2", "3"};
    auto& c = s.configs.emplace_back();
    c.numeric_precision = "octuple_full";
    c.ic_master = {{"x","1"},{"y","2"},{"z","3"}};
    c.k_forward["x"] = "2";
    c.k_backward["x"] = "1";
    c.iter_of_synchr_text = "1";
    c.pre_scaller_text = "2";
    c.h_text = ".125";
    c.window_text = ".375";
    c.t_max_text = ".5";
    c.error_estim = 4;
    c.err_var = 0;
    c.trace_mode = true;
    c.trace_point = 0;
    run(engine, s, c);
    check(c.result.n_pts_traj == 2 && c.result.amountOfX_traj == 3, "FastSync shape");
    check(c.result.traj_full == std::vector<double>({1, 2, 3, 1.25, 1.5, 3.75}), "FastSync sampling or layout");
    check_close(c.result.sync_error.at(1), std::pow(.75*.875, 2), "FastSync contraction");
    check(c.trace_pending && s.start_pending_trace(engine),"Octuple trace not started");
    finish(s);
    check(c.trace.ok && c.trace.err.size()==6 && c.trace.x0[0]==1,"Octuple trace " + c.trace.error);
    check_close(c.trace.err[0],1,"trace start");
    check_close(c.trace.err[3],std::pow(.75*.875,2),"trace reverse endpoint");
    c.run_method=2; c.gn_obs=0;
    run(engine,s,c);
    check_close(c.result.sync_error.at(1),std::pow(.75*.875,2),"BFN contraction");
    c.run_method=3; c.rc_q_text="0"; c.rc_p0_text="1"; c.rc_turn_pump=false;
    run(engine,s,c);
    check_close(c.result.sync_error.at(0),2./3,"Riccati contraction");
    check(s.start_pending_trace(engine),"Riccati trace not started");
    finish(s);
    check(c.trace.ok && c.trace.v.size()==6,"Riccati covariance trace " + c.trace.error);
    check_close(c.trace.v[0],14,"initial Mahalanobis norm squared");
    c.rc_analytic_jac=true;
    s.sys.rhs[0]="x";
    c.scheme="Euler";
    run(engine,s,c);
    check(std::isfinite(c.result.sync_error.at(0)) && c.result.sync_error.at(0)<1,"Analytic TRS_Riccati");
    c.rc_analytic_jac=false;
    s.sys.rhs[0]="1";
    c.run_method=1; c.gn_bank_time_text="1"; c.gn_p_text="3"; c.gn_k=1;
    c.error_estim=2;
    run(engine,s,c);
    check(!c.trace_pending && c.result.sync_error.size()==2,"GN observer");
    c.run_method=0; c.error_estim=4;
    c.mode=1; c.n_pts_text="2"; c.pid=true; c.ki_forward["x"]="0.25";
    c.ic_random_offset=true;
    run(engine,s,c);
    check(c.result.heatmap.size()==4 && c.result.mode==1 && !c.result.diverged_cells,"FastSync PID grid");
    c.mode=0;
    c.scheme = kBdfSchemeOde;
    check(!s.run_async(engine,0) && !c.last_error.empty(),"FastSync admitted a backward BDF step");
    c.numeric_precision = "double";
    check(!s.run_trace_async(engine, 0), "Changing the selector allowed a double trace on an Octuple run");
}

void neural(ParametricEngine& engine) {
    NeuralSession s;
    s.sys.vars=s.vars={"x"};
    s.sys.rhs={"-x"};
    auto& c=s.configs.emplace_back();
    auto& pop=c.populations.emplace_back();
    pop.size_text="2";
    pop.initial_conditions["x"]="1";
    c.laws.emplace_back().expr={"K*(x_j-x_i)"};
    c.numeric_precision="octuple_full";
    c.scheme="Euler"; c.h_text=".125"; c.t_max_text=".25";
    c.pre_scaller_text="1"; c.observed_per_pop_text="2";
    for (auto schedule:{NeuralSchedule::Old,NeuralSchedule::Post,NeuralSchedule::Heun,NeuralSchedule::Stage}) {
        c.schedule=schedule;
        check(s.run_async(engine,0),"Neural launch");
        finish(s);
        check(c.last_run_ok && c.result.ok,"Neural "+c.last_error);
        check(c.result.traces.size()==6 && c.result.means.size()==3 && c.result.order.size()==3 &&
              !c.result.precision_csv.empty(),"Neural result shape");
        const double h=.125;
        const double factor=schedule==NeuralSchedule::Stage ? 1-h+h*h/2-h*h*h/6+h*h*h*h/24 : 1-h;
        check_close(c.result.means.back(),factor*factor,"Neural decay");
        check_close(c.result.spread.back(),0,"Neural identical nodes");
    }
    s.sys.rhs={"t"};
    c.schedule=NeuralSchedule::Stage;
    c.transient_text=".125";
    check(s.run_async(engine,0),"Time-dependent Neural launch");
    finish(s);
    check(c.last_run_ok && c.result.ok,"Time-dependent Neural "+c.last_error);
    check_close(c.result.means.back(),1+.375*.375/2,"Neural stage time after transient");
}

void network(ParametricEngine& engine) {
    NetworkSession s;
    s.sys.vars = s.vars = {"x"};
    s.sys.params = s.params = {"rate"};
    s.sys.rhs = {"rate"};
    auto& c = s.configs.emplace_back();
    c.numeric_precision = "octuple_full";
    c.h_text = "1";
    c.t_max_text = "2";
    c.ic_spread_text = "0";
    c.initial_conditions["x"] = "1";
    c.param_values["rate"] = "-1";
    c.nodes.resize(2);
    c.nodes[1].initial_conditions["x"] = "0";
    c.nodes[1].param_values["rate"] = "0";
    c.coupling_text = "1";
    c.laws.push_back(net_default_law(s.vars));
    auto& edge = c.edges.emplace_back();
    edge.from = 0;
    edge.to = 1;
    edge.bidirectional = false;
    edge.weight_text = "1." + std::string(39, '0') + "1";
    run(engine, s, c);
    const auto& r = c.result;
    check(r.n_nodes == 2 && r.n_vars == 1 && r.n_points == 3 && r.n_diverged == 0 &&
          r.t0 == 0 && r.dt == 1 && r.pre_scaller == 1, "Network shape");
    check(r.data.at(0) == 1 && r.data.at(1) == 0 && r.data.at(2) == 0 &&
          r.data.at(3) == 1 && r.data.at(4) == -1, "Network node overrides or split step");
    // At t=2 the receiver is w-w*w. Rounding w to double or Quad makes this zero.
    check_close(r.data.at(5)/1e-40, -1, "Network Octuple edge weight");
    c.scheme = kBdfSchemeOde;
    check(!s.run_async(engine,0) && !c.last_error.empty(),"Network restarted BDF on every edge");
}

void order(ParametricEngine& engine) {
    OrderAnalysisSession s;
    s.sys.vars = s.vars = {"x"};
    s.sys.rhs = {"-x"};
    auto& c = s.configs.emplace_back();
    c.numeric_precision = "quad_full";
    c.initial_conditions["x"] = "1";
    c.axis_x_lo_text = ".0625";
    c.axis_x_hi_text = ".125";
    c.axis_x_n_text = "2";
    c.axis_x_log = false;
    c.t_max_text = "1";
    c.endpoint_only = true;
    run(engine, s, c);
    auto end_value = [](int steps) { return std::pow(1.-1./steps, steps); };
    const double e1 = end_value(16)-end_value(8), e2 = end_value(32)-end_value(16);
    check_close(c.result.p.at(1), std::log2(e1/e2), "Order");

    auto calculate = [&](int kind) {
        c.calc_kind = kind;
        if (!s.run_async(engine, 0)) throw std::runtime_error("Order launch " + c.last_error);
        finish(s);
        check(s.last_run_succeeded, "Order mode " + std::to_string(kind) + " " + c.last_error);
    };
    c.h_text = ".125";
    calculate(kOrderCalcErrT);
    check_close(c.errt_result.e_norm.at(0), 1./256, "Error(t)");
    check_close(c.errt_result.rms_norm, c.errt_result.rms_var.at(0), "Error(t) RMS");
    check(c.errt_result.max_norm > 0 && c.errt_result.rms_norm > 0, "Empty error summary");
    c.perf_ref_scheme = "RK4";
    c.perf_repeats_text = "2";
    c.perf_warmup_text = "0";
    calculate(kOrderCalcPerf);
    check(c.perf_result.n_steps.at(0) == 16 && c.perf_result.t_avg.at(1) > 0, "Performance");
    check_close(c.perf_result.e1.at(1), e1, "Performance error");

    c.scheme = "RK45";
    c.adaptive.enabled = true;
    c.perf_tol_lo_text = "1e-4";
    c.perf_tol_hi_text = "1e-6";
    c.perf_tol_n_text = "2";
    calculate(kOrderCalcPerf);
    check(c.perf_result.adaptive && c.perf_result.n_steps.at(1)>0 && c.perf_result.n_rhs.at(1)>0 &&
          c.perf_result.n_rej.size()==2 && c.perf_result.e_end.size()==2, "Adaptive Performance");
    c.adaptive.enabled = false;
    c.scheme = kBdfSchemeOde;
    c.axis_x_lo_text = ".005";
    c.axis_x_hi_text = ".01";
    c.t_max_text = ".1";
    calculate(kOrderCalcPerf);
    // At small h, startup tolerances dominate the Richardson differences.
    // Preserve the genuine non-contraction flag, even with a small endpoint error.
    check(c.perf_result.n_steps.at(1)==10 && c.perf_result.e_ref.at(1)<1e-8 &&
          c.perf_result.e2.at(1)>=c.perf_result.e1.at(1) &&
          c.perf_result.status.at(1)==ORDER_ST_NOCONTRACT, "BDF startup error classification");
    c.axis_x_lo_text = ".05";
    c.axis_x_hi_text = ".1";
    c.t_max_text = "1";
    calculate(kOrderCalcPerf);
    check(c.perf_result.n_steps.at(1)==10 && c.perf_result.e_ref.at(1)<1e-5 &&
          c.perf_result.n_ok==2 && c.perf_result.p.at(1)>3.5, "BDF Performance");
    c.scheme = "Euler";
    s.sys.vars = s.vars = {"x", "y"};
    s.sys.params = s.params = {"d", "c", "b", "a"};
    s.sys.rhs = {"a*x+b*y", "c*x+d*y"};
    c.stab_idx_a = 4;
    c.stab_idx_b = 3;
    c.stab_idx_c = 2;
    c.stab_idx_d = 1;
    c.stab_n_text = "2";
    c.stab_sig_lo_text = "-1";
    c.stab_sig_hi_text = "1e-24";
    c.stab_om_lo_text = "0";
    c.stab_om_hi_text = "2";
    calculate(kOrderCalcStab);
    check_close(c.stab_result.rho.at(2), 2, "Stability matrix slots");
    // 1 + 1e-24 rounds to 1 in the plot. It is unstable in Quad.
    check(c.stab_result.n_stable == 1, "Stability counted after display rounding");
    c.stab_idx_d = c.stab_idx_a;
    check(!s.run_async(engine, 0) && !c.last_error.empty(), "Duplicate matrix slot accepted");
}
} // namespace
#endif

int main() {
#ifdef _WIN32
    try {
        if (!fs::is_regular_file(platform::precision::worker_path())) {
            std::cout << "Missing ucuda-precision.exe, skipping native precision tests\n";
            return 77;
        }
        const auto dir = fs::temp_directory_path() / ("U-CUDA-native-" + std::to_string(GetCurrentProcessId())
                                                    + "-" + std::to_string(GetTickCount64()));
        check(fs::create_directory(dir), "Cannot create isolated test directory");
        check(SetEnvironmentVariableW(L"U_CUDA_MCP_OUTPUT", dir.c_str()) != 0, "Cannot isolate precision output");
        ParametricEngine engine(TrajectoryPrecision::Double);
        phase(dir);
        continuation_phase();
        nonlinear_phase();
        vector_phase(dir);
        sweeps(engine, dir);
        basins(engine);
        fastsync(engine);
        network(engine);
        neural(engine);
        order(engine);
        fs::remove_all(dir);
        std::cout << "Native precision session tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
#else
    return 77;
#endif
}
