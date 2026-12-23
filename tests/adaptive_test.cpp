#include "ucuda/cuda/parametric_engine.h"
#include "ucuda/domain/analysis_tree.h"
#include "ucuda/cuda/nvrtc_engine.h"
#include "ucuda/cuda/runtime_settings.h"
#include "ucuda/cuda/rqa.h"
#include "ucuda/equations/codegen.hpp"
#include "ucuda/equations/adaptive_params.h"
#include "ucuda/numerics/integrator.h"
#include "ucuda/numerics/krs_cpu.h"
#include "ucuda/platform/platform_paths.h"
#include "ucuda/application/session_persistence.h"
#include "ucuda/analysis/order_session.h"
#include "ucuda/storage/data_export.h"
#include <cuda.h>
#ifdef UCUDA_TEST_ARTIFACTS
#include "support/artifacts.h"
#endif
#include <cmath>
#include <cstdio>
#include <string>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <utility>
#include <thread>
#include <chrono>
#include <cstdlib>
#include <future>
#include <atomic>
#include <limits>
#if defined(_WIN32) && !defined(NDEBUG)
#include <crtdbg.h>
#endif

std::string exe_dir() { return platform::executable_dir(); }
static void require(bool pass, const char* message) {
    if (!pass) throw std::runtime_error(message);
}
static void compile(KrsCpuStep& step, const std::string& body, int nx, int nv) {
    std::vector<KrsCpuDiag> diags;
    if (!step.compile(body,nx,nv+kSchemeTailSlots,diags)) {
        for (const auto& d:diags) std::cerr << d.message << '\n';
        throw std::runtime_error("fixed-step native compilation failed");
    }
}

template<class Session, class Save, class Load>
static void legacy_round_trip(const Session& initial, Save save, Load load) {
    // Readers may add an empty default projection to freshly constructed configurations.
    // Compare obsolete-field loading with the same fixture loaded without those fields.
    Session baseline;
    require(load(save(initial),baseline),"fixed-step fixture failed to load");
    const std::string canonical = save(baseline);
    require(canonical.find("\"adaptive\"")==std::string::npos,"new JSON includes adaptive options");
    for (int method : {1,2}) {
        // Add obsolete options to every configuration, including shared/nested Custom sessions.
        std::string legacy = canonical;
        const std::string key = "\"scheme\":";
        size_t pos=0, count=0;
        const std::string obsolete = "\"adaptive\":{\"method\":"+std::to_string(method)+
            ",\"rtol\":1e-99,\"h_min\":42,\"h_max\":0.001,\"unknown\":[1,{\"x\":2}]},";
        while ((pos=legacy.find(key,pos))!=std::string::npos) {
            legacy.insert(pos,obsolete); pos+=obsolete.size()+key.size(); ++count;
        }
        require(count>0,"legacy fixture has no analysis configuration");
        Session loaded;
        require(load(legacy,loaded),"old adaptive session failed to load");
        if (save(loaded)!=canonical) {
            const auto actual=save(loaded);
            size_t i=0; while(i<actual.size() && i<canonical.size() && actual[i]==canonical[i]) ++i;
            std::cerr << "JSON difference at " << i << ": expected " << canonical.substr(i,160)
                      << "\nactual " << actual.substr(i,160) << '\n';
            throw std::runtime_error("ignored adaptive fields changed saved settings");
        }
        Session again;
        require(load(save(loaded),again) && save(again)==canonical,"fixed-step round trip failed");
    }
    Session loaded;
    require(load(canonical,loaded) && save(loaded)==canonical,"old fixed-step session failed to load");
}

static void session_tests() {
    PhaseAnalysisSession phase; phase.step_h="0.125"; phase.scheme="Euler"; phase.decimation="3";
    legacy_round_trip(phase,session_to_json,session_from_json);
    BifurcationAnalysisSession bif; bif.diagrams.emplace_back();
    legacy_round_trip(bif,session_to_json_parametric,session_from_json_parametric);
    LLEAnalysisSession lle; lle.curves.emplace_back();
    legacy_round_trip(lle,session_to_json_lle,session_from_json_lle);
    LyapunovSpectrumAnalysisSession ls; ls.curves.emplace_back();
    legacy_round_trip(ls,session_to_json_ls,session_from_json_ls);
    {
        const auto legacy = session_to_json_ls(ls);
        require(legacy.find("classify")==std::string::npos,"disabled LS JSON changed");
        auto& curve = ls.curves.front();
        curve.classify = true;
        curve.lc.angle = .008;
        curve.lc.angle_hyp = .076543219876;
        curve.lc.gap = .002;
        curve.lc.zero = .0002;
        curve.lc.speed = .03;
        curve.lc.window = 119;
        curve.lc.backtrans = 33;
        curve.lc.p = 2;
        LyapunovSpectrumAnalysisSession restored;
        const auto json = session_to_json_ls(ls);
        require(session_from_json_ls(json,restored),"load classified LS");
        const auto& opt = restored.curves.front().lc;
        require(restored.curves.front().classify && opt.angle==.008 && opt.angle_hyp==.076543219876 &&
                opt.gap==.002 && opt.zero==.0002 && opt.speed==.03 && opt.window==119 &&
                opt.backtrans==33 && opt.p==2 && json==session_to_json_ls(restored),"LS options round trip");
        require(session_from_json_ls(legacy,restored) && !restored.curves.front().classify &&
                restored.curves.front().lc.angle_hyp==.05,"legacy LS defaults");
    }
    Dft1DAnalysisSession dft; dft.configs.emplace_back();
    legacy_round_trip(dft,session_to_json_dft1d,session_from_json_dft1d);
    BasinsAnalysisSession basins; basins.configs.emplace_back();
    legacy_round_trip(basins,session_to_json_basins,session_from_json_basins);
    FastSyncAnalysisSession sync; sync.configs.emplace_back();
    legacy_round_trip(sync,session_to_json_fastsync,session_from_json_fastsync);
    CustomSession custom; custom.shared.h_text="0.125"; custom.shared.scheme="Euler";
    custom.bif_session.diagrams.emplace_back(); custom.lle_session.curves.emplace_back();
    custom.ls_session.curves.emplace_back(); custom.basins_session.configs.emplace_back();
    legacy_round_trip(custom,session_to_json_custom,session_from_json_custom);
}

static void numerical_tests(bool gpu) {
    System sys; sys.vars={"x","y"}; sys.rhs={"-x","-2*y"};
    const double initial[]={1,1}, params[]={0.5,4,1e-12,25,0};
    SystemEvaluator evaluator(sys);
    for (const auto& name : {"Euler","RK4","DOPRI78","Complex CD","Complex CD4","Complex Implicit Euler","SEMP","SIMP"}) {
        const auto body=compute_krs_for_scheme({},sys,name);
        if (body.empty()) throw std::runtime_error(std::string("fixed-step generation failed for ")+name);
        KrsCpuStep step; compile(step,body,2,1);
        std::vector<std::vector<double>> native, interpreted;
        require(computePhasePortraitCPU_custom(step.fn(),initial,2,params,5,.001,101,10,native),"native trajectory failed");
        require(computePhasePortraitCPU(evaluator,int_scheme_from_string(name),initial,2,params,5,.001,101,10,interpreted),"interpreted trajectory failed");
        require(native.size()==101,"sample count changed");
        for(size_t i=0;i<native.size();++i)
            for (int k=0;k<2;++k)
                require(std::abs(native[i][k]-interpreted[i][k])<1e-11,"native and interpreted fixed steps differ");
        require(std::abs(native.back()[0]-std::exp(-.110))<1e-4,"fixed-step decay inaccurate");
        if (gpu) {
            NvrtcEngine engine;
            require(engine.compile(body,2),engine.error().c_str());
            std::vector<std::vector<std::vector<double>>> result;
            require(engine.run_phase_portraits({1,1,2,2},2,{.5,4,1e-12,25,0},.001,101,10,result),engine.error().c_str());
            require(result.size()==2 && result[0].size()==101,"GPU trajectory dimensions changed");
            for(size_t i=0;i<native.size();++i)
                require(std::abs(result[0][i][0]-native[i][0])<1e-11,"CPU/GPU fixed steps differ");
            require(std::abs(result[1].back()[0]-2*native.back()[0])<1e-11,"second GPU trajectory differs");
        }
    }
    // An exact linear custom step detects subdivision, hidden scheme substitution and off-by-one samples.
    KrsCpuStep step; compile(step,"X[0] += h;",1,1);
    std::vector<std::vector<double>> out;
    require(computePhasePortraitCPU_custom(step.fn(),initial,1,params,5,.125,9,3,out),"custom trajectory failed");
    for(int i=0;i<9;++i) require(out[i][0]==1+(3+i)*.125,"custom step/sample ordering changed");
    if(gpu) {
        NvrtcEngine engine; require(engine.compile("X[0] += h;",1),engine.error().c_str());
        std::vector<std::vector<std::vector<double>>> result;
        require(engine.run_phase_portraits({1},1,{.5,4,1e-12,25,0},.125,9,3,result),engine.error().c_str());
        require(result[0]==out,"custom CPU/GPU sample ordering differs");
    }
    // Move ownership and cached custom fixed steps remain valid.
    KrsCpuStep moved(std::move(step));
    require(moved.fn() && !step.fn(),"native step move constructor lost ownership");
    step=std::move(moved);
    require(step.fn() && !moved.fn(),"native step move assignment lost ownership");
}

static void phase_session_tests(bool gpu) {
    PhaseAnalysisSession s;
    s.sys.vars={"x"}; s.sys.rhs={"-x"}; s.vars=s.sys.vars;
    CustomScheme custom; custom.name="linear"; custom.body="X[0] += h;";
    s.custom_schemes.push_back(custom); s.scheme="linear";
    s.step_h="0.125"; s.sim_time="2"; s.skip_time="0.375";
    s.decimation="3"; s.use_gpu=gpu;
    s.ic_sets.clear(); s.ic_sets.emplace_back(); s.ic_sets[0].values["x"]="1";
    s.recompute();
    require(s.result.ok,s.result.error.c_str());
    const auto& result=s.result;
    require(result.trajectories.size()==1 && result.trajectories[0].size()==6,"phase decimation count changed");
    for(size_t i=0;i<6;++i) require(result.trajectories[0][i][0]==1+(3+3*i)*.125,"phase decimation/sample time changed");
    require(result.snapshot.h==.125 && result.snapshot.decimator==3,"phase snapshot step changed");
    const auto temp=std::filesystem::temp_directory_path()/("ucuda-fixed-step-export-"+std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count())+".csv");
    struct Cleanup { std::filesystem::path path; ~Cleanup() {
        std::error_code ec; std::filesystem::remove(path,ec);
        auto config=std::filesystem::path(path.string()+"_config.csv"); std::filesystem::remove(config,ec);
    } } cleanup{temp};
    require(data_export::export_phase(result,result.snapshot,temp.string()),"phase export failed");
    std::ifstream f(temp);
    const std::string csv{std::istreambuf_iterator<char>(f),std::istreambuf_iterator<char>()};
    require(csv.find("adaptive")==std::string::npos,"phase CSV includes adaptive metadata");
    require(csv.find("t, x\n0, 1.375\n0.375, 1.75\n")==0,"phase CSV sample times or columns changed");
    std::ifstream cfg(temp.string()+"_config.csv");
    const std::string metadata{std::istreambuf_iterator<char>(cfg),std::istreambuf_iterator<char>()};
    require(metadata.find("adaptive")==std::string::npos && metadata.find("rtol")==std::string::npos,
            "phase config CSV includes adaptive metadata");
}

static void large_fixed_phase_tests(bool gpu) {
    for (int n : {32,33}) {
        PhaseAnalysisSession s;
        s.use_gpu=gpu;
        s.step_h="0.0078125"; s.sim_time="0.03125"; s.skip_time="0"; s.decimation="1";
        s.ic_sets.resize(1);
        for (int j=0;j<n;++j) {
            const auto name="x"+std::to_string(j);
            s.sys.vars.push_back(name);
            s.sys.rhs.push_back("-"+name);
            s.ic_sets[0].values[name]=std::to_string(j+1);
        }
        s.vars=s.sys.vars;
        for (const char* scheme : {"RK4","RK45","RK6","DOP853","DOPRI78","DOPRI78 (legacy)"}) {
            s.scheme=scheme;
            s.recompute();
            require(s.result.ok,s.result.error.c_str());
            require(s.result.precision_output.csv.empty(),"fixed double phase used precision worker");
            require(s.result.trajectories.size()==1 && s.result.trajectories[0].size()==4,
                    "large phase sample count changed");
            const auto& last=s.result.trajectories[0].back();
            require(last.size()==size_t(n),"large phase dimension changed");
            for (int j=0;j<n;++j)
                require(std::abs(last[j]-(j+1)*std::exp(-3.0/128))<1e-9,"large phase decay inaccurate");
            if (gpu) {
                require(s.prewarm_future.valid(),"large fixed phase skipped GPU prewarm");
                break; // The extra schemes cover the interpreted CPU stage buffers.
            }
        }
    }
}

static void disabled_perf_reference_tests(bool gpu) {
    OrderAnalysisSession s;
    s.vars=s.sys.vars={"x"}; s.sys.rhs={"-x"};
    auto& c=s.configs.emplace_back();
    c.calc_kind=kOrderCalcPerf; c.scheme="RK4"; c.use_gpu=gpu;
    c.initial_conditions["x"]="1";
    c.axis_x_lo_text="0.01"; c.axis_x_hi_text="0.02"; c.axis_x_n_text="2";
    c.t_max_text="0.1"; c.perf_repeats_text="1"; c.perf_warmup_text="0";
    c.perf_ref_scheme=kBdfSchemeOde;
#ifdef _WIN32
    c.perf_ref_substeps_text="1+1";
    require(s.uses_precision_worker(c),"active BDF reference lost precision worker");
#endif
    for (const char* zero : {"1-1","0"}) {
        c.perf_ref_substeps_text=zero;
        require(!s.uses_precision_worker(c),"disabled BDF reference changed Performance backend");
    }
    ParametricEngine engine;
    if (!s.run_async(engine,0)) throw std::runtime_error(c.last_error);
    s.perf_future.wait();
    require(s.poll() && c.perf_last_run_ok && c.perf_result.ok,"Performance with disabled BDF reference failed");
    require(c.perf_result.n_pts==2 && c.perf_result.precision_output.csv.empty(),
            "Performance with disabled reference must use native double");
}

static void cpu_analysis_tests() {
    System sys; sys.vars={"x"}; sys.rhs={"-x"};
    const auto body=codegen_scheme(sys,Scheme::RK4);
    ParametricEngine engine;
    Bifurcation1DRequest bif; bif.krs_body=body; bif.amountOfX=1; bif.initial_conditions={1};
    bif.base_values={.5,4,1e-12,25,0}; bif.n_pts=2; bif.h=.01; bif.t_max=1; bif.use_cpu=true;
    auto br=engine.run_bifurcation_1d(bif); require(br.ok,br.error.c_str());
    Dft1DRequest dft; dft.krs_body=body; dft.amountOfX=1; dft.initial_conditions={1};
    dft.base_values={.5,4,1e-12,25,0}; dft.n_pts=2; dft.h=.01; dft.t_max=1; dft.n_freq=8; dft.use_cpu=true; dft.pre_scaller=3;
    auto dr=engine.run_dft_1d(dft); require(dr.ok,dr.error.c_str());
    // Upstream subtracts the fixed-point check from each normalization block: exactly NT/h steps.
    LLE1DRequest lle; lle.krs_body=body; lle.amountOfX=1; lle.initial_conditions={1};
    lle.base_values={.5,4,1e-12,25,0}; lle.n_pts=2; lle.h=.01; lle.t_max=2; lle.NT=.1; lle.eps=1e-4; lle.use_cpu=true;
    for (bool continuation : {false,true}) {
        lle.continuation=continuation;
        auto r=engine.run_lle_1d(lle); require(r.ok,r.error.c_str());
        require(r.lyapunov.size()==2 && std::abs(r.lyapunov[0]+1.0)<1e-4,"fixed-step CPU LLE normalization interval changed");
    }
    System diagonal; diagonal.vars={"x","y"}; diagonal.rhs={"-x","-2*y"};
    LS1DRequest ls; ls.krs_body=codegen_scheme(diagonal,Scheme::RK4); ls.amountOfX=2;
    ls.initial_conditions={1,1}; ls.base_values={.5,4,1e-12,25,0}; ls.n_pts=2; ls.h=.01;
    ls.t_max=10; ls.NT=.1; ls.eps=1e-4; ls.use_cpu=true;
    for (bool continuation : {false,true}) {
        ls.continuation=continuation;
        auto r=engine.run_ls_1d(ls); require(r.ok,r.error.c_str());
        require(r.spectrum.size()==2 && std::abs(r.spectrum[0][0]+r.spectrum[0][1]+3.0)<1e-4,"fixed-step CPU LS normalization interval changed");
    }
}


static void sampling_sweep_tests(bool gpu) {
    Dft1DRequest req;
    req.krs_body="X[0] += h;"; req.amountOfX=1; req.initial_conditions={1}; req.base_values={.5,4,1e-12,25,0};
    req.n_pts=2; req.h=.125; req.transient_time=.375; req.t_max=3; req.pre_scaller=3;
    req.n_freq=3; req.freq_lo=0; req.freq_hi=1; req.window_type=0; req.use_cpu=!gpu;
    ParametricEngine engine;
    for (bool sweep : {false,true}) {
        req.sweep_over_h=sweep; req.param_lo=.0625; req.param_hi=.125;
        const auto result=engine.run_dft_1d(req);
        require(result.ok,result.error.c_str());
        for(int point=0;point<2;++point) {
            const double h=sweep ? (point==0?.0625:.125) : req.h;
            const int samples=(int)(req.t_max/h/req.pre_scaller);
            // Preserve the legacy extra fixed-point check after the transient loop.
            // Classical GPU DFT passes preScaller to the transient check; CPU/h-sweep pass 1.
            const int skip=(int)(req.transient_time/h)+(gpu && !sweep ? req.pre_scaller : 1);
            require(result.flags[point]==REGIME_OSCILLATION,"linear DFT trajectory was rejected");
            for(int k=0;k<req.n_freq;++k) {
                const double freq=.5*k;
                double cosine=0,sine=0;
                for(int i=0;i<samples;++i) {
                    const double x=1+(skip+i*req.pre_scaller)*h;
                    const double angle=2*3.14159265358979323846*freq*i*h*req.pre_scaller;
                    cosine+=x*std::cos(angle); sine+=x*std::sin(angle);
                }
                const size_t j=(size_t)point*req.n_freq+k;
                if (std::abs(result.ak_cos[j]-cosine/samples)>=1e-11) {
                    std::cerr << "DFT gpu=" << gpu << " sweep=" << sweep << " point=" << point
                              << " freq=" << freq << " actual=" << result.ak_cos[j] << " expected=" << cosine/samples << '\n';
                    throw std::runtime_error("DFT fixed step/preScaller sampling changed");
                }
                require(std::abs(result.bk_sin[j]-sine/samples)<1e-11,"DFT frequency sample spacing changed");
            }
        }
    }
}

static void classified_session_tests(ParametricEngine& engine) {
    LyapunovSpectrumAnalysisSession s;
    s.sys.vars = s.vars = {"x","y","z"};
    s.sys.params = s.params = {"sigma","rho","beta"};
    s.sys.rhs = {"sigma*(y-x)","x*(rho-z)-y","x*y-beta*z"};
    s.curves.emplace_back();
    auto& c = s.curves.front();
    c.scheme = "RK4";
    c.initial_conditions = {{"x","0.2"},{"y","0.2"},{"z","0.2"}};
    c.param_values = {{"sigma","10"},{"rho","28"},{"beta","2.6666666666666665"}};
    c.param_index = 1; c.param_lo_text = "28"; c.param_hi_text = "30";
    c.param_index_2 = 0; c.param_lo_2_text = "10"; c.param_hi_2_text = "12";
    c.n_pts_text = "2"; c.h_text = "0.01"; c.nt_text = "0.1"; c.eps_text = "1e-7";
    c.transient_text = "100"; c.vtr_text = "50"; c.t_max_text = "10000";
    for (bool grid : {false,true}) {
        c.mode_2d = grid;
        c.classify = true;
        if (!s.run_async(engine,0)) throw std::runtime_error(c.last_error);
        c.classify = false; // worker must use its request snapshot
        while (!s.poll()) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        if (!(grid ? c.last_run_2d_ok : c.last_run_ok)) throw std::runtime_error(c.last_error);
        const auto& planes = grid ? c.result_2d.classification : c.result.classification;
        const size_t count = grid ? 4 : 2;
        require(planes.size()==count*(size_t)LSPlane::Count && planes[0]==2 &&
                planes[count]==2,"Lorenz class and split");
        require(planes[count*(size_t)LSPlane::Expansion]==1-planes[count*(size_t)LSPlane::Nonexp1],
                "volume expansion plane");
        const auto temp = std::filesystem::temp_directory_path()/("ucuda-ls-"+std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count())+".csv");
        require(grid ? data_export::export_ls2d(c.result_2d,temp.string()) :
                       data_export::export_ls1d(c.result,temp.string()),"classified LS CSV");
        std::ifstream in(temp);
        std::string header,row;
        std::getline(in,header);
        std::getline(in,row);
        in.close();
        std::filesystem::remove(temp);
        std::filesystem::remove(temp.string()+"_config.csv");
        require(header==std::string(grid ? "rho,sigma," : "rho,")+
                "lambda_1,lambda_2,lambda_3,p,class,min_angle_pseudo,frac_angle_below,min_angle_hyp_q,"
                "min_angle_hyp_q1,frac_vol_nonexp_1,frac_vol_nonexp_4,frac_vol_nonexp_16,min_vol_rate,min_speed_ratio"
                && row.find(grid ? "28,10," : "28,")==0 && row.find(",2,2,")!=std::string::npos,"classified CSV layout");
        if (grid) c.display_exponent_idx = (int)TreeLSLayer::Class;
        const auto spectrum = c.result.spectrum;
        const auto values = c.result_2d.values;
        if (!s.run(engine,0)) throw std::runtime_error(c.last_error);
        require(planes.empty() && c.display_exponent_idx==0 && spectrum==c.result.spectrum && values==c.result_2d.values,
                "plain LS must retain spectrum and clear classification");
    }
}

static void gpu_analysis_tests() {
    System sys; sys.vars={"x"}; sys.rhs={"-x"};
    const auto body=codegen_scheme(sys,Scheme::RK4);
        Bifurcation1DRequest req; req.krs_body=body; req.amountOfX=1; req.initial_conditions={1};
        req.base_values={.5,4,1e-12,25,0}; req.n_pts=2; req.h=.01; req.t_max=1;
        ParametricEngine sweep;
        classified_session_tests(sweep);
        auto br=sweep.run_bifurcation_1d(req);
        if(!br.ok) throw std::runtime_error(br.error);

        LLE1DRequest lle; lle.krs_body=body; lle.amountOfX=1; lle.initial_conditions={1};
        lle.base_values={.5,4,1e-12,25,0}; lle.n_pts=2; lle.h=.01; lle.t_max=2; lle.NT=.1; lle.eps=1e-4;
        auto lr=sweep.run_lle_1d(lle);
        if(!lr.ok) throw std::runtime_error(lr.error);
        require(lr.lyapunov.size()==2 && std::abs(lr.lyapunov[0]+1.0)<1e-4,"fixed-step GPU LLE normalization interval changed");
        lle.use_cpu=true;
        auto lc=sweep.run_lle_1d(lle);
        if(!lc.ok) throw std::runtime_error(lc.error);
        require(std::abs(lc.lyapunov[0]-lr.lyapunov[0])<1e-5,"fixed-step CPU/GPU LLE differs");
        lle.use_cpu=false; lle.continuation=true;
        auto lcont=sweep.run_lle_1d(lle);
        if(!lcont.ok) throw std::runtime_error(lcont.error);
        require(std::abs(lcont.lyapunov[0]+1.0)<1e-4,"fixed-step LLE continuation incorrect");

        System diagonal; diagonal.vars={"x","y"}; diagonal.rhs={"-x","-2*y"};
        auto db=codegen_scheme(diagonal,Scheme::RK4);
        LS1DRequest ls; ls.krs_body=db; ls.amountOfX=2; ls.initial_conditions={1,1};
        ls.base_values={.5,4,1e-12,25,0}; ls.n_pts=2; ls.h=.01; ls.t_max=10; ls.NT=.1; ls.eps=1e-4;
        auto sr=sweep.run_ls_1d(ls);
        if(!sr.ok) throw std::runtime_error(sr.error);
        require(sr.spectrum.size()==2 && std::abs(sr.spectrum[0][0]+sr.spectrum[0][1]+3.0)<1e-4,"fixed-step LS normalization interval changed");
        ls.use_cpu=true;
        auto sc=sweep.run_ls_1d(ls);
        if(!sc.ok) throw std::runtime_error(sc.error);
        require(std::abs(sc.spectrum[0][0]-sr.spectrum[0][0])<1e-4,"fixed-step CPU/GPU LS differs");
        ls.use_cpu=false; ls.continuation=true;
        auto scont=sweep.run_ls_1d(ls);
        if(!scont.ok) throw std::runtime_error(scont.error);
        require(std::abs(scont.spectrum[0][0]+scont.spectrum[0][1]+3.0)<1e-4,"fixed-step LS continuation incorrect");

        Dft1DRequest dft; dft.krs_body=body; dft.amountOfX=1; dft.initial_conditions={1};
        dft.base_values={.5,4,1e-12,25,0}; dft.n_pts=2; dft.h=.01; dft.t_max=1; dft.n_freq=8;
        auto dr=sweep.run_dft_1d(dft); if(!dr.ok) throw std::runtime_error(dr.error);
        BasinsRequest basins; basins.krs_body=db; basins.amountOfX=2;
        basins.initial_conditions={1,1}; basins.base_values={.5,4,1e-12,25,0}; basins.n_pts=2;
        basins.h=.01; basins.t_max=1; basins.transient_time=0;
        auto basin=sweep.run_basins(basins); if(!basin.ok) throw std::runtime_error(basin.error);
        FastSyncRequest sync; sync.krs_body=db; sync.amountOfX=2; sync.values={.5,4,1e-12,25,0};
        sync.ic_master={1,1}; sync.ic_slave={1.01,1.01}; sync.k_forward={1,1}; sync.k_backward={1,1};
        sync.h=.01; sync.t_max=.1; sync.window=.05; sync.iter_of_synchr=2; sync.transient_time=0;
        auto synced=sweep.run_fastsync(sync); if(!synced.ok) throw std::runtime_error(synced.error);

        Bifurcation2DRequest b2; b2.krs_body=db; b2.amountOfX=2; b2.initial_conditions={1,1};
        b2.base_values={.5,4,1e-12,25,0}; b2.n_pts=2; b2.sweep_over_var=b2.sweep_over_var_2=true;
        b2.var_sweep_index=0; b2.var_sweep_index_2=1; b2.h=.01; b2.t_max=1;
        auto b2r=sweep.run_bifurcation_2d(b2); if(!b2r.ok) throw std::runtime_error(b2r.error);
        LLE2DRequest l2; l2.krs_body=db; l2.amountOfX=2; l2.initial_conditions={1,1};
        l2.base_values={.5,4,1e-12,25,0}; l2.n_pts=2; l2.sweep_over_var=l2.sweep_over_var_2=true;
        l2.var_sweep_index=0; l2.var_sweep_index_2=1; l2.h=.01; l2.t_max=1; l2.NT=.1;
        auto l2r=sweep.run_lle_2d(l2); if(!l2r.ok) throw std::runtime_error(l2r.error);
        LS2DRequest s2; s2.krs_body=db; s2.amountOfX=2; s2.initial_conditions={1,1};
        s2.base_values={.5,4,1e-12,25,0}; s2.n_pts=2; s2.sweep_over_var=s2.sweep_over_var_2=true;
        s2.var_sweep_index=0; s2.var_sweep_index_2=1; s2.h=.01; s2.t_max=1; s2.NT=.1;
        auto s2r=sweep.run_ls_2d(s2); if(!s2r.ok) throw std::runtime_error(s2r.error);
        b2.sweep_over_var = l2.sweep_over_var = s2.sweep_over_var = false;
        b2.param_index = l2.param_index = s2.param_index = 0;
        auto check_mixed = [](const auto& r) {
            require(r.ok && r.snapshot.par_or_var==2 && r.snapshot.mixed_parameter_x,
                    "mixed parameter/IC sweep lost its axis order");
        };
        check_mixed(sweep.run_bifurcation_2d(b2));
        check_mixed(sweep.run_lle_2d(l2));
        check_mixed(sweep.run_ls_2d(s2));


    // Uniform phase output remains valid input to RQA.
    NvrtcEngine engine; require(engine.compile(body,1),engine.error().c_str());
    std::vector<std::vector<std::vector<double>>> result;
    require(engine.run_phase_portraits({1},1,{.5,4,1e-12,25,0},.01,129,0,result),engine.error().c_str());
    rqa::Config rq; rq.source=rqa::Source::StateVector; rq.points=128;
    rqa::Result rr; require(rqa::compute(result[0],.01,rq,rr),"RQA failed on fixed-step uniform samples");
}


static void upstream_session_tests() {
    std::vector<double> atol;
    std::string tolerance_error;
    require(adaptive_parse_atol("1e-12",3,atol,tolerance_error) && atol==std::vector<double>(3,1e-12),
            "scalar atol expansion failed");
    require(adaptive_parse_atol("1e-10,2e-10",2,atol,tolerance_error) && atol.size()==2 && atol[1]==2e-10,
            "per-variable atol parsing failed");
    AdaptiveSettings settings; settings.enabled=true; settings.raw_nodes=true;
    settings.rtol="2e-9"; settings.atol="1e-11"; settings.ctrl="Hairer numb";
    settings.h0="0.04"; settings.hmax="0.2"; settings.max_rej="16";
    PhaseAnalysisSession phase; phase.scheme="RK45"; phase.adaptive=settings;
    PhaseAnalysisSession loaded;
    require(session_from_json(session_to_json(phase),loaded) && loaded.adaptive==settings,
            "upstream phase adaptive options did not round trip");
    BifurcationAnalysisSession bif; bif.diagrams.emplace_back(); bif.diagrams[0].adaptive=settings;
    BifurcationAnalysisSession bload;
    require(session_from_json_parametric(session_to_json_parametric(bif),bload) && bload.diagrams[0].adaptive==settings,
            "upstream parametric adaptive options did not round trip");
    CustomSession custom; custom.shared.adaptive=settings; custom.phase_session.adaptive=settings;
    custom.bif_session.diagrams.emplace_back(); custom.bif_session.diagrams[0].adaptive=settings;
    CustomSession cload;
    require(session_from_json_custom(session_to_json_custom(custom),cload) && cload.shared.adaptive==settings
            && cload.phase_session.adaptive==settings && cload.bif_session.diagrams[0].adaptive==settings,
            "upstream Custom adaptive options did not round trip");
}

static void upstream_adaptive_tests(bool gpu) {
    System sys; sys.vars={"x","y"}; sys.rhs={"-x","-2*y"};
    const double ic[]={1,1}, values[]={.5,4,1e-12,25,0};
    for (const std::string scheme : {"RK45","DOPRI78","DOP853","GBS 2-4","Extr(RK4|1,2)","Extr(Complex CD|2,4)"}) {
        std::cerr << "Adaptive scheme: " << scheme << std::endl;
        const AdaptiveCode code=adaptive_code_for_scheme({},sys,scheme);
        require(!code.emb.empty() && !code.deval.empty(),"upstream embedded/dense code missing");
        AdaptiveSettings settings; settings.enabled=true; settings.h0="0.15"; if(scheme=="DOP853") settings.ctrl="Hairer numb"; settings.hmax=(scheme=="RK45" || scheme=="DOP853")?"0.25":"0.05";
        UcudaAdaptParams params{}; std::string err,ctrl;
        require(adaptive_build_params(settings,code,2,1.25,params,err,&ctrl),err.c_str());
        AdaptiveCpuModule module; std::vector<KrsCpuDiag> diags;
        if (!module.compile(code.rhs,code.emb,code.dprep,code.deval,ctrl,2,"",diags)) {
            for(const auto& d:diags) std::cerr<<d.message<<'\n';
            throw std::runtime_error("upstream adaptive CPU build failed for "+scheme);
        }
        for(bool raw : {false,true}) {
            constexpr int cap=512,total=101;
            std::vector<double> data(cap*2),times(cap),log(256*4);double stats[9]{},final_h=0;int logs=0;
            const int count=module.phase()(ic,values,&params,.25,1,.01,total,raw,cap,256,
                        data.data(),times.data(),log.data(),&logs,stats,&final_h,nullptr);
            require(count>1 && (raw || count==total),"upstream adaptive sample count incorrect");
            require(stats[0]>0 && stats[3]>0 && stats[4]>0 && stats[5]>=stats[4] && !stats[7],
                    "upstream adaptive step diagnostics incorrect");
            for(int i=0;i<count;++i) {
                const double t=raw?times[i]:.25+.01*i;
                if(std::abs(data[i*2]-std::exp(-t))>=2e-6 || std::abs(data[i*2+1]-std::exp(-2*t))>=2e-6)
                    std::cerr<<scheme<<" raw="<<raw<<" t="<<t<<" x="<<data[i*2]<<" y="<<data[i*2+1]<<" expected y="<<std::exp(-2*t)<<std::endl;
                require(std::abs(data[i*2]-std::exp(-t))<2e-6 && std::abs(data[i*2+1]-std::exp(-2*t))<2e-6,
                        "upstream adaptive dense/raw trajectory is inaccurate");
                if(raw && i) require(times[i]>times[i-1],"adaptive nodes not ordered");
            }
            if(!gpu) continue;
            PhaseAdaptiveRequest req; req.rhs=code.rhs;req.emb=code.emb;req.dprep=code.dprep;req.deval=code.deval;
            req.ctrl_body=ctrl;req.amountOfX=2;req.ic_flat={1,1};req.N=1;req.values={.5,4,1e-12,25,0};req.params=params;
            req.raw=raw;req.t_skip=.25;req.t_rec=1;req.dt=.01;req.total=total;req.max_pts=cap;req.log_cap=256;
            NvrtcEngine engine; PhaseAdaptiveResult result;
            require(engine.run_phase_portraits_adaptive(req,result),engine.error().c_str());
            require(result.traj.size()==1 && result.traj[0].size()>1,"adaptive GPU output empty");
            require(result.stats[0].nacc>0 && result.stats[0].nrhs>0 && !result.stats[0].diverged,
                    "adaptive GPU diagnostics invalid");
            for(size_t i=0;i<result.traj[0].size();++i) {
                const double t=raw?result.times[0][i]:.25+.01*i;
                require(std::abs(result.traj[0][i][0]-std::exp(-t))<2e-6,
                        "upstream adaptive GPU trajectory is inaccurate");
                if(!raw) require(std::abs(result.traj[0][i][0]-data[i*2])<2e-8,"adaptive CPU/GPU dense mismatch");
            }
        }
    }
    // Exercise the complete session path and its decimation on both backends.
    PhaseAnalysisSession phase;phase.vars=sys.vars;phase.sys=sys;phase.scheme="RK45";
    phase.step_h="0.01";phase.sim_time="1";phase.skip_time="0.25";
    phase.decimation="3";phase.use_gpu=gpu;phase.adaptive.enabled=true;
    phase.ic_sets.clear();phase.ic_sets.emplace_back();phase.ic_sets[0].values={{"x","1"},{"y","1"}};
    phase.regenerate_krs();phase.recompute();
    require(phase.result.ok,phase.result.error.c_str());
    require(phase.result.adaptive && phase.result.step_stats.size()==1,"adaptive session lost diagnostics");
    require(phase.result.trajectories[0].size()==34,"adaptive session decimation count changed");
    for(size_t i=0;i<phase.result.trajectories[0].size();++i)
        require(std::abs(phase.result.trajectories[0][i][0]-std::exp(-(.25+.03*i)))<2e-6,
                "adaptive session transient/decimation spacing changed");
}


static AdaptiveRequest make_upstream_request(const System& sys) {
    const auto code=adaptive_code_for_scheme({},sys,"RK45");
    AdaptiveSettings settings;settings.enabled=true;
    AdaptiveRequest ad;ad.enabled=true;ad.rhs=code.rhs;ad.emb=code.emb;ad.dprep=code.dprep;ad.deval=code.deval;
    std::string err;
    if(!adaptive_build_params(settings,code,(int)sys.vars.size(),10,ad.params,err,&ad.ctrl_body))
        throw std::runtime_error(err);
    return ad;
}
static void review_csv() {
    const auto temp = std::filesystem::temp_directory_path()/("ucuda-clv-"+std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count())+".csv");
    const auto cfg = temp.string()+"_config.csv";
    LS1DResult one;
    LS2DResult grid;
    one.n_pts = grid.n_pts = 1;
    one.n_exponents = grid.n_exponents = 2;
    one.spectrum = {{.25,-2}};
    grid.values = {.25,-2};
    one.classification.assign((size_t)LSPlane::Count, -1.);
    grid.classification = one.classification;
    grid.snapshot.par_or_var = 2;
    for (bool two : {false,true}) for (bool valid : {false,true}) {
        one.flags = {valid ? REGIME_OSCILLATION : REGIME_UNBOUND};
        grid.flags = one.flags;
        grid.snapshot.mixed_parameter_x = valid;
        require(two ? data_export::export_ls2d(grid,temp.string()) : data_export::export_ls1d(one,temp.string()),
                "failed CLV export");
        std::ifstream in(temp);
        std::string header,row;
        std::getline(in,header);
        std::getline(in,row);
        require(!row.empty() && (row.find(",0.25,-2,")!=std::string::npos)==valid,
                "spectrum masked by CLV class or invalid spectrum exported");
        if (two) {
            std::ifstream config(cfg);
            std::getline(config,header);
            std::getline(config,row);
            require(row==(valid ? "Mixed: x=parameter, y=IC" : "Mixed: x=IC, y=parameter"),
                    "mixed CSV axis order");
        }
    }
    std::filesystem::remove(temp);
    std::filesystem::remove(cfg);
}

static void review_numerics(bool gpu) {
    review_csv();
    const std::vector<double> a = {.5,4,1e-12,25,0};
    System grouped;
    grouped.vars = {"x","y","z"};
    grouped.rhs = {"x+(y+z)", "x*(y/z)", "z"};
    const auto body = codegen_scheme(grouped, Scheme::Map);
    KrsCpuStep step;
    compile(step, body, 3, 1);
    numb params[] = {.5,4,(numb)1e-12,25,0};
    const numb big = (std::numeric_limits<numb>::max)()/2;
    numb cancel[] = {big,-big,1};
    numb product[] = {big,4,4};
    step.fn()(cancel, params, 1);
    step.fn()(product, params, 1);
    require(cancel[0] == 0 && product[1] == big, "codegen reassociated grouped operands");

    ParametricEngine engine;
    Bifurcation1DRequest bif;
    bif.krs_body = "X[0] += h;";
    bif.amountOfX = 1; bif.initial_conditions = {0}; bif.base_values = a;
    bif.n_pts = 2; bif.use_cpu = !gpu; bif.emit_all_samples = true;
    bif.h = .1; bif.t_max = 1; bif.pre_scaller = 4;
    std::future<void> warm;
    if (gpu) warm = std::async(std::launch::async, [&] { engine.prewarm(bif); });
    const auto br = engine.run_bifurcation_1d(bif);
    if (warm.valid()) warm.get();
    require(br.ok && br.record_steps == 3 && br.bifurcation_points.at(0).size() == 2 &&
            std::abs(br.bifurcation_points[0][0]-.4) < 1e-6 &&
            std::abs(br.bifurcation_points[0][1]-.8) < 1e-6, "bifurcation grid or transient");

    bif.sweep_over_h = true; bif.param_lo = .1; bif.param_hi = .2; bif.transient_time = .25;
    const auto variable = engine.run_bifurcation_1d(bif);
    require(variable.ok && std::abs(variable.bifurcation_points.at(0).at(0)-.7)<1e-6 &&
            std::abs(variable.bifurcation_points.at(1).at(0)-1.2)<1e-6, "h sweep transient rounding");

    LLE1DRequest l;
    l.amountOfX = 1; l.n_pts = 2; l.use_cpu = !gpu; l.base_values = a;
    l.h = l.NT = 1; l.t_max = 10;
    LS1DRequest s;
    s.amountOfX = 2; s.n_pts = 2; s.use_cpu = !gpu; s.base_values = a;
    s.h = s.NT = 1; s.t_max = 10;
    for (bool chain : {false,true}) {
        l.continuation = s.continuation = chain;
        l.initial_conditions = {1e6}; l.max_value = 0; l.eps = 1e-12;
        l.krs_body = "X[0] += 0;";
        auto lost = engine.run_lle_1d(l);
        require(lost.ok && lost.flags.at(0) == REGIME_UNBOUND && std::isnan(lost.lyapunov.at(0)),
                "unresolved LLE perturbation accepted");
        l.initial_conditions = {0};
        auto resolved = engine.run_lle_1d(l);
        require(resolved.ok && std::abs(resolved.lyapunov.at(0)) < 1e-10, "LLE renormalization drift");
        l.initial_conditions = {1}; l.max_value = 10; l.eps = 1e-4; l.krs_body = "X[0] *= 2;";
        auto over = engine.run_lle_1d(l);
        require(over.ok && over.flags.at(0) == REGIME_UNBOUND, "NT=h bypassed maxValue");
        s.initial_conditions = {1,0}; s.max_value = 10; s.eps = 1e-4;
        s.krs_body = "X[0] *= 2; X[1] *= 2;";
        const auto ls_over = engine.run_ls_1d(s);
        require(ls_over.ok && ls_over.flags.at(0)==REGIME_UNBOUND, "NT=h bypassed LS maxValue");
        s.initial_conditions = {1e6,1e6}; s.max_value = 0; s.eps = 1e-12;
        s.krs_body = "X[0] += 0; X[1] += 0;";
        auto rank = engine.run_ls_1d(s);
        require(rank.ok && rank.flags.at(0) == REGIME_UNBOUND && std::isnan(rank.spectrum.at(0).at(0)),
                "collapsed QR basis accepted");
        auto singular = s;
        singular.initial_conditions = {0,0}; singular.eps = 1e-4;
        singular.krs_body = "X[0] = 0; X[1] = 0;";
        const auto zero = engine.run_ls_1d(singular);
        require(zero.ok && zero.flags.at(0)==REGIME_UNBOUND && std::isnan(zero.spectrum.at(0).at(0)),
                "singular map produced a spurious finite spectrum");
        System static_pair; static_pair.vars = {"x","y"}; static_pair.rhs = {"0","0"};
        auto adaptive = s;
        adaptive.krs_body = codegen_scheme(static_pair,Scheme::RK45);
        adaptive.adaptive = make_upstream_request(static_pair);
        adaptive.vector_transient = adaptive.NT;
        const auto collapsed = engine.run_ls_1d(adaptive);
        require(collapsed.ok && collapsed.flags.at(0)==REGIME_UNBOUND,
                "adaptive QR accepted unresolved clones during warm-up");
    }

    System timed; timed.vars = {"x"}; timed.rhs = {"t*x"};
    l.krs_body = codegen_scheme(timed, Scheme::RK45);
    l.param_lo = .01; l.param_hi = .02; l.sweep_over_h = true;
    const auto invalid = engine.run_lle_1d(l);
    require(!invalid.ok && invalid.error.find("explicit time") != std::string::npos, "variable h reset time");
    l.sweep_over_h = false; l.h = .01; l.t_max = l.NT = 1; l.max_value = 0;
    l.adaptive = make_upstream_request(timed);
    l.adaptive.params.hmax = .05;
    const auto clock = engine.run_lle_1d(l);
    require(clock.ok && std::abs(clock.lyapunov.at(0)-.5) < .002 &&
            std::abs(clock.lyapunov.at(1)-1.5) < .002, "adaptive continuation restarted time");

    System ramp; ramp.vars = {"x"}; ramp.rhs = {"t"};
    SignalMetricsRequest metrics;
    metrics.amountOfX = 1; metrics.initial_conditions = {0}; metrics.base_values = a;
    metrics.continuation = true; metrics.n_pts = 2; metrics.use_cpu = !gpu;
    metrics.h = .125; metrics.t_max = 1; metrics.transient_time = .25;
    metrics.krs_body = codegen_scheme(ramp, Scheme::RK45);
    metrics.adaptive = make_upstream_request(ramp);
    metrics.metric_mask = 1 << SIGM_MAX;
    // x=t²/2. Uniform sampling advances one extra dt for the fixed-point
    // check. The last of eight samples in segment two is at t=2.5.
    const auto trace = engine.run_signal_metrics(metrics);
    require(trace.ok && std::abs(trace.values[SIGM_MAX].at(1)-3.125)<1e-5,
            "adaptive metrics continuation restarted time");

    System still; still.vars = {"x"}; still.rhs = {"0"};
    l.krs_body = codegen_scheme(still, Scheme::RK45);
    l.adaptive = make_upstream_request(still);
    l.adaptive.params.h0 = l.adaptive.params.hmax = 2;
    l.adaptive.lyap_renorm = 1; l.vector_transient = 1;
    const auto warmup = engine.run_lle_1d(l);
    require(warmup.ok && std::abs(warmup.lyapunov.at(0)) < 1e-8, "warm-up consumed measurement");

    if (!gpu) {
        AdaptiveCpuModule mod;
        std::vector<KrsCpuDiag> diags;
        const auto& ad = l.adaptive;
        require(mod.compile(ad.rhs,ad.emb,ad.dprep,ad.deval,ad.ctrl_body,1,ad.prefix,diags),
                "adaptive CPU module for cancellation");
        std::atomic<int> stop{1}, progress{0};
        double out[2]{}, stats[8]{};
        auto chain = [&] {
            mod.lyap()(0,1,2,0.,1.,0,0,0,a.data(),(int)a.size(),l.initial_conditions.data(),
                       &ad.params,ad.axis_kind[0],ad.tol_ratio,0.,1.,1,0,l.eps,0,0.,out,stats,&stop,&progress);
        };
        chain();
        require(progress.load()==0 && out[0]==UCUDA_CANCELLED_VALUE && out[1]==UCUDA_CANCELLED_VALUE,
                "adaptive CPU cancellation");
        stop.store(0);
        chain();
        require(progress.load()==2 && std::abs(out[0])<1e-8 && std::abs(out[1])<1e-8,
                "adaptive CPU progress");
        return;
    }
    l.adaptive = {}; l.vector_transient = 0; l.continuation = false;
    l.NT = .01; l.h = .1;
    auto empty = engine.run_lle_1d(l);
    require(empty.ok && empty.flags.at(0) == REGIME_UNBOUND, "nonfinite LLE has success flag");

    s.continuation = false; s.n_pts = 1; s.t_max = 1; s.initial_conditions = {0,0}; s.eps = 1e-5;
    s.krs_body = "numb x = X[0]; X[0] = 1.25*x-.75*X[1]; X[1] = -.75*x+1.25*X[1];";
    LyapClassOptions options;
    options.window = 2; options.backtrans = 0; options.map = true;
    const auto inverted = engine.run_lyapclass_1d(s, options);
    require(inverted.ok && inverted.cells.at(0).at(0) < 0 && inverted.cells[0][1] > 0 &&
            inverted.cells[0][2] == 0 && inverted.cells[0][3] == 4, "inverted spectrum marked regular");
    auto stable = s;
    stable.krs_body += " X[0] *= .25; X[1] *= .25;";
    const auto contracting = engine.run_lyapclass_1d(stable, options);
    require(contracting.ok && contracting.cells.at(0).at(1)<0 && contracting.cells[0][3]==0,
            "contracting spectrum is regular whatever the order of its exponents");
    options.point = true;
    s.h = .03; s.t_max = s.NT = .1;
    const auto rounded = engine.run_lyapclass_1d(s, options);
    require(rounded.ok && std::abs(rounded.blocks.at(0).at(2)-rounded.cells.at(0).at(0)) < 1e-10,
            "local rate uses requested instead of integrated time");

    // Same finite-time spectra with two different batch boundaries.
    auto set_limit = [](const char* value) {
#ifdef _WIN32
        return _putenv_s("UCUDA_LYAP_BATCH_LIMIT", value);
#else
        return *value ? setenv("UCUDA_LYAP_BATCH_LIMIT",value,1) : unsetenv("UCUDA_LYAP_BATCH_LIMIT");
#endif
    };
    const char* before = std::getenv("UCUDA_LYAP_BATCH_LIMIT");
    const std::string saved = before ? before : "";
    System diagonal;
    diagonal.vars = {"x","y"}; diagonal.rhs = {"-x","-2*y"};
    l.amountOfX = 2; l.initial_conditions = {0,0};
    s.n_pts = l.n_pts = 5;
    s.h = l.h = .01; s.NT = l.NT = .1; s.t_max = l.t_max = .2;
    s.krs_body = l.krs_body = codegen_scheme(diagonal, Scheme::RK45);
    for (bool adaptive : {false,true}) {
        if (adaptive) s.adaptive = l.adaptive = make_upstream_request(diagonal);
        require(set_limit("5")==0, "cannot set GPU batch limit");
        auto one = engine.run_ls_1d(s);
        auto one_lle = engine.run_lle_1d(l);
        require(set_limit("2")==0, "cannot change GPU batch limit");
        auto split = engine.run_ls_1d(s);
        auto split_lle = engine.run_lle_1d(l);
        require(set_limit(saved.c_str())==0, "cannot restore GPU batch limit");
        require(one.ok && split.ok && one.spectrum.size()==5 && one.spectrum == split.spectrum,
                "LS depends on GPU batching");
        require(one_lle.ok && split_lle.ok && one_lle.lyapunov.size()==5 &&
                one_lle.lyapunov == split_lle.lyapunov, "LLE depends on GPU batching");
    }

    NvrtcEngine phase;
    auto run = [&](const char* code, double expected) {
        for (int i=0; i<10; ++i) {
            std::vector<std::vector<std::vector<double>>> out;
            std::string err;
            if (!phase.compile_and_run_phase(code,1,{0},1,a,.1,2,0,out,0,&err))
                throw std::runtime_error(err);
            require(std::abs(out.at(0).at(1).at(0)-expected)<1e-6, "wrong phase kernel");
        }
    };
    System constant; constant.vars = {"x"}; constant.rhs = {"pi"};
    const auto ad = make_upstream_request(constant);
    PhaseAdaptiveRequest p;
    p.rhs = ad.rhs; p.emb = ad.emb; p.dprep = ad.dprep; p.deval = ad.deval;
    p.ctrl_body = ad.ctrl_body; p.params = ad.params; p.amountOfX = p.N = 1;
    p.ic_flat = {0}; p.values = a; p.dt = .1; p.t_rec = 1; p.total = p.max_pts = 11;
    PhaseAdaptiveResult trajectory;
    require(phase.run_phase_portraits_adaptive(p,trajectory) &&
            std::abs(trajectory.traj.at(0).at(10).at(0)-std::acos(-1.))<1e-6,
            "adaptive NVRTC phase lost pi");
    require(phase.compile("X[0] += pi;",1) && phase.ready(), "initial phase kernel missing");
    require(!phase.compile("X[0] = ;",1) && !phase.ready(), "failed NVRTC compile left a stale kernel");
    auto other = std::async(std::launch::async, run, "X[0] += pi;", std::acos(-1.));
    run("X[0] -= 2;", -2);
    other.get();
}

static void upstream_sweep_tests(bool gpu) {
    System sys;sys.vars={"x","y"};sys.rhs={"-x","-2*y"};
    const auto ad=make_upstream_request(sys);
    const auto fixed=codegen_scheme(sys,Scheme::RK45);
    System scalar; scalar.vars={"x"}; scalar.rhs={"-x"};
    const auto scalar_ad=make_upstream_request(scalar);
    ParametricEngine engine;
    for(bool cpu : {true,false}) {
        if(!cpu && !gpu) continue;
        for(bool continuation : {false,true}) {
            LLE1DRequest lle;lle.krs_body=codegen_scheme(scalar,Scheme::RK45);lle.amountOfX=1;lle.initial_conditions={1};lle.base_values={.5,4,1e-12,25,0};
            lle.n_pts=2;lle.h=.01;lle.t_max=2;lle.NT=.1;lle.eps=1e-4;lle.transient_time=.25;
            lle.use_cpu=cpu;lle.continuation=continuation;lle.adaptive=scalar_ad;
            auto lr=engine.run_lle_1d(lle);if(!lr.ok) throw std::runtime_error(lr.error);
            require(lr.ad_stats.size()==8 && lr.ad_stats[0]>0,"adaptive LLE lost step statistics");
            require(std::abs(lr.lyapunov[0]+1)<.01,"adaptive LLE normalization inaccurate");
            LS1DRequest ls;ls.krs_body=fixed;ls.amountOfX=2;ls.initial_conditions={1,1};ls.base_values={.5,4,1e-12,25,0};
            ls.n_pts=2;ls.h=.01;ls.t_max=2;ls.NT=.1;ls.eps=1e-4;ls.transient_time=.25;
            ls.use_cpu=cpu;ls.continuation=continuation;ls.adaptive=ad;
            auto sr=engine.run_ls_1d(ls);if(!sr.ok) throw std::runtime_error(sr.error);
            require(sr.ad_stats.size()==8 && std::abs(sr.spectrum[0][0]+sr.spectrum[0][1]+3)<.01,
                    "adaptive LS normalization inaccurate");
            Bifurcation1DRequest bif;bif.krs_body=fixed;bif.amountOfX=2;bif.initial_conditions={1,1};bif.base_values={.5,4,1e-12,25,0};
            bif.n_pts=2;bif.h=.01;bif.t_max=1;bif.transient_time=.25;bif.use_cpu=cpu;
            bif.continuation=continuation;bif.adaptive=ad;
            auto br=engine.run_bifurcation_1d(bif);if(!br.ok) throw std::runtime_error(br.error);
            require(br.ad_stats.size()==8 && br.ad_stats[0]>0,"adaptive bifurcation statistics missing");
            SignalMetricsRequest metrics;metrics.krs_body=fixed;metrics.amountOfX=2;metrics.initial_conditions={1,1};
            metrics.base_values={.5,4,1e-12,25,0};metrics.n_pts=2;metrics.h=.01;metrics.t_max=1;metrics.transient_time=.25;
            metrics.use_cpu=cpu;metrics.continuation=continuation;metrics.adaptive=ad;
            metrics.metric_mask=(1<<SIGM_MEAN)|(1<<SIGM_MIN)|(1<<SIGM_MAX);
            for(bool raw : {false,true}) {
                metrics.adaptive.raw_nodes=raw;
                auto mr=engine.run_signal_metrics(metrics);if(!mr.ok) throw std::runtime_error(mr.error);
                require(mr.ad_stats.size()==8 && mr.ad_stats[0]>0,"adaptive metrics statistics missing");
                require(std::isfinite(mr.values[SIGM_MEAN][0]),"adaptive metrics output invalid");
            }

        }
    }
}

static void upstream_grid_tests() {
    System sys;sys.vars={"x","y"};sys.rhs={"-x","-2*y"};
    const auto ad=make_upstream_request(sys);const auto body=codegen_scheme(sys,Scheme::RK45);
    ParametricEngine engine;
    BasinsRequest basins;basins.krs_body=body;basins.amountOfX=2;basins.initial_conditions={1,1};
    basins.base_values={.5,4,1e-12,25,0};basins.n_pts=2;basins.h=.01;basins.t_max=1;basins.transient_time=.25;basins.adaptive=ad;
    auto br=engine.run_basins(basins);if(!br.ok) throw std::runtime_error(br.error);
    require(br.ad_stats.size()==16 && br.ad_stats[0]>0,"adaptive basins statistics missing");
    Bifurcation2DRequest bif;bif.krs_body=body;bif.amountOfX=2;bif.initial_conditions={1,1};bif.base_values={.5,4,1e-12,25,0};
    bif.n_pts=2;bif.sweep_over_var=bif.sweep_over_var_2=true;bif.var_sweep_index=0;bif.var_sweep_index_2=1;
    bif.h=.01;bif.t_max=1;bif.transient_time=.25;bif.adaptive=ad;
    auto b2=engine.run_bifurcation_2d(bif);if(!b2.ok) throw std::runtime_error(b2.error);
    require(b2.ad_stats.size()==16,"adaptive bifurcation grid statistics missing");
    LLE2DRequest lle;lle.krs_body=body;lle.amountOfX=2;lle.initial_conditions={1,1};lle.base_values={.5,4,1e-12,25,0};
    lle.n_pts=2;lle.sweep_over_var=lle.sweep_over_var_2=true;lle.var_sweep_index=0;lle.var_sweep_index_2=1;
    lle.h=.01;lle.t_max=2;lle.NT=.1;lle.eps=1e-4;lle.adaptive=ad;
    auto lr=engine.run_lle_2d(lle);if(!lr.ok) throw std::runtime_error(lr.error);
    require(lr.ad_stats.size()==16 && lr.values[0]>=-2.01 && lr.values[0]<=-.99,"adaptive LLE grid invalid");
    LS2DRequest ls;ls.krs_body=body;ls.amountOfX=2;ls.initial_conditions={1,1};ls.base_values={.5,4,1e-12,25,0};
    ls.n_pts=2;ls.sweep_over_var=ls.sweep_over_var_2=true;ls.var_sweep_index=0;ls.var_sweep_index_2=1;
    ls.h=.01;ls.t_max=2;ls.NT=.1;ls.eps=1e-4;ls.adaptive=ad;
    auto sr=engine.run_ls_2d(ls);if(!sr.ok) throw std::runtime_error(sr.error);
    require(sr.ad_stats.size()==16 && std::abs(sr.values[0]+sr.values[4]+3)<.01,
            "adaptive LS grid invalid");
}

// ---- Плотный выход DOP853, CPU = GPU, Лоренц, семейства движка ----
//  - CPU-драйвер (computePhasePortraitCPU_adaptive): плотный выход, отказы, осциллятор, допуск;
//  - GPU (run_phase_portraits_adaptive) совпадает с CPU; Лоренц против мелкого RK4;
//  - адаптивные LLE/LS: показатели линейной системы (классика, продолжение, CPU = GPU);
//  - постоянный шаг: БД 2D, LLE/LS 2D, DFT, бассейны, FastSync считаются; комплексные и
//    композиционные схемы — точность на x' = -x.
namespace {

void require(bool pass, const std::string& message) {
    if (!pass) throw std::runtime_error(message);
}

// "name: value vs ref (tol)" — для сообщений о расхождении чисел.
std::string num(const char* name, double v, double ref, double tol) {
    char b[256];
    std::snprintf(b, sizeof b, "%s: %.17g vs %.17g (tol %.3g)", name, v, ref, tol);
    return b;
}

// Каждое сравнение — ещё и кейс эталона регрессии. Id "upstream.adaptive.<n>" остались от
// отдельного теста upstream_adaptive, который слит сюда: порядок вызовов прежний, поэтому значения
// сверяются с уже принятыми в tests/baselines.
void approx(double v, double ref, double tol, const char* name) {
    require(std::isfinite(v) && std::fabs(v - ref) <= tol, num(name, v, ref, tol));
#ifdef UCUDA_TEST_ARTIFACTS
    static size_t index = 0;
    regression::snapshot("upstream.adaptive." + std::to_string(index++),
        {{"assertion", name}, {"reference", ref}, {"absolute_tolerance", tol}}, {v});
#endif
}

System sys_of(std::vector<std::string> vars, std::vector<std::string> rhs, std::vector<std::string> params = { "p" }) {
    System s;
    s.vars = std::move(vars);
    s.rhs = std::move(rhs);
    s.params = std::move(params);
    return s;
}

// Параметры ядра адаптивного шага: DOP853, Hairer, rtol/atol.
UcudaAdaptParams params_for(const AdaptiveCode& code, int n, double span, const char* rtol, const char* atol,
                            const char* hmax = "") {
    AdaptiveSettings st;
    st.enabled = true;
    st.rtol = rtol;
    st.atol = atol;
    st.hmax = hmax;
    UcudaAdaptParams P{};
    std::string err;
    require(adaptive_build_params(st, code, n, span, P, err), "adaptive_build_params: " + err);
    return P;
}

AdaptiveRequest sweep_adaptive(const System& s, const char* rtol, double span) {
    const AdaptiveCode code = codegen_adaptive(s, Scheme::DOP853);
    AdaptiveRequest a;
    a.enabled = true;
    a.rhs = code.rhs; a.emb = code.emb; a.dprep = code.dprep; a.deval = code.deval;
    a.params = params_for(code, (int)s.vars.size(), span, rtol, "1e-12");
    return a;
}

// CPU: равномерная сетка total точек через dt от 0.
std::vector<std::vector<double>> cpu_grid(const System& s, const std::vector<double>& ic, const std::vector<double>& a,
                                          const UcudaAdaptParams& P, double dt, int total, AdaptiveStats& st) {
    SystemEvaluator ev(s);
    std::vector<std::vector<double>> traj;
    std::vector<double> times, log;
    double hfin = 0;
    computePhasePortraitCPU_adaptive(ev, IntScheme::DOP853, ic.data(), (int)ic.size(), a.data(), P,
                                     false, 0.0, dt * (total - 1), dt, total, 0, 0, traj, times, log, st, hfin);
    return traj;
}

void dense_cpu_tests() {
    const System decay = sys_of({ "x" }, { "-x" });
    const AdaptiveCode code = codegen_adaptive(decay, Scheme::DOP853);
    const std::vector<double> a = { 0.5, 0.0 };
    AdaptiveStats st;
    auto tr = cpu_grid(decay, { 1.0 }, a, params_for(code, 1, 10.0, "1e-9", "1e-12", "1"), 0.01, 1001, st);
    require(tr.size() == 1001, "CPU dense grid: wrong number of samples");
    double emax = 0;
    for (int i = 0; i < 1001; ++i) emax = std::fmax(emax, std::fabs(tr[(size_t)i][0] - std::exp(-0.01 * i)));
    require(emax < 1e-8, num("CPU dense output error", emax, 0, 1e-8));
    require(st.nacc < 250, "dense output forced a step per sample");

    const System osc = sys_of({ "x", "y" }, { "y", "-x" });
    const AdaptiveCode oc = codegen_adaptive(osc, Scheme::DOP853);
    tr = cpu_grid(osc, { 1.0, 0.0 }, a, params_for(oc, 2, 20.0, "1e-10", "1e-12"), 20.0, 2, st);
    approx(tr.back()[0], std::cos(20.0), 2e-8, "oscillator x(20)");
    approx(tr.back()[1], -std::sin(20.0), 2e-8, "oscillator y(20)");

    double err[2];
    const char* tols[2] = { "1e-3", "1e-8" };
    for (int k = 0; k < 2; ++k) {
        tr = cpu_grid(decay, { 1.0 }, a, params_for(code, 1, 2.0, tols[k], "1e-12"), 2.0, 2, st);
        err[k] = std::fabs(tr.back()[0] - std::exp(-2.0));
    }
    require(err[1] < err[0] * 0.01, "tightening rtol did not improve accuracy");

    AdaptiveSettings bad;
    bad.enabled = true;
    bad.rtol = "nan";
    UcudaAdaptParams P{};
    std::string e;
    require(!adaptive_build_params(bad, code, 1, 1.0, P, e) && !e.empty(), "NaN rtol accepted");
    bad.rtol = "0"; bad.atol = "0";
    require(!adaptive_build_params(bad, code, 1, 1.0, P, e), "rtol = atol = 0 accepted");
}

void engine_gpu_tests() {
    NvrtcEngine engine;
    const System decay = sys_of({ "x" }, { "-x" });
    const AdaptiveCode code = codegen_adaptive(decay, Scheme::DOP853);
    const UcudaAdaptParams P = params_for(code, 1, 1.1, "1e-9", "1e-12", "0.5");
    PhaseAdaptiveRequest rq;
    rq.rhs = code.rhs; rq.emb = code.emb; rq.dprep = code.dprep; rq.deval = code.deval;
    rq.amountOfX = 1; rq.ic_flat = { 1.0, 2.0 }; rq.N = 2; rq.values = { 0.5, 0.0 }; rq.params = P;
    rq.t_rec = 1.0; rq.dt = 0.01; rq.total = 101; rq.t_skip = 0.1;
    PhaseAdaptiveResult R;
    require(engine.run_phase_portraits_adaptive(rq, R), "GPU adaptive: " + engine.error());
    require(R.stats.size() == 2 && R.stats[0].nacc > 0, "GPU statistics missing");
    AdaptiveStats st;
    SystemEvaluator ev(decay);
    std::vector<std::vector<double>> traj;
    std::vector<double> times, log;
    double hfin = 0;
    computePhasePortraitCPU_adaptive(ev, IntScheme::DOP853, rq.ic_flat.data(), 1, rq.values.data(), P, false,
                                     0.1, 1.0, 0.01, 101, 0, 0, traj, times, log, st, hfin);
    require(traj.size() == 101 && R.traj[0].size() == 101, "grid sizes");
    for (int i = 0; i < 101; ++i)
        approx(R.traj[0][(size_t)i][0], traj[(size_t)i][0], 1e-9, "CPU / GPU dense output");
    approx(R.traj[1].back()[0], 2.0 * std::exp(-1.1), 2e-8, "GPU ensemble x(1.1)");

    // Лоренц: адаптивный DOP853 на GPU против мелкого RK4 на CPU (cl.exe)
    System lor = sys_of({ "x", "y", "z" }, { "sigma*(y - x)", "x*(rho - z) - y", "x*y - beta*z" },
                        { "sigma", "rho", "beta" });
    const AdaptiveCode lc = codegen_adaptive(lor, Scheme::DOP853);
    PhaseAdaptiveRequest lq;
    lq.rhs = lc.rhs; lq.emb = lc.emb; lq.dprep = lc.dprep; lq.deval = lc.deval;
    lq.amountOfX = 3; lq.ic_flat = { 1, 1, 1 }; lq.N = 1; lq.values = { 0.5, 10, 28, 8.0 / 3 };
    lq.params = params_for(lc, 3, 5.0, "1e-11", "1e-13"); lq.t_rec = 5.0; lq.dt = 5.0; lq.total = 2;
    require(engine.run_phase_portraits_adaptive(lq, R), "GPU Lorenz: " + engine.error());
    KrsCpuStep ref;
    std::vector<KrsCpuDiag> diags;
    require(ref.compile(codegen_scheme(lor, Scheme::RK4), 3, 4, diags), "RK4 reference compile");
    numb X[3] = { 1, 1, 1 }, A[4] = { 0.5, 10, 28, (numb)(8.0 / 3) };
    for (int i = 0; i < 500000; ++i) ref.fn()(X, A, (numb)1e-5);
    for (int k = 0; k < 3; ++k) approx(R.traj[0].back()[(size_t)k], X[k], 1e-5, "Lorenz x(5) vs fine RK4");

    ParametricEngine sweep;
    // адаптивные LLE / LS на линейной системе
    {
        LLE1DRequest q;
        q.krs_body = codegen_scheme(decay, Scheme::DOP853); q.amountOfX = 1; q.initial_conditions = { 1 };
        q.base_values = { 0.5, 0.0 }; q.param_index = 1; q.param_lo = 0; q.param_hi = 1; q.n_pts = 2;
        q.h = 0.01; q.t_max = 2; q.NT = 0.1; q.eps = 1e-4; q.adaptive = sweep_adaptive(decay, "1e-9", 2.0);
        auto g = sweep.run_lle_1d(q);
        require(g.ok && g.lyapunov.size() == 2, "adaptive LLE GPU: " + g.error);
        approx(g.lyapunov[0], -1.0, 1e-4, "adaptive LLE GPU");
        q.use_cpu = true;
        auto c = sweep.run_lle_1d(q);
        require(c.ok, "adaptive LLE CPU: " + c.error);
        approx(c.lyapunov[0], g.lyapunov[0], 1e-5, "adaptive LLE CPU vs GPU");
        q.use_cpu = false; q.continuation = true;
        auto k = sweep.run_lle_1d(q);
        require(k.ok, "adaptive LLE continuation: " + k.error);
        approx(k.lyapunov[0], -1.0, 1e-4, "adaptive LLE continuation");
    }
    const System diag = sys_of({ "x", "y" }, { "-x", "-2*y" });
    {
        LS1DRequest q;
        q.krs_body = codegen_scheme(diag, Scheme::DOP853); q.amountOfX = 2; q.initial_conditions = { 1, 1 };
        q.base_values = { 0.5, 0.0 }; q.param_index = 1; q.param_lo = 0; q.param_hi = 1; q.n_pts = 2;
        q.h = 0.01; q.t_max = 10; q.NT = 0.1; q.eps = 1e-4; q.adaptive = sweep_adaptive(diag, "1e-9", 10.0);
        auto g = sweep.run_ls_1d(q);
        require(g.ok && g.spectrum.size() == 2, "adaptive LS GPU: " + g.error);
        approx(g.spectrum[0][0] + g.spectrum[0][1], -3.0, 1e-4, "adaptive LS trace");
        q.use_cpu = true;
        auto c = sweep.run_ls_1d(q);
        require(c.ok, "adaptive LS CPU: " + c.error);
        approx(c.spectrum[0][0], g.spectrum[0][0], 1e-4, "adaptive LS CPU vs GPU");
        q.use_cpu = false; q.continuation = true;
        auto k = sweep.run_ls_1d(q);
        require(k.ok, "adaptive LS continuation: " + k.error);
        approx(k.spectrum[0][0] + k.spectrum[0][1], -3.0, 1e-4, "adaptive LS continuation trace");
    }
    // постоянный шаг: остальные семейства считаются
    const std::string body = codegen_scheme(diag, Scheme::RK4);
    {
        Dft1DRequest q; q.krs_body = body; q.amountOfX = 2; q.initial_conditions = { 1, 1 }; q.base_values = { 0.5, 0.0 };
        q.param_index = 1; q.param_lo = 0; q.param_hi = 1; q.n_pts = 2; q.h = 0.01; q.t_max = 1;
        auto r = sweep.run_dft_1d(q); require(r.ok, "DFT 1D: " + r.error);
    }
    {
        BasinsRequest q; q.krs_body = body; q.amountOfX = 2; q.initial_conditions = { 1, 1 }; q.base_values = { 0.5, 0.0 };
        q.n_pts = 4; q.h = 0.01; q.t_max = 1; q.transient_time = 0;
        auto r = sweep.run_basins(q); require(r.ok, "basins: " + r.error);
    }
    {
        FastSyncRequest q; q.krs_body = body; q.amountOfX = 2; q.values = { 0.5, 0.0 };
        q.ic_master = { 1, 1 }; q.ic_slave = { 1.01, 1.01 }; q.k_forward = { 1, 1 }; q.k_backward = { 1, 1 };
        q.h = 0.01; q.t_max = 0.1; q.window = 0.05; q.iter_of_synchr = 2; q.transient_time = 0; q.n_pts = 4;
        auto r = sweep.run_fastsync(q); require(r.ok, "FastSync: " + r.error);
    }
    {
        Bifurcation2DRequest q; q.krs_body = body; q.amountOfX = 2; q.initial_conditions = { 1, 1 }; q.base_values = { 0.5, 0.0 };
        q.n_pts = 2; q.sweep_over_var = q.sweep_over_var_2 = true; q.var_sweep_index = 0; q.var_sweep_index_2 = 1;
        q.param_lo = q.param_lo_2 = 0.5; q.param_hi = q.param_hi_2 = 1; q.h = 0.01; q.t_max = 1;
        auto r = sweep.run_bifurcation_2d(q); require(r.ok, "BD 2D: " + r.error);
        LLE2DRequest l; l.krs_body = body; l.amountOfX = 2; l.initial_conditions = { 1, 1 }; l.base_values = { 0.5, 0.0 };
        l.n_pts = 2; l.sweep_over_var = l.sweep_over_var_2 = true; l.var_sweep_index = 0; l.var_sweep_index_2 = 1;
        l.param_lo = l.param_lo_2 = 0.5; l.param_hi = l.param_hi_2 = 1; l.h = 0.01; l.t_max = 1; l.NT = 0.1;
        auto lr = sweep.run_lle_2d(l); require(lr.ok, "LLE 2D: " + lr.error);
        LS2DRequest s2; s2.krs_body = body; s2.amountOfX = 2; s2.initial_conditions = { 1, 1 }; s2.base_values = { 0.5, 0.0 };
        s2.n_pts = 2; s2.sweep_over_var = s2.sweep_over_var_2 = true; s2.var_sweep_index = 0; s2.var_sweep_index_2 = 1;
        s2.param_lo = s2.param_lo_2 = 0.5; s2.param_hi = s2.param_hi_2 = 1; s2.h = 0.01; s2.t_max = 1; s2.NT = 0.1;
        auto sr = sweep.run_ls_2d(s2); require(sr.ok, "LS 2D: " + sr.error);
    }
    // комплексные и композиционные схемы: x(1) на x' = -x, y' = -2y
    for (const char* name : { "Complex CD", "Complex CD4", "Complex Implicit Euler", "SEMP", "SIMP", "CD", "Implicit Midpoint" }) {
        const std::string b = codegen_scheme(diag, scheme_from_name(name));
        std::vector<std::vector<std::vector<double>>> out;
        require(engine.compile(b, 2) && engine.run_phase_portraits({ 1, 1 }, 1, { 0.5, 0.0, 4, 1e-12, 25, 1 }, 0.01, 101, 0, out),
                    std::string(name) + ": " + engine.error());
        approx(out[0].back()[0], std::exp(-1.0), 2e-4, name);
    }
}

}  // namespace

int main(int argc,char** argv) {
    try {
#if defined(_WIN32) && !defined(NDEBUG)
        _CrtSetReportMode(_CRT_ASSERT,_CRTDBG_MODE_FILE);
        _CrtSetReportFile(_CRT_ASSERT,_CRTDBG_FILE_STDERR);
#endif
        const bool gpu=argc>1 && std::string(argv[1])=="--gpu";
        if(gpu && cuInit(0)!=CUDA_SUCCESS) return 77;
#ifdef UCUDA_TEST_ARTIFACTS
        regression::test_context()=gpu ? "adaptive_gpu" : "adaptive_cpu";   // имя теста CTest
#endif
        std::cerr<<"sessions"<<std::endl;session_tests(); upstream_session_tests();
        std::cerr<<"adaptive"<<std::endl;upstream_adaptive_tests(gpu); upstream_sweep_tests(gpu);
        std::cerr<<"fixed"<<std::endl;numerical_tests(gpu); phase_session_tests(gpu);
        large_fixed_phase_tests(gpu); disabled_perf_reference_tests(gpu);
        review_numerics(gpu);
        cpu_analysis_tests(); sampling_sweep_tests(false);
        std::cerr<<"dense"<<std::endl;dense_cpu_tests();
        if(gpu) sampling_sweep_tests(true);
        if(gpu) { gpu_analysis_tests(); upstream_grid_tests(); engine_gpu_tests(); }
        std::cout<<"Fixed and upstream adaptive numerical, serialization and "<<(gpu?"CPU/GPU":"CPU")<<" checks passed\n";
        return 0;
    } catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
