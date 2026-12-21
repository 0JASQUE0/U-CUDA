#include "precision_session.h"
#include "vector_codegen.h"
#include "session_internal.h"
#include "ucuda/cuda/runtime_settings.h"
#include "ucuda/cuda/rqa.h"
#include "ucuda/equations/codegen.hpp"
#include "ucuda/platform/precision_worker.h"
#include <array>
#include <charconv>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <type_traits>

// Full precision sessions use their normal futures, Stop tokens, queues and plots.
// Keep inputs as text until the worker has selected its arithmetic. Only the plot
// buffers are binary64. The original result and the exact inputs stay together.
namespace ucuda::full_precision {
namespace fs = std::filesystem;
using Fields = std::map<std::string,std::string>;
using Cancel = std::shared_ptr<std::atomic<bool>>;
using Progress = std::shared_ptr<std::atomic<float>>;
using std::to_string;

bool large_system(const System& sys) {
#ifdef _WIN32
    // A high-index DAE can add one GGL multiplier per algebraic state.
    size_t width=sys.vars.size();
    if (sys.dae_nx>=0 && size_t(sys.dae_nx)<width)
        for (int k:sys.dae_index) if (k>=3) { width+=width-size_t(sys.dae_nx); break; }
    return width>32 || sys.params.size()+1+kSchemeTailSlots>64;
#else
    return false;
#endif
}

bool needs_worker(const System& sys, const std::string& precision, const std::string& scheme,
                  const std::vector<CustomScheme>& custom, bool adaptive) {
    if (precision!="double" || large_system(sys)) return true;
#ifdef _WIN32
    if (adaptive && !sys.is_map)
        for (const auto& entry:custom) if (entry.name==scheme) return true;
#endif
    return false;
}

static void check(bool condition, const std::string& why) {
    if (!condition) throw std::runtime_error(why);
}

std::string scheme_id(const std::string& name) {
    if (name == "Euler-Cromer") return "euler_cromer";
    if (name == "RK45") return "rk45";
    if (name == "RK6") return "rk6";
    if (name == "RK4") return "rk4";
    if (name == "Explicit Midpoint") return "midpoint";
    if (name == "Euler") return "euler";
    throw std::runtime_error("Full precision does not support this scheme: " + name);
}

bool vector_scheme(const System& sys, const std::string& name, const std::vector<CustomScheme>& custom) {
    if (large_system(sys) || sys.vars.size()>3 || sys.dae_nx>=0 || !sys.zb_g.empty() || !sys.out_exprs.empty()) return true;
    if (!sys.is_map) {
        for (const auto& scheme:custom) if (scheme.name==name) return true;
        if (name!="Euler" && name!="Euler-Cromer" && name!="Explicit Midpoint" &&
            name!="RK4" && name!="RK45" && name!="RK6") return true;
    }
    // The compact CUDA instruction set has no general transcendental operations.
    for (const auto& rhs:sys.rhs) {
        if (rhs.size()>140 || rhs.find('^')!=std::string::npos) return true;
        for (const char* fn:{"sin","cos","tan","exp","log","ln","pow","min","max","cbrt","fmod","floor","ceil","sign"})
            if (rhs.find(fn)!=std::string::npos) return true;
    }
    return false;
}

static bool extended_params(const Fields& values) {
    for (const auto& pair:values)
        if (pair.second.find_first_not_of("0123456789.eE+-*/() ")!=std::string::npos) return true;
    return false;
}

static std::string field(const Fields& values, const std::string& key) {
    auto it = values.find(key);
    return it == values.end() || it->second.empty() ? "0" : it->second;
}

static std::string coord(int index) {
    check(index>=0 && index<3,"State index out of range");
    return std::string(1,"xyz"[index]);
}
static std::string decimal(double x) {
    char text[64];
    auto end = std::to_chars(text,text+sizeof text,x);
    check(end.ec==std::errc{},"Invalid peak setting");
    return {text,end.ptr};
}

struct Request {
    Fields p;
    int dims = 0;
    int target[2]{-1,-1};
    std::string save_path;
    int mask = 0;
    bool vector = false;
    int exponents = 0;

    std::string state_axis(int i) const {
        check(i>=0 && i<dims,"Invalid state axis");
        return vector ? "x"+to_string(i) : coord(i)+"0";
    }
    std::string param_axis(int i, const char* symbol) const {
        if (!vector) return symbol;
        return i<0 ? "symmetry" : "p"+to_string(i);
    }

    template<class Config>
    void compile(const System& sys,const std::vector<CustomScheme>& custom,const Config& c,
                 const AdaptiveSettings& adaptive={},const std::string& reference={}) {
        if (!vector) return;
        p["symmetry"]=c.symmetry_s;
        p["cd_fp_iters"]=c.cd_fp_iters;
        p["newton_tol"]=c.newton.tol; p["newton_max_iters"]=c.newton.max_iters;
        p["newton_full"]=to_string(c.newton.full);
        add_vector_scheme(p,sys,custom,c.scheme,adaptive);
        if (!reference.empty()) {
            p["refscheme"]=reference;
            add_vector_scheme(p,sys,custom,reference,{},true);
        }
    }

    Request(const System& sys, bool generic, const std::string& mode, const std::string& scheme,
            const Fields& ic, const Fields& params, int first=-1, int second=-1,
            const OrderConfig* stability=nullptr) {
        check(mode=="float" || mode=="quad_full" || mode=="octuple_full" || (generic && mode=="double"),
              "Unknown precision. Choose float, double, Quad or Octuple.");
        check(!sys.vars.empty(),"Specify the state variables.");
        dims = int(sys.vars.size());
        exponents = sys.dae_nx>0 ? sys.dae_nx : dims;
        vector = generic;
        if (vector) {
            p={{"native","1"},{"mode",mode},{"model","custom"},{"vector","1"},{"backend","cuda"},{"dims",to_string(dims)},
               {"nparams",to_string(sys.params.size())},{"dae_nx",to_string(sys.dae_nx)},
               {"scheme",sys.is_map?"map":scheme}};
            for (int i=0;i<dims;++i) p["x"+to_string(i)]=field(ic,sys.vars[i]);
            for (size_t i=0;i<sys.params.size();++i) p["p"+to_string(i)]=field(params,sys.params[i]);
            if (stability) {
                p["stab_idx_a"]=to_string(stability->stab_idx_a); p["stab_idx_b"]=to_string(stability->stab_idx_b);
                p["stab_idx_c"]=to_string(stability->stab_idx_c); p["stab_idx_d"]=to_string(stability->stab_idx_d);
            }
            return;
        }
        check(sys.vars.size()==sys.rhs.size(),"Missing state equations.");
        p = {{"native","1"},{"mode",mode},{"model","custom"},{"scheme",sys.is_map?"map":scheme_id(scheme)}};
        Fields symbols;
        for (int i=0;i<dims;++i) {
            symbols[sys.vars[i]] = coord(i);
            p[coord(i)+"0"] = field(ic,sys.vars[i]);
        }
        for (int i=0;i<int(sys.params.size());++i) {
            const auto& key = sys.params[i];
            const auto value = field(params,key);
            check(value.find_first_not_of("0123456789.eEpi+-*/^() ")==std::string::npos,"Invalid parameter: "+key);
            if (i==first || i==second) {
                symbols[key] = i==first ? "p" : "q";
                p[symbols[key]] = value;
            } else symbols[key] = "("+value+")";
        }
        if (stability) {
            const auto& c=*stability;
            const int slots[]={c.stab_idx_a,c.stab_idx_b,c.stab_idx_c,c.stab_idx_d};
            const std::string values[]={"("+c.stab_k_text+")*p","("+c.stab_r_text+")*q","q","p"};
            for (int k=0;k<4;++k) {
                check(slots[k]>0 && slots[k]<=int(sys.params.size()),"Select all four matrix parameters.");
                for (int l=0;l<k;++l) check(slots[k]!=slots[l],"Choose distinct matrix parameters.");
                symbols[sys.params[slots[k]-1]]="("+values[k]+")";
            }
        }
        for (int i=0;i<dims;++i) p["rhs_"+coord(i)] = precision_expression(sys.rhs[i],sys.latex,symbols);
    }
    void integration(const std::string& method, const std::string& h, const std::string& duration,
                     const std::string& discard, const std::string& maximum) {
        p["method"]=method;
        p["h"]=p["scheme"]=="map"?"1":h;
        p["duration"]=duration; p["discard"]=discard; p["maximum"]=maximum;
    }
    void peaks() {
        const auto cfg = get_peak_config();
        p["peak_delta"]=decimal(cfg.eps_peak_delta);
        p["peak_threshold"]=decimal(cfg.peak_threshold);
        p["peak_interval"]=decimal(cfg.eps_interPeak_delta);
        p["peak_limit"]=to_string(cfg.max_amount_of_peaks);
        p["peak_interp"]=to_string(cfg.do_interpolate_peaks);
        p["fp_eps"]=decimal(cfg.eps_fixed_point);
    }
    void axis(int which, const std::string& id, const std::string& lo, const std::string& hi, bool log) {
        const std::string suffix = which ? "2" : "";
        check(!which || id!=p.at("axis"),"Choose two different sweep axes");
        p["axis"+suffix]=id; p["lo"+suffix]=lo; p["hi"+suffix]=hi;
        p[which?"log2":"log1"]=to_string(log);
    }
};

template<class C>
static Request sweep(const System& sys,const std::vector<CustomScheme>& custom,const C& c) {
    constexpr bool dft=std::is_same_v<C,Dft1DConfig>;
    const int first = c.sweep_over_h || c.sweep_over_var ? -1 : c.param_index;
    int second=-1;
    bool grid=false;
    int axis0=0,axis1=0;
    AdaptiveSettings adaptive;
    if constexpr (!dft) {
        grid=c.mode_2d;
        if (grid && !c.sweep_over_h_2 && !c.sweep_over_var_2) second=c.param_index_2;
        if (!sys.is_map && c.adaptive.enabled) {
            adaptive=c.adaptive;
            axis0=c.ad_axis; axis1=grid?c.ad_axis_2:0;
        }
    }
    const bool carry=!grid && c.continuation;
    check(!carry || !c.sweep_over_var,"Continuation requires a parameter or step sweep.");
    bool classify=false;
    if constexpr (std::is_same_v<C,LSCurveConfig>) classify=c.classify;
    check(first<0 || second!=first || axis0 || axis1,"Choose two different sweep parameters");
    bool symmetry=first==-1 && !c.sweep_over_h && !c.sweep_over_var;
    if constexpr (!dft) symmetry|=grid && second==-1 && !c.sweep_over_h_2 && !c.sweep_over_var_2;
    const bool generic=carry || classify || adaptive.enabled || !c.use_gpu || symmetry || extended_params(c.param_values) ||
                       vector_scheme(sys,c.scheme,custom);
    Request r(sys,generic,c.numeric_precision,c.scheme,c.initial_conditions,c.param_values,first,second);
    auto& p=r.p;
    if (!c.use_gpu) p["backend"]="cpu";
    if (carry) {
        p["continuation"]="1";
        p["reverse"]=to_string(c.continuation_reverse);
    }
    auto axis=[&](bool h, bool var, int state, int par, const char* symbol) -> std::string {
        int ad=(*symbol=='p')?axis0:axis1;
        if (ad) return "ad"+to_string(ad);
        if (h) { check(!sys.is_map,"Maps have no step axis"); return "h"; }
        if (var) return r.state_axis(state);
        check((par>=0 || (generic && par==-1)) && par<int(sys.params.size()),"Select a valid sweep axis");
        return r.param_axis(par,symbol);
    };
    r.axis(0,axis(c.sweep_over_h,c.sweep_over_var,c.var_sweep_index,first,"p"),c.param_lo_text,c.param_hi_text,c.log_scale);
    if constexpr (!dft) if (grid)
        r.axis(1,axis(c.sweep_over_h_2,c.sweep_over_var_2,c.var_sweep_index_2,second,"q"),c.param_lo_2_text,c.param_hi_2_text,c.log_scale_2);
    p["n"]=c.n_pts_text;
    const std::string suffix=grid?"_2d":"_1d";
    std::string method;
    if constexpr (std::is_same_v<C,LLECurveConfig> || std::is_same_v<C,LSCurveConfig>) {
        if constexpr (std::is_same_v<C,LSCurveConfig>) {
            if (c.classify) {
                check(!adaptive.enabled && sys.dae_nx<0 && !scheme_is_multistep(c.scheme),
                      "CLV requires a fixed-step ODE or map.");
                const auto& o=c.lc;
                p["classify"]="1"; p["lc_window"]=to_string(o.window);
                p["lc_back"]=to_string(o.backtrans); p["lc_p"]=to_string(o.p);
                p["lc_angle"]=decimal(o.angle); p["lc_gap"]=decimal(o.gap);
                p["lc_zero"]=decimal(o.zero); p["lc_hyp"]=decimal(o.angle_hyp);
                p["lc_speed"]=decimal(o.speed); p["lc_map"]=to_string(sys.is_map);
                p["lc_timed"]=to_string(system_uses_time(sys));
            }
            method="ls"+suffix;
        } else method="lle"+suffix;
        p["vtr"]=c.vtr_text.empty()?"0":c.vtr_text;
        p["eps"]=c.eps_text; p["period"]=c.nt_text;
    } else {
        p["column"]=to_string(c.writable_var); p["stride"]=c.pre_scaller_text;
        if constexpr (dft) {
            method="dft"; p["nfreq"]=c.n_freq_text; p["flo"]=c.freq_lo_text;
            p["fhi"]=c.freq_hi_text; p["flog"]=to_string(c.freq_log_scale); p["window"]=to_string(c.window_type);
        } else if constexpr (std::is_same_v<C,SignalMetricsConfig>) {
            method=grid?"metrics_2d":"metrics"; r.mask=c.metric_mask; r.peaks();
            p["minmax_interp_fixed"]=to_string(c.adaptive.minmax_interp_fixed);
            p["peaks"]=to_string(get_peak_config().do_calculate_peaks);
        } else {
            method="bifurcation"+suffix;
            p["peaks"]=to_string(!c.plot_all_iterates && get_peak_config().do_calculate_peaks);
            p["eps_dbscan"]=c.eps_dbscan_text;
            p["mult1"]=c.mult_peak_text; p["mult2"]=c.mult_interval_text; r.peaks();
        }
    }
    r.integration(method,c.h_text,c.t_max_text,c.transient_text,c.max_value_text);
    if (c.csv_save_enabled) r.save_path=c.csv_output_path;
    r.compile(sys,custom,c,adaptive);
    return r;
}

static Request basins(const System& sys,const std::vector<CustomScheme>& custom,const BasinsConfig& c) {
    Request r(sys,c.resumable || vector_scheme(sys,c.scheme,custom) || extended_params(c.param_values) || (c.adaptive.enabled && !sys.is_map),
              c.numeric_precision,c.scheme,c.initial_conditions,c.param_values);
    r.integration("basins",c.h_text,c.t_max_text,c.transient_text,c.max_value_text);
    if (c.resumable) r.p["checkpoint"]="1";
    r.axis(0,r.state_axis(c.axis_x_var),c.axis_x_lo_text,c.axis_x_hi_text,c.axis_x_symlog);
    r.axis(1,r.state_axis(c.axis_y_var),c.axis_y_lo_text,c.axis_y_hi_text,c.axis_y_symlog);
    r.target[0]=c.axis_x_var; r.target[1]=c.axis_y_var;
    auto& p=r.p;
    p["stride"]=c.pre_scaller_text; p["column"]=to_string(c.writable_var); p["n"]=c.n_pts_text;
    p["feature1"]=to_string(c.feature1); p["feature2"]=to_string(c.feature2);
    p["mult1"]=c.mult_feature1_text; p["mult2"]=c.mult_feature2_text;
    p["eps"]=c.eps_dbscan_text; r.peaks();
    r.compile(sys,custom,c,c.adaptive);
    if (c.csv_save_enabled) r.save_path=c.csv_output_path;
    return r;
}

static Request order(const System& sys,const std::vector<CustomScheme>& custom,const OrderConfig& c) {
    check(!sys.is_map,"Order requires an ODE.");
    const bool perf=c.calc_kind==kOrderCalcPerf;
    const bool curve=c.calc_kind==kOrderCalcOrder;
    const bool two=curve && c.two_d;
    const auto x=c.axis_x_target, y=c.axis_y_target;
    const bool adaptive=perf && c.adaptive.enabled;
    const auto reference=perf ? (c.perf_ref_substeps_text=="0" ? "" : c.perf_ref_scheme) :
        c.calc_kind==kOrderCalcErrT && c.errt_ref==kErrTimeRefScheme ? c.errt_ref_scheme : "";
    const bool generic=vector_scheme(sys,c.scheme,custom) || !c.use_gpu || adaptive ||
        extended_params(c.param_values) || ((curve || perf) && (x==0 || (two && y==0))) ||
        (!reference.empty() && vector_scheme(sys,reference,custom));
    Request r(sys,generic,c.numeric_precision,c.scheme,c.initial_conditions,c.param_values,
              (curve || perf) ? x-1 : -1,two ? y-1 : -1,c.calc_kind==kOrderCalcStab?&c:nullptr);
    auto& p=r.p;
    if (!c.use_gpu) p["backend"]="cpu";
    r.integration(perf?"performance":curve?(two?"order_2d":"order"):"error_time",
                  c.h_text,c.t_max_text,"0",c.max_value_text);
    if (c.calc_kind==kOrderCalcStab) {
        check(r.dims==2 && sys.params.size()>=4,"Stability requires the two-dimensional Dahlquist system.");
        r.integration("stability",c.stab_h_text,"1","0","0");
        r.axis(0,"p",c.stab_sig_lo_text,c.stab_sig_hi_text,false);
        r.axis(1,"q",c.stab_om_lo_text,c.stab_om_hi_text,false);
        p["n"]=c.stab_n_text; p["k"]=c.stab_k_text; p["r"]=c.stab_r_text;
        r.compile(sys,custom,c);
        return r;
    }
    p["snap"]=to_string(c.snap_steps);
    r.compile(sys,custom,c,adaptive?c.adaptive:AdaptiveSettings{},reference);
    if (c.calc_kind==kOrderCalcErrT) {
        p["errnorm"]=to_string(c.errt_norm);
        if (!c.errt_order_text.empty()) p["errorder"]=c.errt_order_text;
        if (c.errt_ref==kErrTimeRefScheme) {
            if (!generic) p["refscheme"]=scheme_id(c.errt_ref_scheme);
            p["substeps"]=c.errt_ref_substeps_text;
        }
        return r;
    }
    auto axis=[&](int i, const char* symbol) {
        check(i==kOrderTargetH || (i==0 && generic) || (i>0 && i<=int(sys.params.size())), "Select h or a system parameter.");
        return i==kOrderTargetH?"h":r.param_axis(i-1,symbol);
    };
    r.target[0]=x; r.target[1]=y;
    if (adaptive) r.axis(0,"ad4",c.perf_tol_lo_text,c.perf_tol_hi_text,true);
    else r.axis(0,axis(x,"p"),c.axis_x_lo_text,c.axis_x_hi_text,c.axis_x_log);
    if (two) {
        check(x!=y,"Choose two different sweep axes");
        r.axis(1,axis(y,"q"),c.axis_y_lo_text,c.axis_y_hi_text,c.axis_y_log);
    }
    p["endpoint"]=to_string(c.endpoint_only);
    p["n"]=adaptive?c.perf_tol_n_text:c.axis_x_n_text;
    if (perf) {
        p["repeats"]=c.perf_repeats_text; p["replicas"]=c.perf_replicas_text; p["warmup"]=c.perf_warmup_text;
        if (!reference.empty()) {
            if (!generic) p["refscheme"]=scheme_id(c.perf_ref_scheme);
            p["substeps"]=c.perf_ref_substeps_text;
        }
    }
    return r;
}

static Request sync_task(const System& sys,const std::vector<CustomScheme>& custom,const FastSyncConfig& c) {
    check(!sys.is_map && c.run_method>=0 && c.run_method<=3,
          "FastSync requires a one-step ODE scheme.");
    const bool gn=c.run_method==1, rc=c.run_method==3;
    check(!(gn || rc) || !c.mode,"GN_observer and TRS_Riccati require On Attractor.");

    Request r(sys,true,c.numeric_precision,c.scheme,c.ic_master,c.param_values);
    if (!vector_scheme(sys,c.scheme,custom) && !extended_params(c.param_values))
        r.p["compact_export"]="1";
    r.integration("native_fastsync",c.h_text,c.t_max_text,c.transient_text,c.max_value_text);
    auto& p=r.p;
    p["window"]=c.window_text; p["fs_error_trs"]=c.fs_error_trs_text;
    p["iter_of_synchr"]=c.iter_of_synchr_text; p["pre_scaller"]=c.pre_scaller_text;
    p["error_estim"]=to_string(c.error_estim); p["err_var"]=to_string(c.err_var);
    p["sync_method"]=to_string(c.run_method);
    p["gn_obs"]=to_string(c.gn_obs>=0 && c.gn_obs<r.dims?c.gn_obs:0);
    if (rc || gn) p["gn_fd"]=c.gn_fd_text;
    if (rc) {
        p["rc_q"]=c.rc_q_text; p["rc_p0"]=c.rc_p0_text;
        p["rc_turn"]=c.rc_turn_pump?c.rc_turn_text:"0";
        if (c.rc_analytic_jac) {
            ExactCodegenLiterals exact;
            std::string why;
            auto jac=codegen_rhs_jacobian(sys,&why);
            check(!jac.empty(),"TRS_Riccati Jacobian: "+why);
            // The secondary CUDA function returns the entire row-major Jacobian.
            p["rc_analytic"]="1";
            p["ref_extra_x"]=to_string(size_t(r.dims)*(r.dims-1));
            p["ref_body"]="numb J[AMOUNTOFX];\n"+jac+
                          "for(int j=0;j<AMOUNTOFX;++j) X[j]=J[j];\n";
        }
    }
    if (gn) {
        p["gn_k"]=to_string(std::clamp(c.gn_k,1,8));
        p["gn_p"]=c.gn_p_text; p["gn_iters"]=c.gn_iters_text; p["gn_bank_time"]=c.gn_bank_time_text;
        if (c.error_estim==3 || c.error_estim==7) p["error_estim"]="2";
        for (int i=0;i<r.dims;++i) {
            auto it=c.gn_bank_ic.find(sys.vars[i]);
            if (it!=c.gn_bank_ic.end() && !it->second.empty()) p["bank_"+to_string(i)]=it->second;
        }
    }
    p["type_of_synch"]=to_string(!c.run_method && c.type_of_synch);
    p["pid"]=to_string(!c.run_method && c.pid); p["ic_random"]=to_string(!gn && c.ic_random_offset);
    p["ic_eps"]=c.ic_eps_text; p["ic_seed"]=c.ic_seed_text;
    p["gs_warmup"]=c.gs_warmup_text;
    if (c.anderson && !gn && !rc && !c.type_of_synch && c.error_estim!=7) {
        p["aa_m"]=to_string(c.anderson_m);
        p["aa_beta"]=c.anderson_beta_text; p["aa_tau"]=c.anderson_tau_text;
    }
    if (c.mode==1) {
        p["sync_grid"]="1"; p["compact_export"]="1";
        p["n"]=c.n_pts_text; p["pre_scaller"]="1";
        p["swap"]=to_string(c.grid_swap_master_slave);
        p["slave_discard"]=c.transient_slave_text;
        r.axis(0,r.state_axis(c.axis_x_var),c.axis_x_lo_text,c.axis_x_hi_text,false);
        r.axis(1,r.state_axis(c.axis_y_var),c.axis_y_lo_text,c.axis_y_hi_text,false);
        r.target[0]=c.axis_x_var; r.target[1]=c.axis_y_var;
    }
    r.compile(sys,custom,c);
    for (int i=0;i<r.dims;++i) {
        p["slave_"+(r.vector?to_string(i):coord(i))]=field(c.ic_slave,sys.vars[i]);
        p["kf_"+(r.vector?to_string(i):coord(i))]=field(c.k_forward,sys.vars[i]);
        p["kb_"+(r.vector?to_string(i):coord(i))]=field(c.k_backward,sys.vars[i]);
        if (c.pid) {
            p["kif_"+to_string(i)]=field(c.ki_forward,sys.vars[i]);
            p["kib_"+to_string(i)]=field(c.ki_backward,sys.vars[i]);
            p["kdf_"+to_string(i)]=field(c.kd_forward,sys.vars[i]);
            p["kdb_"+to_string(i)]=field(c.kd_backward,sys.vars[i]);
        }
    }
    if (c.csv_save_enabled) r.save_path=c.csv_output_path;
    return r;
}

// The display may lose low bits, but it must never change the exported data.
double display(const std::string& value) {
    char* end=nullptr;
    auto d=std::strtod(value.c_str(),&end);
    check(end!=value.c_str() && !*end, "Invalid numeric column in worker output");
    return std::isfinite(d) ? d : std::numeric_limits<double>::quiet_NaN();
}
struct Row {
    int i,j;
    double x,y,value,aux;
    int code;
    double third;
};

template<class Cells, class F>
static void read_rows(const fs::path& path,const Cancel& cancel,Cells cells,F consume,bool allow_empty) {
    std::ifstream in(path);
    std::string line;
    check(bool(std::getline(in,line)),"Missing precision output: "+path.u8string());
    size_t index=0;
    while (std::getline(in,line)) {
        if (cancel && cancel->load()) throw std::runtime_error("Cancelled");
        check(++index<=8388608 && line.size()<=1024+256*cells.size(),"Precision output exceeds limits");
        size_t pos=0;
        for (auto& v:cells) {
            auto end=line.find(',',pos);
            check((end==std::string::npos)==(&v==&cells.back()),"Invalid precision CSV");
            v=line.substr(pos,end-pos); pos=end+1;
        }
        consume(cells,index-1);
    }
    check(in.eof() && (index>0 || allow_empty),"Empty or truncated precision CSV");
}

template<size_t N, class F>
static void read_table(const fs::path& path,const Cancel& cancel,F consume,bool allow_empty=false) {
    read_rows(path,cancel,std::array<std::string,N>{},consume,allow_empty);
}

void read_vector_table(const std::string& path,size_t width,const Cancel& cancel,
                       const std::function<void(const VectorRow&, size_t)>& consume) {
    read_rows(fs::u8path(path),cancel,VectorRow(width),consume,false);
}

void read_network_table(const std::string& path, const Cancel& cancel,
                        const std::function<void(const std::array<std::string,8>&, size_t)>& consume) {
    read_table<8>(fs::u8path(path),cancel,consume);
}

static fs::path invoke(const Fields& fields,const Cancel& cancel,const Progress& progress,
                       PrecisionOutput& output) {
#ifdef _WIN32
    static std::atomic<unsigned> serial{0};
    const auto stamp=std::chrono::system_clock::now().time_since_epoch().count();
    const auto dir=platform::precision::output_dir()/
        ("native-"+to_string(stamp)+"-"+to_string(GetCurrentProcessId())+"-"+to_string(++serial));
    check(fs::create_directories(dir),"Cannot create precision output directory.");
    std::ofstream file(dir/"job.txt",std::ios::binary);
    for (const auto& pair:fields) {
        if (pair.first=="body" || pair.first=="adaptive_source" ||
            pair.first=="ref_body" || pair.first=="ref_adaptive_source") {
            std::ofstream source(dir/(pair.first+".cpp"),std::ios::binary);
            source<<pair.second;
            source.close();
            check(source.good(),"Cannot save generated KRS");
            continue;
        }
        check(pair.second.find_first_of("\r\n\0",0,3)==std::string::npos,"Invalid job field");
        // Integers use the same expression and SI syntax as their UI fields.
        if (pair.first=="n" || pair.first=="stride" || pair.first=="nfreq" || pair.first=="repeats" ||
            pair.first=="replicas" || pair.first=="warmup" || pair.first=="substeps" ||
            pair.first=="iter_of_synchr" || pair.first=="pre_scaller" ||
            pair.first=="gn_p" || pair.first=="gn_iters" ||
            (pair.first=="max_points" && (fields.at("method")=="network" ||
                (fields.count("raw_nodes") && fields.at("raw_nodes")=="1")) && !pair.second.empty())) {
            double value=0;
            check(parse_num_checked(pair.second,value) && value>=0 && value<=INT_MAX && std::floor(value)==value,
                  "Invalid integer: "+pair.first);
            file<<pair.first<<'='<<int(value)<<'\n';
        } else file<<pair.first<<'='<<pair.second<<'\n';
    }
    file.close();
    check(file.good(),"Cannot save full-precision input.");
    struct Reporter {
        Progress token;
        void store(int percent) { if (token) token->store(percent*.01f); }
    } reporter{progress};
    const bool gpu=!fields.count("backend") || fields.at("backend")=="cuda";
    const std::string label=fields.count("neural_schedule")?"Neural":fields.at("method");
    auto rc=platform::precision::run(dir,*cancel,reporter,fields.count("vector")!=0,gpu,
                                     label+" / "+fields.at("mode"));
    check(!cancel->load(),"Cancelled");
    if (rc) {
        std::ifstream err(dir/"error.txt");
        std::string why;
        std::getline(err,why);
        std::string detail;
        while (why.size()<1800 && std::getline(err,detail)) why+="\n"+detail;
        throw std::runtime_error(why.empty()?"Precision worker failed ("+to_string(rc)+")":why);
    }
    check(fs::is_regular_file(dir/"meta.json"),"Missing precision metadata");
    const bool full=fields.count("vector")!=0 && !fields.count("compact_export");
    const auto& method=fields.at("method");
    const bool vectors=full && (method=="trajectory" || method=="network" ||
        method=="native_fastsync" || method=="ls_1d" || method=="ls_2d");
    output={fields.at("mode"),(dir/(vectors?"vectors.csv":"result.csv")).u8string()};
    output.compiled=full;
    output.cuda=!fields.count("vector") || fields.at("backend")=="cuda";
    check(fs::is_regular_file(fs::u8path(output.csv)),"Missing precision output");
    return dir;
#else
    throw std::runtime_error("Full precision requires the Windows precision worker.");
#endif
}

std::string run_network_worker(const Fields& p,const Cancel& cancel,const Progress& progress,PrecisionOutput& output) {
    invoke(p,cancel,progress,output);
    return output.csv;
}

static std::vector<Row> run(const Request& req,const Cancel& cancel,const Progress& progress,
                            PrecisionOutput& output,BasinsResult* basins=nullptr) {
    const auto dir = invoke(req.p,cancel,progress,output);
    std::vector<Row> rows;
    read_table<8>(dir/"result.csv",cancel,[&](const auto& v,size_t) {
        rows.push_back({std::stoi(v[0]),std::stoi(v[1]),display(v[2]),display(v[3]),
                        display(v[4]),display(v[5]),std::stoi(v[6]),display(v[7])});
        if (basins) {
            if (!rows.back().j) basins->axis_x_text.push_back(v[2]);
            if (!rows.back().i) basins->axis_y_text.push_back(v[3]);
        }
    });
    return rows;
}

// Full-dimensional values are authoritative, including all Lyapunov exponents.
// Keep the original result.csv schema for existing CSV readers.
static std::vector<std::vector<double>> vectors(const PrecisionOutput& output,const std::vector<Row>& rows,
                                                int width,const Cancel& cancel) {
    std::vector<std::vector<double>> result;
    result.reserve(rows.size());
    if (output.compiled) {
        read_vector_table(output.csv,4+width,cancel,[&](const auto& v,size_t i) {
            check(i<rows.size() && std::stoi(v[0])==rows[i].i && std::stoi(v[1])==rows[i].j,
                  "Vector CSV row mismatch");
            auto& row=result.emplace_back();
            row.reserve(width);
            for (int k=0;k<width;++k) row.push_back(display(v[4+k]));
        });
    } else for (const auto& v:rows) {
        auto& row=result.emplace_back(std::initializer_list<double>{v.value,v.aux,v.third});
        row.resize(width);
    }
    check(result.size()==rows.size(),"Missing state vectors");
    return result;
}

static AdaptiveStats to_stats(const std::array<std::string,7>& v) {
    AdaptiveStats stats;
    stats.nacc=display(v[0]); stats.nrej=display(v[1]); stats.nforced=display(v[2]); stats.nrhs=display(v[3]);
    stats.hmin=display(v[4]); stats.hmax=display(v[5]); stats.hmean=display(v[6]);
    return stats;
}

static void span(const std::vector<double>& values,double& lo,double& hi) {
    lo=std::numeric_limits<double>::infinity(); hi=-lo;
    for (double v:values) if (std::isfinite(v)) { lo=std::min(lo,v); hi=std::max(hi,v); }
    if (lo>hi) lo=hi=0;
}

static int count(const Fields& p,const char* key="n") {
    int n=int(parse_num(p.at(key),0));
    check(n>0 && n<=8388608,"Invalid output size");
    return n;
}
static void validate_grid(const std::vector<Row>& rows,int nx,int ny) {
    check(rows.size()==size_t(nx)*ny,"Incomplete precision grid");
    for (size_t t=0;t<rows.size();++t)
        check(rows[t].i==int(t%nx) && rows[t].j==int(t/nx),"Invalid grid order");
}
template<class R>
static void decode_sweep(R& r,const Request& req,const std::vector<Row>& rows,const Cancel& cancel) {
    const auto& p=req.p;
    const bool grid=p.count("axis2")>0;
    int n=r.n_pts=count(p);
    if constexpr (!std::is_same_v<R,Dft1DResult>) {
        if (p.count("adaptive") && p.at("adaptive")=="1") {
            read_table<7>(fs::u8path(r.precision_output.csv).parent_path()/"adaptive.csv",cancel,
                [&](const auto& v,size_t) {
                    const auto st=to_stats(v);
                    r.ad_stats.insert(r.ad_stats.end(),{st.nacc,st.nrej,st.nforced,st.hmean});
                },true);
            if (r.ad_stats.size()!=size_t(n)*(grid?n:1)*4) r.ad_stats.clear();
        }
    }
    r.param_lo=rows.front().x; r.param_hi=rows.back().x;
    if constexpr (std::is_same_v<R,Bifurcation1DResult> || std::is_same_v<R,Dft1DResult> ||
                  std::is_same_v<R,LLE1DResult> || std::is_same_v<R,LS1DResult> ||
                  std::is_same_v<R,SignalMetricsResult>) {
        r.continuation_reverse=p.count("reverse") && p.at("reverse")=="1";
        if (r.continuation_reverse) std::swap(r.param_lo,r.param_hi);
        if constexpr (std::is_same_v<R,SignalMetricsResult>) r.continuation=p.count("continuation")>0;
    }
    if constexpr (std::is_same_v<R,LS1DResult> || std::is_same_v<R,LS2DResult>) {
        if (p.count("classify")) {
            validate_grid(rows,n,grid?n:1);
            constexpr size_t planes=size_t(LSPlane::Count);
            r.classification.resize(planes*rows.size());
            size_t loaded=0;
            read_table<planes>(fs::u8path(r.precision_output.csv).parent_path()/"classification.csv",cancel,
                [&](const auto& cells,size_t i) {
                    check(i<rows.size(),"Excess CLV rows");
                    for (size_t j=0;j<planes;++j) r.classification[j*rows.size()+i]=display(cells[j]);
                    ++loaded;
                });
            check(loaded==rows.size(),"Missing CLV rows");
        }
    }
    if constexpr (std::is_same_v<R,Bifurcation1DResult>) {
        r.bifurcation_points.resize(n); r.peak_times.resize(n); r.flags.resize(n);
        for (const Row& row:rows) {
            check(row.i>=0 && row.i<n,"Invalid bifurcation index");
            auto& points=r.bifurcation_points[row.i];
            points.push_back(row.value); r.peak_times[row.i].push_back(row.aux);
            r.flags[row.i]=row.code<0?-1:int(points.size());
            r.record_steps=std::max(r.record_steps,int(points.size()));
        }
    } else if constexpr (std::is_same_v<R,Dft1DResult>) {
        int f=r.n_freq=count(p,"nfreq");
        validate_grid(rows,n,f);
        r.freq_lo=rows.front().y; r.freq_hi=rows.back().y;
        r.ak_cos.resize(rows.size()); r.bk_sin.resize(rows.size()); r.flags.assign(n,1);
        for (const auto& v:rows) {
            r.ak_cos[v.i*f+v.j]=v.aux;
            r.bk_sin[v.i*f+v.j]=v.third;
        }
    } else {
        validate_grid(rows,n,grid?n:1);
        r.flags.assign(rows.size(),1);
        if constexpr (!std::is_same_v<R,LLE1DResult> && !std::is_same_v<R,LS1DResult>) {
            r.param_lo_2=rows.front().y; r.param_hi_2=rows.back().y;
        }
        if constexpr (std::is_same_v<R,LLE1DResult>) {
            for (const auto& v:rows) r.lyapunov.push_back(v.value);
        } else if constexpr (std::is_same_v<R,LS1DResult>) {
            r.n_exponents=req.exponents;
            r.spectrum=vectors(r.precision_output,rows,r.n_exponents,cancel);
        } else if constexpr (std::is_same_v<R,LS2DResult>) {
            r.n_exponents=req.exponents;
            auto data=vectors(r.precision_output,rows,r.n_exponents,cancel);
            r.min_val.resize(r.n_exponents); r.max_val.resize(r.n_exponents);
            for (int k=0;k<r.n_exponents;++k) {
                std::vector<double> plane;
                for (const auto& row:data) plane.push_back(row[k]);
                span(plane,r.min_val[k],r.max_val[k]);
                r.values.insert(r.values.end(),plane.begin(),plane.end());
            }
        } else if constexpr (std::is_same_v<R,SignalMetricsResult>) {
            r.dimension=grid?2:1;
            r.log_scale=p.at("log1")=="1"; r.log_scale_2=grid && p.at("log2")=="1";
            r.metric_mask=req.mask;
            for (size_t i=0;i<rows.size();++i) r.flags[i]=rows[i].code;
            auto full=fs::u8path(r.precision_output.csv).parent_path()/"metrics_full.csv";
            check(fs::is_regular_file(full),"Missing full metrics CSV");
            r.precision_output.csv=full.u8string();
            read_table<SIGM_COUNT>(fs::u8path(r.precision_output.csv).parent_path()/"metrics.csv",cancel,
                [&](const auto& v,size_t){for (int k=0;k<SIGM_COUNT;++k) r.values[k].push_back(display(v[k]));});
            check(r.values[0].size()==rows.size(),"Incomplete metrics table");
            for (int k=0;k<SIGM_COUNT;++k) span(r.values[k],r.min_val[k],r.max_val[k]);
        } else {
            for (const auto& v:rows) {
                r.values.push_back(v.value);
                if constexpr (std::is_same_v<R,Bifurcation2DResult>) r.flags[r.values.size()-1]=v.value<0?-1:1;
            }
            span(r.values,r.min_val,r.max_val);
        }
    }
}

static void decode(BasinsResult& r,const Request& req,const std::vector<Row>& rows,const Cancel&) {
    int n=r.n_pts=count(req.p);
    validate_grid(rows,n,n);
    r.axis_x_var=req.target[0]; r.axis_y_var=req.target[1];
    r.axis_x_symlog=req.p.at("log1")=="1"; r.axis_y_symlog=req.p.at("log2")=="1";
    for (const auto& v:rows) {
        if (!v.j) r.axis_x_nodes.push_back(v.x);
        if (!v.i) r.axis_y_nodes.push_back(v.y);
        r.basin_idx.push_back(v.code); r.helpful_array.push_back(int(v.third));
        r.avg_peaks.push_back(v.value); r.avg_intervals.push_back(v.aux);
        r.n_clusters=std::max(r.n_clusters,v.code);
        r.min_cluster_idx=std::min(r.min_cluster_idx,v.code);
    }
    r.axis_x_lo=r.axis_x_nodes[r.axis_x_symlog?n/2:0]; r.axis_x_hi=rows.back().x;
    r.axis_y_lo=r.axis_y_nodes[r.axis_y_symlog?n/2:0]; r.axis_y_hi=rows.back().y;
    span(r.avg_peaks,r.avg_peaks_min,r.avg_peaks_max);
    span(r.avg_intervals,r.avg_intervals_min,r.avg_intervals_max);
}

static void decode(FastSyncResult& r,const Request& req,const std::vector<Row>& rows,const Cancel& cancel) {
    if (req.p.count("sync_grid")) {
        r.mode=1;
        r.n_pts_grid=count(req.p);
        validate_grid(rows,r.n_pts_grid,r.n_pts_grid);
        r.axis_x_var=req.target[0]; r.axis_y_var=req.target[1];
        r.axis_x_lo=rows.front().x; r.axis_x_hi=rows.back().x;
        r.axis_y_lo=rows.front().y; r.axis_y_hi=rows.back().y;
        r.total_cells=int(rows.size());
        for (const auto& v:rows) {
            r.heatmap.push_back(v.value);
            if (!std::isfinite(v.value)) ++r.diverged_cells;
        }
        span(r.heatmap,r.min_val,r.max_val);
        return;
    }
    r.n_pts_traj=int(rows.size()); r.amountOfX_traj=req.dims;
    if (r.precision_output.compiled)
        for (const auto& row:vectors(r.precision_output,rows,req.dims,cancel))
            r.traj_full.insert(r.traj_full.end(),row.begin(),row.end());
    for (const auto& v:rows) {
        r.sync_error.push_back(v.value);
        if (r.precision_output.compiled) continue;
        r.traj_full.push_back(v.x);
        if (req.dims>1) r.traj_full.push_back(v.y);
        if (req.dims>2) r.traj_full.push_back(v.aux);
    }
    span(r.sync_error,r.min_val,r.max_val);
}

static void decode(StabilityResult& r,const Request& req,const std::vector<Row>& rows,const Cancel&) {
    const auto& p=req.p;
    int n=r.n_pts_x=r.n_pts_y=count(p);
    validate_grid(rows,n,n);
    r.sigma_lo=rows.front().x; r.sigma_hi=rows.back().x;
    r.omega_lo=rows.front().y; r.omega_hi=rows.back().y;
    r.h=parse_num(p.at("h"),1); r.k=parse_num(p.at("k"),1); r.r=parse_num(p.at("r"),-1);
    for (const auto& v:rows) {
        if (!v.j) r.sigma_vals.push_back(v.x);
        if (!v.i) r.omega_vals.push_back(v.y);
        r.rho.push_back(v.value); r.err.push_back(v.aux); r.status.push_back(v.code);
        if (v.code) ++r.n_bad;
        else { ++r.n_ok; if (v.third==1) ++r.n_stable; }
    }
    span(r.rho,r.rho_min,r.rho_max); span(r.err,r.err_min,r.err_max);
}

static void decode(ErrTimeResult& r,const Request& req,const std::vector<Row>& rows,const Cancel& cancel) {
    auto dir=fs::u8path(r.precision_output.csv).parent_path();
    r.norm=std::stoi(req.p.at("errnorm"));
    r.ref_is_half=!req.p.count("refscheme");
    r.ref_substeps=r.ref_is_half?2:count(req.p,"substeps");
    read_table<7>(dir/"steps.csv",cancel,[&](const auto& v,size_t){
        r.n_steps=std::stoll(v[2]); r.h_eff=display(v[3]); r.order_p=std::stoi(v[6]);
    });
    check(r.n_steps==static_cast<long long>(rows.size()),"Missing time samples");
    r.t_end=rows.back().x;
    for (const auto& v:rows) {
        r.t.push_back(v.x); r.e_norm.push_back(v.value); r.e_rich.push_back(v.aux);
    }
    r.e_var.resize(req.dims);
    read_vector_table((dir/"errors.csv").u8string(),req.vector?req.dims+1:4,cancel,[&](const auto& v,size_t){
        for (int k=0;k<req.dims;++k) r.e_var[k].push_back(display(v[k+1]));
    });
    check(r.e_var.front().size()==rows.size(),"Missing component errors");
    read_table<4>(dir/"error_summary.csv",cancel,[&](const auto& v,size_t k){
        check(std::stoi(v[0])==int(k)-2,"Invalid error summary");
        if (k==0) { r.max_norm=display(v[1]); r.rms_norm=display(v[2]); r.t_at_max=display(v[3]); }
        else if (k==1) { r.max_rich=display(v[1]); r.rms_rich=display(v[2]); }
        else { r.max_var.push_back(display(v[1])); r.rms_var.push_back(display(v[2])); }
    });
    check(int(r.max_var.size())==req.dims,"Incomplete error summary");
}

template<class R>
static void decode_order(R& r,const Request& req,const std::vector<Row>& rows,const Cancel& cancel) {
    constexpr bool perf=std::is_same_v<R,PerfResult>;
    const auto& p=req.p;
    int n=count(p), ny=p.count("axis2")?n:1;
    validate_grid(rows,n,ny);
    auto axis=[&](int k) {
        int target=req.target[k];
        return OrderAxis{target<0?OrderAxisKind::H:OrderAxisKind::Value,std::max(0,target),
            k?rows.front().y:rows.front().x,k?rows.back().y:rows.back().x,p.at(k?"log2":"log1")=="1",n};
    };
    if constexpr (perf) {
        r.n_pts=n; r.axis=axis(0);
        r.repeats=count(p,"repeats"); r.replicas=count(p,"replicas"); r.warmup=int(parse_num(p.at("warmup"),0));
    } else {
        r.n_pts_x=n; r.n_pts_y=ny;
        r.axis_x=axis(0); if (ny>1) r.axis_y=axis(1);
    }
    for (const Row& v:rows) {
        r.status.push_back(v.code); r.e1.push_back(v.aux);
        if (v.code==ORDER_ST_OK) ++r.n_ok;
        else if (v.code==ORDER_ST_DIVERGED) ++r.n_diverged;
        else if (v.code==ORDER_ST_FLOOR) ++r.n_floor;
        else ++r.n_nocontract;
        if constexpr (perf) {
            r.axis_vals.push_back(v.x); r.t_min.push_back(v.y); r.t_avg.push_back(v.value);
        } else {
            if (!v.j) r.axis_x_vals.push_back(v.x);
            if (!v.i) r.axis_y_vals.push_back(v.y);
            r.p.push_back(v.value);
        }
        r.e_ref.push_back(perf && p.count("refscheme")?v.third:std::numeric_limits<double>::quiet_NaN());
    }
    read_table<7>(fs::u8path(r.precision_output.csv).parent_path()/"steps.csv",cancel,[&](const auto& v,size_t k){
        check(k<rows.size() && std::stoi(v[0])==rows[k].i && std::stoi(v[1])==rows[k].j,"Invalid step table");
        r.h_eff.push_back(display(v[3])); r.e2.push_back(display(v[4]));
        if constexpr (std::is_same_v<R,PerfResult>) {
            r.n_steps.push_back(std::stoll(v[2])); r.t_max.push_back(display(v[5])); r.p.push_back(display(v[6]));
        }
    });
    check(r.h_eff.size()==rows.size(),"Missing steps");
    if constexpr (perf) {
        if (p.count("refscheme") && p.at("endpoint")=="1" && p.at("snap")=="1") r.e_end=r.e_ref;
        if (p.at("axis")=="ad4") {
            r.adaptive=true;
            r.ad_desc=p.at("ctrl");
            std::fill(r.e1.begin(),r.e1.end(),std::numeric_limits<double>::quiet_NaN());
            if (p.count("refscheme")) r.e_end=r.e_ref;
            const auto dir=fs::u8path(r.precision_output.csv).parent_path();
            read_table<3>(dir/"adaptive_performance.csv",cancel,[&](const auto& v,size_t k){
                check(k<rows.size() && std::stoi(v[0])==rows[k].i,"Invalid adaptive counters");
                r.n_rhs.push_back(display(v[1])); r.n_rej.push_back(display(v[2]));
            });
            check(r.n_rhs.size()==rows.size(),"Missing adaptive counters");
        }
    }
    span(r.e1,r.e1_min,r.e1_max); span(r.e_ref,r.eref_min,r.eref_max);
    if constexpr (perf) { span(r.t_avg,r.t_lo,r.t_hi); span(r.e2,r.e2_min,r.e2_max); }
    else span(r.p,r.p_min,r.p_max);
}

template<class R,class S>
static void submit(S& s,std::future<R>& future,Request req) {
    auto cancel=s.cancel_token=std::make_shared<std::atomic<bool>>(false);
    auto progress=s.progress_token=std::make_shared<std::atomic<float>>(0.0f);
    s.compute_start_time=std::chrono::steady_clock::now();
    future=std::async(std::launch::async,[req=std::move(req),cancel,progress] {
        R result;
        if constexpr (std::is_same_v<R,SignalMetricsResult>) result.dimension=req.p.count("axis2")?2:1;
        try {
            BasinsResult* basins=nullptr;
            if constexpr (std::is_same_v<R,BasinsResult>) basins=&result;
            auto rows=run(req,cancel,progress,result.precision_output,basins);
            if constexpr (std::is_same_v<R,OrderResult> || std::is_same_v<R,PerfResult>)
                decode_order(result,req,rows,cancel);
            else if constexpr (std::is_same_v<R,BasinsResult> || std::is_same_v<R,FastSyncResult> ||
                               std::is_same_v<R,StabilityResult> || std::is_same_v<R,ErrTimeResult>)
                decode(result,req,rows,cancel);
            else decode_sweep(result,req,rows,cancel);
            if (!req.save_path.empty() && !cancel->load()) {
                auto src=fs::u8path(result.precision_output.csv);
                auto path=fs::u8path(req.save_path);
                if (fs::is_directory(path)) path/=src.parent_path().filename().string()+".csv";
                fs::copy_file(src,path,fs::copy_options::overwrite_existing);
            }
            result.ok=true; progress->store(1);
        } catch (const std::exception& e) { result.error=e.what(); }
        result.cancelled=cancel->load();
        return result;
    });
    s.in_flight=true;
}

template<class S,class C>
static bool launch(S& s,C& c,int index) {
    try {
        if constexpr (std::is_same_v<C,OrderConfig>) {
            auto req=order(s.sys,s.custom_schemes,c);
            switch (c.calc_kind) {
            case kOrderCalcOrder: submit(s,s.run_future,std::move(req)); break;
            case kOrderCalcPerf: submit(s,s.perf_future,std::move(req)); break;
            case kOrderCalcStab: submit(s,s.stab_future,std::move(req)); break;
            case kOrderCalcErrT: submit(s,s.errt_future,std::move(req)); break;
            default: throw std::invalid_argument("Unknown Order analysis");
            }
            s.running_kind=c.calc_kind;
        } else if constexpr (std::is_same_v<C,BasinsConfig>) {
            s.progress_phase_token=std::make_shared<std::atomic<int>>(0);
            submit(s,s.run_future,basins(s.sys,s.custom_schemes,c));
        } else if constexpr (std::is_same_v<C,FastSyncConfig>) {
            submit(s,s.run_future,sync_task(s.sys,s.custom_schemes,c)); s.running_trace=false;
        } else if constexpr (std::is_same_v<C,Dft1DConfig>) {
            submit(s,s.run_future,sweep(s.sys,s.custom_schemes,c));
        } else {
            auto req=sweep(s.sys,s.custom_schemes,c);
            s.is_2d_run=c.mode_2d;
            if constexpr (std::is_same_v<C,SignalMetricsConfig>) submit(s,s.run_future,std::move(req));
            else if (c.mode_2d) submit(s,s.run_future_2d,std::move(req));
            else submit(s,s.run_future,std::move(req));
        }
        if constexpr (std::is_same_v<C,BifurcationDiagramConfig>) s.running_diagram_index=index;
        else if constexpr (std::is_same_v<C,LLECurveConfig> || std::is_same_v<C,LSCurveConfig>) s.running_curve_index=index;
        else s.running_config_index=index;
        return true;
    } catch (const std::exception& e) {
        s.cancel_token.reset(); s.progress_token.reset();
        if constexpr (std::is_same_v<C,BasinsConfig>) s.progress_phase_token.reset();
        c.last_error=e.what(); return false;
    }
}

bool start(BifurcationAnalysisSession& s,int i) { return launch(s,s.diagrams[i],i); }
bool start(LLEAnalysisSession& s,int i) { return launch(s,s.curves[i],i); }
bool start(LyapunovSpectrumAnalysisSession& s,int i) { return launch(s,s.curves[i],i); }
bool start(SignalMetricsAnalysisSession& s,int i) { return launch(s,s.configs[i],i); }
bool start(BasinsAnalysisSession& s,int i) { return launch(s,s.configs[i],i); }
bool start(Dft1DAnalysisSession& s,int i) { return launch(s,s.configs[i],i); }
bool start(FastSyncAnalysisSession& s,int i) { return launch(s,s.configs[i],i); }

bool start_trace(FastSyncAnalysisSession& s,int i) {
    auto& c=s.configs[i];
    try {
        auto req=sync_task(s.sys,s.custom_schemes,c);
        check(!c.mode && c.numeric_precision==c.result.precision_output.mode,
              "Recompute the trajectory in the selected precision before tracing.");
        const int point=c.trace_point;
        req.p["trace_point"]=to_string(point);
        req.p["discard"]="0"; req.p["pre_scaller"]="1";
        auto cancel=s.cancel_token=std::make_shared<std::atomic<bool>>(false);
        auto progress=s.progress_token=std::make_shared<std::atomic<float>>(0.0f);
        auto source=fs::u8path(c.result.precision_output.csv).parent_path()/"vectors.csv";
        s.compute_start_time=std::chrono::steady_clock::now();
        s.run_future=std::async(std::launch::async,[req=std::move(req),cancel,progress,point,source]() mutable {
            FastSyncResult result;
            auto& tr=result.trace;
            tr.point=point;
            try {
                read_vector_table(source.u8string(),4+req.dims,cancel,[&](const VectorRow& row,size_t index){
                    if (index!=size_t(point)) return;
                    for (int j=0;j<req.dims;++j) {
                        req.p["x"+to_string(j)]=row[4+j];
                        tr.x0.push_back(display(row[4+j]));
                    }
                });
                check(tr.x0.size()==size_t(req.dims),"FastSync trace point is missing.");
                const auto dir=invoke(req.p,cancel,progress,result.precision_output);
                tr.method=std::stoi(req.p.at("sync_method"));
                tr.err_var=std::stoi(req.p.at("err_var"));
                tr.h=parse_num(req.p.at("h"),0);
                read_table<5>(dir/"trace.csv",cancel,[&](const auto& v,size_t index){
                    const int cycle=std::stoi(v[0]), back=std::stoi(v[1]), k=std::stoi(v[2]);
                    if (!cycle && !back) ++tr.lw;
                    check(cycle>=0 && (back==0 || back==1) && k>=0 && k<tr.lw &&
                          index==(2*size_t(cycle)+back)*tr.lw+(back?tr.lw-1-k:k),"Invalid trace order");
                    tr.cycles=cycle+1;
                    tr.err.push_back(display(v[3]));
                    if (tr.method==3) tr.v.push_back(display(v[4]));
                    if (back && !k) {
                        std::reverse(tr.err.end()-tr.lw,tr.err.end());
                        if (!tr.v.empty()) std::reverse(tr.v.end()-tr.lw,tr.v.end());
                    }
                });
                check(tr.err.size()==2*size_t(tr.cycles)*tr.lw,"Incomplete FastSync trace");
                result.ok=tr.ok=true;
            } catch (const std::exception& e) { result.error=e.what(); }
            result.cancelled=cancel->load();
            return result;
        });
        s.running_config_index=i; s.in_flight=true; s.running_trace=true;
        return true;
    } catch (const std::exception& e) {
        s.cancel_token.reset(); s.progress_token.reset();
        c.trace={}; c.trace.point=c.trace_point; c.trace.error=e.what(); ++c.trace_generation;
        return false;
    }
}
bool start(OrderAnalysisSession& s,int i) { return launch(s,s.configs[i],i); }
} // namespace ucuda::full_precision

namespace ucuda::analysis_detail {
AnalysisResult compute_precise_phase(const PhaseRunInputs& in) {
    using namespace ucuda::full_precision;
    const bool vector=in.continuation || !in.obs_exprs.empty() || !in.rqa_jobs.empty() ||
                      !in.use_gpu || extended_params(in.param_values) || vector_scheme(in.sys,in.scheme,in.custom_schemes) ||
                      (in.adaptive.enabled && !in.sys.is_map);
    check(!in.ic_sets.empty(),"Set at least one initial condition.");
    check(in.exact_override.empty() || in.exact_override.size()==in.ic_sets.size(),"Changed continuation inputs");
    auto cancel=in.cancel?in.cancel:std::make_shared<std::atomic<bool>>(false);
    AnalysisResult result;
    auto& snap=result.snapshot;
    snap.vars=in.vars; snap.params=in.params; snap.is_map=in.sys.is_map; snap.scheme=in.scheme;
    snap.h=snap.is_map?1:parse_num(in.step_h,0); snap.t_max=parse_num(in.sim_time,0);
    snap.t_skip=in.skip_transient?parse_num(in.skip_time,0):0; snap.decimator=std::max(1,int(parse_num(in.decimation,1)));
    snap.gpu_fmad=false;
    snap.a.push_back(parse_num(in.symmetry_s,0.5));
    for (const auto& key:in.params) snap.a.push_back(parse_num(field(in.param_values,key),0));
    result.features_cap=get_peak_config().max_amount_of_peaks;
    std::vector<fs::path> paths;
    for (const auto& ic:in.ic_sets) {
        const size_t index=paths.size();
        Request req(in.sys,vector,in.numeric_precision,in.scheme,ic.values,in.param_values);
        if (in.continuation) {
            req.p["continuation"]="1";
            if (!in.ic_override.empty()) {
                check(!in.exact_override.empty() && in.exact_override[index].size()==size_t(req.dims+1),
                      "Precision or state changed. Restart continuation from the initial conditions.");
                const auto& state=in.exact_override[index];
                req.p["start_time"]=state.front();
                for (int k=0;k<req.dims;++k) req.p["x"+to_string(k)]=state[1+k];
            }
        }
        if (!in.obs_exprs.empty()) {
            Fields names;
            int slot=0;
            for (const auto& var:in.sys.vars) names[var]="v"+to_string(slot++);
            for (const auto& par:in.sys.params) names[par]="v"+to_string(slot++);
            names.emplace("t","v"+to_string(slot));
            req.p["observables"]=to_string(in.obs_exprs.size());
            for (size_t k=0;k<in.obs_exprs.size();++k)
                req.p["obs"+to_string(k)]=precision_expression(in.obs_exprs[k],in.sys.latex,names);
        }
        if (!in.use_gpu) req.p["backend"]="cpu";
        req.integration("trajectory",in.step_h,in.sim_time,in.skip_transient?in.skip_time:"0","0");
        req.p["stride"]=in.decimation;
        req.compile(in.sys,in.custom_schemes,in,in.adaptive);
        const bool full_grid=(!in.rqa_jobs.empty() || in.continuation) &&
                              (!req.p.count("raw_nodes") || req.p.at("raw_nodes")!="1");
        if (full_grid) {
            req.p["stride"]="1";
            req.p["peak_stride"]=to_string(snap.decimator);
        }
        req.peaks();
        req.p["peaks"]=to_string(get_peak_config().do_calculate_peaks);
        PrecisionOutput output;
        auto rows=run(req,cancel,{},output);
        paths.push_back(fs::u8path(output.csv));
        if (paths.size()==1) result.precision_output=output;
        const int width=req.dims+int(in.obs_exprs.size());
        auto& trajectory=result.trajectories.emplace_back(vectors(output,rows,width,cancel));
        if (in.continuation) {
            read_rows(paths.back().parent_path()/"state.csv",cancel,VectorRow(req.dims+1),
                [&](const auto& state,size_t row) {
                    check(!row,"Invalid continuation state");
                    result.exact_states.push_back(state);
                },false);
        }
        if (req.vector && req.p.at("adaptive")=="1") {
            result.adaptive=true;
            result.raw_nodes=req.p.at("raw_nodes")=="1";
            if (result.raw_nodes) {
                auto& times=result.times.emplace_back();
                for (const auto& point:rows) times.push_back(point.x);
            }
            read_table<7>(paths.back().parent_path()/"adaptive.csv",cancel,[&](const auto& v,size_t){
                result.step_stats.push_back(to_stats(v));
            });
            result.step_log.emplace_back();
            snap.adaptive="adaptive "+in.scheme+", controller "+req.p.at("ctrl");
        }
        result.labels.push_back(ic.label); result.visible.push_back(ic.visible);
        snap.ic_labels.push_back(ic.label);
        std::string text="(";
        auto& init=snap.ic_flat.emplace_back();
        for (const auto& key:in.vars) {
            const auto v=field(ic.values,key);
            text+=(init.empty()?"":", ")+v; init.push_back(parse_num(v,0));
        }
        result.ic_text.push_back(text+")");
        for (const auto& job:in.rqa_jobs) if (job.ic==int(index)) {
            auto& out=result.rqa_out.emplace_back();
            out.job=job;
            if (result.raw_nodes) out.res.error="RQA needs uniform adaptive output";
            else rqa::compute(trajectory,snap.h,job.cfg,out.res);
        }
        result.final_states.emplace_back(trajectory.back().begin(),trajectory.back().begin()+req.dims);
        result.final_t=std::max(result.final_t,rows.back().x);
        result.final_step=in.step0+static_cast<long long>((rows.size()-1)*(full_grid?1:snap.decimator));
        if (full_grid && snap.decimator>1) {
            size_t n=1;
            for (size_t i=snap.decimator;i<trajectory.size();i+=snap.decimator)
                trajectory[n++]=std::move(trajectory[i]);
            trajectory.resize(n);
        }
        auto& features=result.features.emplace_back(width+1);
        read_table<4>(paths.back().parent_path()/"peaks.csv",cancel,[&](const auto& v,size_t) {
            auto& series=features.at(std::stoul(v[0]));
            if (!std::isfinite(series.first_time)) {
                series.first_time=display(v[1]);
                series.first_peak=display(v[2]);
            } else {
                series.peaks.push_back(display(v[2]));
                series.intervals.push_back(display(v[3]));
            }
        },true);
    }
    if (paths.size()>1) {
        auto merge=[&](const char* from,const char* to) {
            auto dest=paths.front().parent_path()/to;
            std::ofstream out(dest);
            for (size_t i=0;i<paths.size();++i) {
                std::ifstream src(paths[i].parent_path()/from);
                std::string line;
                check(bool(std::getline(src,line)),"Missing trajectory data");
                if (!i) out<<"ic,"<<line<<'\n';
                while (std::getline(src,line)) {
                    check(!cancel->load(),"Cancelled");
                    out<<i<<','<<line<<'\n';
                }
                check(src.eof(),"Cannot read trajectory data");
            }
            out.close(); check(out.good(),"Cannot save trajectory set");
            return dest.u8string();
        };
        result.precision_output.csv=merge(vector?"vectors.csv":"result.csv","trajectories.csv");
        merge("peaks.csv","trajectory_peaks.csv");
        if (result.adaptive) merge("adaptive.csv","trajectory_adaptive.csv");
    }
    result.ok=true;
    if (in.circuit_show) append_circuit_trajectory(in,snap.a,snap.h,snap.t_max,snap.decimator,result);
    if (in.circuit_show || !in.rqa_jobs.empty())
        result.note+=" RQA and circuit processing use double. The integrated states retain the selected precision.";
    return result;
}
} // namespace ucuda::analysis_detail
