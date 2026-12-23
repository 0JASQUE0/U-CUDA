#include "ucuda/analysis/custom_session.h"
#include "ucuda/domain/num_parse.h"   // parse_num — единый разбор числовых полей
#include <algorithm>
#include <cmath>       // std::sqrt — геометрическая середина лог-диапазона
#include <cstdio>
#include <set>

// Helpers

namespace {

// Format a double as text with enough precision to survive round-tripping
// through the string-based InputText fields the rest of the codebase uses.
std::string fmt_d(double v) {
    char buf[64];
    // %.6g strips float→double round-trip noise from SliderFloat inputs.
    std::snprintf(buf, sizeof(buf), "%.6g", v);
    return buf;
}

// Copy the shared integrator/IC/params block into any per-run config that
// holds the same-named string fields. Templated to avoid repeating six times.
template <typename Cfg>
void copy_integrator_and_state(const CustomTabSharedConfig& s, Cfg& c) {
    c.scheme           = s.scheme;
    c.numeric_precision = s.numeric_precision;
    c.symmetry_s       = s.symmetry_s;
    c.cd_fp_iters      = s.cd_fp_iters;
    c.newton      = s.newton;
    c.h_text           = s.h_text;
    c.t_max_text       = s.t_max_text;
    c.transient_text   = s.transient_text;
    c.max_value_text   = s.max_value_text;
    c.adaptive         = s.adaptive;
    // Not every config has pre_scaller_text (LLE/LS don't); apply where it
    // exists via a separate overload set below.
    c.initial_conditions = s.initial_conditions;
    c.param_values       = s.param_values;
}

// Overload to also carry pre_scaller_text for configs that have it.
void copy_prescaller(const CustomTabSharedConfig& s, BifurcationDiagramConfig& c) { c.pre_scaller_text = s.pre_scaller_text; }
void copy_prescaller(const CustomTabSharedConfig& s, BasinsConfig&           c) { c.pre_scaller_text = s.pre_scaller_text; }
void copy_prescaller(const CustomTabSharedConfig&,   LLECurveConfig&) { /* no such field */ }
void copy_prescaller(const CustomTabSharedConfig&,   LSCurveConfig&)  { /* no such field */ }

} // namespace

// Effective sweep ranges (respects inherit_sweep_from_2d + level_2d_enabled)

EffectiveSweep effective_sweep_x(const CustomTabSharedConfig& s) {
    EffectiveSweep e;
    if (s.inherit_sweep_from_2d && s.level_2d_enabled) {
        // Inherit: sweep AXIS (par/lo/hi) comes from L2D. Resolution
        // stays L1D's own — L1D is cheap and interactive, users often
        // want higher N there than the expensive N_x·N_y L2D grid.
        e.par_index  = s.axis_x_par_index;
        e.over_var   = s.axis_x_over_var;
        e.var_index  = s.axis_x_var_index;
        e.over_h     = s.axis_x_over_h;
        e.log_scale  = s.axis_x_log;
        e.lo_text    = s.axis_x_lo_text;
        e.hi_text    = s.axis_x_hi_text;
    } else {
        e.par_index  = s.sweep_x_par_index;
        e.over_var   = s.sweep_x_over_var;
        e.var_index  = s.sweep_x_var_index;
        e.over_h     = s.sweep_x_over_h;
        e.log_scale  = s.sweep_x_log;
        e.lo_text    = s.sweep_x_lo_text;
        e.hi_text    = s.sweep_x_hi_text;
    }
    e.n_pts_text = s.n_x_1d_text;
    return e;
}

EffectiveSweep effective_sweep_y(const CustomTabSharedConfig& s) {
    EffectiveSweep e;
    if (s.inherit_sweep_from_2d && s.level_2d_enabled) {
        e.par_index  = s.axis_y_par_index;
        e.over_var   = s.axis_y_over_var;
        e.var_index  = s.axis_y_var_index;
        e.over_h     = s.axis_y_over_h;
        e.log_scale  = s.axis_y_log;
        e.lo_text    = s.axis_y_lo_text;
        e.hi_text    = s.axis_y_hi_text;
    } else {
        e.par_index  = s.sweep_y_par_index;
        e.over_var   = s.sweep_y_over_var;
        e.var_index  = s.sweep_y_var_index;
        e.over_h     = s.sweep_y_over_h;
        e.log_scale  = s.sweep_y_log;
        e.lo_text    = s.sweep_y_lo_text;
        e.hi_text    = s.sweep_y_hi_text;
    }
    e.n_pts_text = s.n_y_1d_text;
    return e;
}

namespace {

// Ось свипа может быть не параметром и не начальным условием, а ШАГОМ. Тогда
// drill-down по карте (или крестик на 1D-срезе) задаёт именно h, и брать его
// для запуска из общего поля h_text нельзя: расчёт пошёл бы не в той точке, по
// которой кликнули. Для 1D-срезов это делает pin_fixed_h в app_model.cpp, а
// Phase/TimeDomain и Basins строятся здесь — раньше они молча оставались на
// базовом шаге.
//
// Параметры сюда попадают сами: их пиннит в s.param_values обработчик клика по
// карте. Начальные условия для Phase намеренно не трогаем (см. комментарий в
// apply_shared_to_phase — набор НУ принадлежит самой сессии).
//
// Ось берём ЭФФЕКТИВНУЮ — ту же, по которой пиннит остальной 1D-конвейер
// (pin_axis в gui.cpp), поэтому смысл fix_x/fix_y везде один и тот же. По h
// может свипаться только одна ось (движок кодирует её одним hSweepAxis), так
// что порядок проверок ниже неоднозначности не создаёт.
void pin_swept_h(const CustomTabSharedConfig& s, std::string& h_text) {
    const EffectiveSweep esx = effective_sweep_x(s);
    const EffectiveSweep esy = effective_sweep_y(s);
    if (esx.over_h && s.fix_x_value > 0.0)      h_text = fmt_num_shortest(s.fix_x_value);
    else if (esy.over_h && s.fix_y_value > 0.0) h_text = fmt_num_shortest(s.fix_y_value);
}

} // namespace

// apply_shared_to_* — one function per (type, mode) combination.

void apply_shared_to_bif2d(const CustomTabSharedConfig& s, BifurcationDiagramConfig& c) {
    copy_integrator_and_state(s, c);
    copy_prescaller(s, c);
    c.mode_2d           = true;
    c.colored_1d        = false;
    c.param_index       = s.axis_x_par_index;
    c.sweep_over_var    = s.axis_x_over_var;
    c.var_sweep_index   = s.axis_x_var_index;
    c.sweep_over_h      = s.axis_x_over_h;
    c.log_scale         = s.axis_x_log;
    c.param_lo_text     = s.axis_x_lo_text;
    c.param_hi_text     = s.axis_x_hi_text;
    c.n_pts_text        = s.resolution_text;
    c.param_index_2     = s.axis_y_par_index;
    c.sweep_over_var_2  = s.axis_y_over_var;
    c.var_sweep_index_2 = s.axis_y_var_index;
    c.sweep_over_h_2    = s.axis_y_over_h;
    c.log_scale_2       = s.axis_y_log;
    c.param_lo_2_text   = s.axis_y_lo_text;
    c.param_hi_2_text   = s.axis_y_hi_text;
    // Переменная БД — общая для 2D и обоих 1D-срезов (см. bif_writable_var).
    // Комбинацию (-1) 2D-путь принимает наравне с 1D.
    c.writable_var      = s.bif_writable_var;
    // eps_dbscan_text stays on the sub-config (edited in the L2D detail panel).
}

void apply_shared_to_bif1d(const CustomTabSharedConfig& s, BifurcationDiagramConfig& c, int dir) {
    copy_integrator_and_state(s, c);
    copy_prescaller(s, c);
    // L1D-specific integrator overrides (finer h / different TT/CT than L2D).
    c.h_text         = s.l1d_h_text;
    c.transient_text = s.l1d_transient_text;
    c.t_max_text     = s.l1d_t_max_text;
    c.mode_2d      = false;
    c.colored_1d   = false;
    c.continuation = s.continuation_1d_enabled;
    // Наследуется от Level 2D целиком (переменная БД + отображение Y).
    c.writable_var     = s.bif_writable_var;
    c.plot_inter_peaks = s.plot_inter_peaks_1d;

    EffectiveSweep sweep_x = effective_sweep_x(s);
    EffectiveSweep sweep_y = effective_sweep_y(s);
    // Лог-масштаб — свойство оси, поэтому срез берёт его из СВОЕЙ оси свипа:
    // X-срез идёт вдоль X → log от оси X, Y-срез → log от оси Y.
    c.log_scale = (dir == 0) ? sweep_x.log_scale : sweep_y.log_scale;

    if (dir == 0) {
        // X-slice: sweep along X, fix Y at fix_y_value.
        c.param_index     = sweep_x.par_index;
        c.sweep_over_var  = sweep_x.over_var;
        c.var_sweep_index = sweep_x.var_index;
        c.sweep_over_h    = sweep_x.over_h;
        c.param_lo_text   = sweep_x.lo_text;
        c.param_hi_text   = sweep_x.hi_text;
        c.n_pts_text      = sweep_x.n_pts_text;
        if (!sweep_y.over_var && sweep_y.par_index >= 0 && sweep_y.par_index < (int)s.param_values.size()) {
            // Overwrite the fixed-axis param value in the per-config copy.
            // (Uses the parameter NAME from shared.param_values ordered by
            // params[] — caller supplies params via CustomSession::params.)
        }
        // Pin the fixed axis value via param_values below (see apply-time
        // wrapping in run_next_in_custom_queue where param name is known).
    } else {
        // Y-slice: sweep along Y, fix X at fix_x_value.
        c.param_index     = sweep_y.par_index;
        c.sweep_over_var  = sweep_y.over_var;
        c.var_sweep_index = sweep_y.var_index;
        c.sweep_over_h    = sweep_y.over_h;
        c.param_lo_text   = sweep_y.lo_text;
        c.param_hi_text   = sweep_y.hi_text;
        c.n_pts_text      = sweep_y.n_pts_text;
    }
}

void apply_shared_to_lle2d(const CustomTabSharedConfig& s, LLECurveConfig& c) {
    copy_integrator_and_state(s, c);
    c.mode_2d           = true;
    c.param_index       = s.axis_x_par_index;
    c.sweep_over_var    = s.axis_x_over_var;
    c.var_sweep_index   = s.axis_x_var_index;
    c.sweep_over_h      = s.axis_x_over_h;
    c.log_scale         = s.axis_x_log;
    c.param_lo_text     = s.axis_x_lo_text;
    c.param_hi_text     = s.axis_x_hi_text;
    c.n_pts_text        = s.resolution_text;
    c.param_index_2     = s.axis_y_par_index;
    c.sweep_over_var_2  = s.axis_y_over_var;
    c.var_sweep_index_2 = s.axis_y_var_index;
    c.sweep_over_h_2    = s.axis_y_over_h;
    c.log_scale_2       = s.axis_y_log;
    c.param_lo_2_text   = s.axis_y_lo_text;
    c.param_hi_2_text   = s.axis_y_hi_text;
    // eps_text / nt_text — собственные поля слота [0]; правятся в панели
    // Level 2D и оттуда же наследуются срезами (см. apply_shared_to_lle1d).
}

void apply_shared_to_lle1d(const CustomTabSharedConfig& s, const LLECurveConfig& c2d,
                           LLECurveConfig& c, int dir) {
    copy_integrator_and_state(s, c);
    c.h_text         = s.l1d_h_text;
    c.transient_text = s.l1d_transient_text;
    c.t_max_text     = s.l1d_t_max_text;
    c.mode_2d = false;
    EffectiveSweep sweep = (dir == 0) ? effective_sweep_x(s) : effective_sweep_y(s);
    c.param_index     = sweep.par_index;
    c.sweep_over_var  = sweep.over_var;
    c.var_sweep_index = sweep.var_index;
    c.sweep_over_h    = sweep.over_h;
    c.log_scale       = sweep.log_scale;   // от своей оси, см. apply_shared_to_bif1d
    c.param_lo_text   = sweep.lo_text;
    c.param_hi_text   = sweep.hi_text;
    c.n_pts_text      = sweep.n_pts_text;
    // LLE-специфика — из слота 2D: срез разрезает ту же карту, считать его с
    // другими eps/NT бессмысленно (см. объявление в custom_session.h).
    c.eps_text = c2d.eps_text;
    c.vtr_text = c2d.vtr_text;
    c.nt_text  = c2d.nt_text;
}

void apply_shared_to_ls2d(const CustomTabSharedConfig& s, LSCurveConfig& c) {
    copy_integrator_and_state(s, c);
    c.mode_2d           = true;
    c.param_index       = s.axis_x_par_index;
    c.sweep_over_var    = s.axis_x_over_var;
    c.var_sweep_index   = s.axis_x_var_index;
    c.sweep_over_h      = s.axis_x_over_h;
    c.log_scale         = s.axis_x_log;
    c.param_lo_text     = s.axis_x_lo_text;
    c.param_hi_text     = s.axis_x_hi_text;
    c.n_pts_text        = s.resolution_text;
    c.param_index_2     = s.axis_y_par_index;
    c.sweep_over_var_2  = s.axis_y_over_var;
    c.var_sweep_index_2 = s.axis_y_var_index;
    c.sweep_over_h_2    = s.axis_y_over_h;
    c.log_scale_2       = s.axis_y_log;
    c.param_lo_2_text   = s.axis_y_lo_text;
    c.param_hi_2_text   = s.axis_y_hi_text;
}

void apply_shared_to_ls1d(const CustomTabSharedConfig& s, const LSCurveConfig& c2d,
                          LSCurveConfig& c, int dir) {
    copy_integrator_and_state(s, c);
    c.h_text         = s.l1d_h_text;
    c.transient_text = s.l1d_transient_text;
    c.t_max_text     = s.l1d_t_max_text;
    c.mode_2d = false;
    EffectiveSweep sweep = (dir == 0) ? effective_sweep_x(s) : effective_sweep_y(s);
    c.param_index     = sweep.par_index;
    c.sweep_over_var  = sweep.over_var;
    c.var_sweep_index = sweep.var_index;
    c.sweep_over_h    = sweep.over_h;
    c.log_scale       = sweep.log_scale;   // от своей оси, см. apply_shared_to_bif1d
    c.param_lo_text   = sweep.lo_text;
    c.param_hi_text   = sweep.hi_text;
    c.n_pts_text      = sweep.n_pts_text;
    // LS-специфика — из слота 2D, как и в apply_shared_to_lle1d.
    c.eps_text = c2d.eps_text;
    c.vtr_text = c2d.vtr_text;
    c.nt_text  = c2d.nt_text;
}

void apply_shared_to_phase(const CustomTabSharedConfig& s, PhaseAnalysisState& ph,
                           const std::vector<std::string>& /*vars*/) {
    // Shared config drives the integrator + parameter values on Run. IC-sets are owned by
    // PhaseAnalysisSession and edited via the L3 Phase controls panel (parity with the Analysis tab),
    // so the shared "Initial conditions" block affects only BD/LLE/LS/Basins — not phase, which
    // typically wants several ICs the shared field can't express. Ensure at least one slot exists so
    // recompute_async has something to run.
    ph.scheme     = s.scheme;
    ph.numeric_precision = s.numeric_precision;
    ph.symmetry_s = s.symmetry_s;
    ph.cd_fp_iters = s.cd_fp_iters;
    ph.newton = s.newton;
    ph.step_h     = s.h_text;
    ph.sim_time   = s.t_max_text;
    ph.skip_time  = s.transient_text;
    ph.param_values = s.param_values;
    ph.adaptive     = s.adaptive;
    pin_swept_h(s, ph.step_h);
    if (ph.ic_sets.empty()) {
        InitialConditionSet ic;
        ic.label = "IC 1";
        ph.ic_sets.push_back(std::move(ic));
    }
}

void apply_shared_to_basins(const CustomTabSharedConfig& s, BasinsConfig& c) {
    copy_integrator_and_state(s, c);
    copy_prescaller(s, c);
    pin_swept_h(s, c.h_text);   // drill-down по оси-шагу, см. pin_swept_h
    // axis_x_var/axis_y_var are IC-space, edited in the Basins detail panel.
    // Shared param_values (with fix_x/fix_y overrides for the L2D axes)
    // are applied by the queue driver, which knows the parameter names.
}

// CustomSession members

void CustomSession::load_from_record(const SystemRecord& r,
                                     const std::vector<std::string>& vars_,
                                     const std::vector<std::string>& params_) {
    vars   = vars_;
    params = params_;
    custom_schemes = r.custom_schemes;
    enabled_builtin_schemes = enabled_builtins_from_record(r);

    // Hard-reset shared to struct defaults BEFORE seeding from the record. Previously we overrode
    // only a subset of fields (scheme, symmetry, h, ICs, param_values, default sweep indices), and
    // everything else (fix_x/y, sweep ranges, resolution, level/sub-type enables, inherit flag, log
    // scales, level3_kind…) leaked from the PREVIOUS system when the new one had no saved
    // _last_custom.json. That fed the wrong fix_x/fix_y and axis targets straight into the kernel via
    // apply_shared_to_bif2d/pin_param and made the second system's Run look "similar but wrong". Now
    // defaults come from the struct itself and the assignments below override just what the record
    // specifies.
    shared = CustomTabSharedConfig{};

    // Seed shared config from the record's defaults.
    shared.scheme         = default_scheme_from_record(r, "Euler");
    shared.symmetry_s     = r.symmetry_s.empty() ? std::string("0.5") : r.symmetry_s;
    shared.cd_fp_iters    = r.cd_fp_iters.empty() ? std::string("4") : r.cd_fp_iters;
    shared.newton    = newton_from_record(r);
    shared.h_text         = default_h_from_record(r);
    // Seed L1D integrator overrides from the same shared defaults; user
    // can drift them apart later in the L1D detail panel.
    shared.l1d_h_text         = shared.h_text;
    shared.l1d_transient_text = shared.transient_text;
    shared.l1d_t_max_text     = shared.t_max_text;
    shared.initial_conditions.clear();
    for (const auto& v : vars) {
        auto it = r.init_conditions.find(v);
        shared.initial_conditions[v] = (it != r.init_conditions.end()) ? it->second : std::string();
    }
    shared.param_values.clear();
    for (const auto& p : params) {
        auto it = r.param_values.find(p);
        shared.param_values[p] = (it != r.param_values.end()) ? it->second : std::string();
    }

    // Choose sensible default sweep axes (params[0]/params[1] if available).
    if (params.size() >= 1) shared.axis_x_par_index = 0;
    if (params.size() >= 2) shared.axis_y_par_index = 1;
    shared.sweep_x_par_index = shared.axis_x_par_index;
    shared.sweep_y_par_index = shared.axis_y_par_index;

    // Default fix_x/y to the MIDPOINT of the effective sweep range instead of the struct-default 0.0.
    // On a fresh system 0.0 on the pinned axis pushed many systems into degenerate trajectories, and
    // 1D-Run appeared to «produce nothing» until the user dragged the fix slider off zero; midpoint
    // of the default 0..1 is 0.5, гораздо более нейтральная стартовая точка.
    // parse_num (num_parse.h) — тот же разбор, что у движка, включая дробь "a/b": иначе середина
    // диапазона "0..8/3" считалась бы от 8, а не от 2.667.
    auto safe_parse = [](const std::string& s, double def) { return parse_num(s, def); };
    // На лог-оси середина диапазона геометрическая, а не арифметическая: узлы свипа лежат на
    // 10^(l0 + (l1-l0)*t), и «серединный» узел — sqrt(lo*hi). Раньше и здесь бралось (lo+hi)/2,
    // поэтому на лог-свипе крест стартовал почти у правого края (для 0.001..10 это 5.0005 вместо
    // 0.1) и до первого движения ползунка выглядел привязанным к линейной шкале. Условие
    // lo>0 && hi>0 — тот же guard, что у log_ok/sweep_value_at.
    auto sweep_mid = [&safe_parse](const EffectiveSweep& e) {
        const double lo = safe_parse(e.lo_text, 0.0);
        const double hi = safe_parse(e.hi_text, 1.0);
        if (e.log_scale && lo > 0.0 && hi > 0.0) return std::sqrt(lo * hi);
        return (lo + hi) * 0.5;
    };
    {
        shared.fix_x_value = sweep_mid(effective_sweep_x(shared));
        shared.fix_y_value = sweep_mid(effective_sweep_y(shared));
    }

    // Seed sub-sessions. Each Bif/LLE/LS gets 3 slots: [0]=2D, [1]=1D-X, [2]=1D-Y.
    bif_session.load_from_record(r, vars, params);
    bif_session.add_diagram();  // slot 1
    bif_session.add_diagram();  // slot 2
    if (bif_session.diagrams.size() >= 3) {
        bif_session.diagrams[0].label = "Custom 2D";        bif_session.diagrams[0].label_is_manual = true;
        bif_session.diagrams[1].label = "Custom 1D X";      bif_session.diagrams[1].label_is_manual = true;
        bif_session.diagrams[2].label = "Custom 1D Y";      bif_session.diagrams[2].label_is_manual = true;
    }

    lle_session.load_from_record(r, vars, params);
    lle_session.add_curve();
    lle_session.add_curve();
    if (lle_session.curves.size() >= 3) {
        lle_session.curves[0].label = "Custom LLE 2D";     lle_session.curves[0].label_is_manual = true;
        lle_session.curves[1].label = "Custom LLE 1D X";   lle_session.curves[1].label_is_manual = true;
        lle_session.curves[2].label = "Custom LLE 1D Y";   lle_session.curves[2].label_is_manual = true;
    }

    ls_session.load_from_record(r, vars, params);
    ls_session.add_curve();
    ls_session.add_curve();
    if (ls_session.curves.size() >= 3) {
        ls_session.curves[0].label = "Custom LS 2D";       ls_session.curves[0].label_is_manual = true;
        ls_session.curves[1].label = "Custom LS 1D X";     ls_session.curves[1].label_is_manual = true;
        ls_session.curves[2].label = "Custom LS 1D Y";     ls_session.curves[2].label_is_manual = true;
    }

    phase_session.load_from_record(r, vars, params);
    basins_session.load_from_record(r, vars, params);

    loaded_system_name = r.name;
    last_error.clear();
}

void CustomSession::enqueue_level_2d(std::deque<CustomQueueItem>& q) const {
    if (!shared.level_2d_enabled) return;
    if (shared.bif2d_enabled) q.push_back({ CustomQueueItem::Kind::Bif2D });
    if (shared.lle2d_enabled) q.push_back({ CustomQueueItem::Kind::LLE2D });
    if (shared.ls2d_enabled ) q.push_back({ CustomQueueItem::Kind::LS2D  });
}

void CustomSession::enqueue_level_1d(std::deque<CustomQueueItem>& q) const {
    if (!shared.level_1d_enabled) return;
    if (shared.bif1d_x_enabled) q.push_back({ CustomQueueItem::Kind::Bif1D_X });
    if (shared.bif1d_y_enabled) q.push_back({ CustomQueueItem::Kind::Bif1D_Y });
    if (shared.lle1d_x_enabled) q.push_back({ CustomQueueItem::Kind::LLE1D_X });
    if (shared.lle1d_y_enabled) q.push_back({ CustomQueueItem::Kind::LLE1D_Y });
    if (shared.ls1d_x_enabled)  q.push_back({ CustomQueueItem::Kind::LS1D_X  });
    if (shared.ls1d_y_enabled)  q.push_back({ CustomQueueItem::Kind::LS1D_Y  });
}

void CustomSession::enqueue_level_1d_partial(std::deque<CustomQueueItem>& q,
                                             bool x_slices, bool y_slices) const {
    if (!shared.level_1d_enabled) return;
    if (x_slices) {
        if (shared.bif1d_x_enabled) q.push_back({ CustomQueueItem::Kind::Bif1D_X });
        if (shared.lle1d_x_enabled) q.push_back({ CustomQueueItem::Kind::LLE1D_X });
        if (shared.ls1d_x_enabled)  q.push_back({ CustomQueueItem::Kind::LS1D_X  });
    }
    if (y_slices) {
        if (shared.bif1d_y_enabled) q.push_back({ CustomQueueItem::Kind::Bif1D_Y });
        if (shared.lle1d_y_enabled) q.push_back({ CustomQueueItem::Kind::LLE1D_Y });
        if (shared.ls1d_y_enabled)  q.push_back({ CustomQueueItem::Kind::LS1D_Y  });
    }
}

void CustomSession::enqueue_level_3(std::deque<CustomQueueItem>& q) const {
    if (!shared.level_phase_enabled) return;
    q.push_back({ shared.level3_kind == 0 ? CustomQueueItem::Kind::Phase
                                          : CustomQueueItem::Kind::Basins });
}

bool CustomSession::any_in_flight() const {
    return bif_session.in_flight
        || lle_session.in_flight
        || ls_session.in_flight
        || phase_session.in_flight
        || basins_session.in_flight;
}

void CustomSession::request_cancel_all() {
    bif_session.request_cancel();
    lle_session.request_cancel();
    ls_session.request_cancel();
    phase_session.request_cancel();
    basins_session.request_cancel();
    invalidate_signatures();
    hold_auto_recompute();
}

void CustomSession::hold_auto_recompute() {
    // A slider move that has not settled is kept as a negative time: the settle code then
    // only copies the new crosshair into the shared fields and queues nothing.
    for (double* t : {&shared.last_fix_x_change_time, &shared.last_fix_y_change_time})
        if (*t > 0.0) *t = -*t;
}

void CustomSession::invalidate_signatures() {
    for (LevelSig* sig : {&sig_l2d, &sig_l1d, &sig_l3}) *sig = LevelSig{};
}

bool CustomSession::poll_all() {
    bool any = false;
    if (bif_session.poll())     any = true;
    if (lle_session.poll())     any = true;
    if (ls_session.poll())      any = true;
    if (phase_session.poll())   any = true;
    if (basins_session.poll())  any = true;
    return any;
}

// Level signatures — string blobs summarising every input a level consumes.
// Two identical strings ⇒ downstream compute lands on identical data ⇒ the
// Run drainer can skip the level.
namespace {
    // Append map<string, string> sorted by key for deterministic output.
    void sig_append_map(std::string& o, const char* tag,
                        const std::map<std::string, std::string>& m,
                        const std::set<std::string>* skip = nullptr) {
        o += tag; o += "{";
        for (const auto& kv : m) {
            if (skip && skip->count(kv.first)) continue;
            o += kv.first; o += "="; o += kv.second; o += ";";
        }
        o += "}";
    }
    // Параметры и НУ, чьё значение при расчёте задаёт ось свипа или fix_x/fix_y, а не поле:
    // крест пишет их в param_values, и без пропуска уровень считался бы грязным зря.
    struct SigSkip { std::set<std::string> pv, ic; };
    void sig_skip_axis(SigSkip& k, const CustomSession& cs, bool over_var, bool over_h,
                       int par_index, int var_index) {
        if (over_h) return;
        if (over_var) {
            if (var_index >= 0 && var_index < (int)cs.vars.size()) k.ic.insert(cs.vars[var_index]);
        } else if (par_index >= 0 && par_index < (int)cs.params.size()) {
            k.pv.insert(cs.params[par_index]);
        }
    }
    void sig_append_int(std::string& o, const char* tag, int v) {
        o += tag; o += "="; o += std::to_string(v); o += ";";
    }
    void sig_append_bool(std::string& o, const char* tag, bool v) {
        o += tag; o += "="; o += (v ? "1" : "0"); o += ";";
    }
    void sig_append_str(std::string& o, const char* tag, const std::string& v) {
        o += tag; o += "="; o += v; o += ";";
    }
    void sig_append_double(std::string& o, const char* tag, double v) {
        char b[64]; std::snprintf(b, sizeof(b), "%.17g", v);
        o += tag; o += "="; o += b; o += ";";
    }
    // Shared integrator + IC + params — feed all three levels.
    void sig_append_shared_state(std::string& o, const CustomTabSharedConfig& s,
                                 const SigSkip* skip = nullptr) {
        sig_append_str(o, "sc", s.scheme);
        sig_append_str(o, "precision", s.numeric_precision);
        sig_append_str(o, "sym", s.symmetry_s);
        sig_append_str(o, "fpn", s.cd_fp_iters);
        sig_append_str(o, "ntol", s.newton.tol);
        sig_append_str(o, "nit", s.newton.max_iters);
        sig_append_str(o, "nfull", s.newton.full ? "1" : "0");
        sig_append_str(o, "h",   s.h_text);
        sig_append_str(o, "tt",  s.transient_text);
        sig_append_str(o, "ct",  s.t_max_text);
        sig_append_str(o, "dec", s.pre_scaller_text);
        sig_append_str(o, "mv",  s.max_value_text);
        sig_append_map(o, "ic", s.initial_conditions, skip ? &skip->ic : nullptr);
        sig_append_map(o, "pv", s.param_values,       skip ? &skip->pv : nullptr);
    }
}

std::string build_l2d_signature(const CustomTabSharedConfig& s, const CustomSession& cs) {
    std::string o; o.reserve(512);
    sig_append_bool(o, "en", s.level_2d_enabled);
    SigSkip skip;
    sig_skip_axis(skip, cs, s.axis_x_over_var, s.axis_x_over_h, s.axis_x_par_index, s.axis_x_var_index);
    sig_skip_axis(skip, cs, s.axis_y_over_var, s.axis_y_over_h, s.axis_y_par_index, s.axis_y_var_index);
    sig_append_shared_state(o, s, &skip);
    sig_append_int (o, "axp",  s.axis_x_par_index);
    sig_append_bool(o, "axv",  s.axis_x_over_var);
    sig_append_bool(o, "axh",  s.axis_x_over_h);
    sig_append_int (o, "axvi", s.axis_x_var_index);
    sig_append_bool(o, "axlg", s.axis_x_log);
    sig_append_str (o, "axlo", s.axis_x_lo_text);
    sig_append_str (o, "axhi", s.axis_x_hi_text);
    sig_append_int (o, "ayp",  s.axis_y_par_index);
    sig_append_bool(o, "ayv",  s.axis_y_over_var);
    sig_append_bool(o, "ayh",  s.axis_y_over_h);
    sig_append_int (o, "ayvi", s.axis_y_var_index);
    sig_append_bool(o, "aylg", s.axis_y_log);
    sig_append_str (o, "aylo", s.axis_y_lo_text);
    sig_append_str (o, "ayhi", s.axis_y_hi_text);
    sig_append_str (o, "res",  s.resolution_text);
    // Переменная БД задаётся здесь, а читают её и L2D, и L1D — поэтому она
    // входит в ОБЕ сигнатуры (иначе Run пропустил бы «грязный» уровень).
    sig_append_int (o, "wv",   s.bif_writable_var);
    sig_append_bool(o, "b2",   s.bif2d_enabled);
    sig_append_bool(o, "l2",   s.lle2d_enabled);
    sig_append_bool(o, "s2",   s.ls2d_enabled);
    if (!cs.bif_session.diagrams.empty()) {
        sig_append_str(o, "beps", cs.bif_session.diagrams[0].eps_dbscan_text);
        sig_append_str(o, "bmp",  cs.bif_session.diagrams[0].mult_peak_text);
        sig_append_str(o, "bmi",  cs.bif_session.diagrams[0].mult_interval_text);
    }
    if (!cs.lle_session.curves.empty()) {
        sig_append_str(o, "leps", cs.lle_session.curves[0].eps_text);
        sig_append_str(o, "lvtr", cs.lle_session.curves[0].vtr_text);
        sig_append_str(o, "lnt",  cs.lle_session.curves[0].nt_text);
    }
    if (!cs.ls_session.curves.empty()) {
        sig_append_str(o, "seps", cs.ls_session.curves[0].eps_text);
        sig_append_str(o, "svtr", cs.ls_session.curves[0].vtr_text);
        sig_append_str(o, "snt",  cs.ls_session.curves[0].nt_text);
    }
    return o;
}

namespace {
// Подпись L1D без fx/fy: хвост с ними пишут l1d_fix_*_part, чтобы автопересчёт половины срезов мог
// проверить, что вторая половина посчитана при текущих полях.
std::string l1d_signature_base(const CustomTabSharedConfig& s, const CustomSession& cs) {
    std::string o; o.reserve(512);
    sig_append_bool(o, "en", s.level_1d_enabled);
    // Effective sweep — resolves inherit vs own automatically.
    EffectiveSweep sx = effective_sweep_x(s);
    EffectiveSweep sy = effective_sweep_y(s);
    // Обе оси свипуются или пиннятся из fix_x/fix_y (pin_fixed_* в app_queues.cpp).
    SigSkip skip;
    sig_skip_axis(skip, cs, sx.over_var, sx.over_h, sx.par_index, sx.var_index);
    sig_skip_axis(skip, cs, sy.over_var, sy.over_h, sy.par_index, sy.var_index);
    sig_append_shared_state(o, s, &skip);
    // L1D integrator overrides. При оси по h шаг задают свип и pin_fixed_h, а pin_axis крестом
    // переписывает l1d_h_text.
    if (!sx.over_h && !sy.over_h) sig_append_str(o, "lh", s.l1d_h_text);
    sig_append_str(o, "ltt", s.l1d_transient_text);
    sig_append_str(o, "lct", s.l1d_t_max_text);
    sig_append_int (o, "sxp",  sx.par_index);
    sig_append_bool(o, "sxv",  sx.over_var);
    sig_append_bool(o, "sxh",  sx.over_h);
    sig_append_int (o, "sxvi", sx.var_index);
    sig_append_bool(o, "sxlg", sx.log_scale);
    sig_append_str (o, "sxlo", sx.lo_text);
    sig_append_str (o, "sxhi", sx.hi_text);
    sig_append_str (o, "sxn",  sx.n_pts_text);
    sig_append_int (o, "syp",  sy.par_index);
    sig_append_bool(o, "syv",  sy.over_var);
    sig_append_bool(o, "syh",  sy.over_h);
    sig_append_int (o, "syvi", sy.var_index);
    sig_append_bool(o, "sylg", sy.log_scale);
    sig_append_str (o, "sylo", sy.lo_text);
    sig_append_str (o, "syhi", sy.hi_text);
    sig_append_str (o, "syn",  sy.n_pts_text);
    // Переменная БД (см. build_l2d_signature). plot_inter_peaks_1d сюда НЕ
    // входит — оба массива приходят из одного прогона, это только отрисовка.
    sig_append_int (o, "wv",   s.bif_writable_var);
    sig_append_bool(o, "cnt", s.continuation_1d_enabled);
    sig_append_bool(o, "bx", s.bif1d_x_enabled);
    sig_append_bool(o, "by", s.bif1d_y_enabled);
    sig_append_bool(o, "lx", s.lle1d_x_enabled);
    sig_append_bool(o, "ly", s.lle1d_y_enabled);
    sig_append_bool(o, "sx", s.ls1d_x_enabled);
    sig_append_bool(o, "sy", s.ls1d_y_enabled);
    // LLE/LS-срезы наследуют eps/NT из своего слота 2D (apply_shared_to_lle1d / _ls1d), значит
    // правка этих полей в панели Level 2D обязана пометить L1D грязным — иначе Run посчитал бы
    // только карту, а срез остался бы со старым eps. Каждый тип учитываем только когда включён хотя
    // бы один его срез: на данные остальных эти поля не влияют.
    if ((s.lle1d_x_enabled || s.lle1d_y_enabled) && !cs.lle_session.curves.empty()) {
        sig_append_str(o, "leps", cs.lle_session.curves[0].eps_text);
        sig_append_str(o, "lvtr", cs.lle_session.curves[0].vtr_text);
        sig_append_str(o, "lnt",  cs.lle_session.curves[0].nt_text);
    }
    if ((s.ls1d_x_enabled || s.ls1d_y_enabled) && !cs.ls_session.curves.empty()) {
        sig_append_str(o, "seps", cs.ls_session.curves[0].eps_text);
        sig_append_str(o, "svtr", cs.ls_session.curves[0].vtr_text);
        sig_append_str(o, "snt",  cs.ls_session.curves[0].nt_text);
    }
    return o;
}

// Fix positions — X-slice pins Y at fix_y, Y-slice pins X at fix_x.
std::string l1d_fix_x_part(double fx) { std::string o; sig_append_double(o, "fx", fx); return o; }
std::string l1d_fix_y_part(double fy) { std::string o; sig_append_double(o, "fy", fy); return o; }
} // namespace

std::string build_l1d_signature(const CustomTabSharedConfig& s, const CustomSession& cs) {
    return l1d_signature_base(s, cs) + l1d_fix_x_part(s.fix_x_value) + l1d_fix_y_part(s.fix_y_value);
}

std::string build_l3_signature(const CustomTabSharedConfig& s, const CustomSession& cs) {
    std::string o; o.reserve(512);
    sig_append_bool(o, "en", s.level_phase_enabled);
    sig_append_int (o, "kind", s.level3_kind);
    sig_append_shared_state(o, s);
    if (s.level3_kind == 0) {
        // Phase: sim/skip/decimation + all ic_sets (each IC is a map<var,text>).
        sig_append_str(o, "st", cs.phase_session.sim_time);
        sig_append_str(o, "sk", cs.phase_session.skip_time);
        sig_append_str(o, "dc", cs.phase_session.decimation);
        for (size_t i = 0; i < cs.phase_session.ic_sets.size(); ++i) {
            std::string tag = "ic" + std::to_string(i);
            sig_append_map(o, tag.c_str(), cs.phase_session.ic_sets[i].values);
        }
    } else if (!cs.basins_session.configs.empty()) {
        const auto& bc = cs.basins_session.configs[0];
        sig_append_int(o, "bxv",  bc.axis_x_var);
        sig_append_str(o, "bxlo", bc.axis_x_lo_text);
        sig_append_str(o, "bxhi", bc.axis_x_hi_text);
        sig_append_int(o, "byv",  bc.axis_y_var);
        sig_append_str(o, "bylo", bc.axis_y_lo_text);
        sig_append_str(o, "byhi", bc.axis_y_hi_text);
        sig_append_str(o, "bn",   bc.n_pts_text);
        sig_append_int(o, "bwv",  bc.writable_var);
        sig_append_int(o, "f1",   bc.feature1);
        sig_append_int(o, "f2",   bc.feature2);
        sig_append_str(o, "beps", bc.eps_dbscan_text);
    }
    return o;
}

void CustomSession::commit_pending_signatures() {
    // Read each level's success from its sub-sessions' last_run flags.
    // Sticky flags — reflect the most recent completed run on that slot,
    // exactly what we want to attribute to the pending commit.
    // A level is current only if EVERY enabled sub-session of it succeeded.
    auto level_ok = [](std::initializer_list<std::pair<bool, bool>> parts) {
        bool any = false;
        for (auto [enabled, ok] : parts) {
            if (!enabled) continue;
            if (!ok) return false;
            any = true;
        }
        return any;
    };
    auto slot_ok = [](auto& coll, size_t i) { return coll.size() > i && coll[i].last_run_ok; };
    auto slot_2d_ok = [](auto& coll) { return !coll.empty() && coll[0].last_run_2d_ok; };
    const bool l2d_ok = level_ok({
        {shared.bif2d_enabled, slot_2d_ok(bif_session.diagrams)},
        {shared.lle2d_enabled, slot_2d_ok(lle_session.curves)},
        {shared.ls2d_enabled,  slot_2d_ok(ls_session.curves)}});
    const bool l1d_ok = level_ok({
        {shared.bif1d_x_enabled, slot_ok(bif_session.diagrams, 1)},
        {shared.bif1d_y_enabled, slot_ok(bif_session.diagrams, 2)},
        {shared.lle1d_x_enabled, slot_ok(lle_session.curves,   1)},
        {shared.lle1d_y_enabled, slot_ok(lle_session.curves,   2)},
        {shared.ls1d_x_enabled,  slot_ok(ls_session.curves,    1)},
        {shared.ls1d_y_enabled,  slot_ok(ls_session.curves,    2)}});

    bool l3_ok = false;
    if (shared.level3_kind == 0) l3_ok = phase_session.result.ok;
    else l3_ok = !basins_session.configs.empty() && basins_session.configs[0].last_run_ok;

    auto commit = [](LevelSig& sig, bool ok) {
        if (!sig.pending_armed) { sig.launch_failed = false; return; }
        sig.committed     = sig.pending;
        sig.committed_ok  = ok && !sig.launch_failed;
        sig.pending_armed = false;
        sig.launch_failed = false;
        sig.pending.clear();
    };
    commit(sig_l2d, l2d_ok);
    commit(sig_l1d, l1d_ok);
    commit(sig_l3,  l3_ok);
}

void CustomSession::arm_auto_recompute_signatures(bool x_slices, bool y_slices, bool l3) {
    auto arm = [](LevelSig& sig, std::string current) {
        sig.pending       = std::move(current);
        sig.pending_armed = true;
    };
    if (l3) arm(sig_l3, build_l3_signature(shared, *this));
    if (!x_slices && !y_slices) return;
    const std::string base = l1d_signature_base(shared, *this);
    const std::string fx   = l1d_fix_x_part(shared.fix_x_value);
    const std::string fy   = l1d_fix_y_part(shared.fix_y_value);
    if (!(x_slices && y_slices)) {
        // Нетронутая половина срезов должна быть посчитана при тех же полях и своей фиксации
        // (Y-срезы — при fix_x, X-срезы — при fix_y), иначе уровень остаётся грязным для Run.
        const std::string& c = sig_l1d.committed;
        // Half of the level is recomputed but the level cannot be confirmed: a Run must
        // recompute it, even if the sliders go back to the committed values.
        if (!sig_l1d.committed_ok || c.compare(0, base.size(), base) != 0) {
            sig_l1d.committed_ok = false;
            return;
        }
        const std::string tail = c.substr(base.size());
        const bool kept_ok = x_slices
            ? tail.compare(0, fx.size(), fx) == 0
            : tail.size() >= fy.size() && tail.compare(tail.size() - fy.size(), fy.size(), fy) == 0
                                       && tail.compare(0, 3, "fx=") == 0;
        if (!kept_ok) { sig_l1d.committed_ok = false; return; }
    }
    arm(sig_l1d, base + fx + fy);
}
