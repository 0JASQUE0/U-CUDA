#include "gui_common.h"
#include "gui_inputs.h"
#include "gui_integration.h"
#include "gui_fields.h"
#include "gui_plot.h"
#include "tab_basins.h"
#include "tab_phase.h"
using namespace ucuda::ui_detail;

namespace {
struct BasinsPlotViews {
    std::array<HeatmapView, 4> heatmaps;
    Plot2DView scatter;
    std::unique_ptr<PlotRenderer> renderer;
    bool standalone = false;
    bool select_saved_tab = true;
    std::vector<double> heatmap_values;
    const int* heatmap_source = nullptr;
    int heatmap_generation = -1;
    bool heatmap_states = false;
    const int* range_flags = nullptr;
    int range_generation = -1;
    bool has_diverged = false;

    const double* heatmap_data(const int* source, size_t total, int generation, bool states) {
        if (source != heatmap_source || total != heatmap_values.size() ||
            generation != heatmap_generation || states != heatmap_states) {
            heatmap_values.resize(total);
            if (states) {
                std::transform(source, source + total, heatmap_values.begin(), regime_code);
            } else {
                std::copy_n(source, total, heatmap_values.begin());
            }
            heatmap_source = source;
            heatmap_generation = generation;
            heatmap_states = states;
        }
        return heatmap_values.data();
    }

    struct ScatterClusterCache {
        bool valid = false;
        int gen = 0;
        bool renumber = false;
        size_t total = 0;
        int valid_pts = 0;
        double vmin = 0.0, vmax = 0.0;
        const int* src_idx = nullptr;
        const double* src_x = nullptr;
        std::vector<int> ids;
        std::vector<std::vector<double>> bufs;
        std::vector<std::string> labels;
    } clusters;

    BasinsPlotViews() {
        heatmaps[0].discrete_default = true;
        heatmaps[0].discrete = true;
        scatter.points_mode = true;
        scatter.show_legend = false;
        scatter.point_size_px = 3.0f;
        scatter.pad_x = scatter.pad_y = true;
        scatter.pad_frac = 0.025;
        scatter.pad_degenerate_rel = true;
    }
};

auto& basins_plot_views() {
    return ui_resource<std::map<unsigned, BasinsPlotViews>, 1000>();
}

std::pair<double, double> basins_plot_color_range(const BasinsConfig& c, unsigned owner_id) {
    const int max_id = c.renumber_spiral ? c.n_clusters_spiral : c.result.n_clusters;
    const int min_id = c.renumber_spiral ? c.min_cluster_idx_spiral : c.result.min_cluster_idx;
    if (min_id < 0) return {min_id, std::max(min_id, max_id)};

    const auto& flags = c.result.helpful_array;
    const auto view = basins_plot_views().find(owner_id);
    if (view == basins_plot_views().end()) {
        const double lo = std::any_of(flags.begin(), flags.end(), regime_is_unbound) ? 0.0 : 1.0;
        return {lo, std::max(lo, (double)max_id)};
    }
    auto& cache = view->second;
    if (cache.range_flags != flags.data() || cache.range_generation != c.data_generation) {
        cache.has_diverged = std::any_of(flags.begin(), flags.end(), regime_is_unbound);
        cache.range_flags = flags.data();
        cache.range_generation = c.data_generation;
    }
    const double lo = cache.has_diverged ? 0.0 : 1.0;
    return {lo, std::max(lo, (double)max_id)};
}
} // namespace

namespace ucuda::ui_detail {
[[nodiscard]] unsigned basins_base_oid(int config_index) {
    return 0x1BA50000u + (unsigned)config_index * 5u;
}
}

namespace ucuda::ui_detail {
static ImVec4 basins_id_color(const BasinsConfig& c, const AppModel& model,
                              unsigned owner_id, int display_id,
                              double vmin, double vmax) {
    int  cm     = (c.colormap_idx[0] >= 0) ? c.colormap_idx[0] : model.basins_colormap;
    bool reverse = false;
    // discrete_default для этого вью = true, поэтому дефолт (пока панель ни
    // разу не рисовалась) — дискретный, по одной полосе на целый id.
    int  n_disc  = std::max(1, (int)std::lround(vmax - vmin) + 1);

    auto it = basins_plot_views().find(owner_id);
    if (it != basins_plot_views().end()) {
        const HeatmapView& hv = it->second.heatmaps[0];
        reverse = hv.reverse_colormap;
        n_disc  = hv.discrete ? (hv.discrete_levels > 0 ? hv.discrete_levels : n_disc) : 0;
    }
    cm = colormap_id_or(cm, kColormapTurbo);

    // Нормировка — по РАЗДВИНУТОМУ диапазону, ровно как в HeatmapView::render (там vmax <= vmin
    // даёт vmax = vmin + 1), а число полос считается по исходному — тоже как там. Раньше здесь
    // вырожденный диапазон давал t = 0.5, а карта для того же id — t = 0, и единственный бассейн
    // получал на портрете другой цвет, чем на хитмапе.
    double vmax_n = vmax;
    if (vmax_n <= vmin) vmax_n = vmin + 1.0;
    const double range = vmax_n - vmin;
    float t = (float)(((double)display_id - vmin) / range);
    if (t < 0.0f) t = 0.0f; else if (t > 1.0f) t = 1.0f;
    if (n_disc > 0) {
        const float nb = (float)n_disc;
        float k = std::floor(t * nb);
        if (k >= nb) k = nb - 1.0f;
        t = (nb > 1.0f) ? (k / (nb - 1.0f)) : 0.5f;
    }
    if (reverse) t = 1.0f - t;
    return ImGui::ColorConvertU32ToFloat4(cmap_sample(t, (HeatmapColormap)cm));
}
}

namespace ucuda::ui_detail {
ImVec4 basins_id_color(const BasinsConfig& c, const AppModel& model,
                              int config_index, int display_id) {
    const unsigned owner_id = basins_base_oid(config_index);
    const auto [vmin, vmax] = basins_plot_color_range(c, owner_id);
    return basins_id_color(c, model, owner_id, display_id, vmin, vmax);
}

void forget_basins_plot(unsigned owner_id) {
    basins_plot_views().erase(owner_id);
}
}

namespace ucuda::ui_detail {
void draw_basins_phase_controls(AppModel& model, int cfg_idx) {
    draw_basins_phase_controls(model, model.basins_session, cfg_idx);
}

void draw_basins_phase_controls(AppModel& model, BasinsAnalysisSession& s, int cfg_idx) {
    if (cfg_idx < 0 || cfg_idx >= (int)s.configs.size()) return;
    BasinsConfig&    c  = s.configs[(size_t)cfg_idx];
    BasinsPhaseSlot& sl = s.phase_slot(cfg_idx);

    ImGui::TextDisabled("One random grid cell per basin; scheme/h/params come from this config.");

    bool changed = false;

    // Run / Autorun / устройство
    const bool basins_busy = s.in_flight && s.running_config_index == cfg_idx;
    const bool phase_busy  = sl.phase.in_flight;
    const bool no_data     = !c.last_run_ok || c.result.basin_idx.empty();
    {
        const bool block = basins_busy || phase_busy || no_data;
        if (block) ImGui::BeginDisabled();
        if (ImGui::Button(phase_busy ? "Recomputing..." : "Run portraits", ImVec2(160, 0)))
            s.request_phase_run(cfg_idx);
        if (block) ImGui::EndDisabled();
        ImGui::SameLine();
        if (ImGui::Checkbox("Autorun", &c.pp_autorun)) changed = true;
        ImGui::SameLine();
        if (c.numeric_precision != "double") ImGui::TextDisabled("GPU (same precision as the grid)");
        else if (ImGui::Checkbox("GPU##pp", &c.pp_use_gpu)) changed = true;
    }
    // Custom КРС на CPU требует внешнего компилятора — та же проверка, что и в
    // draw_phase_controls; без него молча возвращаем GPU.
    if (scheme_needs_compiled_body(c.scheme, s.custom_schemes) && !c.pp_use_gpu) {
        std::string why;
        if (!cpu_compiler_available(&why)) {
            ImGui::TextColored(readable_text(ImVec4(1, 0.5f, 0.3f, 1)), "(custom scheme requires GPU: %s)", why.c_str());
            c.pp_use_gpu = true;
        }
    }

    // Собственные параметры интегрирования
    changed |= InputNumStr("computing time##pp", c.pp_t_max_text, kFieldW);
    changed |= InputNumStr("transient time##pp", c.pp_transient_text, kFieldW);
    changed |= InputNumStr("decimator##pp",      c.pp_prescaller_text, kFieldW);
    ImGui::TextDisabled("Decimator only thins the drawn points (applied after integration).");
    changed |= InputNumStr("max attractors##pp", c.pp_max_attractors_text, kFieldW);
    item_w(200);
    if (slider_float_typed("FP marker size##pp", &c.pp_marker_size, 2.0f, 12.0f, "%.0f px"))
        changed = true;

    // Сводка: сколько бассейнов нашлось / сколько рисуем / сколько памяти
    if (no_data) {
        ImGui::TextDisabled("No basins data yet — run the map first.");
    } else {
        int n_basins = 0;
        const int  n   = c.result.n_pts;
        const int* ids = basins_display_ids(c);
        if (ids && n > 0) {
            std::unordered_set<int> seen;
            const size_t tot = (size_t)n * (size_t)n;
            for (size_t k = 0; k < tot; ++k) if (ids[k] != 0) seen.insert(ids[k]);
            n_basins = (int)seen.size();
        }
        const int drawn = (int)sl.cells.size();
        if (n_basins == 0) {
            ImGui::TextDisabled("No basins found (every cell diverged) — nothing to draw.");
        } else {
            ImGui::Text("%d basin(s) found, %d drawn", n_basins, drawn);
            int limit = parse_int_or(c.pp_max_attractors_text, 1);
            if (limit < 1) limit = 1;
            if (n_basins > limit) {
                ImGui::SameLine();
                ImGui::TextColored(readable_text(ImVec4(1.0f, 0.75f, 0.3f, 1.0f)), "(limited to %d)", limit);
            }
            // Оценка объёма: движок держит траектории целиком (децимация
            // применяется уже после расчёта), поэтому память считаем по
            // полному числу шагов.
            const double h  = parse_ratio_or(c.h_text, 0.0);
            const double tt = parse_ratio_or(c.pp_t_max_text, 0.0);
            const int    kept = (drawn > 0) ? drawn : std::min(n_basins, limit);
            if (h > 0 && tt > 0 && kept > 0) {
                const double steps = tt / h;
                const double mb = steps * (double)kept * (double)s.vars.size() * 8.0 / (1024.0 * 1024.0);
                ImGui::TextDisabled("%d x %.0f points ~ %.1f MB on GPU (x4-5 on host)", kept, steps, mb);
            }
        }
    }

    // Статус актуальности
    const std::string sig = build_basins_phase_signature(c);
    if (!no_data && sig != sl.run_signature && !phase_busy) {
        ImGui::TextColored(readable_text(ImVec4(1.0f, 0.75f, 0.3f, 1.0f)),
                           c.pp_autorun ? "Rebuilding..." : "Stale - press Run portraits");
    }
    // compute_phase_portrait кладёт в error тайминг успешного прогона
    // ("recompute: N ms") — это не ошибка, красить в оранжевый нечего.
    if (!sl.phase.result.error.empty()) {
        const bool is_timing = sl.phase.result.error.rfind("recompute:", 0) == 0;
        if (is_timing) ImGui::TextDisabled("%s", sl.phase.result.error.c_str());
        else ImGui::TextColored(readable_text(ImVec4(1, 0.5f, 0, 1)), "%s", sl.phase.result.error.c_str());
    }

    // Окна (проекции)
    ucuda::ui_detail::block_separator("Windows");
    int pr_to_remove = -1;
    for (int i = 0; i < (int)sl.phase.projections.size(); ++i) {
        Projection& pr = sl.phase.projections[i];
        // 3D в этом режиме не поддерживается (нет точечного рендера в
        // Plot3DView) — старые сессии с Phase3D мягко приводим к 2D.
        if (pr.type == ProjType::Phase3D) pr.type = ProjType::Phase2D;
        ImGui::PushID(2000 + i);
        item_w(90);
        InputTextStr("##pplabel", pr.label); ImGui::SameLine();
        item_w(110);
        const char* tnames[] = { "Phase 2D", "Time domain" };
        int t = (pr.type == ProjType::TimeDomain) ? 1 : 0;
        if (ImGui::Combo("##pptype", &t, tnames, 2)) {
            pr.type = (t == 1) ? ProjType::TimeDomain : ProjType::Phase2D;
            sl.phase.fit_request = true;
        }
        ImGui::SameLine();
        if (pr.type == ProjType::Phase2D) {
            const auto& vars = sl.phase.vars;
            ImGui::Text("X:"); ImGui::SameLine();
            item_w(55);
            if (ImGui::BeginCombo("##ppx", vars.empty() ? "-" : vars[pr.axis_x < (int)vars.size() ? pr.axis_x : 0].c_str())) {
                for (int k = 0; k < (int)vars.size(); ++k)
                    if (ImGui::Selectable(vars[k].c_str(), pr.axis_x == k)) { pr.axis_x = k; sl.phase.fit_request = true; }
                ImGui::EndCombo();
            }
            ImGui::SameLine(); ImGui::Text("Y:"); ImGui::SameLine();
            item_w(55);
            if (ImGui::BeginCombo("##ppy", vars.empty() ? "-" : vars[pr.axis_y < (int)vars.size() ? pr.axis_y : 0].c_str())) {
                for (int k = 0; k < (int)vars.size(); ++k)
                    if (ImGui::Selectable(vars[k].c_str(), pr.axis_y == k)) { pr.axis_y = k; sl.phase.fit_request = true; }
                ImGui::EndCombo();
            }
        } else {
            if ((int)pr.show_var.size() != (int)sl.phase.vars.size())
                pr.show_var.assign(sl.phase.vars.size(), true);
            ImGui::Text("vars:"); ImGui::SameLine();
            for (int k = 0; k < (int)sl.phase.vars.size(); ++k) {
                bool v = pr.show_var[k];
                if (ImGui::Checkbox(sl.phase.vars[k].c_str(), &v)) pr.show_var[k] = v;
                ImGui::SameLine();
            }
        }
        ImGui::SameLine();
        if (ImGui::SmallButton("X")) pr_to_remove = i;
        ImGui::PopID();
    }
    if (pr_to_remove >= 0) { sl.phase.remove_projection(pr_to_remove); changed = true; }
    if (ImGui::Button("Add 2D plot")) {
        sl.phase.add_projection();
        changed = true;
    }
    ImGui::SameLine();
    if (ImGui::Button("Add time domain")) {
        sl.phase.add_projection();
        sl.phase.projections.back().type = ProjType::TimeDomain;
        changed = true;
    }
    ImGui::SameLine();
    if (ImGui::Button("Reset windows layout##pp")) sl.phase.layout_generation++;

    // Легенда/видимость бассейнов
    if (!sl.phase.ic_sets.empty()) {
        ucuda::ui_detail::block_separator("Basins drawn");
        ImGui::Checkbox("Legend shows initial conditions##pp", &sl.phase.legend_show_ic);
        const int* ids = basins_display_ids(c);
        for (int k = 0; k < (int)sl.phase.ic_sets.size(); ++k) {
            ImGui::PushID(3000 + k);
            ImGui::Checkbox("##ppvis", &sl.phase.ic_sets[k].visible);
            ImGui::SameLine();
            if (ids && k < (int)sl.cells.size() &&
                sl.cells[k] >= 0 && sl.cells[k] < (int)c.result.basin_idx.size()) {
                const ImVec4 col = basins_id_color(c, model, cfg_idx, ids[sl.cells[k]]);
                ImGui::ColorButton("##ppcol", col,
                                   ImGuiColorEditFlags_NoTooltip | ImGuiColorEditFlags_NoDragDrop,
                                   ImVec2(12, 12));
                ImGui::SameLine();
            }
            ImGui::TextUnformatted(sl.phase.ic_sets[k].label.c_str());
            ImGui::PopID();
        }
    }

    if (changed) s.phase_settings_dirty = true;
}
}

namespace ucuda::ui_detail {
void draw_basins_controls(AppModel& model, SystemLibrary& lib) {
    BasinsAnalysisSession& s = model.basins_session;
    // Чей конфиг правит эта панель — для ПКМ-рассылки "во все такие же".
    model.broadcast_source_tab = BroadcastTab::Basins;
    model.broadcast_source_idx = s.active_config_index;

    ImGui::Text("Basins of attraction");
    ImGui::TextDisabled("DBSCAN clustering in (avgPeak, avgInterval) plane.");

    // Run / Run all... — сразу под пикером системы, над таб-баром: управляют активным конфигом
    // и должны быть доступны без прокрутки. "Run all..." кладёт выбранные индексы в
    // model.basins_queue; draw_gui тикает очередь после poll'ов.
    {
        const bool no_cfg = s.configs.empty();
        RunAllGroup g;
        g.pick_id = "pbasins_";
        g.n       = (int)s.configs.size();
        g.label   = [&s](int i) { return s.configs[i].label; };
        g.enqueue = [&model](int i) { model.enqueue_basins(i); };
        draw_run_and_run_all("##run_all_basins", s.in_flight, no_cfg,
                             s.in_flight || no_cfg, 160.0f,
                             [&model, &s]() {
                                 model.run_basins(s.active_config_index);
                             },
                             {}, { g },
                             [&model]() { model.start_next_in_basins_queue(); },
                             model.basins_queue().size());
    }
    ImGui::Separator();

    // Tab bar: одна вкладка на Basins-config + "+" для add. Зеркалит
    // draw_bifurcation_controls. Активная вкладка хранится в
    // s.active_config_index и используется Ctrl+R + плотами.
    const TabBarResult tabs = draw_config_tab_bar(
        "##basins_tabs", "basins_tab_", (int)s.configs.size(),
        s.in_flight, s.running_config_index,
        [&s](int i) { return s.configs[i].label; },
        {},
        [&s]() { s.add_config(); });
    if (tabs.active    >= 0) s.active_config_index = tabs.active;
    if (tabs.to_remove >= 0) model.remove_basins_config(tabs.to_remove);

    if (s.configs.empty()) {
        ImGui::TextDisabled("No basins configs. Press '+' to add one.");
        return;
    }
    if (s.active_config_index < 0 || s.active_config_index >= (int)s.configs.size())
        s.active_config_index = 0;
    BasinsConfig& c = s.configs[s.active_config_index];
    // Поля активного конфига: ПКМ — во все конфиги вкладки и сброс к умолчанию.
    const ConfigFieldScope<BasinsConfig> cfg_field_scope(model, "Basins", s.configs, s.active_config_index);

    // Inline rename для активной вкладки.
    draw_label_rename("Label##basins_label", c.label);
    ImGui::Separator();

    // Scheme
    draw_scheme_combo("Scheme", c.scheme, s.custom_schemes, {}, &s.enabled_builtin_schemes,
                      &model, model.is_map, &s.wrapper_schemes);
    draw_numeric_precision(c.numeric_precision, c.result.precision_output);
#ifdef _WIN32
    ImGui::Checkbox("Resumable grid", &c.resumable);
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Use the precision worker with pause and disk checkpoints.\n"
                          "Run the same settings to recover finished batches after Stop or restart.\n"
                          "The default double engine can be faster.");
#endif
    ImGui::Separator();

    // Axes (X, Y по двум IC-переменным)
    if (!s.vars.empty()) {
        if (c.axis_x_var < 0 || c.axis_x_var >= (int)s.vars.size()) c.axis_x_var = 0;
        if (c.axis_y_var < 0 || c.axis_y_var >= (int)s.vars.size())
            c.axis_y_var = (s.vars.size() > 1) ? 1 : 0;
        const std::vector<const char*> items = c_str_list(s.vars);

        // ±log — сетка легаси basinsOfAttraction_logAxes: |x| по логарифму на [lo, hi] по обе
        // стороны от нуля, lo/hi тогда — границы модуля. Условия проверяет run_basins.
        auto symlog_toggle = [](const char* id, bool& on) {
            ImGui::SameLine();
            ImGui::Checkbox(id, &on);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("|x| log-spaced on [lo, hi] on both sides of 0\n"
                                  "(nodes -hi..-lo, +lo..+hi, monotone).\n"
                                  "lo, hi > 0; Resolution even.");
        };
        item_w(kComboW, combo_items_need(items.data(), (int)items.size()));
        ImGui::Combo("Axis X (IC)", &c.axis_x_var, items.data(), (int)items.size());
        symlog_toggle("\xC2\xB1log##bas_xsym", c.axis_x_symlog);
        InputNumStr(c.axis_x_symlog ? "|X| lo" : "X lo", c.axis_x_lo_text, kFieldW);
        InputNumStr(c.axis_x_symlog ? "|X| hi" : "X hi", c.axis_x_hi_text, kFieldW);

        item_w(kComboW, combo_items_need(items.data(), (int)items.size()));
        ImGui::Combo("Axis Y (IC)", &c.axis_y_var, items.data(), (int)items.size());
        symlog_toggle("\xC2\xB1log##bas_ysym", c.axis_y_symlog);
        InputNumStr(c.axis_y_symlog ? "|Y| lo" : "Y lo", c.axis_y_lo_text, kFieldW);
        InputNumStr(c.axis_y_symlog ? "|Y| hi" : "Y hi", c.axis_y_hi_text, kFieldW);
    } else {
        ImGui::TextDisabled("No variables (load a system first)");
    }
    InputNumStr("Resolution", c.n_pts_text, kFieldW,
                [&]{ field_apply_all_menu(&model, BroadcastField::Resolution, {},
                                        "Resolution", c.n_pts_text); });

    // Writable var (для peak finder)
    draw_writable_var_combo(s.vars, c.writable_var, "Writable var##bas_wv");

    ImGui::Separator();

    // Integration (collapsible, swapped above Features)
    {
        IntegrationFields f;
        f.h           = &c.h_text;
        f.symmetry_s  = &c.symmetry_s;
        f.cd_fp_iters = &c.cd_fp_iters;
        f.newton      = &c.newton;
        f.t_max       = &c.t_max_text;
        f.transient   = &c.transient_text;
        f.pre_scaller = &c.pre_scaller_text;
        f.max_value   = &c.max_value_text;
        f.adaptive      = &c.adaptive;
        f.adaptive_opts = kAdUiRaw | kAdUiInterp;
        draw_integration_block("Integration", c.scheme, s.custom_schemes, f, &model, model.is_map);
    }

    // Features (DBSCAN axes + plot data) (collapsible)
    // 12 фич (см. BF_* в configCUDA.h / enum BasinFeature в analysis_session.h).
    // Feature 1 пишется в outAvgPeaks-буфер (X-координата DBSCAN), Feature 2 —
    // в AvgTimeOfPeaks-буфер (Y-координата). Множители применяются ПОСЛЕ
    // вычисления фичи и нужны для масштабирования кластеризации.
    if (ucuda::ui_detail::block_header("Features (DBSCAN axes + plot data)",
                                ImGuiTreeNodeFlags_DefaultOpen)) {
        if (c.feature1 < 0 || c.feature1 >= BF_FEATURE_COUNT) c.feature1 = BF_FEATURE1_DEFAULT;
        if (c.feature2 < 0 || c.feature2 >= BF_FEATURE_COUNT) c.feature2 = BF_FEATURE2_DEFAULT;
        item_w(220, combo_items_need(kBasinFeatureNames, BF_FEATURE_COUNT));
        ImGui::Combo("Feature 1##bas", &c.feature1, kBasinFeatureNames, BF_FEATURE_COUNT);
        ImGui::SameLine();
        InputNumStr("mult##bas_f1", c.mult_feature1_text, 80);
        item_w(220, combo_items_need(kBasinFeatureNames, BF_FEATURE_COUNT));
        ImGui::Combo("Feature 2##bas", &c.feature2, kBasinFeatureNames, BF_FEATURE_COUNT);
        ImGui::SameLine();
        InputNumStr("mult##bas_f2", c.mult_feature2_text, 80);
    }

    // DBSCAN eps — кластеризационный радиус в пространстве (Feature 1, Feature 2). Оставлен
    // снаружи Features-секции: тюнится чаще, чем выбор самих фич. Рядом кнопка "Clustering":
    // перезапускает только DBSCAN-фазу по уже посчитанным фичам (avg_peaks / avg_intervals в
    // c.result) — в десятки-сотни раз быстрее полного Run. Дизейблится без валидного
    // предыдущего результата или во время расчёта.
    InputNumStr("DBSCAN eps", c.eps_dbscan_text, kFieldW);
    ImGui::SameLine();
    const bool can_recluster = !s.in_flight && c.last_run_ok &&
                               !c.result.avg_peaks.empty() &&
                               !c.result.avg_intervals.empty() &&
                               !c.result.helpful_array.empty();
    if (!can_recluster) ImGui::BeginDisabled();
    const bool full_run = c.numeric_precision != "double" || !c.result.precision_output.csv.empty();
    if (ImGui::Button(full_run ? "Recompute and cluster" : "Clustering")) {
        model.recluster_basins(s.active_config_index);
    }
    if (!can_recluster) ImGui::EndDisabled();
    if (full_run)
        ImGui::TextWrapped("Recomputes the entire grid with current settings to preserve feature precision.");
    ImGui::TextDisabled("Clustering radius in (Feature 1, Feature 2) space.");

    draw_named_num_fields("Initial conditions", s.vars, c.initial_conditions,
                          "Values for non-axis variables.",
                          &model, BroadcastField::InitCondition);
    draw_named_num_fields("Parameters", s.params, c.param_values,
                          nullptr, &model, BroadcastField::Param);

    // Phase portraits from basins (collapsible)
    // Отдельные окна 2D / Time domain по одной представительной точке из
    // каждого найденного бассейна (см. draw_basins_phase_controls).
    if (ucuda::ui_detail::block_header("Phase portraits")) {
        draw_basins_phase_controls(model, s.active_config_index);
    }

    draw_csv_output_block("CSV output", "Save to file", c.csv_save_enabled,
                          "##basins_csv_path", c.csv_output_path,
                          "Writes 4 files: <path>, _1.csv (Feature 1), _2.csv (Feature 2), _3.csv (states).");

    if (c.last_run_ok) {
        ImGui::TextColored(readable_text(ImVec4(0.4f, 1.0f, 0.4f, 1.0f)),
            "OK: %dx%d, %d clusters (+ %d FP clusters)",
            c.result.n_pts, c.result.n_pts,
            c.result.n_clusters, -c.result.min_cluster_idx);
        draw_regime_summary(c.result.helpful_array, &c.regime_counts, c.data_generation);
        draw_adaptive_stats(c.result.ad_stats);
    } else if (!c.last_error.empty()) {
        draw_error_box("##basins_err", c.last_error);
    }
}
}

namespace ucuda::ui_detail {
void draw_basins_plot(AppModel& model, SystemLibrary& lib, const GuiCallbacks& cb) {
    BasinsAnalysisSession& s = model.basins_session;
    if (s.configs.empty()) {
        ImGui::TextDisabled("No data yet. Press Run.");
        return;
    }
    if (s.active_config_index < 0 || s.active_config_index >= (int)s.configs.size())
        s.active_config_index = 0;
    static int seen_epoch = 0;
    if (session_reloaded(model, AppModel::AppMode::Basins, seen_epoch)) {
        for (auto& entry : basins_plot_views()) {
            auto& views = entry.second;
            if (!views.standalone) continue;
            views.clusters.valid = false;
            views.select_saved_tab = true;
            views.heatmap_source = nullptr;
            views.range_generation = -1;
            for (auto& view : views.heatmaps) invalidate_view(view);
            invalidate_view(views.scatter);
        }
    }
    const int ci = s.active_config_index;
    const unsigned owner_id = basins_base_oid(ci);
    basins_plot_views()[owner_id].standalone = true;
    draw_basins_plot(model, s, ci, cb, owner_id, [&]() {
        if (!model.loaded_name.empty())
            lib.save_session(model.loaded_name, "_last_basins", session_to_json_basins(s));
    });
}

void draw_basins_plot(AppModel& model, BasinsAnalysisSession& s, int ci,
                      const GuiCallbacks& cb, unsigned base_oid,
                      const std::function<void()>& save_colormap) {
    if (ci < 0 || ci >= (int)s.configs.size()) {
        ImGui::TextDisabled("No data yet. Press Run.");
        return;
    }
    BasinsConfig& c = s.configs[ci];
    const bool basins_busy = s.in_flight && ci == s.running_config_index;
    const int n = c.result.n_pts;
    const size_t total = n > 0 ? (size_t)n * (size_t)n : 0;
    if (!c.last_run_ok || total == 0 || c.result.basin_idx.size() != total ||
        c.result.avg_peaks.size() != total || c.result.avg_intervals.size() != total ||
        c.result.helpful_array.size() != total) {
        ImGui::TextDisabled(basins_busy ? "Computing basins..." : "No data yet. Press Run.");
        return;
    }
    auto& views = basins_plot_views()[base_oid];
    auto& [hm_basins_v, hm_avgpk_v, hm_avgint_v, hm_states_v] = views.heatmaps;
    Plot2DView& scatter_v = views.scatter;
    auto& renderer = views.standalone ? ui_resource<std::unique_ptr<PlotRenderer>, 3000>()
                                      : views.renderer;
    if (!renderer) renderer = std::make_unique<PlotRenderer>();

    // Right-click "Export data..." — exports the full 4-file Basins set (basin_idx, avg_peaks,
    // avg_intervals, helpful_array) at the chosen path. All four heatmap views share the same
    // source result, so one lambda works for any tab; scatter (tab 4) uses Plot2DView and gets
    // the same hook. Если включён Renumber (spiral), basin_idx уйдёт в файл перенумерованным —
    // чтобы экспорт совпадал с тем, что пользователь видит на экране.
    auto basins_export_extras = [&c, &cb, basins_busy]() {
        draw_export_menu_item(basins_busy, cb, [&c](const std::string& path) {
            if (c.renumber_spiral) {
                ensure_basins_spiral_cache(c);
                BasinsResult tmp = c.result;
                tmp.basin_idx       = c.basin_idx_spiral;
                tmp.n_clusters      = c.n_clusters_spiral;
                tmp.min_cluster_idx = c.min_cluster_idx_spiral;
                data_export::export_basins(tmp, path);
            } else {
                data_export::export_basins(c.result, path);
            }
        });
    };
    // Ctrl+T: у четырёх карт обе оси — сетка начальных условий, то есть прямо
    // поля расчёта. Scatter живёт в пространстве фич (avgPeak, avgInterval) и
    // диапазонов расчёта по своим осям не имеет — ему только экспорт.
    const std::vector<ViewRangeTarget> vrt = { vr_target(s.configs, ci,
        &BasinsConfig::axis_x_lo_text, &BasinsConfig::axis_x_hi_text,
        &BasinsConfig::axis_y_lo_text, &BasinsConfig::axis_y_hi_text) };
    auto grid_extras = [&](HeatmapView& hv) {
        return [&basins_export_extras, &vrt, &model, &hv]() {
            basins_export_extras();
            draw_view_range_menu(vrt, hv.x_axis, hv.y_axis, hv.swap_axes, &model);
        };
    };
    hm_basins_v.popup_extras = grid_extras(hm_basins_v);
    hm_avgpk_v.popup_extras  = grid_extras(hm_avgpk_v);
    hm_avgint_v.popup_extras = grid_extras(hm_avgint_v);
    hm_states_v.popup_extras = grid_extras(hm_states_v);
    scatter_v.popup_extras   = basins_export_extras;

    // Inner tab-bar — переключение по 5 видам.
    // Имена 2-го и 3-го табов нейтральные — они показывают выбранную фичу
    // (Feature 1/2 из BasinsConfig), которая может быть не "avg peaks/interval".
    const char* tab_names[5] = { "Basins", "Feature 1", "Feature 2", "States", "Scatter" };
    c.active_plot_tab = std::clamp(c.active_plot_tab, 0, 4);
    ImGui::PushID(static_cast<int>(base_oid));
    if (ImGui::BeginTabBar("##basins_inner")) {
        for (int t = 0; t < 5; ++t) {
            const ImGuiTabItemFlags flags = views.select_saved_tab && c.active_plot_tab == t
                                          ? ImGuiTabItemFlags_SetSelected : ImGuiTabItemFlags_None;
            if (ImGui::BeginTabItem(tab_names[t], nullptr, flags)) {
                if (!views.select_saved_tab && c.active_plot_tab != t) {
                    c.active_plot_tab = t;
                    s.phase_settings_dirty = true;
                }
                ImGui::EndTabItem();
            }
        }
        ImGui::EndTabBar();
        views.select_saved_tab = false;
    }
    ImGui::PopID();

    // Renumber (spiral) — общий для Basins и Scatter.
    const auto draw_renumber = [&c, &s](bool same_line) {
        if (c.active_plot_tab != 0 && c.active_plot_tab != 4) return;
        if (same_line) ImGui::SameLine();
        if (ImGui::Checkbox("Renumber (spiral)", &c.renumber_spiral)) {
            c.basin_idx_spiral_gen = -1;
            s.phase_settings_dirty = true;
        }
    };

    {
        // Per-tab colormap: приоритет — выбор, сохранённый в ЭТОМ config'е
        // (уходит в _last_basins.json); -1 = не задан → app-дефолт из Settings.
        // Так два basins-config'а могут иметь разные колормапы — как у
        // Bif/LLE/LS/DFT1D. Раньше выбор был только глобальный.
        int* cfg_field  = nullptr;
        int  app_default = kColormapTurbo;
        HeatmapView* active_hm = nullptr;
        switch (c.active_plot_tab) {
            case 0: cfg_field = &c.colormap_idx[0]; app_default = model.basins_colormap;        active_hm = &hm_basins_v; break;
            case 1: cfg_field = &c.colormap_idx[1]; app_default = model.basins_avgpk_colormap;  active_hm = &hm_avgpk_v;  break;
            case 2: cfg_field = &c.colormap_idx[2]; app_default = model.basins_avgint_colormap; active_hm = &hm_avgint_v; break;
            case 3: cfg_field = &c.colormap_idx[3]; app_default = model.basins_states_colormap; active_hm = &hm_states_v; break;
            default: break;  // Scatter (4) — Plot2DView, без colormap
        }

        if (cfg_field && active_hm) {
            // Синхронизируем выбор в сам view ДО тулбара: тулбар читает
            // hv.colormap как источник истины. Без этого на первом кадре combo
            // показал бы дефолт view'а вместо сохранённого значения.
            const int cm = colormap_id_or(*cfg_field, app_default);
            active_hm->colormap = (HeatmapColormap)cm;

            HeatmapToolbarOpts topts;
            topts.persist_colormap = [cfg_field, &save_colormap](int picked) {
                *cfg_field = picked;   // per-config, уходит в сессию
                save_colormap();
            };
            topts.extras = [draw_renumber]() { draw_renumber(/*same_line*/ true); };
            draw_heatmap_toolbar(*active_hm, topts);
        } else toolbar_row([&]() {
            // Scatter-таб: Renumber и стиль точек (форма, размер, α — per-config,
            // уходят в _last_basins.json через phase_settings_dirty).
            draw_renumber(/*same_line*/ false);
            if (c.active_plot_tab == 4) {
                ImGui::SameLine();
                if (draw_style_toolbar("Custom point style", "bas_scatter", c.scatter_custom_style,
                        [&c]() {
                            if (c.scatter_marker < 0 || c.scatter_marker >= kPointMarkerCount)
                                c.scatter_marker = 0;
                            bool ch = false;
                            item_w(150, combo_items_need(kPointMarkerNames, kPointMarkerCount));
                            ch |= ImGui::Combo("Marker##bas_scatter", &c.scatter_marker,
                                               kPointMarkerNames, kPointMarkerCount);
                            item_w(150);
                            ch |= slider_float_typed("Point size##bas_scatter", &c.scatter_point_size,
                                                     0.5f, 25.0f, "%.1f");
                            item_w(150);
                            ch |= slider_float_typed("Alpha##bas_scatter", &c.scatter_alpha,
                                                     0.0f, 1.0f, "%.2f");
                            return ch;
                        }))
                    s.phase_settings_dirty = true;
            }
        });
    }
    if (c.renumber_spiral) ensure_basins_spiral_cache(c);

    double xlo = c.result.axis_x_lo, xhi = c.result.axis_x_hi;
    double ylo = c.result.axis_y_lo, yhi = c.result.axis_y_hi;
    // Шкала осей — свойство посчитанной сетки (результата), а не текущих галок конфига.
    for (HeatmapView* hv : { &hm_basins_v, &hm_avgpk_v, &hm_avgint_v, &hm_states_v }) {
        hv->x_axis.symlog = c.result.axis_x_symlog;
        hv->y_axis.symlog = c.result.axis_y_symlog;
    }

    auto axis_name = [&](int var_idx) -> std::string {
        if (var_idx >= 0 && var_idx < (int)s.vars.size())
            return s.vars[var_idx] + "(0)";
        return std::string("x");
    };
    std::string ax_x = axis_name(c.result.axis_x_var);
    std::string ax_y = axis_name(c.result.axis_y_var);

    bool fit = c.fit_request;
    if (fit) c.fit_request = false;

    ImVec2 avail = ImGui::GetContentRegionAvail();
    ImVec2 origin = ImGui::GetCursorScreenPos();

    if (c.active_plot_tab == 0) {
        // Basins idx — turbo-discrete через GL_NEAREST. Spectrum [min..max].
        // Если Renumber (spiral) включён, читаем перенумерованный basin_idx
        // и считаем colorbar-диапазон от него же — иначе brightest band не
        // совпадёт с фактическими id'ами на хитмапе.
        const int* src_idx = c.renumber_spiral
                                 ? c.basin_idx_spiral.data()
                                 : c.result.basin_idx.data();
        const auto [vmin, vmax] = basins_plot_color_range(c, base_oid);
        // colormap уже засинхронен из model.basins_colormap перед тулбаром.
        hm_basins_v.x_axis.name = ax_x;
        hm_basins_v.y_axis.name = ax_y;
        // gen-token включает renumber_spiral, иначе HeatmapView::data_gen_cached
        // не инвалидируется при toggle галки и пиксели остаются от прошлой версии.
        // Сам swap_axes уже отлавливается через HeatmapView::swap_axes_cached_.
        int hm_basins_gen = c.data_generation * 2 + (c.renumber_spiral ? 1 : 0);
        const double* values = views.heatmap_data(src_idx, total, hm_basins_gen, false);
        // id бассейна: <= -1 — кластер равновесий, 0 — unbound, >= 1 — колебательный.
        hm_basins_v.cell_regime = regime_cell_label(c.result.helpful_array, n);
        hm_basins_v.value_name = "basin";
        hm_basins_v.value_is_regime_code = true;
        hm_basins_v.render(*renderer, origin, avail,
                          /*owner_id*/ base_oid + 0u, hm_basins_gen,
                          n, n, values,
                          xlo, xhi, ylo, yhi,
                          vmin, vmax, fit);
        handle_view_range_keys(vrt, hm_basins_v.x_axis, hm_basins_v.y_axis, plot_window_active(),
                               hm_basins_v.swap_axes, &model);
    }
    else if (c.active_plot_tab == 1) {
        hm_avgpk_v.x_axis.name = ax_x;
        hm_avgpk_v.y_axis.name = ax_y;
        // У равновесия здесь последняя точка траектории — настоящее значение, не код.
        hm_avgpk_v.cell_regime = regime_cell_label(c.result.helpful_array, n);
        hm_avgpk_v.value_name = "feature 1";
        hm_avgpk_v.render(*renderer, origin, avail,
                         /*owner_id*/ base_oid + 1u, c.data_generation,
                         n, n, c.result.avg_peaks.data(),
                         xlo, xhi, ylo, yhi,
                         c.result.avg_peaks_min, c.result.avg_peaks_max, fit);
        handle_view_range_keys(vrt, hm_avgpk_v.x_axis, hm_avgpk_v.y_axis, plot_window_active(),
                               hm_avgpk_v.swap_axes, &model);
    }
    else if (c.active_plot_tab == 2) {
        hm_avgint_v.x_axis.name = ax_x;
        hm_avgint_v.y_axis.name = ax_y;
        // У равновесия avgPeakFinderCUDA пишет сюда -1 — код, а не величину фичи.
        hm_avgint_v.cell_regime = regime_cell_label(c.result.helpful_array, n);
        hm_avgint_v.value_name = "feature 2";
        hm_avgint_v.value_is_regime_code = true;
        hm_avgint_v.render(*renderer, origin, avail,
                          /*owner_id*/ base_oid + 2u, c.data_generation,
                          n, n, c.result.avg_intervals.data(),
                          xlo, xhi, ylo, yhi,
                          c.result.avg_intervals_min, c.result.avg_intervals_max, fit);
        handle_view_range_keys(vrt, hm_avgint_v.x_axis, hm_avgint_v.y_axis, plot_window_active(),
                               hm_avgint_v.swap_axes, &model);
    }
    else if (c.active_plot_tab == 3) {
        // States: рисуем helpful_array КАК ЕСТЬ, в канонических REGIME_*
        // (-1 = FP, 0 = Unbound, 1 = Oscillation). Раньше здесь была
        // перенумерация в 0/1/2, из-за которой подпись под плотом, легенда и
        // коды в экспортируемом _3.csv означали разные вещи.
        const double* values = views.heatmap_data(c.result.helpful_array.data(), total, c.data_generation, true);
        hm_states_v.x_axis.name = ax_x;
        hm_states_v.y_axis.name = ax_y;
        hm_states_v.cell_regime = regime_cell_label(c.result.helpful_array, n, /*with_oscillation*/ true);
        hm_states_v.value_is_regime_code = true;
        hm_states_v.render(*renderer, origin, avail,
                          /*owner_id*/ base_oid + 3u, c.data_generation,
                          n, n, values,
                          xlo, xhi, ylo, yhi,
                          -1.0, 1.0, fit);
        handle_view_range_keys(vrt, hm_states_v.x_axis, hm_states_v.y_axis, plot_window_active(),
                               hm_states_v.swap_axes, &model);
        // Подсказка под плотом — числовые уровни, цвет зависит от выбранной colormap.
        ImGui::TextDisabled("Levels: %d = %s, %d = %s, %d = %s",
                            REGIME_FIXED_POINT, regime_label(REGIME_FIXED_POINT),
                            REGIME_UNBOUND,     regime_label(REGIME_UNBOUND),
                            REGIME_OSCILLATION, regime_label(REGIME_OSCILLATION));
    }
    else if (c.active_plot_tab == 4) {
        // Scatter (avgPeak, avgInterval), точки сгруппированы по basin_idx.
        // Каждый кластер — своя серия (PlotSeriesInput с собственным цветом).
        // С renumber_spiral берём перенумерованные id'ы, чтобы цвета и подписи
        // ("c1", "c2", ...) совпадали с тем, что показывает Basins heatmap.
        const int* src_idx = c.renumber_spiral
                                 ? c.basin_idx_spiral.data()
                                 : c.result.basin_idx.data();
        // Раскладка точек по кластерам — ОДИН раз на результат, а не каждый кадр:
        // на сетке 2000x2000 это 4 млн push_back в std::map и ~64 МБ аллокаций за
        // кадр, тогда как VBO в Plot2DView по тому же gen-токену не перезаливается
        // вовсе. Ключ кэша повторяет gen-токен scatter'а (data_generation +
        // renumber_spiral) плюс размер сетки. Прореживания нет: рисуются все точки,
        // редкие выбросы не теряются.
        auto& sc = views.clusters;
        // Указатели на буферы результата — страховка на случай, когда тот же oid
        // достаётся другому config'у (удаление вкладки) с совпавшим data_generation.
        if (!sc.valid || sc.gen != c.data_generation || sc.renumber != c.renumber_spiral ||
            sc.total != total || sc.src_idx != src_idx || sc.src_x != c.result.avg_peaks.data()) {
            std::map<int, std::vector<double>> bufs;
            int valid_pts = 0;
            for (size_t k = 0; k < total; ++k) {
                int id = src_idx[k];
                double xp = c.result.avg_peaks[k];
                double yp = c.result.avg_intervals[k];
                if (!std::isfinite(xp) || !std::isfinite(yp)) continue;
                if (xp ==  kSentinelNoData || xp == -kSentinelNoData ||
                    yp ==  kSentinelNoData || yp == -kSentinelNoData) continue;
                bufs[id].push_back((double)xp);
                bufs[id].push_back((double)yp);
                ++valid_pts;
            }
            sc.ids.clear(); sc.bufs.clear(); sc.labels.clear();
            sc.ids.reserve(bufs.size()); sc.bufs.reserve(bufs.size()); sc.labels.reserve(bufs.size());
            for (auto& kv : bufs) {
                sc.ids.push_back(kv.first);
                sc.bufs.push_back(std::move(kv.second));
                sc.labels.push_back("c" + std::to_string(kv.first));
            }
            sc.valid_pts = valid_pts;
            // Диапазон colorbar'а карты зависит только от данных и Renumber —
            // кэшируем вместе с раскладкой (он сканирует всю helpful_array).
            const auto [vmin, vmax] = basins_plot_color_range(c, base_oid);
            sc.vmin = vmin;
            sc.vmax = vmax;
            sc.gen       = c.data_generation;
            sc.renumber  = c.renumber_spiral;
            sc.total     = total;
            sc.src_idx   = src_idx;
            sc.src_x     = c.result.avg_peaks.data();
            sc.valid     = true;
        }
        if (sc.valid_pts == 0) {
            ImGui::TextDisabled("No valid (avgPeak, avgInterval) points.");
            return;
        }

        std::vector<PlotSeriesInput> series_in;
        std::vector<bool> init_vis, glob_vis;
        series_in.reserve(sc.bufs.size());
        for (size_t j = 0; j < sc.bufs.size(); ++j) {
            const int id = sc.ids[j];
            // Цвет кластера — ровно тот, которым его ячейки красит карта «Basins»
            // (basins_id_color: та же колормапа, reverse, дискретизация и диапазон
            // FP..0..Osc, живые настройки вью карты). Пересчёт каждый кадр дешёвый
            // (по вызову на кластер), зато смена колормапы видна сразу.
            PlotSeriesInput si;
            si.points   = sc.bufs[j].empty() ? nullptr : sc.bufs[j].data();
            si.n_points = (int)(sc.bufs[j].size() / 2);
            si.color    = basins_id_color(c, model, base_oid, id, sc.vmin, sc.vmax);
            si.label    = sc.labels[j];
            series_in.push_back(si);
            init_vis.push_back(true);
            glob_vis.push_back(true);
        }
        // Имена осей scatter'а — выбранные фичи, из общего kBasinFeatureNames
        // (analysis_session.h: тот же список, что в комбо настроек и в _config.csv).
        int f1 = (c.feature1 >= 0 && c.feature1 < BF_FEATURE_COUNT) ? c.feature1 : BF_FEATURE1_DEFAULT;
        int f2 = (c.feature2 >= 0 && c.feature2 < BF_FEATURE_COUNT) ? c.feature2 : BF_FEATURE2_DEFAULT;
        scatter_v.x_axis.name = kBasinFeatureNames[f1];
        scatter_v.y_axis.name = kBasinFeatureNames[f2];
        // ε-окружность под курсором. Здесь она точна по определению: точки scatter'а — ровно те
        // avg_peaks/avg_intervals-буферы, которые читает cell-level DBSCAN (CUDA_dbscan_kernel:
        // sqrt(dx^2+dy^2) <= eps), и множители Feature 1/2 в них уже вписаны на GPU, поэтому
        // накрытые кружком ячейки — кандидаты попасть в один бассейн.
        scatter_v.hover_circle_r = parse_ratio_or(c.eps_dbscan_text, 0.5);
        // Стиль точек — каждый кадр из config'а (immediate mode). Выключенный
        // стиль возвращает прежний вид: marker -1 = сплошной GL-пойнт 3 px.
        // α через point_alpha, а не через цвет серии: point_alpha включает
        // смешивание (у сплошного GL-пойнта альфа писалась бы прямо в текстуру).
        if (c.scatter_custom_style) {
            const int mk = (c.scatter_marker >= 0 && c.scatter_marker < kPointMarkerCount)
                         ? c.scatter_marker : 0;
            scatter_v.point_marker  = mk;
            scatter_v.point_size_px = c.scatter_point_size;
            scatter_v.point_alpha   = c.scatter_alpha;
        } else {
            scatter_v.point_marker  = -1;
            scatter_v.point_size_px = 3.0f;
            scatter_v.point_alpha   = -1.0f;
        }
        // gen-token включает renumber_spiral — иначе Plot2DView::series_cache_
        // не перезаливает GPU-буфер и подписи/цвета остаются от прошлой версии.
        int scatter_gen = c.data_generation * 2 + (c.renumber_spiral ? 1 : 0);
        scatter_v.render(*renderer, origin, avail,
                             /*owner_id*/ base_oid + 4u, scatter_gen,
                             series_in, init_vis, glob_vis, fit);
    }
}
}

namespace ucuda::ui_detail {
void draw_basins_phase_windows(AppModel& model, const GuiCallbacks& cb) {
    BasinsAnalysisSession& s = model.basins_session;
    s.ensure_phase_slots();
    if (s.configs.empty()) return;
    int ci = s.active_config_index;
    if (ci < 0 || ci >= (int)s.configs.size()) ci = 0;
    // title_suffix / owner_id_delta — свои на config: docking-раскладка в
    // imgui.ini и кэш рендереров не должны пересекаться ни между конфигами,
    // ни с проекциями режима Phase analysis.
    draw_basins_phase_windows(model, s, ci, cb, "##bpp" + std::to_string(ci), 0x1BA50000 + ci * 16);
}

void draw_basins_phase_windows(AppModel& model, BasinsAnalysisSession& s, int ci, const GuiCallbacks& cb,
                               const std::string& title_suffix, int owner_id_delta,
                               const ProjHookFn& before_begin, const ProjHookFn& after_begin,
                               std::optional<unsigned> plot_owner_id,
                               const ProjVisibilityFn& visible, const ProjHookFn& on_close_copy) {
    s.ensure_phase_slots();
    if (ci < 0 || ci >= (int)s.configs.size()) return;
    BasinsConfig&    c  = s.configs[(size_t)ci];
    BasinsPhaseSlot& sl = s.phase_slot(ci);

    // 3D-проекций в этом режиме нет (Plot3DView не умеет точечные серии, а
    // бассейны-равновесия рисуются маркером) — старые сессии мягко приводим.
    for (auto& pr : sl.phase.projections)
        if (pr.type == ProjType::Phase3D) pr.type = ProjType::Phase2D;

    // display-id ячейки → цвет бассейна + признак «равновесие» (id < 0).
    const int* ids = basins_display_ids(c);
    const size_t n_cells = c.result.basin_idx.size();
    const unsigned basins_owner = plot_owner_id.value_or(basins_base_oid(ci));
    const auto range = basins_plot_color_range(c, basins_owner);
    PhaseStyleFn style_fn = [&c, &sl, &model, basins_owner, ids, n_cells, range]
                            (int k, PhaseSeriesStyle& out) -> bool {
        if (!ids || k < 0 || k >= (int)sl.cells.size()) return false;
        const int cell = sl.cells[(size_t)k];
        if (cell < 0 || (size_t)cell >= n_cells) return false;
        const int id = ids[(size_t)cell];
        out.color      = basins_id_color(c, model, basins_owner, id, range.first, range.second);
        out.as_point   = (id < 0);         // FP-бассейн — одна точка
        out.point_size = c.pp_marker_size;
        out.marker     = (int)PointMarker::Circle;
        return true;
    };

    // Диаграмма признаков здесь — облако (пик; IPI) по выбранным ячейкам, а cell-level
    // DBSCAN бассейнов мерит eps в пространстве (Feature1 x mult1, Feature2 x mult2) по
    // ОДНОЙ точке на ячейку. Единицы совпадают с осями диаграммы только при выбранных
    // средних: тогда точка ячейки — центроид этого облака и eps-кружок на нём осмыслен.
    // На RMS/StDev/log-фичах множители относятся к другой величине, поэтому там оставляем
    // сырые оси и без кружка. Клампы f1/f2 повторяют engine (analysis_session.cpp): вне
    // диапазона он берёт дефолт, т.е. средние.
    FeatureClusterParams clust;
    {
        const int f1 = (c.feature1 >= 0 && c.feature1 < BF_FEATURE_COUNT) ? c.feature1 : BF_FEATURE1_DEFAULT;
        const int f2 = (c.feature2 >= 0 && c.feature2 < BF_FEATURE_COUNT) ? c.feature2 : BF_FEATURE2_DEFAULT;
        if (f1 == BF_AVG_PEAKS && f2 == BF_AVG_INTERVALS) {
            clust.valid         = true;
            clust.mult_peak     = parse_ratio_or(c.mult_feature1_text, 1.0);
            clust.mult_interval = parse_ratio_or(c.mult_feature2_text, 1.0);
            clust.eps           = parse_ratio_or(c.eps_dbscan_text,    0.5);
        }
    }

    const size_t n_before = sl.phase.projections.size();
    draw_projection_windows(sl.phase, cb, before_begin, after_begin, title_suffix, owner_id_delta,
                            style_fn, clust, visible, on_close_copy);
    // Окно могли закрыть крестиком — список окон изменился, надо сохранить.
    if (sl.phase.projections.size() != n_before) s.phase_settings_dirty = true;
}
}

namespace ucuda::ui_detail {
void basins_phase_tick(AppModel& model) {
    BasinsAnalysisSession& s = model.basins_session;
    s.ensure_phase_slots();
    const double now = ImGui::GetTime();
    for (int i = 0; i < (int)s.configs.size(); ++i) {
        BasinsConfig&    c  = s.configs[(size_t)i];
        BasinsPhaseSlot& sl = *s.phase_slots[(size_t)i];
        const std::string sig = build_basins_phase_signature(c);
        if (sig != sl.pending_signature) {
            sl.pending_signature = sig;
            sl.pending_since     = now;
        }
        if (sig == sl.run_signature) continue;         // актуально
        if (!c.pp_autorun) continue;
        if (!c.last_run_ok || c.result.basin_idx.empty()) continue;
        if (sl.phase.in_flight) continue;
        if (now - sl.pending_since < kBasinsPhaseDebounceSec) continue;   // ещё печатают
        s.request_phase_run(i);
    }
}
}
