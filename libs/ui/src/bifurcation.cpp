#include "gui_common.h"
#include "gui_inputs.h"
#include "gui_integration.h"
#include "gui_fields.h"
#include "gui_plot.h"
#include "tab_parametric.h"
using namespace ucuda::ui_detail;

namespace ucuda::ui_detail {
void draw_diagram_controls(AppModel& model, BifurcationAnalysisSession& s, int idx) {
    BifurcationDiagramConfig& bd = s.diagrams[idx];
    // Поля активного конфига: ПКМ — во все конфиги вкладки и сброс к умолчанию.
    const ConfigFieldScope<BifurcationDiagramConfig> cfg_field_scope(model, "Bifurcation", s.diagrams, idx);
    // Чей конфиг правит эта панель — для ПКМ-рассылки "во все такие же".
    model.broadcast_source_tab = BroadcastTab::Bifurcation;
    model.broadcast_source_idx = idx;

    item_w(kComboW);
    if (InputTextStr("Label", bd.label))
        bd.label_is_manual = !bd.label.empty();   // empty → back to auto
    ImGui::Separator();

    // Scheme (built-in + custom)
    draw_scheme_combo("Scheme", bd.scheme, s.custom_schemes, {}, &s.enabled_builtin_schemes,
                      &model, model.is_map, &s.wrapper_schemes);
    if (draw_numeric_precision(bd.numeric_precision, bd.mode_2d ? bd.result_2d.precision_output : bd.result.precision_output) && bd.numeric_precision != "double") bd.use_gpu = true;
    ImGui::Separator();

    // Sweep target (parameter ИЛИ initial condition): один combo с разделителем — сверху
    // параметры, снизу переменные (IC). Выбор переменной → БД строится по начальному
    // условию (par_or_var = 0 в engine), это runtime-флаг, без пересборки PTX.
    // dt (h) доступен и в continuation: шаг пересчитывается в каждой точке цепочки
    // (run_bif1d_continuation / _cpu). Вторую ось гасим только в 2D-режиме — в 1D флаг
    // sweep_over_h_2 не используется.
    draw_sweep_target_combo("Sweep", s.params, s.vars,
                            bd.param_index, bd.sweep_over_var, bd.var_sweep_index,
                            bd.sweep_over_h,
                            bd.mode_2d ? &bd.sweep_over_h_2 : nullptr,
                            /*note_when_empty*/ true, kComboW,
                            scheme_uses_symmetry(bd.scheme, s.custom_schemes),
                            &model, BroadcastField::SweepTarget, !model.is_map,
                            &bd.ad_axis, &bd.adaptive);
    InputNumStr(bd.sweep_over_h ? "h lo" : "Param lo", bd.param_lo_text, kFieldW,
                [&]{ field_apply_all_menu(&model, BroadcastField::SweepLo, {},
                                        bd.sweep_over_h ? "h lo" : "Param lo", bd.param_lo_text); });
    InputNumStr(bd.sweep_over_h ? "h hi" : "Param hi", bd.param_hi_text, kFieldW,
                [&]{ field_apply_all_menu(&model, BroadcastField::SweepHi, {},
                                        bd.sweep_over_h ? "h hi" : "Param hi", bd.param_hi_text); });
    ImGui::Checkbox("Log scale##bd_log", &bd.log_scale);
    if (bd.log_scale) { ImGui::SameLine(); ImGui::TextDisabled("(lo/hi > 0)"); }

    // Continuation: каждая следующая точка стартует с конечного x[] предыдущей. Единый блок
    // с LLE и LS 1D (draw_continuation_device_block); он же гасит и сбрасывает флаги в 2D,
    // где run_bif2d идёт своим 3-kernel pipeline'ом и continuation игнорирует — скрытое
    // состояние туда утекать не должно. Классического CPU-свипа у БД нет, поэтому радио
    // GPU/CPU влияет только на continuation.
    draw_continuation_device_block(bd, "bd", bd.mode_2d || bd.sweep_over_var, bd.mode_2d);

    ImGui::Separator();

    // 2D mode: хитмап «период»(p1, p2) через DBSCAN
    if (ImGui::Checkbox("2D mode (period heatmap)", &bd.mode_2d) && bd.mode_2d)
        bd.colored_1d = false;   // взаимоисключающе с Colored 1D diagram
    if (bd.mode_2d) {
        ImGui::Indent();
        // Пункт "dt (h)" прячется, если шаг уже занял X: ровно одна ось = h.
        if (!s.params.empty() || !s.vars.empty())
            draw_sweep_target_combo("Sweep Y", s.params, s.vars,
                                    bd.param_index_2, bd.sweep_over_var_2, bd.var_sweep_index_2,
                                    bd.sweep_over_h_2, &bd.sweep_over_h,
                                    /*note_when_empty*/ false, kComboW,
                                    scheme_uses_symmetry(bd.scheme, s.custom_schemes),
                                    &model, BroadcastField::SweepTarget2, !model.is_map,
                                    &bd.ad_axis_2, &bd.adaptive);
        InputNumStr(bd.sweep_over_h_2 ? "h2 lo" : "Param2 lo", bd.param_lo_2_text, kFieldW,
                [&]{ field_apply_all_menu(&model, BroadcastField::SweepLo2, {},
                                        bd.sweep_over_h_2 ? "h2 lo" : "Param2 lo", bd.param_lo_2_text); });
        InputNumStr(bd.sweep_over_h_2 ? "h2 hi" : "Param2 hi", bd.param_hi_2_text, kFieldW,
                [&]{ field_apply_all_menu(&model, BroadcastField::SweepHi2, {},
                                        bd.sweep_over_h_2 ? "h2 hi" : "Param2 hi", bd.param_hi_2_text); });
        ImGui::Checkbox("Log scale##bd_log2", &bd.log_scale_2);
        if (bd.log_scale_2) { ImGui::SameLine(); ImGui::TextDisabled("(lo/hi > 0)"); }
        InputNumStr("DBSCAN eps", bd.eps_dbscan_text, kFieldW);
        // Множители осей кластеризации. Дефолт mult interval = 0 схлопывает
        // ось интервалов, т.е. период считается только по амплитуде пиков.
        InputNumStr("mult peak##bd_mp",     bd.mult_peak_text, kFieldW);
        InputNumStr("mult interval##bd_mi", bd.mult_interval_text, kFieldW);
        ImGui::TextDisabled("Scale the (peak, interval) axes before clustering;");
        ImGui::TextDisabled("0 disables an axis. See Feature diagram in Phase analysis.");
        ImGui::TextDisabled("Grid is square (Resolution applies to both axes).");
        ImGui::Unindent();
    }

    ImGui::Separator();

    // Variable + resolution + inter-peaks
    draw_writable_var_combo(s.vars, bd.writable_var, "Writable var##bd_wv");
    InputNumStr("Resolution", bd.n_pts_text, kFieldW,
                [&]{ field_apply_all_menu(&model, BroadcastField::Resolution, {},
                                        "Resolution", bd.n_pts_text); });
    // Every iterate vs peaks only. Inter-peaks is meaningless in the first mode
    // (consecutive samples are one step apart by construction), so it is hidden.
    if (ImGui::Checkbox("Plot every iterate (no peak filter)", &bd.plot_all_iterates))
        bd.fit_request = true;
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip(
            "On: the diagram gets every recorded iterate - the convention for\n"
            "discrete maps, and the default for them.\n"
            "Off: only local maxima (a Poincare section), the convention for flows.\n"
            "For a map the peak filter drops the lower branch of every period-2\n"
            "orbit and leaves the period-1 windows empty.");
    // Адаптивный шаг пишет только пики (ядра адаптивного шага сырых отсчётов не выдают).
    if (bd.plot_all_iterates && bd.adaptive.enabled && !model.is_map) {
        ImGui::SameLine();
        ImGui::TextColored(readable_text(ImVec4(1.0f, 0.55f, 0.3f, 1.0f)), "(not with the adaptive step: peaks only)");
    }
    // Inter-peak times are not filled in the all-iterates path (pushRaw writes
    // zeros), so a stale toggle would plot a flat line at 0.
    if (bd.plot_all_iterates) bd.plot_inter_peaks = false;
    if (!bd.mode_2d && !bd.plot_all_iterates)
        if (ImGui::Checkbox("Plot inter-peaks instead of peak values", &bd.plot_inter_peaks))
            bd.fit_request = true;

    ImGui::Separator();

    // ----- Colored 1D diagram (collapsible): density-хитмапа поверх
    // классической БД. Вкл/выкл — чекбоксом в тулбаре над самим плотом
    // (draw_bifurcation_plot), не здесь. Здесь — только настройки, видны
    // когда режим уже активен.
    if (bd.colored_1d && ucuda::ui_detail::block_header("Colored 1D diagram##bd_c1d", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::TextDisabled("Toggle this mode from the plot toolbar.");
        InputNumStr("Y resolution", bd.colored_1d_b_text, kFieldW);
        ImGui::TextDisabled("X resolution follows Resolution above.");
        ImGui::Checkbox("Custom Y range", &bd.colored_1d_custom_y);
        if (bd.colored_1d_custom_y) {
            InputNumStr("Ymin", bd.colored_1d_ymin_text, kFieldW);
            InputNumStr("Ymax", bd.colored_1d_ymax_text, kFieldW);
            ImGui::TextDisabled("Points outside [Ymin, Ymax] are discarded.");
        }
        ImGui::Checkbox("Logarithmic density scale", &bd.colored_1d_log);
    }

    // Integration (collapsible)
    {
        IntegrationFields f;
        f.h           = &bd.h_text;
        f.symmetry_s  = &bd.symmetry_s;
        f.cd_fp_iters = &bd.cd_fp_iters;
        f.newton      = &bd.newton;
        f.t_max       = &bd.t_max_text;
        f.transient   = &bd.transient_text;
        f.pre_scaller = &bd.pre_scaller_text;
        f.max_value   = &bd.max_value_text;
        f.adaptive      = &bd.adaptive;
        f.adaptive_opts = kAdUiRaw | kAdUiInterp;
        draw_integration_block("Integration##bd_int", bd.scheme, s.custom_schemes, f, &model, model.is_map);
    }

    draw_named_num_fields("Initial conditions##bd_ic", s.vars,   bd.initial_conditions,
                          nullptr, &model, BroadcastField::InitCondition);
    draw_named_num_fields("Parameters##bd_par",        s.params, bd.param_values,
                          nullptr, &model, BroadcastField::Param);
    draw_csv_output_block("CSV output##bd_csv", "Save to file", bd.csv_save_enabled,
                          "##csv_path", bd.csv_output_path,
                          "Path is kept even when save is off. Also writes <path>_config.csv.");

    // Run-кнопка живёт на уровне draw_parametric_controls (рядом с Run all),
    // общая для Bif/LLE/LS. Здесь — только статусная строка.

    if (bd.mode_2d) {
        if (bd.last_run_2d_ok) {
            ImGui::TextColored(readable_text(ImVec4(0.4f, 1.0f, 0.4f, 1.0f)),
                "OK: %dx%d heatmap, period(min..max) = %.0f..%.0f",
                bd.result_2d.n_pts, bd.result_2d.n_pts,
                bd.result_2d.min_val, bd.result_2d.max_val);
            draw_regime_summary(bd.result_2d.flags, &bd.regime_counts_2d, bd.data_generation_2d);
            draw_adaptive_stats(bd.result_2d.ad_stats);
        }
        else if (!bd.last_error.empty()) {
            draw_error_box("##par_err_2d", bd.last_error);
        }
    } else {
        if (bd.last_run_ok) {
            // flags[] здесь — сырой выход peakFinder: N > 0 = число пиков.
            int total_peaks = 0, max_peaks = 0;
            for (int f : bd.result.flags)
                if (regime_is_oscillation(f)) {
                    total_peaks += f;
                    if (f > max_peaks) max_peaks = f;
                }
            ImGui::TextColored(readable_text(ImVec4(0.4f, 1.0f, 0.4f, 1.0f)),
                "OK: n_pts=%d, peaks total=%d (max per param=%d)",
                bd.result.n_pts, total_peaks, max_peaks);
            draw_regime_summary(bd.result.flags);
            draw_adaptive_stats(bd.result.ad_stats);
        }
        else if (!bd.last_error.empty()) {
            draw_error_box("##par_err", bd.last_error);
        }
    }
}
}

namespace ucuda::ui_detail {
void draw_bifurcation_controls(AppModel& model, SystemLibrary& /*lib*/) {
    BifurcationAnalysisSession& s = model.bifurcation_session;

    // Tab bar: одна вкладка на БД + кнопка "+" справа (копия последней). Активная вкладка
    // хранится в s.active_diagram_index и используется Ctrl+R. request_select_diagram —
    // внешний запрос выбрать вкладку от тулбара Colored 1D над плотом, иначе галка
    // включалась бы у одной БД, а настройки показывались для другой.
    // Run-кнопка и Ctrl+R живут в draw_parametric_controls (общие для Bif/LLE/LS).
    const TabBarResult tabs = draw_config_tab_bar(
        "##bd_tabs", "bd_tab_", (int)s.diagrams.size(),
        s.in_flight, s.running_diagram_index,
        [&s](int i) { return s.diagrams[i].label; },
        [&model, &s](int i) { draw_diagram_controls(model, s, i); },
        [&s]() { s.add_diagram(); },
        s.request_select_diagram);
    s.request_select_diagram = -1;   // запрос потреблён этим кадром
    if (tabs.active    >= 0) s.active_diagram_index = tabs.active;
    if (tabs.to_remove >= 0) model.remove_bifurcation_diagram(tabs.to_remove);
}
}

namespace ucuda::ui_detail {
ParamPlotKind to_param_plot_kind(ParametricPlotWindow::Kind kind) {
    switch (kind) {
    case ParametricPlotWindow::Kind::LLE: return ParamPlotKind::LLE;
    case ParametricPlotWindow::Kind::LS:  return ParamPlotKind::LS;
    case ParametricPlotWindow::Kind::Metrics: return ParamPlotKind::Metrics;
    case ParametricPlotWindow::Kind::Bifurcation:
    default:                              return ParamPlotKind::Bifurcation;
    }
}
}

namespace ucuda::ui_detail {
void configure_plot_view(Plot2DView& view, ParametricPlotWindow::Kind kind) {
    configure_param_plot_view(view, to_param_plot_kind(kind));
}
}

namespace ucuda::ui_detail {
void draw_bifurcation_plot(AppModel& model, SystemLibrary& lib, const GuiCallbacks& cb,
                                   ParametricPlotWindow& win,
                                   PlotRenderer& renderer, Plot2DView& view,
                                   std::map<int, std::unique_ptr<HeatmapView>>& heatmap_map,
                                   std::vector<BifurcationPointCache>& point_cache) {
    BifurcationAnalysisSession& s = model.bifurcation_session;
    // Per-diagram HeatmapView, keyed by diagram index within THIS window's own map (map is
    // already per-window, so no cross-window bleed). Per-diagram persisted choice takes
    // priority; falls back to the shared "last touched anywhere" default (get_or_create_heatmap).
    auto get_bd_heatmap = [&](int idx) -> HeatmapView& {
        const int cfg_cm = (idx >= 0 && idx < (int)s.diagrams.size())
                           ? s.diagrams[idx].colormap_idx : -1;
        return get_or_create_heatmap(heatmap_map, idx, cfg_cm, model.heatmap_colormap);
    };

    if (win.members.empty()) {
        ImGui::TextDisabled("No diagrams assigned to this window.");
        return;
    }

    // Тулбар-тумблер над плотом: переключает ЭТО окно между classic scatter и colored-1D
    // heatmap напрямую, минуя Plot windows → Type → Members, держа diagram-флаг синхронно с
    // window-флагом. Если членов больше одного (overlay), оставляем первого как фокусного —
    // heatmap-режимы single-member, как и при переключении через Type combo.
    // Только для Bifurcation 1D: поверх настоящего 2D Colored 1D смысла не имеет. Часть тулбара:
    // скрытый в меню диаграммы (Show → Toolbar) прячет и его.
    if (!win.mode_2d) toolbar_row([&]() {
        bool c1d = win.colored_1d;
        if (ImGui::Checkbox("Colored 1D diagram##bdtoolbar", &c1d)) {
            win.colored_1d = c1d;
            int focus = win.members[0];
            if (win.members.size() > 1) win.members.resize(1);
            if (focus >= 0 && focus < (int)s.diagrams.size()) {
                s.diagrams[focus].colored_1d = c1d;
                // Переключаем панель контролов на ЭТУ же БД: настройки
                // Colored 1D показываются для диаграммы активной вкладки, и без
                // этого галка включалась бы у одной БД, а блок настроек не
                // появлялся бы (он относился к другой).
                s.request_select_diagram = focus;
                if (!model.loaded_name.empty())
                    lib.save_session(model.loaded_name, "_last_parametric",
                                     session_to_json_parametric(model.bifurcation_session));
            }
            model.parametric_plot_windows_dirty = true;
        }
        // Custom point style — справа от Colored 1D; в colored-режиме плот становится
        // хитмапой и стиль точек неприменим → disabled. Настройка живёт в самой БД, а окно
        // может показывать несколько БД наложением: читаем у фокусного члена (members[0]),
        // а пишем во ВСЕ члены окна — маркер и размер это свойства вида, они одни на окно.
        ImGui::SameLine();
        ImGui::BeginDisabled(win.colored_1d);
        {
            const int focus = win.members[0];
            if (focus >= 0 && focus < (int)s.diagrams.size()) {
                BifurcationDiagramConfig& fbd = s.diagrams[focus];
                if (draw_point_style_toolbar(fbd, "bdtoolbar")) {
                    for (int m : win.members) {
                        if (m < 0 || m >= (int)s.diagrams.size() || m == focus) continue;
                        s.diagrams[m].custom_point_style = fbd.custom_point_style;
                        s.diagrams[m].point_marker       = fbd.point_marker;
                        s.diagrams[m].point_size         = fbd.point_size;
                        s.diagrams[m].point_alpha        = fbd.point_alpha;
                    }
                    if (!model.loaded_name.empty())
                        lib.save_session(model.loaded_name, "_last_parametric",
                                         session_to_json_parametric(model.bifurcation_session));
                }
            }
        }
        ImGui::EndDisabled();
        ImGui::Separator();
    });

    if (win.mode_2d) {
        for (size_t mi = 0; mi < win.members.size(); ++mi) {
            int idx = win.members[mi];
            if (idx < 0 || idx >= (int)s.diagrams.size()) continue;
            BifurcationDiagramConfig& bdact = s.diagrams[idx];
            if (mi > 0) ImGui::Separator();
            ImGui::PushID(idx);

            const unsigned bd_oid = 0xBD2D0000u + (unsigned)idx;
            HeatmapView& hb = get_bd_heatmap(idx);

            // Тулбар цветовой шкалы — общая реализация (см. draw_heatmap_toolbar).
            {
                HeatmapToolbarOpts topts;
                topts.persist_colormap = [&](int cm) {
                    bdact.colormap_idx = cm;   // persist per-diagram only
                    if (!model.loaded_name.empty())
                        lib.save_session(model.loaded_name, "_last_parametric",
                                         session_to_json_parametric(model.bifurcation_session));
                };
                draw_heatmap_toolbar(hb, topts);
            }

            if (!bdact.last_run_2d_ok || bdact.result_2d.values.empty()) {
                ImGui::TextDisabled("No 2D data yet. Press Run.");
                ImGui::PopID();
                continue;
            }

            // Подписи осей — общий auto_axis_name (раньше здесь жила локальная
            // копия, отличавшаяся только fallback'ом "x" вместо "var").
            hb.x_axis.name = auto_axis_name(s.params, s.vars, bdact.param_index,
                                            bdact.sweep_over_var, bdact.var_sweep_index,
                                            bdact.sweep_over_h);
            hb.y_axis.name = auto_axis_name(s.params, s.vars, bdact.param_index_2,
                                            bdact.sweep_over_var_2, bdact.var_sweep_index_2,
                                            bdact.sweep_over_h_2);
            hb.x_axis.log_scale = bdact.log_scale;
            hb.y_axis.log_scale = bdact.log_scale_2;

            bool fit = bdact.fit_request_2d;
            if (fit) bdact.fit_request_2d = false;

            const bool bd_busy = s.in_flight && s.is_2d_run && idx == s.running_diagram_index;
            // Ctrl+T: обе оси карты — это и есть диапазоны свипа.
            const std::vector<ViewRangeTarget> vrt = { vr_target(s.diagrams, idx,
                &BifurcationDiagramConfig::param_lo_text,   &BifurcationDiagramConfig::param_hi_text,
                &BifurcationDiagramConfig::param_lo_2_text, &BifurcationDiagramConfig::param_hi_2_text) };
            hb.popup_extras = [&bdact, &cb, bd_busy, &vrt, &model, &hb]() {
                draw_export_menu_item(bd_busy, cb, [&bdact](const std::string& p) {
                    data_export::export_bif2d(bdact.result_2d, p);
                });
                draw_view_range_menu(vrt, hb.x_axis, hb.y_axis, hb.swap_axes, &model);
            };

            // Значение ячейки — сырой выход DBSCAN: число кластеров пиков, -1 / 0 — коды режима.
            hb.cell_regime = regime_cell_label(bdact.result_2d.flags, bdact.result_2d.n_pts);
            hb.cell_not_computed = cancelled_cell_mask(bdact.result_2d.flags, bdact.result_2d.n_pts);
            hb.value_name = "period";
            hb.value_is_regime_code = true;
            ImVec2 avail = ImGui::GetContentRegionAvail();
            ImVec2 origin = ImGui::GetCursorScreenPos();
            hb.render(renderer, origin, avail,
                      /*owner_id*/ bd_oid, bdact.data_generation_2d,
                      bdact.result_2d.n_pts, bdact.result_2d.n_pts,
                      bdact.result_2d.values.data(),
                      bdact.result_2d.param_lo,   bdact.result_2d.param_hi,
                      bdact.result_2d.param_lo_2, bdact.result_2d.param_hi_2,
                      bdact.result_2d.min_val, bdact.result_2d.max_val,
                      fit);
            handle_view_range_keys(vrt, hb.x_axis, hb.y_axis, plot_window_active(),
                               hb.swap_axes, &model);
            ImGui::PopID();
        }
        return;
    }

    if (win.colored_1d) {
        for (size_t mi = 0; mi < win.members.size(); ++mi) {
            int idx = win.members[mi];
            if (idx < 0 || idx >= (int)s.diagrams.size()) continue;
            BifurcationDiagramConfig& bdact = s.diagrams[idx];
            if (mi > 0) ImGui::Separator();
            ImGui::PushID(idx);

            const unsigned c1d_oid = 0xBD1D0000u + (unsigned)idx;
            HeatmapView& hc = get_bd_heatmap(idx);

            {
                HeatmapToolbarOpts topts;
                topts.persist_colormap = [&](int cm) {
                    bdact.colormap_idx = cm;   // per-diagram (shared with mode_2d)
                    if (!model.loaded_name.empty())
                        lib.save_session(model.loaded_name, "_last_parametric",
                                         session_to_json_parametric(model.bifurcation_session));
                };
                draw_heatmap_toolbar(hc, topts);
            }

            if (!bdact.last_run_ok || bdact.result.bifurcation_points.empty()) {
                ImGui::TextDisabled("No 1D data yet. Press Run.");
                ImGui::PopID();
                continue;
            }

            const auto& source = bdact.plot_inter_peaks ? bdact.result.peak_times
                                                         : bdact.result.bifurcation_points;
            int npts = bdact.result.n_pts;
            int B = parse_int_or(bdact.colored_1d_b_text, 2);
            if (B < 2) B = 2;

            // Y-диапазон: авто (глобальный min/max ±2.5%, см. MATLAB Sup/Slow)
            // либо ручной (точки за пределами отбрасываются при биннинге).
            double ylo, yhi;
            if (bdact.colored_1d_custom_y) {
                ylo = parse_ratio_or(bdact.colored_1d_ymin_text, 0.0);
                yhi = parse_ratio_or(bdact.colored_1d_ymax_text, 1.0);
                if (yhi < ylo) std::swap(ylo, yhi);
                if (yhi - ylo < 1e-12) yhi = ylo + 1.0;
            } else {
                double vmin =  std::numeric_limits<double>::infinity();
                double vmax = -std::numeric_limits<double>::infinity();
                for (int k = 0; k < npts && k < (int)source.size(); ++k) {
                    if (k < (int)bdact.result.flags.size() &&
                        !regime_is_oscillation(bdact.result.flags[k])) continue;
                    for (double y : source[k]) {
                        if (y < vmin) vmin = y;
                        if (y > vmax) vmax = y;
                    }
                }
                if (!std::isfinite(vmin) || !std::isfinite(vmax)) { vmin = 0.0; vmax = 1.0; }
                double dd = vmax - vmin;
                if (dd < 1e-12) dd = 1.0;
                ylo = vmin - dd * 0.025;
                yhi = vmax + dd * 0.025;
            }

            bool stale = bdact.colored_1d_built_from       != bdact.data_generation
                      || bdact.colored_1d_cache_b           != B
                      || bdact.colored_1d_cache_log         != bdact.colored_1d_log
                      || bdact.colored_1d_cache_custom_y    != bdact.colored_1d_custom_y
                      || bdact.colored_1d_cache_inter_peaks != bdact.plot_inter_peaks
                      || bdact.colored_1d_cache_ymin_used   != ylo
                      || bdact.colored_1d_cache_ymax_used   != yhi;
            if (stale) {
                size_t plane_size = (size_t)B * (size_t)npts;
                bdact.colored_1d_cache.assign(plane_size, kSentinelNoData);
                std::vector<int> counts((size_t)B);
                double vmin =  std::numeric_limits<double>::infinity();
                double vmax = -std::numeric_limits<double>::infinity();
                double yrange = yhi - ylo;
                for (int k = 0; k < npts; ++k) {
                    bool diverged = k >= (int)bdact.result.flags.size() ||
                                    !regime_is_oscillation(bdact.result.flags[k]);
                    if (diverged) continue;   // остаётся 999 (тот же серый sentinel, что и mode_2d)
                    std::fill(counts.begin(), counts.end(), 0);
                    int colmax = 0;
                    if (k < (int)source.size()) {
                        for (double y : source[k]) {
                            if (bdact.colored_1d_custom_y && (y < ylo || y > yhi)) continue;
                            int bin = (int)std::lround((y - ylo) / yrange * (B - 1));
                            if (bin < 0) bin = 0; else if (bin >= B) bin = B - 1;
                            int cnt = ++counts[(size_t)bin];
                            if (cnt > colmax) colmax = cnt;
                        }
                    }
                    if (colmax <= 0) {
                        // Не diverged, просто ни одна точка не попала в диапазон —
                        // 0-плотность по колонке (не sentinel: это не "нет данных
                        // из-за расхождения траектории", а просто пустой срез).
                        double v0 = bdact.colored_1d_log ? std::log10(1e-6) : 0.0;
                        for (int b = 0; b < B; ++b)
                            bdact.colored_1d_cache[(size_t)b * (size_t)npts + (size_t)k] = v0;
                        continue;
                    }
                    double inv = 1.0 / (double)colmax;
                    for (int b = 0; b < B; ++b) {
                        double density = counts[(size_t)b] * inv;
                        double v = bdact.colored_1d_log ? std::log10(std::max(density, 1e-6)) : density;
                        bdact.colored_1d_cache[(size_t)b * (size_t)npts + (size_t)k] = v;
                        if (v < vmin) vmin = v;
                        if (v > vmax) vmax = v;
                    }
                }
                bdact.colored_1d_cache_vmin = std::isfinite(vmin) ? vmin : 0.0;
                bdact.colored_1d_cache_vmax = std::isfinite(vmax) ? vmax : 1.0;
                bdact.colored_1d_built_from      = bdact.data_generation;
                bdact.colored_1d_cache_b         = B;
                bdact.colored_1d_cache_log       = bdact.colored_1d_log;
                bdact.colored_1d_cache_custom_y  = bdact.colored_1d_custom_y;
                bdact.colored_1d_cache_inter_peaks = bdact.plot_inter_peaks;
                bdact.colored_1d_cache_ymin_used = ylo;
                bdact.colored_1d_cache_ymax_used = yhi;
                ++bdact.colored_1d_cache_gen;
            }

            hc.x_axis.name = auto_axis_name(s.params, s.vars, bdact.param_index,
                                             bdact.sweep_over_var, bdact.var_sweep_index, bdact.sweep_over_h);
            hc.x_axis.log_scale = bdact.log_scale;
            hc.y_axis.name = (bdact.writable_var >= 0 && bdact.writable_var < (int)s.vars.size())
                            ? s.vars[bdact.writable_var] : "X";
            if (bdact.plot_inter_peaks) hc.y_axis.name += " interval";

            bool fit = bdact.fit_request;
            if (fit) bdact.fit_request = false;

            const bool c1d_busy = s.in_flight && !s.is_2d_run && idx == s.running_diagram_index;
            // Ctrl+T: X — диапазон свипа, Y — окно гистограммы плотности.
            // Запись в ymin/ymax сама включает custom_y (см. ViewRangeTarget),
            // иначе значения легли бы мимо: при авто-Y их никто не читает.
            const std::vector<ViewRangeTarget> vrt = { vr_target(s.diagrams, idx,
                &BifurcationDiagramConfig::param_lo_text,        &BifurcationDiagramConfig::param_hi_text,
                &BifurcationDiagramConfig::colored_1d_ymin_text, &BifurcationDiagramConfig::colored_1d_ymax_text,
                &BifurcationDiagramConfig::colored_1d_custom_y) };
            hc.popup_extras = [&bdact, &cb, c1d_busy, &vrt, &model, &hc]() {
                draw_export_menu_item(c1d_busy, cb, [&bdact](const std::string& p) {
                    data_export::export_bif1d(bdact.result, p);
                });
                draw_view_range_menu(vrt, hc.x_axis, hc.y_axis, hc.swap_axes, &model);
            };

            // Тот же lo/hi/reverse-разбор, что и у классического scatter'а
            // ниже (continuation хранит снапшот в result, иначе — из текстов).
            double lo = (bdact.continuation && bdact.result.param_hi != bdact.result.param_lo)
                        ? bdact.result.param_lo : parse_ratio_or(bdact.param_lo_text, 0.0);
            double hi = (bdact.continuation && bdact.result.param_hi != bdact.result.param_lo)
                        ? bdact.result.param_hi : parse_ratio_or(bdact.param_hi_text, 1.0);
            bool rev = bdact.result.continuation_reverse;
            double x0 = rev ? hi : lo;
            double x1 = rev ? lo : hi;

            hc.cell_regime = regime_cell_label(bdact.result.flags, 0);   // флаг на колонку
            hc.cell_not_computed = cancelled_cell_mask(bdact.result.flags, 0);
            ImVec2 avail = ImGui::GetContentRegionAvail();
            ImVec2 origin = ImGui::GetCursorScreenPos();
            hc.render(renderer, origin, avail,
                      /*owner_id*/ c1d_oid, bdact.colored_1d_cache_gen,
                      npts, B,
                      bdact.colored_1d_cache.data(),
                      x0, x1,
                      ylo, yhi,
                      bdact.colored_1d_cache_vmin, bdact.colored_1d_cache_vmax,
                      fit);
            handle_view_range_keys(vrt, hc.x_axis, hc.y_axis, plot_window_active(),
                               hc.swap_axes, &model);
            ImGui::PopID();
        }
        return;
    }

    // Имеется ли хотя бы одна БД этого окна с готовыми данными?
    bool any_data = false;
    for (int idx : win.members) {
        if (idx < 0 || idx >= (int)s.diagrams.size()) continue;
        const auto& bd = s.diagrams[idx];
        if (bd.last_run_ok && !bd.result.bifurcation_points.empty()) { any_data = true; break; }
    }
    if (!any_data) {
        ImGui::TextDisabled("No data yet. Press Run.");
        return;
    }

    // Подписи осей + X-fit диапазон (см. configure_sweep_x_axis). Заодно
    // собираем writable_var по членам — он нужен для Y-подписи ниже.
    int shared_var_idx = -2;   // -2 init, -1 combination, [0,N) — single var
    bool var_idx_mixed = false;  // отдельный флаг — нельзя реюзать -1 (теперь это combination)
    for (int idx : win.members) {
        if (idx < 0 || idx >= (int)s.diagrams.size()) continue;
        const auto& bd = s.diagrams[idx];
        if (!bd.last_run_ok) continue;
        if (shared_var_idx == -2) shared_var_idx = bd.writable_var;
        else if (shared_var_idx != bd.writable_var) var_idx_mixed = true;
    }
    configure_sweep_x_axis_from(view, win.members, s.diagrams, s.params, s.vars);
    // Y-label: combination (-1) -> "x0+pi*x1+e*x2"; single var -> имя переменной;
    // mixed / нет данных -> generic "X".
    if (var_idx_mixed || shared_var_idx == -2) {
        view.y_axis.name = "X";
    } else if (shared_var_idx == -1) {
        // Комбинация — общая подпись combo_var_label. Раньше формула была
        // выписана здесь ТРЕТЬЕЙ копией и печаталась без пробелов
        // ("x+pi*y+e*z"); теперь подпись оси совпадает с пунктом комбо
        // ("x + pi*y + e*z"), из которого пользователь эту комбинацию и выбрал.
        view.y_axis.name = s.vars.empty() ? std::string("X") : combo_var_label(s.vars);
    } else if (shared_var_idx >= 0 && shared_var_idx < (int)s.vars.size()) {
        view.y_axis.name = s.vars[shared_var_idx];
    } else {
        view.y_axis.name = "X";
    }

    if (point_cache.size() != win.members.size()) {
        point_cache.resize(win.members.size());
        view.series_generation = -1;
    }
    // Узлы сетки перезаполняются каждый кадр: данные могли пересчитаться.
    view.snap_x_nodes      = nullptr;
    view.snap_x_node_count = 0;

    std::vector<PlotSeriesInput> series_in;
    std::vector<bool> init_vis;
    std::vector<bool> glob_vis;
    series_in.reserve(win.members.size());
    init_vis.reserve(win.members.size());
    glob_vis.reserve(win.members.size());

    bool any_fit = false;
    int  data_gen = 0;

    // Сетка снапа фокусной (первой посчитанной) диаграммы окна — заполняется
    // в цикле ниже теми же lo/hi/npts, по которым строятся точки.
    double snap_lo_focus = 0.0, snap_hi_focus = 0.0;
    int    snap_n_focus  = 0;

    for (size_t mi = 0; mi < win.members.size(); ++mi) {
        int idx = win.members[mi];
        auto& cache = point_cache[mi];
        if (idx < 0 || idx >= (int)s.diagrams.size()) {
            if (!cache.points.empty()) view.series_generation = -1;
            cache = {};
            continue;
        }
        BifurcationDiagramConfig& bd = s.diagrams[idx];

        if (bd.last_run_ok && !bd.result.bifurcation_points.empty()) {
            // Диапазон прогона (run_bifurcation_1d), не текстовые поля: их правка до Run
            // не должна переносить посчитанные точки на другую сетку.
            const double lo = bd.result.param_lo, hi = bd.result.param_hi;
            bool rev = bd.result.continuation_reverse;
            int npts = bd.result.n_pts;
            // Сетка снапа — ровно та, по которой строятся точки ниже. Раньше
            // она бралась из bd.result.param_lo/hi, а классический (не
            // continuation) прогон их не заполняет: снап уходил на дефолты
            // структуры, [0, 1], и курсор садился на узлы чужой сетки.
            if (snap_n_focus == 0) {
                snap_lo_focus = lo; snap_hi_focus = hi; snap_n_focus = npts;
                set_snap_nodes(view, win.id, npts, lo, hi, bd.log_scale, rev, bd.continuation);
            }
            if (cache.update(bd, {npts, npts, lo, hi, bd.log_scale, rev, false}, /*finite_only*/ false))
                view.series_generation = -1;
        } else if (!cache.points.empty()) {
            cache = {};
            view.series_generation = -1;
        }

        PlotSeriesInput si;
        si.points   = cache.points.data();
        si.n_points = (int)(cache.points.size() / 2);
        si.sorted_x = cache.sorted_x;
        si.color    = ic_base_color((int)mi);
        // α в custom-режиме — через альфу цвета серии (GL-путь её блендит),
        // как в Custom line style у Phase2D/TimeDomain.
        if (bd.custom_point_style) si.color.w = bd.point_alpha;
        si.label    = bd.label;
        series_in.push_back(si);
        init_vis.push_back(true);
        glob_vis.push_back(true);   // membership in this window IS the visibility gate

        // data_gen накапливает per-BD generation + toggle inter_peaks
        // (как было в одно-БД версии — чтобы тоггл триггерил перерисовку VBO).
        data_gen = data_gen * 31 + bd.data_generation * 2 + (bd.plot_inter_peaks ? 1 : 0);
        if (bd.fit_request) { any_fit = true; bd.fit_request = false; }
    }

    // Right-click "Export data..." for the bifurcation 1D line plot. The
    // submenu lists every diagram in the session that has a finished run
    // (not just this window's members — export isn't scoped to a window).
    // Ctrl+T: по X идёт свип, по Y — значение переменной, входа в расчёте у
    // него нет, поэтому Y-пара остаётся нулевой. Целей столько же, сколько
    // диаграмм в окне; первая (она же фокусная — по ней берутся snap-сетка и
    // стиль точек) достаётся Ctrl+T, все — Ctrl+Shift+T.
    std::vector<ViewRangeTarget> vrt;
    for (int idx : win.members)
        if (idx >= 0 && idx < (int)s.diagrams.size())
            vrt.push_back(vr_target(s.diagrams, idx,
                &BifurcationDiagramConfig::param_lo_text, &BifurcationDiagramConfig::param_hi_text));

    view.popup_extras = [&s, &cb, &vrt, &model, &view]() {
        draw_export_submenu("bd", (int)s.diagrams.size(),
            [&s](int i) { return s.diagrams[i].label; },
            [&s](int i) { return s.diagrams[i].last_run_ok; },
            [&s](int i) { return s.in_flight && i == s.running_diagram_index; },
            [&s](int i, const std::string& p) { data_export::export_bif1d(s.diagrams[i].result, p); },
            cb);
        draw_view_range_menu(vrt, view.x_axis, view.y_axis, /*swapped*/ false, &model);
    };

    // Snap X к узлам фокусной БД — по той же сетке, что и её точки (см. выше).
    apply_snap_x(view, snap_lo_focus, snap_hi_focus, snap_n_focus);

    // Маркер/размер точек — свойства вида (одни на окно): берём у фокусного
    // члена, тулбар выше держит остальных членов синхронно.
    {
        const int aidx = win.members.empty() ? -1 : win.members[0];
        if (aidx >= 0 && aidx < (int)s.diagrams.size())
            apply_point_style(view, s.diagrams[aidx]);
    }

    ImVec2 avail = ImGui::GetContentRegionAvail();
    ImVec2 origin = ImGui::GetCursorScreenPos();

    view.render(renderer, origin, avail, /*owner_id*/ 0xBE0F1D, data_gen,
                series_in, init_vis, glob_vis, any_fit);
    handle_view_range_keys(vrt, view.x_axis, view.y_axis, plot_window_active(), /*swapped*/ false, &model);
}
}
