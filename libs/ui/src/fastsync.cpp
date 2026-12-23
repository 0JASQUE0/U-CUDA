#include "gui_common.h"
#include "gui_inputs.h"
#include "gui_integration.h"
#include "gui_fields.h"
#include "gui_plot.h"
#include "tab_fastsync.h"
using namespace ucuda::ui_detail;

// Методы (= вкладки): 0 PID_TRS, 1 GN_observer, 2 BFN_vecK, 3 TRS_Riccati.
static constexpr int kTrsMethods = 4;
static const char* const kTrsName[kTrsMethods] = { "PID_TRS", "GN_observer", "BFN_vecK", "TRS_Riccati" };

static int fs_method_of(const FastSyncConfig& c) {
    return (c.run_method >= 0 && c.run_method < kTrsMethods) ? c.run_method : 0;
}

namespace ucuda::ui_detail {
// Режим истории ошибки: щелчок ЛКМ без сдвига (без Ctrl/Shift) по полю [pmin, pmax] выбирает
// ближайшую к курсору точку траектории не дальше 15 px; proj(i, out) — экранная позиция точки i,
// false — точку не видно. -1 — выбора в этом кадре нет. Сдвиг мыши — по-прежнему пан/вращение.
static int fs_pick_point(unsigned oid, ImVec2 pmin, ImVec2 pmax, int n,
                         const std::function<bool(int, ImVec2&)>& proj) {
    static std::map<unsigned, ImVec2> press;
    ImGuiIO& io = ImGui::GetIO();
    const bool inside = ImGui::IsMouseHoveringRect(pmin, pmax)
                     && ImGui::IsWindowHovered(ImGuiHoveredFlags_AllowWhenBlockedByActiveItem);
    if (inside && ImGui::IsMouseClicked(ImGuiMouseButton_Left) && !io.KeyCtrl && !io.KeyShift && !io.KeyAlt)
        press[oid] = io.MousePos;
    auto it = press.find(oid);
    if (it == press.end() || !ImGui::IsMouseReleased(ImGuiMouseButton_Left)) return -1;
    const ImVec2 p0 = it->second;
    press.erase(it);
    const float dx = io.MousePos.x - p0.x, dy = io.MousePos.y - p0.y;
    if (dx * dx + dy * dy > 9.0f || !ImGui::IsMouseHoveringRect(pmin, pmax)) return -1;
    int best = -1;
    float best_d2 = 15.0f * 15.0f;
    ImVec2 q;
    for (int i = 0; i < n; ++i) {
        if (!proj(i, q)) continue;
        const float ex = q.x - io.MousePos.x, ey = q.y - io.MousePos.y;
        const float d2 = ex * ex + ey * ey;
        if (d2 < best_d2) { best_d2 = d2; best = i; }
    }
    return best;
}

// Маркер выбранной точки: кольцо с тёмной обводкой, в пределах поля.
static void fs_draw_point_marker(ImVec2 p, ImVec2 pmin, ImVec2 pmax) {
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->PushClipRect(pmin, pmax, true);
    dl->AddCircle(p, 7.0f, IM_COL32(0, 0, 0, 230), 20, 4.0f);
    dl->AddCircle(p, 7.0f, IM_COL32(255, 255, 255, 255), 20, 2.0f);
    dl->AddCircleFilled(p, 2.0f, IM_COL32(255, 255, 255, 255));
    dl->PopClipRect();
}

static bool fs_trace_available(const FastSyncConfig& c) {
    return !c.result.ok || (c.result.precision_output.csv.empty()
        ? c.numeric_precision == "double" : c.numeric_precision == c.result.precision_output.mode);
}

// Новая выбранная точка: история ставится в очередь (сессия может быть занята).
static void fs_select_trace_point(FastSyncConfig& c, int point) {
    if (point < 0) return;
    c.trace_point = point;
    c.trace = FastSyncTrace{};
    c.trace.point = point;
    c.trace_generation++;
    c.trace_pending = true;
}

// График одного конфига ci в окне win_id. Виды и кэши — по (окно, конфиг): один и тот же
// конфиг может лежать в нескольких окнах со своим зумом.
static void draw_fastsync_plot_cfg(AppModel& model, const GuiCallbacks& cb, const int ci, const int win_id,
                                   PlotRenderer& rend) {
    FastSyncAnalysisSession& s = model.fastsync_session;
    if (ci < 0 || ci >= (int)s.configs.size()) {
        ImGui::TextDisabled("No preset in this window. Pick one in \"Members...\".");
        return;
    }
    FastSyncConfig& c = s.configs[(size_t)ci];

    const unsigned base_oid = 0x5F50000u + (unsigned)win_id * 4096u + (unsigned)ci;
    PlotRenderer* renderer = &rend;
    auto& hm_map = ui_resource<std::map<unsigned, std::unique_ptr<HeatmapView>>, 11>();
    auto& traj_map = ui_resource<std::map<unsigned, std::unique_ptr<Plot2DView>>, 12>();
    static int seen_epoch = 0;
    if (session_reloaded(model, AppModel::AppMode::FastSync, seen_epoch)) {
        invalidate_views(hm_map);
        invalidate_views(traj_map);
    }

    // Visualization toolbar — общая реализация (draw_heatmap_toolbar). Цветовая шкала
    // FastSync держится в HeatmapView даже в mode 0 (colored trajectory, где хитмапы нет),
    // чтобы тулбар совпадал с остальными вкладками до последнего виджета; персистентность
    // при этом в config'е (он уходит в сессию), поэтому синхронизируем в обе стороны.
    auto& hv_slot = hm_map[base_oid];
    if (!hv_slot) hv_slot = std::make_unique<HeatmapView>();
    HeatmapView& hv = *hv_slot;

    c.colormap_idx = colormap_id_or(c.colormap_idx, kColormapTurbo);
    hv.colormap         = (HeatmapColormap)c.colormap_idx;   // config → view
    hv.autoscale        = c.autoscale_color;
    hv.manual_vmin_text = c.c_min_text;
    hv.manual_vmax_text = c.c_max_text;
    // swap_axes — вид окна (PlotWindowPrefs): карта берёт его в render(), конфиг только отражает.
    {
        HeatmapToolbarOpts topts;
        topts.persist_colormap = [&](int cm) { c.colormap_idx = cm; };
        // Swap axes осмыслен только в grid-режиме (там оси — две IC).
        topts.show_swap = (c.mode != 0);
        if (c.mode == 0) {
            // Толщина/α для colored trajectory. Выбор Display X/Y живёт в
            // Controls-панели рядом с прочими compute-параметрами.
            topts.extras_tail = [&]() {
                ImGui::SameLine(); item_w(120);
                slider_float_typed("Line width", &c.line_width, 0.1f, 12.0f, "%.2f");
                ImGui::SameLine(); item_w(120);
                slider_float_typed("Alpha", &c.alpha, 0.0f, 1.0f, "%.2f");
            };
        }
        draw_heatmap_toolbar(hv, topts);
    }
    c.autoscale_color = hv.autoscale;              // view → config
    c.c_min_text      = hv.manual_vmin_text;
    c.c_max_text      = hv.manual_vmax_text;
    c.swap_axes       = plot_window_prefs_current().swap_axes;

    if (!c.last_run_ok) {
        ImGui::TextDisabled("No data yet. Press Run.");
        return;
    }
    // Результат посчитан в другом режиме (переключили On Attractor <-> On Grid после Run):
    // рисовать нечего — траектории у сетки нет, карты у траектории нет. Раньше сетка
    // рисовалась пустой картой по старой траектории, а траектория (2D/3D) — «No trajectory data».
    if (c.result.mode != c.mode) {
        ImGui::TextDisabled("No data for this mode yet. Press Run.");
        return;
    }

    bool fit = c.fit_request;
    if (fit) c.fit_request = false;
    ImVec2 avail  = ImGui::GetContentRegionAvail();
    ImVec2 origin = ImGui::GetCursorScreenPos();

    auto var_name = [&](int idx) -> std::string {
        if (idx >= 0 && idx < (int)s.vars.size()) return s.vars[idx];
        return std::string("x");
    };

    // cmin/cmax: при autoscale берём диапазон актуальных значений из result. Введённый
    // вручную vmin > vmax — это сигнал «перевернуть колормапу», а не ошибка: сортируем
    // диапазон и взводим invert_cmap, чтобы mode-0 (colored trajectory) отзеркалил
    // соответствие value→цвет. Heatmap-режим берёт user-typed как раньше — HeatmapView
    // сам защищается от обратного диапазона.
    double cmin_user, cmax_user;
    if (c.autoscale_color) {
        cmin_user = c.result.min_val;
        cmax_user = c.result.max_val;
        if (!(cmax_user > cmin_user)) cmax_user = cmin_user + 1.0;
    } else {
        cmin_user = parse_ratio_or(c.c_min_text, -12.0);
        cmax_user = parse_ratio_or(c.c_max_text,   0.0);
    }
    bool invert_cmap = (!c.autoscale_color) && (cmin_user > cmax_user);
    double cmin = std::min(cmin_user, cmax_user);
    double cmax = std::max(cmin_user, cmax_user);
    if (!(cmax > cmin)) cmax = cmin + 1.0;
    HeatmapColormap cmap = (HeatmapColormap)colormap_id_or(c.colormap_idx, kColormapTurbo);

    if (c.mode == 0) {
        // Colored trajectory + manual colorbar справа.
        const int nX = c.result.amountOfX_traj;
        if (nX <= 0 || c.result.n_pts_traj <= 0) {
            ImGui::TextDisabled("No trajectory data.");
            return;
        }
        int vx = (c.axis_x_var >= 0 && c.axis_x_var < nX) ? c.axis_x_var : 0;
        int vy = (c.axis_y_var >= 0 && c.axis_y_var < nX) ? c.axis_y_var : (nX > 1 ? 1 : 0);

        // Резервируем место справа под colorbar. Тики и ширина считаются теми
        // же общими хелперами, что у HeatmapView — раньше здесь была своя
        // копия с 5 равноотстоящими тиками и продублированными константами.
        const std::vector<ColorbarTick> cb_ticks =
            colorbar_ticks((float)cmin, (float)cmax, /*n_discrete*/ 0);
        // Колорбар скрыт в меню графика (Show → Colorbar): место под него не держим.
        const bool show_cb = plot_window_prefs_current().colorbar;
        const float cb_total = show_cb ? colorbar_total_width(cb_ticks) : 0.0f;

        ImVec2 plot_avail(std::max(64.0f, avail.x - cb_total), avail.y);
        // Колорбар справа от плота — в «Copy image» он должен попасть вместе с ним.
        const float shot_extra = std::max(0.0f, avail.x - plot_avail.x);

        const bool fs_busy = s.in_flight &&
                             ci == s.running_config_index;

        if (c.plot_3d && nX >= 3) {
            // 3D: та же окраска по ошибке синхронизации, но в GL (draw_line_3d_cmap): цвет
            // интерполируется вдоль сегмента, глубина — depth test, а не сортировка сегментов.
            auto& traj3d_map = ui_resource<std::map<unsigned, std::unique_ptr<Plot3DView>>, 3008>();
            static int seen_epoch_3d = 0;
            if (session_reloaded(model, AppModel::AppMode::FastSync, seen_epoch_3d))
                invalidate_views(traj3d_map);
            int vz =(c.axis_z_var >= 0 && c.axis_z_var < nX) ? c.axis_z_var : 2;
            auto& slot3 = traj3d_map[base_oid];
            if (!slot3) {
                slot3 = std::make_unique<Plot3DView>();
                slot3->show_legend = false;
            }
            Plot3DView& v3 = *slot3;
            v3.x_name = var_name(vx);
            v3.y_name = var_name(vy);
            v3.z_name = var_name(vz);
            v3.line_thickness_px = c.line_width;
            v3.screenshot_extra_right = shot_extra;
            v3.external_colorbar = true;

            // Смена осей — новый bbox: перезаливка (токен) и автоподгонка.
            auto& last_axes3 = ui_resource<std::map<unsigned, int>, 3009>();
            const int axes_key = (vx * 64 + vy) * 64 + vz;
            auto it3 = last_axes3.find(base_oid);
            if (it3 == last_axes3.end() || it3->second != axes_key) {
                v3.view_valid = false;
                last_axes3[base_oid] = axes_key;
            }

            const int n_in = c.result.n_pts_traj;
            auto key = std::make_tuple(seen_epoch, base_oid, c.data_generation, c.result.traj_full.data(),
                                       n_in, nX, vx, vy, vz);
            struct Trajectory3D { std::vector<float> xyz, values; };
            static std::map<unsigned, PlotDataCache<decltype(key), Trajectory3D>> caches3;
            auto& cache = caches3[base_oid];
            if (cache.update(key, [&](Trajectory3D& data) {
                data.xyz.resize((size_t)n_in * 3);
                data.values.resize((size_t)n_in);
                for (int i = 0; i < n_in; ++i) {
                    const double* row = &c.result.traj_full[(size_t)i * nX];
                    data.xyz[3*i + 0] = (float)row[vx];
                    data.xyz[3*i + 1] = (float)row[vy];
                    data.xyz[3*i + 2] = (float)row[vz];
                    data.values[i] = (float)c.result.sync_error[i];
                }
            })) v3.series_generation = -1;

            std::vector<PlotSeriesInput3D> s3(1);
            s3[0].points       = cache.data.xyz.data();
            s3[0].n_points     = n_in;
            s3[0].color        = ImVec4(1, 1, 1, c.alpha);
            s3[0].label        = "trajectory";
            s3[0].values       = cache.data.values.data();
            s3[0].colormap     = (int)cmap;
            s3[0].cmin         = (float)cmin;
            s3[0].cmax         = (float)cmax;
            s3[0].cmap_reverse = invert_cmap;   // значения сырые, шкала переворачивается в шейдере
            std::vector<bool> vis(1, true);
            v3.popup_extras = [&c, &cb, fs_busy]() {
                draw_export_menu_item(fs_busy, cb, [&c](const std::string& p) {
                    data_export::export_fastsync(c.result, p);
                });
            };
            v3.render(*renderer, origin, plot_avail, (int)base_oid,
                      c.data_generation * 1000000 + axes_key, s3, vis, vis, fit);
            v3.popup_extras = nullptr;

            if (c.trace_mode && c.run_method != 1 && fs_trace_available(c)) {
                const ImVec2 pmin = v3.last_img_pos;
                const ImVec2 pmax(pmin.x + v3.last_img_size.x, pmin.y + v3.last_img_size.y);
                auto proj = [&](int i, ImVec2& out) {
                    const double* row = &c.result.traj_full[(size_t)i * nX];
                    float zc = 0.0f;
                    out = project_to_screen(v3.last_mvp, (float)row[vx], (float)row[vy], (float)row[vz],
                                            pmin, v3.last_img_size.x, v3.last_img_size.y, &zc);
                    return zc >= -1.0f && zc <= 1.0f;
                };
                fs_select_trace_point(c, fs_pick_point(base_oid, pmin, pmax, n_in, proj));
                ImVec2 q;
                if (c.trace_point >= 0 && c.trace_point < n_in && proj(c.trace_point, q))
                    fs_draw_point_marker(q, pmin, pmax);
            }

            if (show_cb)
            draw_colorbar(ImGui::GetWindowDrawList(),
                          ImVec2(v3.last_img_pos.x + v3.last_img_size.x + kColorbarGap,
                                 v3.last_img_pos.y),
                          v3.last_img_size.y, (float)cmin, (float)cmax, cmap,
                          /*reverse*/ invert_cmap, /*n_discrete*/ 0, cb_ticks);
            return;
        }

        auto& slot = traj_map[base_oid];
        if (!slot) {
            slot = std::make_unique<Plot2DView>();
            slot->points_mode  = false;
            slot->show_legend  = false;
            slot->imdraw_lines = true;
            slot->pad_x = true; slot->pad_y = true;
            // Это фазовый портрет (оси — переменные состояния), поэтому линий
            // x=0 / y=0 быть не должно — как в Phase 2D. Раньше здесь стоял
            // дефолт Plot2DView (true), и одна и та же по смыслу диаграмма
            // рисовалась в двух вкладках по-разному.
            slot->show_zero_x = false;
            slot->show_zero_y = false;
        }
        Plot2DView& v = *slot;
        v.x_axis.name = var_name(vx);
        v.y_axis.name = var_name(vy);
        v.line_thickness_px = c.line_width;
        v.screenshot_extra_right = shot_extra;
        v.external_colorbar = true;

        // Если поменялись axes — форсим (a) fit, чтобы view нашёл новый bbox;
        // (b) re-upload GPU-кэша точек, иначе series_cache_.bbox() даст старый
        // диапазон. Поэтому передаём генерационный токен, зависящий от (vx,vy).
        auto& last_axes = ui_resource<std::map<unsigned, std::pair<int,int>>, 3010>();
        auto it_ax = last_axes.find(base_oid);
        if (it_ax == last_axes.end() || it_ax->second.first != vx || it_ax->second.second != vy) {
            v.view_valid = false;     // force autofit
            last_axes[base_oid] = { vx, vy };
        }

        const int n_in = c.result.n_pts_traj;
        int vz = -1;
        for (int k = 0; k < nX; ++k) if (k != vx && k != vy) { vz = k; break; }
        auto key = std::make_tuple(seen_epoch, base_oid, c.data_generation, c.result.traj_full.data(), n_in, nX, vx, vy,
                                   invert_cmap, invert_cmap ? cmin + cmax : 0.0, c.invert_depth);
        struct Trajectory2D {
            std::vector<double> xy;
            std::vector<float> values;
            std::vector<int> order;
        };
        static std::map<unsigned, PlotDataCache<decltype(key), Trajectory2D>> caches2;
        auto& cache = caches2[base_oid];
        if (cache.update(key, [&](Trajectory2D& data) {
            data.xy.resize((size_t)n_in * 2);
            data.values.resize((size_t)n_in);
            for (int i = 0; i < n_in; ++i) {
                data.xy[2*i + 0] = (float)c.result.traj_full[(size_t)i * nX + (size_t)vx];
                data.xy[2*i + 1] = (float)c.result.traj_full[(size_t)i * nX + (size_t)vy];
                const double error = c.result.sync_error[i];
                data.values[i] = (float)(invert_cmap ? (cmin + cmax - error) : error);
            }

            // Draw segments far-to-near along the first axis outside the projection.
            data.order.clear();
            const int n_seg = n_in - 1;
            if (vz >= 0 && n_seg > 0) {
                data.order.resize(n_seg);
                std::vector<float> depth(n_seg);
                for (int k = 0; k < n_seg; ++k) {
                    data.order[k] = k;
                    float za = (float)c.result.traj_full[(size_t)k       * nX + (size_t)vz];
                    float zb = (float)c.result.traj_full[(size_t)(k + 1) * nX + (size_t)vz];
                    depth[k] = 0.5f * (za + zb);
                }
                std::sort(data.order.begin(), data.order.end(), [&](int a, int b) {
                    return c.invert_depth ? depth[a] > depth[b] : depth[a] < depth[b];
                });
            }
        })) v.series_generation = -1;

        std::vector<PlotSeriesInput> series_in(1);
        series_in[0].points   = cache.data.xy.data();
        series_in[0].n_points = n_in;
        series_in[0].color    = ImVec4(1, 1, 1, c.alpha);  // .w → alpha-multiplier на cmap_sample()
        series_in[0].label    = "trajectory";
        series_in[0].values   = cache.data.values.data();
        series_in[0].colormap = cmap;
        series_in[0].cmin     = (float)cmin;
        series_in[0].cmax     = (float)cmax;
        series_in[0].segment_order = cache.data.order.empty() ? nullptr : cache.data.order.data();
        std::vector<bool> vis(1, true);
        // Synthetic generation token: меняется при смене (data_generation, vx, vy),
        // чтобы Plot2DView::series_cache_ перезалил GPU-буфер → bbox()/autofit
        // подхватили новую X/Y проекцию.
        int gen_token = c.data_generation * 1000 + vx * 10 + vy;
        // Right-click popup получает дополнительный пункт "Invert depth axis"
        // через popup_extras callback. vz/var_name захватываются по значению.
        const int   vz_capture       = vz;
        const std::string vz_name    = (vz >= 0) ? var_name(vz) : std::string{};
        v.popup_extras = [vz_capture, vz_name, &c, &cb, fs_busy]() {
            if (vz_capture >= 0) {
                std::string lbl = "Invert depth axis (" + vz_name + ")";
                ImGui::MenuItem(lbl.c_str(), nullptr, &c.invert_depth);
            } else {
                ImGui::BeginDisabled();
                ImGui::MenuItem("Invert depth axis (2D system — N/A)", nullptr, false);
                ImGui::EndDisabled();
            }
            ImGui::Separator();
            draw_export_menu_item(fs_busy, cb, [&c](const std::string& p) {
                data_export::export_fastsync(c.result, p);
            });
        };
        v.render(*renderer, origin, plot_avail,
                 /*owner_id*/ (int)base_oid, gen_token,
                 series_in, vis, vis, fit);
        v.popup_extras = nullptr; // не утечь callback в другой кадр

        if (c.trace_mode && c.run_method != 1 && fs_trace_available(c)) {
            auto proj = [&](int i, ImVec2& out) {
                const double* row = &c.result.traj_full[(size_t)i * nX];
                out = v.data_to_screen(row[vx], row[vy]);
                return true;
            };
            fs_select_trace_point(c, fs_pick_point(base_oid, v.last_plot_min, v.last_plot_max, n_in, proj));
            ImVec2 q;
            if (c.trace_point >= 0 && c.trace_point < n_in && proj(c.trace_point, q))
                fs_draw_point_marker(q, v.last_plot_min, v.last_plot_max);
        }

        // Colorbar справа — общая реализация (draw_colorbar). Марджины плота обязаны
        // совпадать с Plot2DView (он рисует внутри plot_avail): продублированные здесь
        // тремя числами, они разъезжались при любой правке лэйаута, поэтому берутся из
        // plot_2d_margins() — один источник истины.
        // Берём марджины, которыми render отработал ЭТИМ кадром: левый теперь
        // зависит от длины подписей оси Y, и пересчитать его здесь заново
        // значило бы разъехаться с плотом на кадр после каждого зума.
        const float margin_left   = v.last_margin_left;
        const float margin_top    = v.last_margin_top;
        const float margin_right  = v.last_margin_right;
        const float margin_bottom = v.last_margin_bottom;
        const float plot_w = std::max(64.0f, plot_avail.x - margin_left - margin_right);
        const float plot_h = std::max(64.0f, plot_avail.y - margin_top  - margin_bottom);
        if (show_cb)
        draw_colorbar(ImGui::GetWindowDrawList(),
                      ImVec2(origin.x + margin_left + plot_w + kColorbarGap,
                             origin.y + margin_top),
                      plot_h, (float)cmin, (float)cmax, cmap,
                      /*reverse*/ invert_cmap, /*n_discrete*/ 0, cb_ticks);
    }
    else {
        // Heatmap. `hv` — тот же view, на котором выше стоял тулбар; здесь
        // только доопределяем численный диапазон (cmin/cmax уже отсортированы
        // выше, HeatmapView обратный диапазон не ждёт) и подписи осей.
        HeatmapView& h = hv;
        h.manual_vmin = (float)cmin;
        h.manual_vmax = (float)cmax;
        h.x_axis.name = var_name(c.result.axis_x_var) + "(0)";
        h.y_axis.name = var_name(c.result.axis_y_var) + "(0)";
        const bool fs_busy = s.in_flight &&
                             ci == s.running_config_index;
        // Ctrl+T: обе оси карты — сетка начальных условий (см. Basins).
        const std::vector<ViewRangeTarget> vrt = {
            vr_target(s.configs, ci,
                      &FastSyncConfig::axis_x_lo_text, &FastSyncConfig::axis_x_hi_text,
                      &FastSyncConfig::axis_y_lo_text, &FastSyncConfig::axis_y_hi_text) };
        h.popup_extras = [&c, &cb, fs_busy, &vrt, &model, &h]() {
            draw_export_menu_item(fs_busy, cb, [&c](const std::string& p) {
                data_export::export_fastsync(c.result, p);
            });
            draw_view_range_menu(vrt, h.x_axis, h.y_axis, h.swap_axes, &model);
        };
        h.render(*renderer, origin, avail,
                 /*owner_id*/ (int)base_oid, c.data_generation,
                 c.result.n_pts_grid, c.result.n_pts_grid,
                 c.result.heatmap.data(),
                 c.result.axis_x_lo, c.result.axis_x_hi,
                 c.result.axis_y_lo, c.result.axis_y_hi,
                 c.result.min_val, c.result.max_val,
                 fit);
        handle_view_range_keys(vrt, h.x_axis, h.y_axis, plot_window_active(),
                               h.swap_axes, &model);
    }
}
}


// ---------------------------------------------------------------------------
// Окна графиков — как в Parametric: тип окна — вкладка (метод), Members — её
// подвкладка (пресет). Список окон один на режим и виден в панели каждой вкладки.
namespace ucuda::ui_detail {
static std::string fs_window_auto_label(const FastSyncAnalysisSession& s, const FastSyncPlotWindow& w) {
    std::string l = kTrsName[(w.method >= 0 && w.method < kTrsMethods) ? w.method : 0];
    if (!w.members.empty() && w.members[0] >= 0 && w.members[0] < (int)s.configs.size())
        l += ": " + s.configs[(size_t)w.members[0]].label;
    return l;
}

static void draw_fs_members_list(AppModel& model, FastSyncPlotWindow& win) {
    const FastSyncAnalysisSession& s = model.fastsync_session;
    bool any = false;
    for (int ci = 0; ci < (int)s.configs.size(); ++ci) {
        if (fs_method_of(s.configs[(size_t)ci]) != win.method) continue;
        any = true;
        const bool sel = !win.members.empty() && win.members[0] == ci;
        const std::string lbl = s.configs[(size_t)ci].label + "##fsmem" + std::to_string(ci);
        if (ImGui::RadioButton(lbl.c_str(), sel)) {
            win.members.assign(1, ci);
            model.fastsync_plot_windows_dirty = true;
        }
    }
    if (!any) ImGui::TextDisabled("(no %s presets)", kTrsName[win.method]);
}

// Тип окна = вкладка. Смена типа очищает members: подвкладки другой вкладки не подходят.
static void draw_fs_type_combo(AppModel& model, FastSyncPlotWindow& win, const char* id, float w) {
    int t = (win.method >= 0 && win.method < kTrsMethods) ? win.method : 0;
    item_w(w, combo_items_need(kTrsName, kTrsMethods));
    if (ImGui::Combo(id, &t, kTrsName, kTrsMethods) && t != win.method) {
        win.method = t;
        win.members.clear();
        model.fastsync_plot_windows_dirty = true;
    }
}

static void draw_fs_window_menu(AppModel& model, FastSyncPlotWindow& win) {
    ucuda::ui_detail::block_separator("Window");
    item_w(ImGui::GetFontSize() * 12.0f);
    if (InputTextStr("Label##fswlabel_m", win.label)) {
        win.label_is_manual = !win.label.empty();   // пусто — снова «вкладка: подвкладка»
        model.fastsync_plot_windows_dirty = true;
    }
    draw_fs_type_combo(model, win, "Type##fswtype_m", ImGui::GetFontSize() * 12.0f);
    ucuda::ui_detail::block_separator("Members");
    draw_fs_members_list(model, win);
}

// Раздел «Plot windows» в панели вкладки method: все окна режима; Add window — окно
// этой вкладки с её активной подвкладкой.
static void draw_fs_plot_windows_manager(AppModel& model, const int method, const int active_cfg) {
    ImGui::Separator();
    ucuda::ui_detail::block_separator("Plot windows");
    int win_to_remove = -1;
    for (int i = 0; i < (int)model.fastsync_plot_windows.size(); ++i) {
        FastSyncPlotWindow& win = model.fastsync_plot_windows[(size_t)i];
        ImGui::PushID(win.id);
        item_w(220);
        if (InputTextStr("##fswlabel", win.label)) {
            win.label_is_manual = !win.label.empty();
            model.fastsync_plot_windows_dirty = true;
        }
        ImGui::SameLine();
        draw_fs_type_combo(model, win, "##fswtype", 130);
        ImGui::SameLine();
        if (ImGui::Button("Members...")) ImGui::OpenPopup("edit_fs_window_members");
        if (ImGui::BeginPopup("edit_fs_window_members")) {
            draw_fs_members_list(model, win);
            ImGui::EndPopup();
        }
        ImGui::SameLine();
        if (ImGui::SmallButton("X")) win_to_remove = i;
        ImGui::PopID();
    }
    if (win_to_remove >= 0) model.remove_fastsync_plot_window(win_to_remove);
    if (ImGui::Button("Add window")) {
        const auto& cs = model.fastsync_session.configs;
        std::vector<int> m;
        if (active_cfg >= 0 && active_cfg < (int)cs.size() && fs_method_of(cs[(size_t)active_cfg]) == method)
            m.push_back(active_cfg);
        model.add_fastsync_plot_window(method, m);
    }
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("New %s window with the preset open in this panel.", kTrsName[method]);
    ImGui::SameLine();
    if (ImGui::Button("Reset windows layout")) model.fastsync_layout_generation++;
}

// Окна «Error per iteration»: по одному на конфиг с включённым режимом истории (не GN).
// По X — время внутри окна синхронизации, по Y — ||Xm − Xs|| (лог-ось); на итерацию две
// кривые: прямой проход сплошной (0 → window), обратный пунктиром (window → 0).
// Счётчик итераций выбирает k; «Show 1..k» — все итерации до k, иначе только k-я.
// У TRS_Riccati «Show V» добавляет V = eᵀP⁻¹e тем же цветом, тонкой линией с точками.
static void draw_fastsync_trace_windows(AppModel& model, const GuiCallbacks& cb) {
    FastSyncAnalysisSession& s = model.fastsync_session;
    auto& renderers = ui_resource<std::map<int, std::unique_ptr<PlotRenderer>>, 3031>();
    auto& views     = ui_resource<std::map<int, std::unique_ptr<Plot2DView>>, 3032>();
    struct TraceSeries { int gen = -1, k0 = -1, k1 = -1; bool v = false; std::vector<std::vector<double>> pts; };
    auto& series_cache = ui_resource<std::map<int, TraceSeries>, 3033>();

    for (int ci = 0; ci < (int)s.configs.size(); ++ci) {
        FastSyncConfig& c = s.configs[(size_t)ci];
        if (!c.trace_mode || c.run_method == 1 || c.mode != 0 || !fs_trace_available(c)) continue;

        const std::string title = "Error per iteration: " + c.label + "###fs_trace_" + std::to_string(ci);
        ImGui::SetNextWindowPos(ImVec2(120.0f + 30.0f * (float)(ci % 5), 120.0f + 30.0f * (float)(ci % 5)),
                                ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize(ImVec2(760, 520), ImGuiCond_FirstUseEver);
        bool open = true;
        if (ImGui::Begin(title.c_str(), &open)) {
            ImGui::PushID(ci);
            const FastSyncTrace& tr = c.trace;
            const bool busy = s.in_flight && s.running_trace && s.running_config_index == ci;
            const int nX = c.result.amountOfX_traj;

            if (c.trace_point < 0) {
                ImGui::TextDisabled("Click a point of the coloured trajectory (2D or 3D plot).");
            } else {
                // Точка: номер, время от начала траектории (после транзиента) и состояние.
                const int pre = std::max(1, parse_int_or(c.pre_scaller_text, 1));
                std::string where = "Point #" + std::to_string(c.trace_point);
                if (c.last_run_ok && c.result.mode == 0 && c.trace_point < c.result.n_pts_traj && nX > 0) {
                    char buf[64];
                    std::snprintf(buf, sizeof(buf), "   t = %.6g   (", (double)c.trace_point * pre * c.result.snapshot.h);
                    where += buf;
                    for (int j = 0; j < nX; ++j) {
                        std::snprintf(buf, sizeof(buf), "%s%s = %.6g", j ? ", " : "",
                                      j < (int)s.vars.size() ? s.vars[(size_t)j].c_str() : "x",
                                      c.result.traj_full[(size_t)c.trace_point * nX + j]);
                        where += buf;
                    }
                    where += ")";
                    if (c.trace_point < (int)c.result.sync_error.size()) {
                        std::snprintf(buf, sizeof(buf), "   map value = %.6g", c.result.sync_error[(size_t)c.trace_point]);
                        where += buf;
                    }
                }
                ImGui::TextUnformatted(where.c_str());
            }

            // Счётчик итераций.
            const int cycles = tr.cycles > 0 ? tr.cycles : std::max(1, parse_int_or(c.iter_of_synchr_text, 100));
            int k = (c.trace_iter <= 0 || c.trace_iter > cycles) ? cycles : c.trace_iter;
            item_w(140);
            if (ImGui::InputInt("Iteration##fs_trace_iter", &k, 1, 10)) c.trace_iter = std::clamp(k, 1, cycles);
            k = std::clamp(k, 1, cycles);
            ImGui::SameLine(); ImGui::Text("of %d", cycles);
            ImGui::SameLine();
            if (ImGui::Button("First##fs_trace_first")) c.trace_iter = 1;
            ImGui::SameLine();
            if (ImGui::Button("Last##fs_trace_last")) c.trace_iter = 0;
            ImGui::SameLine();
            ImGui::Checkbox("Show 1..k##fs_trace_cum", &c.trace_cumulative);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("On: iterations 1..k (colour runs from the first to the last).\nOff: iteration k only.");
            const bool has_v = tr.v.size() == tr.err.size() && !tr.v.empty();
            if (has_v) {
                ImGui::SameLine();
                ImGui::Checkbox("Show V##fs_trace_v", &c.trace_show_v);
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("V = e^T P^-1 e over all variables: the error in units of the\n"
                                      "Riccati covariance P. The Kalman filter decreases V on every\n"
                                      "step (linear approximation), while ||e|| may rise for a while.");
            }
            const bool show_v = has_v && c.trace_show_v;
            k = (c.trace_iter <= 0 || c.trace_iter > cycles) ? cycles : c.trace_iter;

            if (busy) {
                const float p = s.progress_token ? s.progress_token->load() : 0.0f;
                ImGui::Text("Computing the error history... %.0f%%", 100.0f * p);
            } else if (c.trace_pending) {
                ImGui::TextDisabled(c.last_run_ok ? "Waiting for the running job..." : "Press Run first.");
            } else if (!tr.error.empty()) {
                ImGui::TextColored(readable_text(ImVec4(1.0f, 0.45f, 0.35f, 1.0f)), "%s", tr.error.c_str());
            }

            const bool have = tr.ok && tr.lw > 1 && tr.cycles > 0
                           && tr.err.size() >= (size_t)2 * tr.cycles * tr.lw && tr.point == c.trace_point;
            if (have) {
                const int k1 = std::min(k, tr.cycles);
                const int k0 = c.trace_cumulative ? 1 : k1;
                TraceSeries& ts = series_cache[ci];
                const bool rebuilt = ts.gen != c.trace_generation || ts.k0 != k0 || ts.k1 != k1 || ts.v != show_v;
                const int n_src = show_v ? 2 : 1;           // 0 — ||e||, 1 — V
                if (rebuilt) {
                    ts.gen = c.trace_generation; ts.k0 = k0; ts.k1 = k1; ts.v = show_v;
                    ts.pts.assign((size_t)2 * n_src * (k1 - k0 + 1), {});
                    for (int src = 0; src < n_src; ++src)
                    for (int m = k0; m <= k1; ++m)
                        for (int dir = 0; dir < 2; ++dir) {
                            std::vector<double>& p = ts.pts[(size_t)src * 2 * (k1 - k0 + 1) + (size_t)2 * (m - k0) + dir];
                            p.resize((size_t)2 * tr.lw);
                            const std::vector<double>& srcv = src == 0 ? tr.err : tr.v;
                            const double* e = &srcv[(size_t)(2 * (m - 1) + dir) * tr.lw];
                            for (int q = 0; q < tr.lw; ++q) {
                                // Обратный проход идёт по времени окна от window к 0.
                                const int i = dir == 0 ? q : tr.lw - 1 - q;
                                p[(size_t)2 * q]     = (double)i * tr.h;
                                // inf (разлёт) сломал бы автоподгонку осей: разрыв, как у NaN.
                                p[(size_t)2 * q + 1] = std::isfinite(e[i]) ? e[i]
                                                     : std::numeric_limits<double>::quiet_NaN();
                            }
                        }
                }

                auto& rslot = renderers[ci];
                if (!rslot) rslot = std::make_unique<PlotRenderer>();
                auto& vslot = views[ci];
                if (!vslot) {
                    vslot = std::make_unique<Plot2DView>();
                    vslot->y_axis.display_log = true;
                    vslot->show_zero_x = false;
                    vslot->show_zero_y = false;
                }
                Plot2DView& v = *vslot;
                v.x_axis.name = "t in window";
                v.y_axis.name = (tr.err_var >= 0 && tr.err_var < (int)s.vars.size())
                              ? "|e_" + s.vars[(size_t)tr.err_var] + "|" : std::string("||e||");
                if (show_v) v.y_axis.name += ",  V = e^T P^-1 e";
                const int n_it = k1 - k0 + 1;
                v.show_legend = n_it <= (show_v ? 2 : 4);

                std::vector<PlotSeriesInput> in((size_t)2 * n_src * n_it);
                for (int src = 0; src < n_src; ++src)
                for (int m = k0; m <= k1; ++m) {
                    const float t = (n_it > 1) ? (float)(m - k0) / (float)(n_it - 1) : 1.0f;
                    const ImVec4 col = ImGui::ColorConvertU32ToFloat4(
                        cmap_sample_id(0.1f + 0.8f * t, colormap_id_or(c.colormap_idx, kColormapTurbo)));
                    for (int dir = 0; dir < 2; ++dir) {
                        const size_t at = (size_t)src * 2 * n_it + (size_t)2 * (m - k0) + dir;
                        PlotSeriesInput& si = in[at];
                        si.points   = ts.pts[at].data();
                        si.n_points = tr.lw;
                        si.color    = ImVec4(col.x, col.y, col.z, src == 0 ? 1.0f : 0.55f);
                        si.label    = std::string(src == 0 ? "" : "V ")
                                    + (dir == 0 ? "Forward " : "Backward ") + std::to_string(m);
                        if (src == 1)      { si.dash_period_px = dir == 0 ? 5.0f : 12.0f; si.dash_on_px = 2.0f; }
                        else if (dir == 1) { si.dash_period_px = 10.0f; si.dash_on_px = 6.0f; }
                    }
                }
                std::vector<bool> vis(in.size(), true);
                const int token = (int)(((unsigned)c.trace_generation * 7919u + (unsigned)k0 * 131071u
                                         + (unsigned)k1 + (show_v ? 0x20000000u : 0u)) & 0x3fffffffu);
                v.popup_extras = [&c, &cb, busy]() {
                    draw_export_menu_item(busy, cb, [&c](const std::string& p) {
                        data_export::export_fastsync_trace(c.result, c.trace, p);
                    });
                };
                v.render(*rslot, ImGui::GetCursorScreenPos(), ImGui::GetContentRegionAvail(),
                         0x5F70000 + ci, token, in, vis, vis, rebuilt);
                v.popup_extras = nullptr;
            }
            ImGui::PopID();
        }
        ImGui::End();
        if (!open) c.trace_mode = false;
    }
}

void draw_fastsync_plot_windows(AppModel& model, const GuiCallbacks& cb) {
    auto& renderers = ui_resource<std::map<int, std::unique_ptr<PlotRenderer>>, 3030>();
    FastSyncAnalysisSession& s = model.fastsync_session;
    int to_remove = -1;
    for (int i = 0; i < (int)model.fastsync_plot_windows.size(); ++i) {
        FastSyncPlotWindow& win = model.fastsync_plot_windows[(size_t)i];
        if (!win.label_is_manual) win.label = fs_window_auto_label(s, win);
        auto& renderer = renderers[win.id];
        if (!renderer) renderer = std::make_unique<PlotRenderer>();

        // "###": ID окна — из id и поколения раскладки, подпись можно менять (как в Parametric).
        const std::string title = win.label + "###fswin" + std::to_string(win.id)
                                + "_g" + std::to_string(model.fastsync_layout_generation);
        bool open = true;
        const float ox = 60.0f + (float)(i % 5) * 35.0f, oy = 80.0f + (float)(i % 5) * 35.0f;
        ImGui::SetNextWindowPos(ImVec2(ox, oy), ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize(ImVec2(700, 550), ImGuiCond_FirstUseEver);
        if (ImGui::Begin(title.c_str(), &open)) {
            ImGui::PushID(win.id);
            set_heatmap_toolbar_head([&model, &win]() { draw_fs_window_menu(model, win); });
            const int ci = win.members.empty() ? -1 : win.members[0];
            draw_fastsync_plot_cfg(model, cb, ci, win.id, *renderer);
            if (!take_heatmap_toolbar_head_used() && !plot_toolbar_hidden()) {
                // Тулбара нет (в окне нет пресета): меню окна — своей стрелкой.
                if (ImGui::ArrowButton("##fswin_menu_open", ImGuiDir_Down)) ImGui::OpenPopup("##fswin_menu");
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("Label, type and preset of this window");
                constrain_popup_height_below_item();
                if (ImGui::BeginPopup("##fswin_menu")) {
                    draw_fs_window_menu(model, win);
                    ImGui::EndPopup();
                }
            }
            ImGui::PopID();
        }
        ImGui::End();
        if (!open) to_remove = i;
    }
    if (to_remove >= 0) {
        renderers.erase(model.fastsync_plot_windows[(size_t)to_remove].id);
        model.remove_fastsync_plot_window(to_remove);
    }
    draw_fastsync_trace_windows(model, cb);
}
}

namespace ucuda::ui_detail {
// Панель вкладки PID_TRS (method 0) и GN_TRS (method 1). Конфиги общие: одна
// система, одно окно мастера. GN_TRS прячет то, чем не пользуется (слейв,
// связь, цикл вперёд-назад, Андерсон), и показывает свои поля. Run и Run all
// каждой вкладки ставят конфигу run_method своей вкладки.
//
// Подвкладки (конфиги) у каждой вкладки свои: s.configs общий вектор, а
// принадлежность задаёт FastSyncConfig::run_method. Активный конфиг панели
// хранится отдельно (active_own); на время отрисовки панель ставит его в
// s.active_config_index (по нему работают ПКМ-рассылка, Ctrl+R и окно графика),
// а после — возвращает прежний, если панель не в фокусе. Так график показывает
// конфиг той вкладки, с которой пользователь работает.

// Активная подвкладка каждой вкладки (глобальный индекс конфига) и активная вкладка.
static int active_own[kTrsMethods] = { -1, -1, -1, -1 };
static int s_fs_tab = 0;

static void draw_trs_controls(AppModel& model, SystemLibrary& lib, const int method) {
    const bool gn   = (method == 1);
    const bool veck = (method == 2);
    const bool rc   = (method == 3);
    const bool obsm = veck || rc;          // связь по одной наблюдаемой
    FastSyncAnalysisSession& s = model.fastsync_session;

    auto own_list = [&s, method]() {
        std::vector<int> v;
        for (int i = 0; i < (int)s.configs.size(); ++i) {
            const int rm = s.configs[(size_t)i].run_method;
            if ((rm >= 0 && rm < kTrsMethods ? rm : 0) == method) v.push_back(i);
        }
        return v;
    };
    std::vector<int> mine = own_list();
    // Вкладка без своих конфигов (старые сессии, новая система): один конфиг с
    // настройками последнего конфига другой вкладки.
    if (mine.empty() && !s.configs.empty() && !s.in_flight) {
        const int keep = s.active_config_index;
        s.add_config(method);
        s.active_config_index = keep;
        mine = own_list();
    }
    auto local_of = [&mine](int global) {
        for (int k = 0; k < (int)mine.size(); ++k) if (mine[(size_t)k] == global) return k;
        return -1;
    };
    if (local_of(active_own[method]) < 0)
        active_own[method] = (local_of(s.active_config_index) >= 0) ? s.active_config_index
                           : (mine.empty() ? -1 : mine.front());

    // Панель в фокусе (или только что показана) — её конфиг становится общим
    // активным; иначе после отрисовки общий активный возвращается.
    // Одно окно Controls: рисуется только выбранная вкладка, её конфиг и есть активный.
    const bool claim = true;
    struct ActiveSwap {
        int& ref; int prev; bool keep;
        ~ActiveSwap() { if (!keep) ref = prev; }
    } swap_guard{ s.active_config_index, s.active_config_index, claim };
    if (active_own[method] >= 0) s.active_config_index = active_own[method];

    // Чей конфиг правит эта панель — для ПКМ-рассылки "во все такие же".
    model.broadcast_source_tab = BroadcastTab::FastSync;
    model.broadcast_source_idx = s.active_config_index;

    // Source of truth для custom-схем — AppModel (редактируются в Library).
    // load_from_record() сохраняет снапшот ОДНОКРАТНО при входе в режим, поэтому
    // схемы, добавленные позже, не видны без рефреша. Подтягиваем актуальный
    // список каждый кадр, чтобы Combo и compute_krs_for_scheme работали с live.
    s.custom_schemes = model.custom_schemes;
    s.wrapper_schemes   = model.enabled_wrapper_schemes();

    if (gn) {
        ImGui::Text("GN_observer");
        ImGui::TextDisabled("Start of each window from ONE observed variable (Gauss-Newton).");
    } else if (veck) {
        ImGui::Text("BFN_vecK");
        ImGui::TextDisabled("Forward-backward cycle; the error of ONE observed variable\n"
                            "drives every slave equation through a gain vector K.");
    } else if (rc) {
        ImGui::Text("TRS_Riccati");
        ImGui::TextDisabled("Forward-backward cycle from ONE observed variable; the gain\n"
                            "vector follows the Riccati equation (extended Kalman filter).");
    } else {
        ImGui::Text("Fast Synchro (PID_TRS)");
        ImGui::TextDisabled("Recurrent synchronization analysis (anti-sync error).");
    }

    // Tab bar конфигов этой вкладки (локальные индексы 0..mine.size()-1).
    static int seen_local[kTrsMethods] = { -1, -1, -1, -1 };
    static const char* const kTabsId[kTrsMethods]  = { "##fs_tabs", "##gn_tabs", "##vk_tabs", "##rc_tabs" };
    static const char* const kTabPfx[kTrsMethods]  = { "fs_tab_", "gn_tab_", "vk_tab_", "rc_tab_" };
    const int active_local = local_of(active_own[method]);
    const int request = (active_local != seen_local[method]) ? active_local : -1;
    const int added_before = (int)s.configs.size();
    const TabBarResult tabs = draw_config_tab_bar(
        kTabsId[method], kTabPfx[method], (int)mine.size(),
        s.in_flight, s.in_flight ? local_of(s.running_config_index) : -1,
        [&s, &mine](int i) { return s.configs[(size_t)mine[(size_t)i]].label; },
        {},
        [&s, method]() { s.add_config(method); },
        request);
    if ((int)s.configs.size() > added_before) {
        // «+»: новый конфиг — в конце вектора, он и становится активным.
        active_own[method] = (int)s.configs.size() - 1;
        s.active_config_index = active_own[method];
        swap_guard.keep = true;
        mine = own_list();
    } else if (tabs.active >= 0 && request < 0 && tabs.active < (int)mine.size()) {
        if (mine[(size_t)tabs.active] != active_own[method]) swap_guard.keep = true;
        active_own[method] = mine[(size_t)tabs.active];
        s.active_config_index = active_own[method];
    }
    seen_local[method] = local_of(active_own[method]);
    if (tabs.to_remove >= 0 && tabs.to_remove < (int)mine.size()) {
        const int g_rm = mine[(size_t)tabs.to_remove];
        model.remove_fastsync_config(g_rm);
        // Индексы сдвинулись: прежний активный — на следующий кадр (проверка выше).
        if (swap_guard.prev > g_rm) --swap_guard.prev;
        for (int& a : active_own) a = -1;
        return;
    }

    if (mine.empty() || active_own[method] < 0) {
        ImGui::TextDisabled("No %s configs. Press '+' to add one.", kTrsName[method]);
        return;
    }
    if (s.active_config_index < 0 || s.active_config_index >= (int)s.configs.size())
        s.active_config_index = 0;
    FastSyncConfig& c = s.configs[s.active_config_index];
    // Поля активного конфига: ПКМ — во все конфиги вкладки и сброс к умолчанию.
    const ConfigFieldScope<FastSyncConfig> cfg_field_scope(model, "FastSync", s.configs, s.active_config_index);

    // Label rename.
    draw_label_rename("Label##fs_label", c.label);
    ImGui::Separator();

    // Mode. GN_TRS пока только On Attractor.
    ImGui::Text("Mode:");
    ImGui::RadioButton("On Attractor", &c.mode, 0); ImGui::SameLine();
    const bool attr_only = gn || rc;
    ImGui::BeginDisabled(attr_only && c.mode == 0);
    ImGui::RadioButton("On Grid",      &c.mode, 1);
    ImGui::EndDisabled();
    if (attr_only && c.mode != 0)
        ImGui::TextColored(readable_text(ImVec4(1.0f, 0.55f, 0.3f, 1.0f)),
                           "%s works On Attractor only.", kTrsName[method]);
    ImGui::Separator();

    // Scheme
    draw_scheme_combo("Scheme", c.scheme, s.custom_schemes, {}, &s.enabled_builtin_schemes,
                      &model, model.is_map, &s.wrapper_schemes, true, false);
    draw_numeric_precision(c.numeric_precision, c.result.precision_output, true);
    if (c.numeric_precision != "double")
        ImGui::TextWrapped("PID_TRS supports On Attractor and On Grid. Use a one-step scheme. Start with a small grid.");
    if (scheme_uses_symmetry(c.scheme, s.custom_schemes))
        InputNumStr("symmetry s", c.symmetry_s, kFieldW);
    if (scheme_uses_cd_fp_iters(c.scheme)) {
        InputNumStr("FP iterations n", c.cd_fp_iters, kFieldW);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", kCdFpItersTip);
    }
    if (scheme_uses_newton(c.scheme))
        draw_newton_fields(c.newton, kFieldW, "fs_newton");
    ImGui::Separator();

    // Mode-specific axes
    if (c.mode == 1 && !s.vars.empty()) {
        if (c.axis_x_var < 0 || c.axis_x_var >= (int)s.vars.size()) c.axis_x_var = 0;
        if (c.axis_y_var < 0 || c.axis_y_var >= (int)s.vars.size())
            c.axis_y_var = (s.vars.size() > 1) ? 1 : 0;
        const std::vector<const char*> items = c_str_list(s.vars);

        const char* axis_role_x = c.grid_swap_master_slave ? "Axis X (slave IC)" : "Axis X (master IC)";
        const char* axis_role_y = c.grid_swap_master_slave ? "Axis Y (slave IC)" : "Axis Y (master IC)";
        item_w(kComboW, combo_items_need(items.data(), (int)items.size()));
        ImGui::Combo(axis_role_x, &c.axis_x_var, items.data(), (int)items.size());
        InputNumStr("X lo", c.axis_x_lo_text, kFieldW);
        InputNumStr("X hi", c.axis_x_hi_text, kFieldW);
        item_w(kComboW, combo_items_need(items.data(), (int)items.size()));
        ImGui::Combo(axis_role_y, &c.axis_y_var, items.data(), (int)items.size());
        InputNumStr("Y lo", c.axis_y_lo_text, kFieldW);
        InputNumStr("Y hi", c.axis_y_hi_text, kFieldW);
        InputNumStr("Resolution", c.n_pts_text, kFieldW,
                [&]{ field_apply_all_menu(&model, BroadcastField::Resolution, {},
                                        "Resolution", c.n_pts_text); });
        // Какую сторону перебирать по сетке: master IC (legacy default) или slave IC.
        ImGui::Checkbox("Vary slave IC (master fixed)##fs_gridswap", &c.grid_swap_master_slave);
        ImGui::TextDisabled("Off: grid sweeps master IC, slave fixed. On: grid sweeps slave IC, master fixed.");
        ImGui::Separator();
    }
    else if (c.mode == 0 && !s.vars.empty()) {
        // На траектории — какие 2 переменные показывать как X/Y фазового портрета.
        const std::vector<const char*> items = c_str_list(s.vars);
        item_w(kComboW, combo_items_need(items.data(), (int)items.size()));
        ImGui::Combo("Display X var", &c.axis_x_var, items.data(), (int)items.size());
        item_w(kComboW, combo_items_need(items.data(), (int)items.size()));
        ImGui::Combo("Display Y var", &c.axis_y_var, items.data(), (int)items.size());
        // 3D-портрет — только когда есть третья переменная.
        const bool can_3d = s.vars.size() >= 3;
        if (!can_3d) c.plot_3d = false;
        ImGui::BeginDisabled(!can_3d);
        ImGui::Checkbox("3D plot##fs_plot3d", &c.plot_3d);
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
            ImGui::SetTooltip(can_3d ? "Phase portrait in 3D, coloured by the sync error."
                                     : "Needs at least three state variables.");
        if (c.plot_3d) {
            if (c.axis_z_var < 0 || c.axis_z_var >= (int)s.vars.size()) c.axis_z_var = 2;
            item_w(kComboW, combo_items_need(items.data(), (int)items.size()));
            ImGui::Combo("Display Z var", &c.axis_z_var, items.data(), (int)items.size());
        }
        // История ошибки по итерациям: щелчок по точке траектории — окно ошибки.
        if (!gn && !fs_trace_available(c)) {
            ImGui::TextDisabled("Recompute the trajectory in the selected precision to trace a point.");
        } else if (!gn) {
            if (ImGui::Checkbox("Error per iteration (click a point)##fs_trace", &c.trace_mode)) {
                if (c.trace_mode && c.trace_point >= 0 && c.trace.err.empty()) c.trace_pending = true;
            }
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Click a point of the coloured trajectory (2D or 3D) to see the sync\n"
                                  "error ||Xm - Xs|| inside the window on every forward and backward pass.\n"
                                  "The coloured map itself is computed as before.");
        }
        ImGui::Separator();
    }

    // Integration (collapsible)
    if (ucuda::ui_detail::block_header("Integration", ImGuiTreeNodeFlags_DefaultOpen)) {
        if (!model.is_map) InputNumStr("h",  c.h_text, kFieldW);
        if (c.mode == 0) {
            InputNumStr(model.is_map ? "iterations" : "t_max", c.t_max_text, kFieldW);
        }
        if (c.mode == 1) {
            // On Grid: у каждой системы свой транзиент. Свипуемая сеткой
            // сторона отрабатывает его в КАЖДОЙ ячейке (из её затравки),
            // фиксированная — из своей единственной точки.
            // В random-режиме ведомая сторона стартует ОТ точки свипуемой и
            // своего транзиента не отрабатывает — гасим его поле, чтобы не
            // выглядело действующим.
            const bool master_swept  = !c.grid_swap_master_slave;
            const bool master_derived = c.ic_random_offset && !master_swept;
            const bool slave_derived  = c.ic_random_offset &&  master_swept;
            ImGui::BeginDisabled(master_derived);
            InputNumStr("transient master", c.transient_text, kFieldW);
            ImGui::EndDisabled();
            ImGui::BeginDisabled(slave_derived);
            InputNumStr("transient slave",  c.transient_slave_text, kFieldW);
            ImGui::EndDisabled();
            if (c.ic_random_offset)
                ImGui::TextDisabled(master_swept
                    ? "Master settles per grid cell; slave starts from it (random IC)."
                    : "Slave settles per grid cell; master starts from it (random IC).");
            else
                ImGui::TextDisabled(c.grid_swap_master_slave
                    ? "Slave settles per grid cell, master from its fixed IC."
                    : "Master settles per grid cell, slave from its fixed IC.");
        }
        else {
            InputNumStr("transient",    c.transient_text, kFieldW);
        }
        bool window_changed = InputNumStr("window",           c.window_text, kFieldW);
        if (gn && ImGui::IsItemHovered())
            ImGui::SetTooltip("Signal length per window: Gauss-Newton fits the start of the\n"
                              "window to the observed variable over all its points.");
        bool iter_changed   = false;
        if (!gn) iter_changed = InputNumStr("iter of synch",    c.iter_of_synchr_text, kFieldW);
        if (gn) {
            // У GN_TRS нет циклов вперёд-назад: iter of synch и total sync time не нужны.
        }
        else if (!window_changed && !iter_changed) {
            // window/iter — источник истины в этом кадре (или ничего не
            // менялось, напр. только что загрузили сессию): пересчитываем
            // total sync time ДО отрисовки его поля, без задержки в кадр.
            double window_v = parse_ratio_or(c.window_text, 0.0);
            double iter_v   = std::max(1.0, parse_ratio_or(c.iter_of_synchr_text, 0.0));
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.10g", (2.0 * iter_v - 1.0) * window_v);
            c.total_time_text = buf;
        }
        // Правкой считается ЛЮБОЕ изменение текста, не только набор: "Reset to default" и
        // рассылка из ПКМ пишут в total_time_text мимо возврата InputNumStr, и без пересчёта
        // window следующий кадр вернул бы total, выведенный из прежних window/iter.
        const std::string total_before = c.total_time_text;
        if (!gn && (InputNumStr("total sync time", c.total_time_text, kFieldW) || c.total_time_text != total_before)) {
            // Пользователь правит total → пересчитываем window (iter фиксирован).
            double total_v = parse_ratio_or(c.total_time_text, 0.0);
            double iter_v  = std::max(1.0, parse_ratio_or(c.iter_of_synchr_text, 0.0));
            // Кратчайшая запись, читающаяся в тот же double: с %.10g обратный пересчёт
            // total = (2·iter − 1)·window давал 9950.000001 вместо набранного 9950.
            c.window_text = fmt_num_shortest(total_v / (2.0 * iter_v - 1.0));
        }
        if (c.mode == 0) {
            InputNumStr("decimator",    c.pre_scaller_text, kFieldW);
        }
        InputNumStr("max value",        c.max_value_text, kFieldW);
    }

    // Synchro runtime (collapsible)
    if (ucuda::ui_detail::block_header(gn ? "GN_observer runtime###fs_runtime" : "Synchro runtime###fs_runtime",
                                       ImGuiTreeNodeFlags_DefaultOpen)) {
      if (gn) {
        if (!s.vars.empty()) {
            if (c.gn_obs < 0 || c.gn_obs >= (int)s.vars.size()) c.gn_obs = 0;
            const std::vector<const char*> items = c_str_list(s.vars);
            item_w(kComboW, combo_items_need(items.data(), (int)items.size()));
            ImGui::Combo("Observed var##gn_obs", &c.gn_obs, items.data(), (int)items.size());
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("The receiver knows only this variable of the master.\n"
                                  "Its start value comes from the signal; the other variables are solved for.");
        }
        // Оценщики GN_TRS: номера те же, что у PID_TRS (c.error_estim), без 3 и 7.
        static const int   gn_ee_ids[]   = { 0, 1, 2, 4, 5, 6 };
        static const char* gn_ee_names[] = {
            "0: RMS of ||e|| over the window",
            "1: # GN iterations to reach FS_error_trs",
            "2: ||e|| at last point",
            "4: err_stop / err_start",
            "5: log10(err_stop / err_start)",
            "6: log10(err_stop / err_start) / iter"
        };
        int ee_sel = 2;
        for (int k = 0; k < IM_ARRAYSIZE(gn_ee_ids); ++k) if (gn_ee_ids[k] == c.error_estim) ee_sel = k;
        item_w(280, combo_items_need(gn_ee_names, IM_ARRAYSIZE(gn_ee_names)));
        if (ImGui::Combo("Error estim.##gn_ee", &ee_sel, gn_ee_names, IM_ARRAYSIZE(gn_ee_names)))
            c.error_estim = gn_ee_ids[ee_sel];
        if (c.error_estim == 3 || c.error_estim == 7) c.error_estim = 2;
        switch (c.error_estim) {
        case 0: ImGui::TextDisabled("Free run from the found start; RMS of ||e|| over the\n"
                                    "window points, log10, floor FS error trs."); break;
        case 1: ImGui::TextDisabled("Accepted Gauss-Newton iterations of the winning candidate\n"
                                    "until ||e|| at the window start <= FS error trs\n"
                                    "(0: the bank start is already there; 'iterations' if never)."); break;
        case 2: ImGui::TextDisabled("Free run from the found start to the last window point;\n"
                                    "log10 ||e||, floor FS error trs."); break;
        default:
            ImGui::TextDisabled("err_start: ||e|| of the bank start, err_stop: of the found start,\n"
                                "both at the window start. 6 divides by the accepted GN iterations:\n"
                                "the convergence rate per iteration (compare with PID_TRS per cycle).");
        }
      } else {
        if (obsm) {
            // Связь по одной наблюдаемой: только unidirectional (мастер не слушает слейв).
            c.type_of_synch = 0;
            if (!s.vars.empty()) {
                if (c.gn_obs < 0 || c.gn_obs >= (int)s.vars.size()) c.gn_obs = 0;
                const std::vector<const char*> items = c_str_list(s.vars);
                item_w(kComboW, combo_items_need(items.data(), (int)items.size()));
                ImGui::Combo("Observed var##obs_var", &c.gn_obs, items.data(), (int)items.size());
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("The slave knows only this variable of the master.\n"
                                      "Its error e = Xm_obs - Xs_obs is the only coupling signal.");
            }
        } else {
        static const char* tos_names[] = { "Unidirectional", "Bidirectional" };
        item_w(kComboW, combo_items_need(tos_names, IM_ARRAYSIZE(tos_names)));
        ImGui::Combo("Type of synch.", &c.type_of_synch, tos_names, IM_ARRAYSIZE(tos_names));
        }
        // Формулировки правлены по факту кода (cudaLibrary.cu): и 0, и 2 —
        // евклидовы нормы по переменным, БЕЗ деления на их количество.
        // 0 усредняет по времени (RMS вдоль окна), 2 берёт одну точку.
        static const char* ee_names[] = {
            "0: RMS of ||e|| over last window",
            "1: # iters to reach FS_error_trs",
            "2: ||e|| at last point",
            "3: time to reach FS_error_trs",
            "4: err_stop / err_start",
            "5: log10(err_stop / err_start)",
            "6: log10(err_stop / err_start) / iter",
            "7: log10(rho) per cycle (Gram-Schmidt)"
        };
        item_w(280, combo_items_need(ee_names, IM_ARRAYSIZE(ee_names)));
        ImGui::Combo("Error estim.", &c.error_estim, ee_names, IM_ARRAYSIZE(ee_names));
        if (c.error_estim >= 4 && c.error_estim <= 6)
            ImGui::TextDisabled("err_start/err_stop: ||e|| at the window start before / after all\n"
                                "forward-backward passes. Cells where err_start == 0 come out\n"
                                "non-finite and render as diverged.\n"
                                "6 divides by iter of synch: log10 grows as iter*log10(rho),\n"
                                "so only the per-cycle rate compares with the linearised value.");
        if (c.error_estim == 7) {
            ImGui::TextDisabled("Benettin over the same forward-backward cycle: AMOUNTOFX clones\n"
                                "at master +- eps, Gram-Schmidt and renormalisation every cycle.\n"
                                "Gives log10(rho) per cycle directly - no speckle at low iter,\n"
                                "no saturation, nothing to divide afterwards.");
            InputNumStr("GS warmup cycles", c.gs_warmup_text, kFieldW);
            ImGui::TextDisabled("Cycles dropped from the average while the basis aligns.\n"
                                "Without it the start-basis bias only washes out as O(1/m),\n"
                                "which is why convergence took ~100 cycles. 0 = old behaviour.");
            if (c.type_of_synch != 0)
                ImGui::TextColored(readable_text(ImVec4(1.0f, 0.55f, 0.3f, 1.0f)),
                                   "Estimator 7 needs Unidirectional synchro; every cell comes out as diverged.");
        }
      }   // !gn
        InputNumStr("FS error trs.", c.fs_error_trs_text, kFieldW);

        // Ошибка синхронизации по всем переменным или по одной (g_fsErrVar в
        // fastsync.cuh). Индекс 0 списка — «all» (err_var = -1), дальше переменные.
        {
            std::vector<std::string> ev_names;
            ev_names.reserve(s.vars.size() + 1);
            ev_names.push_back("all (||e||)");
            for (const std::string& v : s.vars) ev_names.push_back(v + " only (|e_" + v + "|)");
            const std::vector<const char*> items = c_str_list(ev_names);
            if (c.err_var < -1 || c.err_var >= (int)s.vars.size()) c.err_var = -1;
            int sel = c.err_var + 1;
            item_w(kComboW, combo_items_need(items.data(), (int)items.size()));
            if (ImGui::Combo("Error over##fs_err_var", &sel, items.data(), (int)items.size()))
                c.err_var = sel - 1;
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Variables in the sync error (estimators 0-6).\n"
                                  "Use one variable when the observation cannot tell\n"
                                  "solutions apart, e.g. Lorenz z: (x, y, z) and (-x, -y, z)\n"
                                  "give the same z signal. Estimator 7 ignores this.");
        }

        // Ускорение Андерсона цикла вперёд-назад. Без ускорения слейв идёт
        // x <- G(x); с ним — смешивание последних m образов G (FsAnderson в fastsync.cuh).
        if (gn) {
            ImGui::Text("Start from the model bank");
            ImGui::SetNextItemWidth(kFieldW);
            ImGui::SliderInt("candidates k##gn_k", &c.gn_k, 1, 8);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Nearest bank windows that start Gauss-Newton. The winner has the least\n"
                                  "residual of the observed variable. Bank windows closer than p points to\n"
                                  "each other count as one (Theiler window).");
            InputNumStr("search points p##gn_p", c.gn_p_text, kFieldW);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Points of the observed signal compared with the bank windows.");
            InputNumStr("bank time##gn_bank_time", c.gn_bank_time_text, kFieldW);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Length of the free model trajectory after the transient.\n"
                                  "Longer bank: closer starts, slower search.");
            ImGui::Text("Gauss-Newton");
            InputNumStr("iterations##gn_iters", c.gn_iters_text, kFieldW);
            InputNumStr("fd step (relative)##gn_fd", c.gn_fd_text, kFieldW);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Jacobian by finite differences: one clone per unknown variable,\n"
                                  "shifted by step * max(1, |x|).");
        }
        if (rc) {
            ImGui::Text("Riccati gain");
            InputNumStr("Q (gain pump)##rc_q", c.rc_q_text, kFieldW);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Constant pump of uncertainty P (process noise, r = 1).\n"
                                  "Keeps P, and so the gain, from decaying to zero.\n"
                                  "Larger Q: stronger coupling, faster, noisier.");
            InputNumStr("P0 (start)##rc_p0", c.rc_p0_text, kFieldW);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Start value P = P0 * I. P carries over between passes and cycles.");
            ImGui::Checkbox("##rc_turn_on", &c.rc_turn_pump);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Pump P at every turn: at the start of each pass except the\n"
                                  "first, P <- P + value * I. The backward pass then starts with\n"
                                  "a strong gain instead of the small P left by the forward pass.");
            ImGui::SameLine();
            ImGui::BeginDisabled(!c.rc_turn_pump);
            InputNumStr("P pump at turn##rc_turn", c.rc_turn_text, kFieldW - ImGui::GetFrameHeight()
                                                                   - ImGui::GetStyle().ItemSpacing.x);
            ImGui::EndDisabled();
            ImGui::Checkbox("Analytic Jacobian##rc_ajac", &c.rc_analytic_jac);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Step Jacobian from the symbolic df/dX of the system:\n"
                                  "F = I + s A + s^2 A^2 / 2, A at the middle of the step (s = +-h).\n"
                                  "Matches the CD step Jacobian to O(h^3); no finite-difference clones.\n"
                                  "Not available for time-dependent, DAE or non-differentiable systems.");
            ImGui::BeginDisabled(c.rc_analytic_jac);
            InputNumStr("fd step (relative)##rc_fd", c.gn_fd_text, kFieldW);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Jacobian of the model step by finite differences:\n"
                                  "one clone per variable, shifted by step * max(1, |x|).");
            ImGui::EndDisabled();
            ImGui::TextDisabled("Per step: P <- F P F' + Q|h| I, K = P[:,obs] / (P_obs,obs + 1/|h|),\n"
                                "X <- step(X) + K (Xm_obs - step(X)_obs). Backward pass: step with -h.\n"
                                "Turn pump: P <- P + value * I before every pass but the first.");
        }
        const bool aa_allowed = (c.type_of_synch == 0 && c.error_estim != 7 && !rc);
        if (!gn && !rc) {
        ImGui::BeginDisabled(!aa_allowed);
        ImGui::Checkbox("Anderson acceleration##fs_anderson", &c.anderson);
        ImGui::EndDisabled();
        if (!aa_allowed && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
            ImGui::SetTooltip("Needs Unidirectional synchro and an estimator other than 7.");
        if (c.anderson && aa_allowed) {
            ImGui::SetNextItemWidth(kFieldW);
            if (ImGui::InputInt("history depth m##fs_aa_m", &c.anderson_m, 1, 1))
                c.anderson_m = std::clamp(c.anderson_m, 1, 5);
            InputNumStr("mixing beta##fs_aa_beta", c.anderson_beta_text, kFieldW);
            InputNumStr("switch-on residual##fs_aa_tau", c.anderson_tau_text, kFieldW);
            ImGui::TextDisabled("Mixes the last m cycle images G(x) by least squares.\n"
                                "Mixing starts only when ||G(x) - x|| < switch-on residual;\n"
                                "a cycle that diverges from a mixed point rolls back.\n"
                                "Speeds up cells with rho < 1; it cannot make rho > 1 cells\n"
                                "converge from a far slave start.");
        }
        }   // !gn
    }

    // Parameters (collapsible, placed under Synchro runtime)
    draw_named_num_fields("Parameters", s.params, c.param_values,
                          nullptr, &model, BroadcastField::Param);

    // Парные сворачиваемые секции: клик по любому заголовку сворачивает обе половины.
    // Общее состояние навязывается каждому заголовку через SetNextItemOpen каждый кадр,
    // IsItemToggledOpen ловит клик и переключает его. Переменные рисуются построчно,
    // чтобы x_master вставал напротив x_slave (то же для K forward/backward).
    auto paired_header = [](const char* label, bool& open) {
        ImGui::SetNextItemOpen(open, ImGuiCond_Always);
        ucuda::ui_detail::block_header(label, ImGuiTreeNodeFlags_None);
        if (ImGui::IsItemToggledOpen()) open = !open;
    };
    auto paired_input = [&](const char* var,
                            std::map<std::string, std::string>& m,
                            const char* id_prefix) {
        std::string pid = std::string(id_prefix) + var;
        ImGui::PushID(pid.c_str());
        InputNumStr(var, m[var], 100);
        ImGui::PopID();
    };

    // Master init | Slave init.
    // В режиме случайных НУ ведущей (свипуемой) остаётся одна сторона, вторая
    // получает её точку ± eps — её поля гасим, чтобы не читались как рабочие.
    // On Attractor ведущий всегда мастер; On Grid — та сторона, которую
    // перебирает сетка (см. grid_swap_master_slave).
    const bool fs_master_leads   = (c.mode == 0) || !c.grid_swap_master_slave;
    const bool fs_master_derived = !gn && c.ic_random_offset && !fs_master_leads;
    const bool fs_slave_derived  = c.ic_random_offset &&  fs_master_leads;
    static bool ic_open = true;
    // GN_TRS: вторая колонка — старт банка (слейва у него нет). Пустое поле —
    // старт мастера + 1 (см. build_fastsync_request).
    if (ImGui::BeginTable("##fs_ic_table", 2)) {
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        paired_header("Master init##fs_master_ic", ic_open);
        ImGui::TableSetColumnIndex(1);
        paired_header(gn ? "Bank init##gn_bank_ic" : "Slave init##fs_slave_ic", ic_open);
        if (ic_open) {
            for (const auto& v : s.vars) {
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                ImGui::BeginDisabled(fs_master_derived);
                paired_input(v.c_str(), c.ic_master, "icm_");
                ImGui::EndDisabled();
                ImGui::TableSetColumnIndex(1);
                if (gn) {
                    paired_input(v.c_str(), c.gn_bank_ic, "gnb_");
                } else {
                    ImGui::BeginDisabled(fs_slave_derived);
                    paired_input(v.c_str(), c.ic_slave,  "ics_");
                    ImGui::EndDisabled();
                }
            }
        }
        ImGui::EndTable();
    }
    if (gn) {
        ImGui::TextDisabled("Bank init: start of the free model trajectory (the bank).\n"
                            "Empty field: master init + 1.");
    } else {

    // Переключатель НУ второй системы: фиксированные (как раньше) либо
    // случайный отступ в eps-окрестности точки ведущей системы.
    ImGui::Checkbox("Random IC (eps-offset)##fs_ic_random", &c.ic_random_offset);
    if (c.ic_random_offset) {
        InputNumStr("eps",  c.ic_eps_text,  kFieldW);
        InputNumStr("seed", c.ic_seed_text, kFieldW);
        // Оценщик 7 сам расставляет клонов и НУ слейва не читает — про eps ему
        // всё сказано выше, здесь бы вышла неправда про slave.
        if (c.error_estim == 7)
            ImGui::TextDisabled("Estimator 7 ignores this: it perturbs its own clones by eps, seed unused.");
        else if (c.mode == 0)
            ImGui::TextDisabled("Slave starts at the master point of its own window, +-eps per coordinate.");
        else
            ImGui::TextDisabled(fs_master_leads
                ? "Slave starts at the master cell point (after its transient), +-eps per coordinate."
                : "Master starts at the slave cell point (after its transient), +-eps per coordinate.");
        if (c.error_estim != 7)
            ImGui::TextDisabled("Same seed reproduces the run bit-for-bit.");
    } else if (c.error_estim == 7) {
        // Оценщик 7 сам расставляет клонов вокруг мастера, seed ему не нужен
        // (базис единичный, не случайный), но величину возмущения берёт отсюда.
        InputNumStr("eps", c.ic_eps_text, kFieldW);
        ImGui::TextDisabled("Estimator 7 starts its clones at master +-eps; the slave IC above is unused.");
    } else {
        ImGui::TextDisabled("Off: the second system uses the fixed IC above (legacy behaviour).");
    }

    // Связь слейва с мастером: П-регулятор (K) либо ПИД (Kp, Ki, Kd на каждый проход).
    // BFN_vecK и TRS_Riccati — без ПИД; у TRS_Riccati коэффициенты считает Риккати.
    if (obsm) {
        c.pid = false;
    } else {
    ImGui::Checkbox("PID coupling (I, D terms)##fs_pid", &c.pid);
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Off: slave step adds K (Xm - Xs), a proportional controller.\n"
                          "On: Kp e + Ki * integral of e + Kd * de/dt, time running along each pass.\n"
                          "The integral and the previous error reset at the start of every pass.");
    }

    static bool k_open = true;
    if (rc) {
        // Коэффициенты связи TRS_Riccati — из уравнения Риккати, таблицы K нет.
    }
    else if (c.pid) {
        // Одна таблица: строка — переменная, в каждой половине Kp Ki Kd.
        paired_header("Coupling gains##fs_pid_gains", k_open);
        const ImGuiTableFlags tf = ImGuiTableFlags_SizingStretchSame | ImGuiTableFlags_BordersInnerV;
        if (k_open && ImGui::BeginTable("##fs_pid_table", 7, tf)) {
            ImGui::TableSetupColumn("##var", ImGuiTableColumnFlags_WidthFixed, ImGui::CalcTextSize("xxxx").x);
            for (int i = 0; i < 6; ++i) ImGui::TableSetupColumn(nullptr, ImGuiTableColumnFlags_WidthStretch);
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(1); ImGui::TextUnformatted("Forward (h>0)");
            ImGui::TableSetColumnIndex(4); ImGui::TextUnformatted("Backward (h<0)");
            ImGui::TableNextRow();
            static const char* kHead[3] = { "Kp", "Ki", "Kd" };
            for (int i = 0; i < 6; ++i) { ImGui::TableSetColumnIndex(1 + i); ImGui::TextDisabled("%s", kHead[i % 3]); }
            std::map<std::string, std::string>* cols[6] = {
                &c.k_forward, &c.ki_forward, &c.kd_forward,
                &c.k_backward, &c.ki_backward, &c.kd_backward };
            static const char* kId[6] = { "kf_", "kif_", "kdf_", "kb_", "kib_", "kdb_" };
            for (const auto& v : s.vars) {
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                ImGui::AlignTextToFramePadding();
                ImGui::TextUnformatted(v.c_str());
                for (int i = 0; i < 6; ++i) {
                    ImGui::TableSetColumnIndex(1 + i);
                    std::string& val = (*cols[i])[v];
                    if (val.empty()) val = "0";
                    const std::string id = std::string("##") + kId[i] + v;
                    InputNumStr(id.c_str(), val, ImGui::GetContentRegionAvail().x);
                }
            }
            ImGui::EndTable();
            ImGui::TextDisabled("Keep Kd < 1: the discrete D term overshoots a step at Kd >= 1.");
        }
    }
    // K forward (h>0) | K backward (h<0).
    else if (ImGui::BeginTable("##fs_k_table", 2)) {
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        paired_header(veck ? "K forward: e_obs into##fs_kf" : "K forward (h>0)##fs_kf",  k_open);
        ImGui::TableSetColumnIndex(1);
        paired_header(veck ? "K backward: e_obs into##fs_kb" : "K backward (h<0)##fs_kb", k_open);
        if (k_open) {
            for (const auto& v : s.vars) {
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                paired_input(v.c_str(), c.k_forward,  "kf_");
                ImGui::TableSetColumnIndex(1);
                paired_input(v.c_str(), c.k_backward, "kb_");
            }
        }
        ImGui::EndTable();
        if (veck)
            ImGui::TextDisabled("Row v: the error of the observed variable, e = Xm_obs - Xs_obs,\n"
                                "enters the equation of v with this gain. The backward gains\n"
                                "usually differ in sign (Lorenz from x: Kf = (66, 62, 0),\n"
                                "Kb = (101, -75, 0) for window 0.15).");
    }
    }   // !gn: random IC, coupling

    // CSV output (collapsible, moved to the bottom)
    draw_csv_output_block("CSV output", "Save to file##fs_csv", c.csv_save_enabled,
                          "##fs_csv_path", c.csv_output_path,
                          c.mode == 0
                              ? "Writes one row per trajectory point: x[0],..,x[N-1],sync_error."
                              : "Writes 2 header lines (X/Y ranges) + n_pts x n_pts error matrix (row-major).");

    // Итог последнего расчёта. Конфиг общий, поэтому вкладка показывает итог,
    // только если его посчитал её метод.
    const bool own_result = (c.result.method == method);
    if (c.last_run_ok && !own_result) {
        const int rm = c.result.method;
        ImGui::TextDisabled("Last result of this config: %s.", kTrsName[(rm >= 0 && rm < kTrsMethods) ? rm : 0]);
    } else if (c.last_run_ok && gn) {
        int hit = 0, fin = 0;
        const double floor_lg = std::log10(parse_ratio_or(c.fs_error_trs_text, 1e-12)) + 1e-9;
        for (double e : c.result.sync_error) { fin += std::isfinite(e); hit += (e <= floor_lg); }
        const int n = c.result.n_pts_traj;
        ImGui::TextColored(readable_text(ImVec4(0.4f, 1.0f, 0.4f, 1.0f)),
            "OK: %d windows, sync_err [%.4g, %.4g]", n, c.result.min_val, c.result.max_val);
        const int ee = c.result.snapshot.error_estim;
        if (ee == 0 || ee == 2) {
            ImGui::TextDisabled("at the error floor: %d (%.1f%%); no finite residual: %d",
                                hit, n > 0 ? 100.0 * hit / n : 0.0, n - fin);
        } else {
            std::vector<double> v;
            for (double e : c.result.sync_error) if (std::isfinite(e)) v.push_back(e);
            if (!v.empty()) {
                std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
                ImGui::TextDisabled("estimator %d: median %.4g; non-finite: %d", ee, v[v.size() / 2], n - fin);
            }
        }
        if (!c.result.gn_work.empty()) {
            std::vector<double> w = c.result.gn_work;
            std::nth_element(w.begin(), w.begin() + w.size() / 2, w.end());
            ImGui::TextDisabled("median scheme steps per window: %.0f", w[w.size() / 2]);
        }
    } else if (c.last_run_ok) {
        if (c.mode == 0)
            ImGui::TextColored(readable_text(ImVec4(0.4f, 1.0f, 0.4f, 1.0f)),
                "OK: traj %d pts, sync_err [%.4g, %.4g]",
                c.result.n_pts_traj, c.result.min_val, c.result.max_val);
        else {
            ImGui::TextColored(readable_text(ImVec4(0.4f, 1.0f, 0.4f, 1.0f)),
                "OK: grid %dx%d, sync_err [%.4g, %.4g]",
                c.result.n_pts_grid, c.result.n_pts_grid,
                c.result.min_val, c.result.max_val);
            // Разлетевшиеся ячейки несут NaN и рисуются тёмно-серым; без счётчика
            // сплошь серая карта неотличима от "расчёт не пошёл".
            if (c.result.diverged_cells > 0)
                ImGui::TextColored(readable_text(ImVec4(1.0f, 0.75f, 0.3f, 1.0f)),
                    "diverged: %d of %d cells (maxValue / nan-inf)",
                    c.result.diverged_cells, c.result.total_cells);
        }
    } else if (!c.last_error.empty() && c.run_method == method) {
        static const char* const kErrId[kTrsMethods] = { "##fs_err", "##gn_err", "##vk_err", "##rc_err" };
        draw_error_box(kErrId[method], c.last_error, /*lines*/ 10);
    }
}

// Окно Controls Fast Synchro — как в Parametric: общие Run / Run all сверху, под ними
// вкладки-методы, ниже общий раздел Plot windows. Run — активная подвкладка активной
// вкладки; Run all — группы по вкладкам, отмеченное идёт в fastsync_queue.
void draw_fastsync_controls(AppModel& model, SystemLibrary& lib) {
    FastSyncAnalysisSession& s = model.fastsync_session;
    const int tab = (s_fs_tab >= 0 && s_fs_tab < kTrsMethods) ? s_fs_tab : 0;
    const int ci  = active_own[tab];
    const bool ci_ok = ci >= 0 && ci < (int)s.configs.size() && fs_method_of(s.configs[(size_t)ci]) == tab;
    {
        static const char* const kPick[kTrsMethods] = { "pfs_", "gfs_", "vfs_", "rfs_" };
        std::vector<RunAllGroup> groups;
        for (int m = 0; m < kTrsMethods; ++m) {
            std::vector<int> idx;
            for (int i = 0; i < (int)s.configs.size(); ++i)
                if (fs_method_of(s.configs[(size_t)i]) == m) idx.push_back(i);
            groups.push_back(RunAllGroup{
                kTrsName[m], kPick[m], (int)idx.size(),
                [&s, idx](int i) { return s.configs[(size_t)idx[(size_t)i]].label; },
                [&model, idx](int i) { model.enqueue_fastsync(idx[(size_t)i]); } });
        }
        draw_run_and_run_all("##run_all_fastsync", s.in_flight, !ci_ok,
                             s.in_flight || s.configs.empty(), 160.0f,
                             [&model, &s, tab, ci, ci_ok]() {
                                 if (!ci_ok) return;
                                 s.active_config_index = ci;
                                 // Результат должен быть виден: пресета нет ни в одном окне —
                                 // новое окно этой вкладки с ним.
                                 bool shown = false;
                                 for (const auto& w : model.fastsync_plot_windows)
                                     shown |= (!w.members.empty() && w.members[0] == ci);
                                 if (!shown) model.add_fastsync_plot_window(tab, { ci });
                                 model.run_fastsync(ci);
                             },
                             // Cancel — между Run и Run all.
                             [&s]() {
                                 ImGui::SameLine();
                                 if (s.in_flight && ImGui::Button("Cancel")) s.request_cancel();
                             },
                             groups,
                             [&model]() { model.start_next_in_fastsync_queue(); },
                             model.fastsync_queue().size());
    }
    ImGui::Separator();

    if (ImGui::BeginTabBar("##fs_methods")) {
        for (int m = 0; m < kTrsMethods; ++m) {
            if (ImGui::BeginTabItem(kTrsName[m])) {
                s_fs_tab = m;
                draw_trs_controls(model, lib, m);
                ImGui::EndTabItem();
            }
        }
        ImGui::EndTabBar();
    }

    // Окна графиков: тип — вкладка, Members — подвкладка (как в Parametric).
    draw_fs_plot_windows_manager(model, s_fs_tab, s.active_config_index);
}
}
