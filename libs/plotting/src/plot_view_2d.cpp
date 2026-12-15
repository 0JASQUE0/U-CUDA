#include "ucuda/plotting/plot_view_2d.h"
#include "imgui_internal.h"   // MarkIniSettingsDirty (вид окна в imgui.ini)
#include "ucuda/domain/grid_snap.h"
#include "ucuda/domain/num_parse.h"   // parse_num_checked — поля min/max осей
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

// Радиус притяжения тултипа к точке по вертикали: дальше курсор считается
// висящим в пустоте и подпись Y идёт по самому курсору.
static constexpr double kTooltipSnapPx = 12.0;

// Маркер узла на пути ImDrawList (режим point_markers). Формы и их номера — те
// же, что у шейдерной маски GL-точек (PointMarker), поэтому один и тот же
// комбо в UI годится обоим путям. marker вне диапазона — кружок, как было до
// появления формы.
//
// Заливка идёт ПОД контуром, а контур — тёмный: светлый маркер на светлой
// сетке иначе теряется. Cross/Plus заливки не имеют вовсе, у них контур и есть
// сама фигура, поэтому рисуются толщиной в 2 px.
static void draw_node_marker(ImDrawList* dl, ImVec2 p, float r, int marker,
                             ImU32 col, ImU32 edge) {
    switch (marker) {
    case (int)PointMarker::Square:
        dl->AddRectFilled(ImVec2(p.x - r, p.y - r), ImVec2(p.x + r, p.y + r), col);
        dl->AddRect(ImVec2(p.x - r, p.y - r), ImVec2(p.x + r, p.y + r), edge, 0.0f, 0, 1.0f);
        break;
    case (int)PointMarker::Diamond: {
        const ImVec2 a(p.x, p.y - r * 1.25f), b(p.x + r * 1.25f, p.y);
        const ImVec2 c(p.x, p.y + r * 1.25f), d(p.x - r * 1.25f, p.y);
        dl->AddQuadFilled(a, b, c, d, col);
        dl->AddQuad(a, b, c, d, edge, 1.0f);
        break;
    }
    case (int)PointMarker::TriangleUp: {
        const ImVec2 a(p.x, p.y - r * 1.3f), b(p.x + r * 1.2f, p.y + r * 0.9f),
                     c(p.x - r * 1.2f, p.y + r * 0.9f);
        dl->AddTriangleFilled(a, b, c, col);
        dl->AddTriangle(a, b, c, edge, 1.0f);
        break;
    }
    case (int)PointMarker::TriangleDown: {
        const ImVec2 a(p.x, p.y + r * 1.3f), b(p.x + r * 1.2f, p.y - r * 0.9f),
                     c(p.x - r * 1.2f, p.y - r * 0.9f);
        dl->AddTriangleFilled(a, b, c, col);
        dl->AddTriangle(a, b, c, edge, 1.0f);
        break;
    }
    case (int)PointMarker::Cross:
        dl->AddLine(ImVec2(p.x - r, p.y - r), ImVec2(p.x + r, p.y + r), col, 2.0f);
        dl->AddLine(ImVec2(p.x - r, p.y + r), ImVec2(p.x + r, p.y - r), col, 2.0f);
        break;
    case (int)PointMarker::Plus:
        dl->AddLine(ImVec2(p.x - r * 1.3f, p.y), ImVec2(p.x + r * 1.3f, p.y), col, 2.0f);
        dl->AddLine(ImVec2(p.x, p.y - r * 1.3f), ImVec2(p.x, p.y + r * 1.3f), col, 2.0f);
        break;
    default:
        dl->AddCircleFilled(p, r, col, 12);
        dl->AddCircle(p, r, edge, 12, 1.0f);
        break;
    }
}

// Единственное место, где заданы марджины 2D-плота (см. plot_view_2d.h).
// margin_left/bottom увеличены, чтобы вместить тики + центрированное
// название оси, и растут вместе с кеглем подписей (Settings -> Plot font
// size): иначе на крупном кегле имя оси уезжает за нижний край блока, а
// Y-подпись — за левый.
void plot_2d_margins(float& left, float& top, float& right, float& bottom) {
    left   = 78.0f * plot_font_scale();
    top    = 20.0f;
    right  = 20.0f;
    bottom = plot_bottom_margin();
}

void plot_2d_margins_for(const AxisInfo& y, const char* y_name,
                         float& left, float& top, float& right, float& bottom) {
    plot_2d_margins(left, top, right, bottom);
    left = plot_y_axis_margin(y, y_name);
}


// Поля min / max оси в меню по ПКМ. Любое значение, в том числе за пределами данных: введённое
// ставит user_range, и clamp_view / автоподгонка ось больше не трогают. Принимается число или
// выражение, как в полях параметров (дроби, скобки, pi), при котором min < max; на лог-оси — > 0.
// Неподходящее молча не применяется: в поле остаётся прежнее значение.
static void axis_range_inputs(AxisInfo& ax, const char* tag, bool positive_only) {
    char lo_buf[48], hi_buf[48];
    std::snprintf(lo_buf, sizeof(lo_buf), "%.10g", ax.view_min);
    std::snprintf(hi_buf, sizeof(hi_buf), "%.10g", ax.view_max);
    auto accept = [&](const char* text, bool is_min) {
        double v = 0.0;
        if (!parse_num_checked(text, v) || !std::isfinite(v)) return;
        if (positive_only && !(v > 0.0)) return;
        const double lo = is_min ? v : ax.view_min, hi = is_min ? ax.view_max : v;
        if (!(lo < hi)) return;
        ax.view_min = lo; ax.view_max = hi;
        ax.user_range = true;
    };
    char id[32];
    ImGui::SetNextItemWidth(120);
    std::snprintf(id, sizeof(id), "min##%s", tag);
    if (ImGui::InputText(id, lo_buf, sizeof(lo_buf), ImGuiInputTextFlags_EnterReturnsTrue)) accept(lo_buf, true);
    ImGui::SetNextItemWidth(120);
    std::snprintf(id, sizeof(id), "max##%s", tag);
    if (ImGui::InputText(id, hi_buf, sizeof(hi_buf), ImGuiInputTextFlags_EnterReturnsTrue)) accept(hi_buf, false);
}

// Границы оси по данным: lo/hi — в координатах VBO (на лог-оси там log10). Возвращает мировые
// значения с запасом frac (по умолчанию 5%); на лог-оси запас — в ЛОГ-домене: линейные 5% от диапазона 0.1..14 дали
// бы view_min = -0.595, ось ушла бы в минус и лог-режим молча выключился бы сам. Вырожденный
// лог-диапазон (одно значение) раздвигается на полдекады — как линейный на единицу.
// frac — доля размаха с каждой стороны (Plot2DView::pad_frac); degenerate_rel — см.
// Plot2DView::pad_degenerate_rel.
static void axis_range_from_data(double lo, double hi, bool log_axis, bool pad,
                                 double frac, bool degenerate_rel,
                                 double& wlo, double& whi) {
    if (log_axis) {
        double lpad = pad ? (hi - lo) * frac : 0.0;
        if (pad && lpad < 1e-9 && hi - lo < 1e-9) lpad = 0.5;
        wlo = std::pow(10.0, lo - lpad);
        whi = std::pow(10.0, hi + lpad);
    } else {
        double p = pad ? (hi - lo) * frac : 0.0;
        // Порог вырожденности относительный для данных меньше единицы: ошибки порядка
        // 1e-11 с размахом 1e-11 — не константа, и абсолютный 1e-9 раздувал ось до ±1.
        // Для |y| >= 1 порог прежний, 1e-9.
        const double scale = std::max(std::fabs(lo), std::fabs(hi));
        const double thr = 1e-9 * std::min(1.0, scale);
        if (pad && (p < thr || p == 0.0)) {
            const double rel = scale * frac;
            p = (degenerate_rel && rel >= 1e-9) ? rel : 1.0;
        }
        wlo = lo - p;
        whi = hi + p;
    }
}

bool Plot2DView::data_bbox(double& xmin, double& xmax, double& ymin, double& ymax) const {
    if (!own_bbox_)
        return render_visible_mask_.empty()
               ? series_cache_.bbox(xmin, xmax, ymin, ymax)
               : series_cache_.bbox_filtered(xmin, xmax, ymin, ymax, render_visible_mask_);
    const double inf = std::numeric_limits<double>::infinity();
    xmin = inf; xmax = -inf; ymin = inf; ymax = -inf;
    for (size_t k = 0; k < series_bbox_.size(); ++k) {
        if (k < render_visible_mask_.size() && !render_visible_mask_[k]) continue;
        const auto& b = series_bbox_[k];
        if (std::isfinite(b[0])) { xmin = std::min(xmin, b[0]); xmax = std::max(xmax, b[1]); }
        if (std::isfinite(b[2])) { ymin = std::min(ymin, b[2]); ymax = std::max(ymax, b[3]); }
    }
    return xmin <= xmax && ymin <= ymax;
}

void Plot2DView::do_autofit() {
    double xmin, xmax, ymin, ymax;
    bool ok = data_bbox(xmin, xmax, ymin, ymax);
    if (ok) {
        double wxmin, wxmax, wymin, wymax;
        axis_range_from_data(xmin, xmax, series_xlog_cached, pad_x, pad_frac, pad_degenerate_rel, wxmin, wxmax);
        axis_range_from_data(ymin, ymax, series_ylog_cached, pad_y, pad_frac, pad_degenerate_rel, wymin, wymax);
        // A locked axis must survive autofit — pan/zoom/rect-zoom already skip
        // locked axes, but fit_request used to stomp them on every data change
        // (esp. visible in phase continuation, where each tick refit the view).
        // Ручной диапазон (user_range) переживает автоподгонку так же, как заблокированная ось.
        if (!shared_x_range && !x_axis.lock && !x_axis.user_range) {
            if (x_fit_use_explicit) {
                x_axis.view_min = x_fit_min;
                x_axis.view_max = x_fit_max;
            } else {
                x_axis.view_min = wxmin;
                x_axis.view_max = wxmax;
            }
        }
        if (!y_axis.lock && !y_axis.user_range) {
            if (y_fit_use_explicit) { y_axis.view_min = y_fit_min; y_axis.view_max = y_fit_max; }
            else                    { y_axis.view_min = wymin;     y_axis.view_max = wymax; }
        }
        view_valid = true;
    }
    else if (x_fit_use_explicit && !shared_x_range && !x_axis.lock && !x_axis.user_range) {
        // Нет данных, но есть явный X-диапазон → ось всё равно показываем.
        x_axis.view_min = x_fit_min;
        x_axis.view_max = x_fit_max;
        view_valid = true;
    }
    else if (y_fit_use_explicit && !y_axis.lock && !y_axis.user_range) {
        y_axis.view_min = y_fit_min;
        y_axis.view_max = y_fit_max;
        view_valid = true;
    }
    else if (shared_x_range) view_valid = true;
}

void Plot2DView::fit_x() {
    x_axis.user_range = false;   // явный Auto fit отменяет ручной диапазон
    if (x_fit_use_explicit) {
        x_axis.view_min = x_fit_min;
        x_axis.view_max = x_fit_max;
        return;
    }
    double xmin, xmax, ymin, ymax;
    if (data_bbox(xmin, xmax, ymin, ymax))   // тот же перевод и лог-домен запаса, что в do_autofit
        axis_range_from_data(xmin, xmax, series_xlog_cached, pad_x, pad_frac, pad_degenerate_rel, x_axis.view_min, x_axis.view_max);
}

void Plot2DView::fit_y() {
    y_axis.user_range = false;   // явный Auto fit отменяет ручной диапазон
    if (y_fit_use_explicit) {
        y_axis.view_min = y_fit_min;
        y_axis.view_max = y_fit_max;
        return;
    }
    double xmin, xmax, ymin, ymax;
    if (data_bbox(xmin, xmax, ymin, ymax))
        axis_range_from_data(ymin, ymax, series_ylog_cached, pad_y, pad_frac, pad_degenerate_rel, y_axis.view_min, y_axis.view_max);
}

ImVec2 Plot2DView::data_to_screen(double x, double y) const {
    const double sx = last_xlog_ ? std::log10(x > 0.0 ? x : 1e-300) : x;
    const double sy = last_ylog_ ? std::log10(y > 0.0 ? y : 1e-300) : y;
    const double dx = last_sx1_ - last_sx0_, dy = last_sy1_ - last_sy0_;
    const float w = last_plot_max.x - last_plot_min.x, h = last_plot_max.y - last_plot_min.y;
    return ImVec2(last_plot_min.x + (float)(dx != 0.0 ? (sx - last_sx0_) / dx : 0.5) * w,
                  last_plot_min.y + (float)(dy != 0.0 ? (last_sy1_ - sy) / dy : 0.5) * h);
}

void Plot2DView::render(PlotRenderer& renderer,
    ImVec2 block_origin, ImVec2 avail_size,
    int owner_id,
    int data_generation,
    const std::vector<PlotSeriesInput>& series_in,
    const std::vector<bool>& init_visible,
    const std::vector<bool>& global_visible,
    bool fit_request, const std::vector<PlotXBand>* x_bands)
{
    // Вид окна (Axes display, Toolbar) — общий на окно и сохраняется в imgui.ini (plot_axis.h).
    // Ссылка берётся здесь: в попапе меню текущим окном будет уже сам попап.
    PlotWindowPrefs& wp = plot_window_prefs_current();
    const bool show_x_label = wp.x_label, show_x_ticks = wp.x_ticks;
    const bool show_y_label = wp.y_label, show_y_ticks = wp.y_ticks;
    // Инверсия осей — вид окна (переживает перезапуск, хранится в раскладках окон).
    x_axis.invert = wp.invert_x;
    y_axis.invert = wp.invert_y;
    const bool legend_on = show_legend && wp.legend;

    // 1. Пересобираем кэш, если сменилось поколение данных ИЛИ режим осей. Лог-ось переносит саму
    // координату: в VBO уходит log10, потому что GL рисует вершины аффинной make_ortho_mvp, а
    // логарифм не аффинен (см. XS/XW и YS/YW ниже). Флаги обязаны входить в условие перезаливки —
    // иначе переключение lin/log не тронуло бы уже залитый буфер и график остался бы в прежних
    // координатах. X логарифмический по сетке свипа (log_scale) или по выбору пользователя
    // (display_log), Y — только по выбору пользователя.
    const bool upload_xlog = x_axis.log_scale || x_axis.display_log;
    const bool upload_ylog = y_axis.display_log;
    const auto is_bar = [](const PlotSeriesInput& s) { return s.bar_width > 0 && std::isfinite(s.bar_width); };
    const bool has_bars = std::any_of(series_in.begin(), series_in.end(), is_bar);
    const bool upload_series = data_generation != series_generation ||
                               series_xlog_cached != upload_xlog || series_ylog_cached != upload_ylog ||
                               visible.size() != series_in.size();
    // Неположительная координата на лог-оси невыразима: уводим точку далеко за край (-300 в
    // лог-домене) вместо NaN, который испортил бы весь VBO. В начало координат и в границы
    // данных такие заглушки не идут.
    const double kLogOff = -300.0;
    auto tf = [kLogOff](double v, bool lg) { return lg ? ((v > 0.0) ? std::log10(v) : kLogOff) : v; };
    auto real = [kLogOff](double v, bool lg) { return !lg || v != kLogOff; };
    // Заливка VBO в текущем начале координат (series_origin_x_/y_). bbox кэша — абсолютный,
    // поэтому перезаливка с другим началом его не меняет.
    auto upload_cache = [&]() {
        series_cache_.clear();
        std::vector<double> log_buf;
        for (const auto& s : series_in) {
            if ((upload_xlog || upload_ylog) && s.points && s.n_points > 0) {
                log_buf.assign(s.points, s.points + (size_t)s.n_points * 2);
                for (size_t t = 0; t < log_buf.size(); t += 2) {
                    log_buf[t]     = tf(log_buf[t], upload_xlog);
                    log_buf[t + 1] = tf(log_buf[t + 1], upload_ylog);
                }
                series_cache_.upload(log_buf.data(), s.n_points,
                                     series_origin_x_, series_origin_y_);
            } else {
                series_cache_.upload(s.points, s.n_points,
                                     series_origin_x_, series_origin_y_);
            }
        }
    };
    if (upload_series) {
        bool count_changed = ((int)visible.size() != (int)series_in.size());
        // Свой bbox — при лог-Y и пользовательском лог-X; лог-сетка свипа без display_log
        // остаётся на прежнем (см. own_bbox_ в plot_view_2d.h).
        own_bbox_ = has_bars || upload_ylog || (upload_xlog && !x_axis.log_scale);
        // Начало координат для VBO: центр данных ПОСЛЕ лог-переноса, общий на весь
        // набор (матрица проекции одна на все серии). Проход по данным здесь дешевле
        // самой заливки и делается только при перезаливке.
        {
            const double inf = std::numeric_limits<double>::infinity();
            double xlo = inf, xhi = -inf, ylo = inf, yhi = -inf;
            series_bbox_.assign(series_in.size(), { inf, -inf, inf, -inf });
            for (size_t k = 0; k < series_in.size(); ++k) {
                const auto& s = series_in[k];
                if (!s.points || s.n_points <= 0) continue;
                auto& b = series_bbox_[k];
                const bool bars = is_bar(s);
                for (int i = 0; i < s.n_points; ++i) {
                    const double center = s.points[(size_t)i * 2 + 0];
                    const double x = tf(center, upload_xlog);
                    const double y = tf(s.points[(size_t)i * 2 + 1], upload_ylog);
                    if (real(x, upload_xlog)) {
                        if (x < xlo) xlo = x;  if (x > xhi) xhi = x;
                        if (x < b[0]) b[0] = x; if (x > b[1]) b[1] = x;
                    }
                    if (real(y, upload_ylog)) {
                        if (y < ylo) ylo = y;  if (y > yhi) yhi = y;
                        if (y < b[2]) b[2] = y; if (y > b[3]) b[3] = y;
                    }
                    if (bars) {
                        for (const double edge : {center - 0.5 * s.bar_width, center + 0.5 * s.bar_width}) {
                            const double bound = tf(edge, upload_xlog);
                            if (!std::isfinite(bound) || !real(bound, upload_xlog)) continue;
                            b[0] = std::min(b[0], bound); b[1] = std::max(b[1], bound);
                        }
                    }
                }
                if (bars && !upload_ylog && b[2] <= b[3]) { b[2] = std::min(b[2], 0.0); b[3] = std::max(b[3], 0.0); }
            }
            for (auto& b : series_bbox_) {   // нет ни одной точки по оси — NaN (см. data_bbox)
                if (!(b[0] <= b[1])) b[0] = b[1] = std::numeric_limits<double>::quiet_NaN();
                if (!(b[2] <= b[3])) b[2] = b[3] = std::numeric_limits<double>::quiet_NaN();
            }
            series_origin_x_ = (xlo <= xhi) ? (xlo + xhi) * 0.5 : 0.0;
            series_origin_y_ = (ylo <= yhi) ? (ylo + yhi) * 0.5 : 0.0;
        }
        upload_cache();
        series_xlog_cached = upload_xlog;
        series_ylog_cached = upload_ylog;
        series_generation = data_generation;
        // Не сбрасываем view_valid здесь: смена набора серий (вкл/выкл переменной через show_var)
        // не должна двигать вид. Автофит — только по fit_request или когда вида ещё не было.
        // Исключение: если число серий изменилось, старые индексы не годятся, поэтому локальную
        // видимость пересобираем из init_visible.
        if (count_changed) {
            visible.assign(series_in.size(), true);
            for (size_t k = 0; k < series_in.size() && k < init_visible.size(); ++k)
                visible[k] = init_visible[k];
        }
    }
    if (visible.size() != series_in.size()) // страховка от рассинхрона
        visible.resize(series_in.size(), true);

    // Итоговая видимость серии: глобальная (галочка вкладки) и локальная (легенда)
    auto eff_visible = [&](int k) -> bool {
        bool loc = (k < (int)visible.size()) ? visible[k] : true;
        bool glob = (k < (int)global_visible.size()) ? global_visible[k] : true;
        return loc && glob;
        };

    // Итоговый цвет серии: пользовательский override (ПКМ по строке легенды),
    // если он задан для этой подписи, поверх цвета от caller'а. Alpha всегда
    // caller'ская — за неё отвечают слайдеры Alpha в Phase/TimeDomain/Bif.
    auto series_color = [&](const PlotSeriesInput& s) -> ImVec4 {
        auto it = wp.series_colors.find(s.label);
        if (it == wp.series_colors.end()) return s.color;
        return ImVec4(it->second.x, it->second.y, it->second.z, s.color.w);
        };

    // Кэшируем маску видимости — её используют do_autofit/fit_x/fit_y, чтобы
    // НЕ включать скрытые серии (через легенду) в авто-диапазон осей.
    render_visible_mask_.resize(series_cache_.size());
    for (int k = 0; k < series_cache_.size(); ++k)
        render_visible_mask_[k] = eff_visible(k);

    // Переключили lin/log в меню оси: VBO уже перезалит в новом домене (шаг 1), маска готова —
    // теперь подгонка считает по правильным координатам.
    if (pending_fit_x_) { pending_fit_x_ = false; fit_x(); }
    if (pending_fit_y_) { pending_fit_y_ = false; fit_y(); }

    // Detect legend-toggle across frames (legend clicks flip visible[k] later in this render, so the
    // change lands in NEXT frame's mask). Any bit that flipped → autofit, so newly-visible series
    // come into view. Was asymmetric before: turning OFF shrunk the view via clamp, turning ON left
    // the clamp bounds wider but the view stayed zoomed.
    bool visibility_changed = false;
    if (render_visible_mask_prev_.size() == render_visible_mask_.size()) {
        for (size_t k = 0; k < render_visible_mask_.size(); ++k) {
            if (render_visible_mask_prev_[k] != render_visible_mask_[k]) {
                visibility_changed = true;
                break;
            }
        }
    }
    render_visible_mask_prev_ = render_visible_mask_;

    // 2. Автофит при первом показе или по явному запросу (fit_request)
    if (!view_valid || fit_request || visibility_changed) do_autofit();

    // Bounds for view clamping — computed once per frame, applied by clamp_view
    // below after all interactions. Padded on continuous data to match the 5%
    // autofit padding so a freshly-fit view is not immediately clipped; for
    // BD/LLE/LS the X-axis follows the explicit sweep range (no padding).
    double clamp_lo_x = 0.0, clamp_hi_x = 0.0, clamp_lo_y = 0.0, clamp_hi_y = 0.0;
    bool has_bounds_x = false, has_bounds_y = false;
    {
        double xmn, xmx, ymn, ymx;
        bool ok = data_bbox(xmn, xmx, ymn, ymx);
        if (x_fit_use_explicit) {
            clamp_lo_x = std::min(x_fit_min, x_fit_max);
            clamp_hi_x = std::max(x_fit_min, x_fit_max);
            has_bounds_x = true;
        } else if (ok) {
            // bbox снят с VBO, а на лог-оси там лежит log10(x) (см. заливку
            // выше). Границы клампа обязаны быть в тех же единицах, что
            // view_min/view_max, то есть МИРОВЫХ — иначе clamp_view ниже
            // сравнивает логарифм с мировым значением и переставляет вид в
            // лог-домен: свежий autofit тут же затирался, ось показывала
            // -4..-1 вместо 1e-4..0.1, а данные уезжали за край.
            // Пересчёт повторяет do_autofit операция в операцию, чтобы
            // только что подогнанный вид ровно совпал с границами и не был
            // сдвинут на первом же кадре.
            axis_range_from_data(xmn, xmx, series_xlog_cached, pad_x, pad_frac, pad_degenerate_rel, clamp_lo_x, clamp_hi_x);
            has_bounds_x = true;
        }
        if (y_fit_use_explicit) {
            clamp_lo_y = std::min(y_fit_min, y_fit_max);
            clamp_hi_y = std::max(y_fit_min, y_fit_max);
            has_bounds_y = true;
        } else if (ok) {
            // На лог-Y — так же, как по X: границы мировые, запас в лог-домене.
            axis_range_from_data(ymn, ymx, series_ylog_cached, pad_y, pad_frac, pad_degenerate_rel, clamp_lo_y, clamp_hi_y);
            has_bounds_y = true;
        }
    }
    auto clamp_view = [&]() {
        if (has_bounds_x && !x_axis.lock && !x_axis.user_range) {
            double rx = x_axis.view_max - x_axis.view_min;
            if (rx >= clamp_hi_x - clamp_lo_x) {
                x_axis.view_min = clamp_lo_x; x_axis.view_max = clamp_hi_x;
            } else {
                if (x_axis.view_min < clamp_lo_x) {
                    x_axis.view_min = clamp_lo_x; x_axis.view_max = clamp_lo_x + rx;
                }
                if (x_axis.view_max > clamp_hi_x) {
                    x_axis.view_max = clamp_hi_x; x_axis.view_min = clamp_hi_x - rx;
                }
            }
        }
        if (has_bounds_y && !y_axis.lock && !y_axis.user_range) {
            double ry = y_axis.view_max - y_axis.view_min;
            if (ry >= clamp_hi_y - clamp_lo_y) {
                y_axis.view_min = clamp_lo_y; y_axis.view_max = clamp_hi_y;
            } else {
                if (y_axis.view_min < clamp_lo_y) {
                    y_axis.view_min = clamp_lo_y; y_axis.view_max = clamp_lo_y + ry;
                }
                if (y_axis.view_max > clamp_hi_y) {
                    y_axis.view_max = clamp_hi_y; y_axis.view_min = clamp_hi_y - ry;
                }
            }
        }
    };

    // 3. Отступы и размеры
    // margin_left/bottom увеличены, чтобы вместить тики + центрированное
    // название оси (X — под тиками, Y — повернутое вертикально слева).
    float margin_left, margin_top, margin_right, margin_bottom;
    plot_2d_margins_for(y_axis, y_axis.name.empty() ? "y" : y_axis.name.c_str(),
                        margin_left, margin_top, margin_right, margin_bottom);
    // Скрытые в меню подписи и числа осей не держат места: график растёт на освободившееся —
    // но только в своём направлении (слева у Y, снизу у X).
    if (!show_y_ticks || !show_y_label) {
        margin_left = show_y_ticks
            ? plot_y_axis_margin(y_axis, "")
            : plot_left_margin_for_width(0.0f, show_y_label);
    }
    margin_bottom = plot_bottom_margin_for(show_x_ticks, show_x_label);
    // Верх и право — постоянные, даже без чисел осей: тики Y не должны менять высоту графика,
    // а тики X — ширину, иначе рамки соседних окон с разными галками перестают совпадать.
    // Полоса подписей x_bands — поверх итогового верхнего поля; общий левый отступ
    // (выравнивание соседних окон) главнее локального.
    const float band_height = x_bands ? ImGui::GetFontSize() + 5.0f : 0.0f;
    if (!wp.fit_pane) {
        margin_top += band_height;
        if (shared_margin_left > 0) margin_left = shared_margin_left;
    } else {
        // Fit to pane: каждое поле узкое, если ему нечего держать. Ось X (числа или имя) держит
        // низ, а слева и справа — запас под крайние числа; ось Y держит лево, а сверху и снизу —
        // запас под крайние числа. Общий левый отступ соседних окон выравнивает подписи Y — без
        // них он не нужен.
        const bool x_shown = show_x_ticks || show_x_label;
        const bool y_shown = show_y_ticks || show_y_label;
        const float compact = plot_compact_margin();
        if (y_shown && shared_margin_left > 0) margin_left = shared_margin_left;
        if (!y_shown && !x_shown) margin_left = compact;
        if (!x_shown) margin_right = compact;
        if (!y_shown) margin_top = compact;
        if (!x_shown && !y_shown) margin_bottom = compact;
        margin_top += band_height;
    }
    // Записи легенды — до полей: положение *outside забирает место у поля графика.
    std::vector<LegendEntry> legend_entries;
    ImVec2 legend_sz(0.0f, 0.0f);
    if (legend_on) {
        legend_entries.reserve(series_in.size());
        for (const auto& s : series_in) {
            LegendEntry e{ s.label, series_color(s) };
            // Квадрат в легенде ОПОЗНАЁТ серию, поэтому всегда непрозрачен:
            // слайдер Alpha гасит саму кривую, а не ярлык. Полупрозрачный
            // маркер к тому же сливался с фоном легенды, а на скрытой записи
            // (visible == false) множился на 0.35 и исчезал совсем.
            e.color.w = 1.0f;
            legend_entries.push_back(e);
        }
        legend_sz = legend_size(legend_entries, global_visible, wp.legend_place.columns);
        legend_reserve_margins(wp.legend_place.location, legend_sz,
                               margin_left, margin_top, margin_right, margin_bottom);
    }
    last_margin_left   = margin_left;
    last_margin_top    = margin_top;
    last_margin_right  = margin_right;
    last_margin_bottom = margin_bottom;

    int plot_w = std::max(64, (int)(avail_size.x - margin_left - margin_right));
    int plot_h = std::max(64, (int)(avail_size.y - margin_top - margin_bottom));

    ImGui::Dummy(avail_size);
    // Левый верхний угол картинки — на целом пикселе: сюда идёт AddImage с
    // FBO, и дробный origin размывал бы всю картинку билинейной выборкой, а
    // рамку и тики смещал бы на полпикселя относительно неё.
    ImVec2 img_pos = ImVec2(std::floor(block_origin.x + margin_left),
                            std::floor(block_origin.y + margin_top));

    double ex0, ex1, ey0, ey1;
    axis_effective(x_axis, ex0, ex1);
    axis_effective(y_axis, ey0, ey1);

    // Логарифмическая ось X
    // Реализована переносом координаты: на экран (VBO, MVP, тики, курсор,
    // крест) уходит log10(x), наружу — view_min/max, snap_x, crosshair_x,
    // колбэки, подписи — всё остаётся МИРОВЫМ. XS/XW — единственная пара
    // переходов, через неё обязаны идти все X-формулы ниже.
    //
    // Активна только при положительных границах: чекбокс можно включить до
    // Run, и log10(<=0) отравил бы NaN'ом весь кадр. Концы диапазона в обоих
    // режимах совпадают, поэтому подписи границ на оси остаются на месте.
    const bool xlog = (x_axis.log_scale || x_axis.display_log) && std::min(ex0, ex1) > 0.0;
    auto XS = [xlog](double w) { return xlog ? std::log10(w > 0.0 ? w : 1e-300) : w; };
    auto XW = [xlog](double s) { return xlog ? std::pow(10.0, s) : s; };
    const double sx0 = XS(ex0), sx1 = XS(ex1);
    // То же для Y (AxisInfo::display_log): YS/YW — единственная пара переходов для всех
    // Y-формул экрана ниже (MVP, Y(), курсор, зум, пан, рамка, крест, подсказки).
    const bool ylog = y_axis.display_log && std::min(ey0, ey1) > 0.0;
    auto YS = [ylog](double w) { return ylog ? std::log10(w > 0.0 ? w : 1e-300) : w; };
    auto YW = [ylog](double s) { return ylog ? std::pow(10.0, s) : s; };
    const double sy0 = YS(ey0), sy1 = YS(ey1);

    // Зум вокруг точки и сдвиг — в экранной координате: на лог-оси
    // арифметика по мировым значениям увела бы вид от курсора.
    auto zoom_x_about = [&](double center_w, double scale) {
        const double c = XS(center_w);
        x_axis.view_min = XW(c + (XS(x_axis.view_min) - c) * scale);
        x_axis.view_max = XW(c + (XS(x_axis.view_max) - c) * scale);
    };
    auto pan_x_by_px = [&](double dpx) {
        const double d = -dpx / (double)plot_w * (sx1 - sx0);
        x_axis.view_min = XW(XS(x_axis.view_min) + d);
        x_axis.view_max = XW(XS(x_axis.view_max) + d);
    };
    auto zoom_y_about = [&](double center_w, double scale) {
        const double c = YS(center_w);
        y_axis.view_min = YW(c + (YS(y_axis.view_min) - c) * scale);
        y_axis.view_max = YW(c + (YS(y_axis.view_max) - c) * scale);
    };
    // Сдвиг вниз по экрану (dpx > 0) поднимает вид — как прежний линейный пан по Y.
    auto pan_y_by_px = [&](double dpx) {
        const double d = dpx / (double)plot_h * (sy1 - sy0);
        y_axis.view_min = YW(YS(y_axis.view_min) + d);
        y_axis.view_max = YW(YS(y_axis.view_max) + d);
    };
    // Мировой Y под экранной долей высоты my (0 — низ, 1 — верх).
    auto y_at = [&](double my) { return YW(sy0 + my * (sy1 - sy0)); };

    // Начало координат VBO — центр данных; если вид ушёл от него на много своих ширин
    // (зум в основную полосу при редких выбросах до max_value), float-вершины теряют
    // разряды и точки ложатся ступеньками. Тогда переливаем VBO в центре вида: при
    // отношении сдвиг/ширина <= 1e3 ошибка float ~1e3*6e-8 ширины — сотые доли пикселя.
    bool reoriginated = false;
    {
        constexpr double kMaxOffsetPerSpan = 1e3;
        const double vx = std::abs(sx1 - sx0), vy = std::abs(sy1 - sy0);
        const double cx = 0.5 * (sx0 + sx1), cy = 0.5 * (sy0 + sy1);
        const bool far_x = vx > 0.0 && std::isfinite(cx) && std::abs(cx - series_origin_x_) > kMaxOffsetPerSpan * vx;
        const bool far_y = vy > 0.0 && std::isfinite(cy) && std::abs(cy - series_origin_y_) > kMaxOffsetPerSpan * vy;
        if ((far_x || far_y) && series_cache_.size() > 0) {
            if (far_x) series_origin_x_ = cx;
            if (far_y) series_origin_y_ = cy;
            upload_cache();
            reoriginated = true;
        }
    }

    // Одноцветная линия Custom line style, которая идёт GL-путём (см. gpu_thick_lines).
    // Полупрозрачная одноцветная линия идёт этим путём всегда: GL-путь рисует её ломаной со
    // стыками без перекрытия (draw_polyline_2d), а посегментный ImDrawList накладывал бы альфу
    // повторно на каждом стыке — тёмные «крестики» и шершавый край.
    auto gpu_thick_line_series = [this, &series_color](const PlotSeriesInput* si) {
        return imdraw_lines && si && !si->values && !si->segment_order
            && (gpu_thick_lines || series_color(*si).w < 0.999f);
    };

    // 4. FBO render
    float br, bg, bb, ba;
    plot_bg_color(br, bg, bb, ba);
    // Сетка под данными (Show -> Grid over data выключено): кадр данных — с прозрачным фоном,
    // под него ImDrawList кладёт фон плота и линии сетки (см. «5. Вывод FBO»).
    const bool grid_under = wp.grid && !wp.grid_on_top;
    const bool grid_top   = wp.grid && wp.grid_on_top;
    const float fbo_a     = grid_under ? 0.0f : ba;
    // Прозрачный кадр очищается в чёрный (0,0,0,0): тогда сглаженные края, сжатые MSAA, и
    // полупрозрачные линии лежат в нём с premultiplied-цветом (c·a, a), и в «5. Вывод FBO» он
    // кладётся смешиванием (ONE, 1 − SRC_ALPHA). Очистка в цвет фона с обычным (SRC_ALPHA, …)
    // при выводе умножала цвет на альфу второй раз — траектории тускнели при снятом Grid over data.
    const float fbo_r = grid_under ? 0.0f : br;
    const float fbo_g = grid_under ? 0.0f : bg;
    const float fbo_b = grid_under ? 0.0f : bb;
    float mvp[16];
    // Границы — в экранной координате: VBO залит тем же преобразованием.
    // В ТОМ ЖЕ начале координат, в котором залит VBO (см. series_origin_x_):
    // вычитание делается в double, поэтому границы окна становятся малыми по модулю,
    // и float-матрицы хватает с запасом даже на окне шириной 5e-7 около 0.15.
    make_ortho_mvp(sx0 - series_origin_x_, sx1 - series_origin_x_,
                   sy0 - series_origin_y_, sy1 - series_origin_y_, mvp);
    // Кэш готового кадра FBO: точки и линии (оси, курсор и ImDrawList-линии рисуются отдельно,
    // поверх). Ключ — всё, от чего зависит содержимое FBO; не изменилось — FBO не трогаем вовсе.
    // Многослойная ломаная (draw_polyline_2d) дорогая, и без кэша её перерисовка каждый кадр
    // интерфейса садила производительность.
    unsigned long long frame_key = 0;
    if (!series_in.empty() && !has_bars) {
        frame_key = 1469598103934665603ull;
        const auto mix = [&frame_key](const auto& value) {
            const auto* bytes = reinterpret_cast<const unsigned char*>(&value);
            for (size_t i = 0; i < sizeof(value); ++i) {
                frame_key ^= bytes[i];
                frame_key *= 1099511628211ull;
            }
        };
        mix(this); mix(owner_id); mix(data_generation); mix(series_in.size());
        mix(mvp); mix(br); mix(bg); mix(bb); mix(fbo_a);
        for (size_t k = 0; k < series_in.size(); ++k) {
            const bool visible = eff_visible((int)k);
            mix(visible);
            if (!visible) continue;
            const PlotSeriesInput& s = series_in[k];
            const ImVec4 color = series_color(s);
            mix(color.x); mix(color.y); mix(color.z); mix(color.w);
            mix(s.points_override); mix(s.point_marker); mix(s.point_size_px);
            mix(s.values != nullptr); mix(s.segment_order != nullptr);
            mix(s.points); mix(s.n_points);
            mix(s.dash_period_px); mix(s.dash_on_px);
        }
        mix(point_alpha); mix(point_size_px); mix(point_marker);
        mix(points_mode); mix(points_with_lines); mix(imdraw_lines); mix(gpu_thick_lines);
        mix(line_thickness_px);
        if (frame_key == 0) frame_key = 1;
    }
    const bool frame_cached = frame_key != 0 && !upload_series && !reoriginated && renderer.content_key() == frame_key &&
                              renderer.width() == plot_w && renderer.height() == plot_h;
    // Линия серии k в FBO — ломаной со скошенными стыками (draw_polyline_2d) по точкам,
    // прорежённым в экранных координатах; индексы кэшируются до смены данных, вида или размера.
    // Нет программы ломаной — прежняя линия из капсул (draw_line_thick_2d).
    line_idx_cache_.resize(series_cache_.size());
    auto draw_series_line = [&](int k, const PlotSeriesInput* si, const GpuLineSeries& g,
                                const float color[4], float width) {
        // Непрозрачная линия (альфа × покрытие ≥ 1): наложения не видны, и многослойный разбор
        // с прореживанием на CPU — пустая трата. Капсулы одним проходом прямо из VBO; это и путь
        // по умолчанию (1 px, альфа 1), и continuation, где данные меняются каждый кадр.
        // Пунктир живёт только в ломаной (ему нужна длина дуги в px) — мимо капсул.
        const bool dashed = si && si->dash_period_px > 0.0f;
        if (!dashed && color[3] * std::min(width, 1.0f) >= 0.999f &&
            renderer.draw_line_capsules_2d(g.vbo, g.point_count, mvp, color, width))
            return;
        if (si && si->points && si->n_points == g.point_count) {
            unsigned long long key = 1469598103934665603ull;
            auto mix = [&key](const auto& v) {
                const auto* b = reinterpret_cast<const unsigned char*>(&v);
                for (size_t i = 0; i < sizeof(v); ++i) { key ^= b[i]; key *= 1099511628211ull; }
            };
            mix(data_generation); mix(si->points); mix(si->n_points); mix(sx0); mix(sx1);
            mix(sy0); mix(sy1); mix(plot_w); mix(plot_h); mix(xlog); mix(ylog);
            mix(series_origin_x_); mix(series_origin_y_);
            LineIdxCache& lc = line_idx_cache_[(size_t)k];
            if (lc.key != key || !lc.built) {
                lc.key = key;
                lc.built = true;
                lc.xys.clear(); lc.first.clear(); lc.count.clear();
                const double kx = (double)plot_w / (sx1 - sx0), ky = (double)plot_h / (sy1 - sy0);
                const int n = si->n_points;
                bool open = false;
                double lx = 0.0, ly = 0.0, s = 0.0;
                auto close_strip = [&lc]() {
                    if (!lc.count.empty() && lc.count.back() < 2) {   // одиночная точка — не ломаная
                        lc.xys.resize(lc.xys.size() - 3 * (size_t)lc.count.back());
                        lc.first.pop_back(); lc.count.pop_back();
                    }
                };
                for (int i = 0; i < n; ++i) {
                    const double wx = XS(si->points[2 * i]), wy = YS(si->points[2 * i + 1]);
                    const double px = (wx - sx0) * kx, py = (wy - sy0) * ky;
                    if (!std::isfinite(px) || !std::isfinite(py)) {
                        if (open) close_strip();
                        open = false;
                        continue;
                    }
                    if (open) {
                        const double dx = px - lx, dy = py - ly;
                        const double d2 = dx * dx + dy * dy;
                        if (d2 < 0.5625 && i != n - 1) continue;   // < 0.75 px
                        s += std::sqrt(d2);
                    } else {
                        lc.first.push_back((int)(lc.xys.size() / 3));
                        lc.count.push_back(0);
                        open = true;
                    }
                    lc.xys.push_back((float)(wx - series_origin_x_));
                    lc.xys.push_back((float)(wy - series_origin_y_));
                    lc.xys.push_back((float)s);
                    ++lc.count.back();
                    lx = px; ly = py;
                }
                if (open) close_strip();
            }
            if (renderer.draw_polyline_2d(lc.xys, lc.first, lc.count, mvp, color, width,
                                          si->dash_period_px, si->dash_on_px)) return;
        }
        renderer.draw_line_thick_2d(g.vbo, g.point_count, mvp, color, width);
    };
    if (!frame_cached) {
        renderer.begin_frame(plot_w, plot_h, fbo_r, fbo_g, fbo_b, fbo_a);
        for (int k = (int)series_cache_.size() - 1; k >= 0; --k) {
            if (!eff_visible(k)) continue;
            const GpuLineSeries& g = series_cache_.get(k);
            if (!g.valid()) continue;
            const PlotSeriesInput* si = (k < (int)series_in.size()) ? &series_in[k] : nullptr;
            if (si && is_bar(*si)) continue;
            ImVec4 c = si ? series_color(*si) : ImVec4(1, 1, 1, 1);
            float color[4] = { c.x, c.y, c.z, c.w };
            // Per-series override (см. PlotSeriesInput::points_override) имеет
            // приоритет над флагом вью. Точечные серии рисуются здесь ВСЕГДА,
            // даже при imdraw_lines — ImDrawList-проход ниже их пропускает.
            bool  as_points = points_mode;
            int   marker    = point_marker;
            float psize     = point_size_px;
            if (si && si->points_override >= 0) {
                as_points = (si->points_override == 1);
                marker    = si->point_marker;
                if (si->point_size_px > 0.0f) psize = si->point_size_px;
            }
            if (as_points) {
                // Points + линия: линия первой, точки поверх (обе в FBO).
                if (points_with_lines && !(si && si->points_override == 1)) {
                    draw_series_line(k, si, g, color, imdraw_lines ? line_thickness_px : 1.0f);
                    // Точки поверх — со смешиванием (шейдерный квадрат, PointMarker 1): старый сплошной
                    // GL-пойнт пишет α цвета прямо в текстуру плота, и плотные точки закрашивали
                    // траекторию ровным бледным тоном вместо накопления полупрозрачных витков.
                    if (marker < 0) marker = 1;
                }
                float pcolor[4] = { color[0], color[1], color[2], color[3] };
                if (point_alpha >= 0.0f && !(si && si->points_override >= 0)) {
                    pcolor[3] = point_alpha;
                    if (marker < 0) marker = 1;   // альфа — только со смешиванием (см. выше)
                }
                renderer.draw_points(g.vbo, g.point_count, mvp, pcolor, psize, marker);
            }
            else if (!imdraw_lines)
                // Обычная GL-линия — той же ломаной, что толстая: сглаженный край, стыки без
                // перекрытия. Толщина 1 px — ровно та, что давал прежний glLineWidth.
                draw_series_line(k, si, g, color, 1.0f);
            else if (gpu_thick_line_series(si))
                draw_series_line(k, si, g, color, line_thickness_px);
        }
        renderer.end_frame();
        renderer.set_content_key(frame_key);
    }

    // Шаг данных по X — по первым двум точкам каждой видимой серии (наименьший): ось сама
    // шага интегрирования не знает, а крайний круглый тик (0, 500) отстоит от первой/последней
    // точки ровно на долю шага. Два шага — допуск крайних подписей (AxisInfo::edge_tick_tol).
    {
        double ds = 0.0;
        for (int k = 0; k < (int)series_in.size(); ++k) {
            const PlotSeriesInput& s = series_in[k];
            if (!eff_visible(k) || !s.points || s.n_points < 2 || is_bar(s)) continue;
            const double d = std::fabs(s.points[2] - s.points[0]);
            if (std::isfinite(d) && d > 0.0 && (ds == 0.0 || d < ds)) ds = d;
        }
        x_axis.edge_tick_tol = 2.0 * ds;
    }
    // Snap-to-node тиков X — активируется, когда caller выставил snap-конфиг
    // (1D Bif/LLE/LS). Оси других графиков (Phase/TimeDomain) идут по дефолту
    // без snap.
    const double snap_axis_lo = std::min(snap_x_min, snap_x_max);
    const double snap_axis_hi = std::max(snap_x_min, snap_x_max);
    const int    snap_axis_n  = (snap_x_to_grid && snap_x_n > 1) ? snap_x_n : 0;
    // Только линии сетки (подписи рисует шаг 8): под кадром данных или поверх всего.
    auto draw_grid_lines = [&](ImDrawList* d) {
        const ImU32 cg = plot_col_grid();
        draw_axis_x_grid(d, x_axis, img_pos, (float)plot_w, (float)plot_h, cg, 0,
                         snap_axis_lo, snap_axis_hi, snap_axis_n, false, true);
        draw_axis_y_grid(d, y_axis, img_pos, (float)plot_w, (float)plot_h, cg, 0, false, true);
    };

    // 5. Вывод FBO
    ImDrawList* dl = ImGui::GetWindowDrawList();
    if (grid_under) {
        // Кадр данных прозрачен вне данных: под ним — фон плота и сетка.
        dl->AddRectFilled(img_pos, ImVec2(img_pos.x + plot_w, img_pos.y + plot_h),
                          ImGui::ColorConvertFloat4ToU32(ImVec4(br, bg, bb, ba)));
        draw_grid_lines(dl);
        // Кадр premultiplied (см. fbo_r): смешивание ONE, 1 − SRC_ALPHA только на эту картинку.
        dl->AddCallback([](const ImDrawList*, const ImDrawCmd*) {
            glBlendFuncSeparate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
        }, nullptr);
    }
    dl->AddImage((ImTextureID)(intptr_t)renderer.texture_id(),
        img_pos, ImVec2(img_pos.x + plot_w, img_pos.y + plot_h),
        ImVec2(0, 1), ImVec2(1, 0));
    if (grid_under) dl->AddCallback(ImDrawCallback_ResetRenderState, nullptr);
    if (x_bands && sx1 != sx0) {
        const float strip_top = img_pos.y - band_height;
        dl->PushClipRect(ImVec2(img_pos.x, strip_top), ImVec2(img_pos.x + plot_w, img_pos.y + plot_h), true);
        const double left = std::min(ex0, ex1), right = std::max(ex0, ex1);
        const auto pixel_x = [&](double x) { return img_pos.x + (float)((XS(x) - sx0) / (sx1 - sx0)) * plot_w; };
        for (const auto& band : *x_bands) {
            const double begin = std::max(left, band.begin), end = std::min(right, band.end);
            if (begin >= end) continue;
            const float a = pixel_x(begin), b = pixel_x(end);
            const float x0 = std::min(a, b), x1 = std::max(a, b);
            const auto tint = [&](float alpha) {
                return ImGui::ColorConvertFloat4ToU32(ImVec4(band.color.x, band.color.y, band.color.z, alpha * band.color.w));
            };
            dl->AddRectFilled(ImVec2(x0, img_pos.y), ImVec2(x1, img_pos.y + plot_h), tint(0.13f));
            dl->AddRectFilled(ImVec2(x0, strip_top), ImVec2(x1, img_pos.y - 1.0f), tint(0.42f));
            const float width = x1 - x0 - 6.0f;
            const char* label = band.label.c_str();
            if (ImGui::CalcTextSize(label).x > width) label = band.short_label.c_str();
            if (*label && ImGui::CalcTextSize(label).x <= width)
                dl->AddText(ImVec2(x0 + 3.0f, strip_top + 2.0f), plot_col_text(), label);
            if (ImGui::IsWindowHovered() && ImGui::IsMouseHoveringRect(ImVec2(x0, strip_top), ImVec2(x1, img_pos.y)))
                ImGui::SetTooltip("%s", band.tooltip.c_str());
        }
        dl->PopClipRect();
    }

    // 6. Legend — INTERACT-проход. Клики по entry-элементам обрабатываем ЗДЕСЬ,
    // ДО плота-InvisibleButton (line ~178), чтобы легенда получала клики как
    // и раньше. Сам визуал легенды рисуем в самом конце — тогда линии данных
    // (imdraw_lines-путь ниже) не перекроют её.
    LegendRightClick legend_rclick;   // ПКМ по легенде: квадрат -> цвет, мимо -> меню плота
    LegendFrame legend_frame;
    legend_frame.plot_min  = img_pos;
    legend_frame.plot_max  = ImVec2(img_pos.x + plot_w, img_pos.y + plot_h);
    legend_frame.block_min = block_origin;
    legend_frame.block_max = ImVec2(block_origin.x + avail_size.x, block_origin.y + avail_size.y);
    if (legend_on && wp.legend_place.location == kLegendBest && legend_sz.x > 0.0f && sx1 != sx0 && sy1 != sy0) {
        // best (как в MATLAB): внутреннее положение, под которым меньше всего точек видимых
        // серий. Точки — с шагом, не больше ~4000 на серию: важна доля, а не точный счёт.
        // При равенстве — первое по порядку MATLAB (northeast, northwest, ...).
        int counts[kLegendWest + 1] = {};
        ImVec2 mins[kLegendWest + 1];
        for (int loc = 0; loc <= kLegendWest; ++loc)
            mins[loc] = legend_origin(loc, wp.legend_place, legend_sz, legend_frame);
        const double kx = plot_w / (sx1 - sx0), ky = plot_h / (sy1 - sy0);
        for (int k = 0; k < (int)series_in.size(); ++k) {
            const PlotSeriesInput& s = series_in[k];
            if (!eff_visible(k) || !s.points || s.n_points <= 0) continue;
            const int step = std::max(1, s.n_points / 4000);
            for (int i = 0; i < s.n_points; i += step) {
                const float px = img_pos.x + (float)((XS(s.points[2 * i]) - sx0) * kx);
                const float py = img_pos.y + (float)((sy1 - YS(s.points[2 * i + 1])) * ky);
                if (!std::isfinite(px) || !std::isfinite(py)) continue;
                for (int loc = 0; loc <= kLegendWest; ++loc)
                    if (px >= mins[loc].x && px <= mins[loc].x + legend_sz.x &&
                        py >= mins[loc].y && py <= mins[loc].y + legend_sz.y) ++counts[loc];
            }
        }
        legend_frame.best = (int)(std::min_element(counts, counts + kLegendWest + 1) - counts);
    }
    if (legend_on)
        draw_legend(dl, legend_frame, wp.legend_place, legend_entries, visible, global_visible,
                    owner_id, LegendPass::Interact, &legend_rclick);

    // 7. Зоны взаимодействия
    ImGui::SetCursorScreenPos(ImVec2(img_pos.x, img_pos.y + plot_h));
    char id_buf[48];
    std::snprintf(id_buf, sizeof(id_buf), "##xaxis_%d", owner_id);
    ImGui::InvisibleButton(id_buf, ImVec2((float)plot_w, margin_bottom),
        ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight);
    bool xax_h = ImGui::IsItemHovered();
    bool xax_a = ImGui::IsItemActive();
    bool xax_dbl = xax_h && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left);

    ImGui::SetCursorScreenPos(ImVec2(img_pos.x - margin_left, img_pos.y));
    std::snprintf(id_buf, sizeof(id_buf), "##yaxis_%d", owner_id);
    ImGui::InvisibleButton(id_buf, ImVec2(margin_left, (float)plot_h),
        ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight);
    bool yax_h = ImGui::IsItemHovered();
    bool yax_a = ImGui::IsItemActive();
    bool yax_dbl = yax_h && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left);

    ImGui::SetCursorScreenPos(img_pos);
    std::snprintf(id_buf, sizeof(id_buf), "##plot_%d", owner_id);
    ImGui::InvisibleButton(id_buf, ImVec2((float)plot_w, (float)plot_h),
        ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight);
    last_sx0_ = sx0; last_sx1_ = sx1; last_sy0_ = sy0; last_sy1_ = sy1;
    last_xlog_ = xlog; last_ylog_ = ylog;
    last_plot_min = img_pos;
    last_plot_max = ImVec2(img_pos.x + (float)plot_w, img_pos.y + (float)plot_h);
    if (plot_probe_enabled()) {   // UI tests: data -> screen of this frame's view (plot_axis.h)
        const float pw = (float)plot_w, ph = (float)plot_h;
        plot_probe_note(ImGui::GetItemID(), [=](double x, double y) {
            return ImVec2(img_pos.x + (float)((XS(x) - sx0) / (sx1 - sx0)) * pw,
                          img_pos.y + (float)((sy1 - YS(y)) / (sy1 - sy0)) * ph);
        });
    }
    bool plot_h_ov = ImGui::IsItemHovered();
    bool plot_a = ImGui::IsItemActive();
    bool plot_dbl = plot_h_ov && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left);

    // 8. Сетка, оси
    ImU32 col_grid = plot_col_grid();
    ImU32 col_axis = plot_col_axis();
    ImU32 col_text = plot_col_text();
    // Подписи тиков; линии сетки — под кадром данных (выше) или поверх линий ImDrawList (ниже).
    draw_axis_x_grid(dl, x_axis, img_pos, (float)plot_w, (float)plot_h, col_grid, col_text,
                     snap_axis_lo, snap_axis_hi, snap_axis_n, show_x_ticks, false);
    draw_axis_y_grid(dl, y_axis, img_pos, (float)plot_w, (float)plot_h, col_grid, col_text,
                     show_y_ticks, false);

    double vrx = sx1 - sx0;
    double vry = sy1 - sy0;
    auto X = [&](double x) { return img_pos.x + (float)((XS(x) - sx0) / vrx) * plot_w; };
    auto Y = [&](double y) { return img_pos.y + (float)((sy1 - YS(y)) / vry) * plot_h; };

    if (show_zero_x && std::min(ex0, ex1) <= 0 && std::max(ex0, ex1) >= 0)
        dl->AddLine(ImVec2(X(0), img_pos.y), ImVec2(X(0), img_pos.y + plot_h), col_axis, 1.5f);
    if (show_zero_y && !ylog && std::min(ey0, ey1) <= 0 && std::max(ey0, ey1) >= 0)
        dl->AddLine(ImVec2(img_pos.x, Y(0)), ImVec2(img_pos.x + plot_w, Y(0)), col_axis, 1.5f);

    if (has_bars && vrx != 0 && vry != 0) {
        const double left = std::min(ex0, ex1), right = std::max(ex0, ex1);
        const double bottom = std::min(ey0, ey1), top = std::max(ey0, ey1);
        const double baseline = ylog ? bottom : 0.0;
        const double mouse_x = XW(sx0 + vrx * (ImGui::GetIO().MousePos.x - img_pos.x) / plot_w);
        dl->PushClipRect(img_pos, ImVec2(img_pos.x + plot_w, img_pos.y + plot_h), true);
        for (size_t k = 0; k < series_in.size(); ++k) {
            const auto& s = series_in[k];
            if (!is_bar(s) || !s.points || !eff_visible((int)k)) continue;
            const ImVec4 c = series_color(s);
            const ImU32 fill = ImGui::ColorConvertFloat4ToU32(ImVec4(c.x, c.y, c.z, c.w * 0.78f));
            const ImU32 border = ImGui::ColorConvertFloat4ToU32(c);
            for (int i = 0; i < s.n_points; ++i) {
                const double center = s.points[(size_t)i * 2], height = s.points[(size_t)i * 2 + 1];
                if (!std::isfinite(center) || !std::isfinite(height)) continue;
                const double a = center - 0.5 * s.bar_width, b = center + 0.5 * s.bar_width;
                const double lo = std::max(left, a), hi = std::min(right, b);
                if (lo >= hi) continue;
                if (plot_h_ov && !ImGui::GetIO().KeyShift && mouse_x >= a && (mouse_x < b || (i + 1 == s.n_points && mouse_x == b)))
                    ImGui::SetTooltip("Bin: %.6g to %.6g\n%s: %.6g", a, b, s.label.c_str(), height);
                if (ylog && height <= 0) continue;
                const double ylo = std::max(bottom, std::min(baseline, height));
                const double yhi = std::min(top, std::max(baseline, height));
                if (ylo >= yhi) continue;
                const float x0 = std::min(X(lo), X(hi)), x1 = std::max(X(lo), X(hi));
                const float gap = x1 - x0 > 6.0f ? 0.75f : 0.0f;
                const ImVec2 p0(x0 + gap, std::min(Y(ylo), Y(yhi))), p1(x1 - gap, std::max(Y(ylo), Y(yhi)));
                dl->AddRectFilled(p0, p1, fill);
                if (x1 - x0 > 3.0f) dl->AddRect(p0, p1, border);
            }
        }
        dl->PopClipRect();
    }

    // Линии данных поверх осей через ImDrawList (только если imdraw_lines).
    // Рисуем посегментно (AddLine), а не AddPolyline — последняя на резких
    // скачках LLE/LS визуально «рвётся» из-за miter-joins при острых углах.
    // Толщина >1px надёжна (ImGui триангулирует), порядок: после осей.
    if (imdraw_lines) {
        ImVec2 cmin_clip = img_pos;
        ImVec2 cmax_clip(img_pos.x + plot_w, img_pos.y + plot_h);
        dl->PushClipRect(cmin_clip, cmax_clip, true);
        for (int k = (int)series_in.size() - 1; k >= 0; --k) {
            if (!eff_visible(k)) continue;
            const PlotSeriesInput& s = series_in[k];
            if (!s.points || s.n_points < 2 || is_bar(s)) continue;
            // Точечные серии (и Points + линия) уже нарисованы в GL-проходе.
            const bool as_pts = s.points_override >= 0 ? (s.points_override == 1) : points_mode;
            if (as_pts) continue;
            if (gpu_thick_line_series(&s)) continue;   // уже в FBO (GL-проход выше)
            const bool   colored = (s.values != nullptr);
            const float  crange  = (s.cmax > s.cmin) ? (s.cmax - s.cmin) : 1.0f;
            const ImU32  uniform_col = ImGui::ColorConvertFloat4ToU32(series_color(s));
            const int    n_seg = s.n_points - 1;

            // Одноцветная серия в порядке точек — с прореживанием в экранных координатах: точка
            // ближе 0.75 px к последней нарисованной пропускается (последняя точка — всегда).
            // Без этого плотная кривая (десятки отрезков на пиксель) рисовалась из субпиксельных
            // отрезков, сглаженные края которых накладывались, и линия выглядела зашумлённой и
            // рваной. Отклонение — меньше 0.75 px, пики сохраняются (их шаги длиннее пикселя).
            // Толстая линия получает круглые стыки: AddLine режет концы торцом, и на изломах
            // между отрезками иначе видны зазубрины.
            if (!colored && !s.segment_order) {
                const float min_d2 = 0.75f * 0.75f;
                // Полупрозрачной линии стыки не рисуем: перекрытие кружка с отрезками дало бы
                // тёмные точки на каждом изломе.
                const bool  joints = line_thickness_px > 2.0f
                                  && ((uniform_col >> IM_COL32_A_SHIFT) & 0xFF) == 0xFF;
                const float jr     = line_thickness_px * 0.5f;
                ImVec2 last(X(s.points[0]), Y(s.points[1]));
                bool last_ok = std::isfinite(last.x) && std::isfinite(last.y);
                for (int i = 1; i < s.n_points; ++i) {
                    const ImVec2 p(X(s.points[2 * i + 0]), Y(s.points[2 * i + 1]));
                    if (!std::isfinite(p.x) || !std::isfinite(p.y)) { last_ok = false; continue; }
                    if (!last_ok) { last = p; last_ok = true; continue; }
                    const float dx = p.x - last.x, dy = p.y - last.y;
                    if (dx * dx + dy * dy < min_d2 && i != s.n_points - 1) continue;
                    dl->AddLine(last, p, uniform_col, line_thickness_px);
                    if (joints) dl->AddCircleFilled(p, jr, uniform_col);
                    last = p;
                }
                continue;
            }

            // Если задан segment_order — painter's algorithm. Иначе линейный
            // обход (старое поведение).
            for (int sk = 0; sk < n_seg; ++sk) {
                const int i = s.segment_order ? s.segment_order[sk] : sk;
                if (i < 0 || i >= n_seg) continue;
                ImVec2 a(X(s.points[2 * i + 0]), Y(s.points[2 * i + 1]));
                ImVec2 b(X(s.points[2 * (i + 1) + 0]), Y(s.points[2 * (i + 1) + 1]));
                ImU32 col = uniform_col;
                if (colored) {
                    // Цвет сегмента — по значению на его старте (i, не i+1) —
                    // mirror MATLAB patch EdgeColor=flat.
                    float t = (s.values[i] - s.cmin) / crange;
                    if (t < 0) t = 0; else if (t > 1) t = 1;
                    col = cmap_sample(t, s.colormap);
                    // s.color.w — alpha-мультипликатор поверх cmap.
                    if (s.color.w < 1.0f) {
                        unsigned aa = (col >> IM_COL32_A_SHIFT) & 0xFF;
                        aa = (unsigned)((float)aa * s.color.w);
                        col = (col & ~IM_COL32_A_MASK) | (aa << IM_COL32_A_SHIFT);
                    }
                }
                dl->AddLine(a, b, col, line_thickness_px);
                // Круглый стык цветом сегмента — то же правило, что у одноцветной ветки выше.
                if (line_thickness_px > 2.0f && ((col >> IM_COL32_A_SHIFT) & 0xFF) == 0xFF)
                    dl->AddCircleFilled(b, line_thickness_px * 0.5f, col);
            }
        }
        dl->PopClipRect();
    }

    // Сетка поверх данных (Show -> Grid over data): после кадра данных и линий ImDrawList.
    if (grid_top) {
        dl->PushClipRect(img_pos, ImVec2(img_pos.x + plot_w, img_pos.y + plot_h), true);
        draw_grid_lines(dl);
        dl->PopClipRect();
    }

    // Crosshair overlay — dark halo + coloured core. Colours encode which
    // sweep-axis the line belongs to (vertical = X-sweep, horizontal =
    // Y-sweep by convention; caller can override crosshair_*_color).
    // Mirrors HeatmapView's crosshair path.
    if (std::isfinite(crosshair_x) || std::isfinite(crosshair_y)) {
        ImU32 col_halo = IM_COL32(0, 0, 0, 220);
        if (std::isfinite(crosshair_x) && crosshair_x >= std::min(ex0, ex1)
                                       && crosshair_x <= std::max(ex0, ex1)) {
            float px = X(crosshair_x);
            ImVec2 a(px, img_pos.y), b(px, img_pos.y + (float)plot_h);
            dl->AddLine(a, b, col_halo, 3.0f);
            dl->AddLine(a, b, (ImU32)crosshair_x_color, 1.5f);
        }
        if (std::isfinite(crosshair_y) && crosshair_y >= std::min(ey0, ey1)
                                       && crosshair_y <= std::max(ey0, ey1)) {
            float py = Y(crosshair_y);
            ImVec2 a(img_pos.x, py), b(img_pos.x + (float)plot_w, py);
            dl->AddLine(a, b, col_halo, 3.0f);
            dl->AddLine(a, b, (ImU32)crosshair_y_color, 1.5f);
        }
    }

    // ε-окружность вокруг курсора (hover_circle_r в plot_view_2d.h) — визуальный подбор DBSCAN eps.
    // Сэмплируем в МИРОВЫХ координатах и гоним каждую точку через X()/Y(): так сами собой выходят и
    // разный масштаб осей (на экране эллипс), и лог-ось X. ImDrawList::AddEllipse не подошёл бы ни
    // там, ни там — он рисует оси-параллельный эллипс в пикселях, а на лог-оси ε-окрестность вообще
    // не эллипс (левый и правый края сжаты по-разному). Halo + ядро — как у crosshair выше, чтобы
    // линия читалась и на светлой, и на тёмной подложке.
    if (plot_h_ov && std::isfinite(hover_circle_r) && hover_circle_r > 0.0) {
        ImGuiIO& io = ImGui::GetIO();
        // Центр — курсор в мировых координатах (та же пара формул, что у
        // читалки координат ниже).
        const double cx = XW(sx0 + (double)(io.MousePos.x - img_pos.x) / (double)plot_w * (sx1 - sx0));
        const double cy = YW(sy1 - (double)(io.MousePos.y - img_pos.y) / (double)plot_h * (sy1 - sy0));
        const int kSeg = 72;
        ImVec2 pts[kSeg];
        // finite — гард на патологический радиус: eps приходит из текстового
        // поля, и на 1e300 экранные координаты переполняются в inf, после чего
        // в vertex buffer уезжают inf/NaN. Тогда просто не рисуем.
        bool finite = true;
        for (int k = 0; k < kSeg; ++k) {
            const double a = 2.0 * 3.14159265358979323846 * (double)k / (double)kSeg;
            // На лог-оси часть окружности может уехать в x <= 0 — XS() клампит
            // такую точку к 1e-300, т.е. далеко за левый край (координата при
            // этом остаётся конечной). Clip-rect ниже это срезает, кривая просто
            // уходит из плота.
            pts[k] = ImVec2(X(cx + hover_circle_r * std::cos(a)),
                            Y(cy + hover_circle_r * std::sin(a)));
            if (!std::isfinite(pts[k].x) || !std::isfinite(pts[k].y)) { finite = false; break; }
        }
        if (finite) {
            dl->PushClipRect(img_pos, ImVec2(img_pos.x + plot_w, img_pos.y + plot_h), true);
            dl->AddPolyline(pts, kSeg, IM_COL32(0, 0, 0, 220), 3.0f, ImDrawFlags_Closed);
            dl->AddPolyline(pts, kSeg, (ImU32)hover_circle_color, 1.5f, ImDrawFlags_Closed);
            dl->PopClipRect();
        }
    }

    // Маркеры узлов поверх линий + подсказка по ближайшему к курсору.
    // Проекция — те же X()/Y(), что у данных, поэтому лог-ось и независимый
    // масштаб осей получаются сами собой. Рисуем ДО рамки и легенды: маркер —
    // это данные, он не должен лезть поверх обрамления.
    if (point_markers && !series_in.empty()) {
        ImGuiIO& io = ImGui::GetIO();
        const float r = point_marker_px;
        // Радиус захвата чуть больше самого маркера: попасть курсором в кружок
        // в 3.5px иначе неприятно.
        const float pick_r = r + 4.0f;
        int   best_s = -1, best_i = -1;
        float best_d2 = pick_r * pick_r;

        dl->PushClipRect(img_pos, ImVec2(img_pos.x + plot_w, img_pos.y + plot_h), true);
        for (int si = 0; si < (int)series_in.size(); ++si) {
            if (!eff_visible(si)) continue;
            const PlotSeriesInput& s = series_in[(size_t)si];
            if (!s.points || s.n_points <= 0 || s.n_points > point_markers_max) continue;
            const ImVec4 c4 = series_color(s);
            const ImU32 col = ImGui::ColorConvertFloat4ToU32(c4);
            // Тёмный контур: светлый маркер на светлой сетке иначе теряется.
            const ImU32 edge = IM_COL32(0, 0, 0, (int)(160.0f * c4.w));
            for (int i = 0; i < s.n_points; ++i) {
                const float px = X(s.points[(size_t)i * 2]);
                const float py = Y(s.points[(size_t)i * 2 + 1]);
                if (!std::isfinite(px) || !std::isfinite(py)) continue;
                if (px < img_pos.x - r || px > img_pos.x + plot_w + r) continue;
                if (py < img_pos.y - r || py > img_pos.y + plot_h + r) continue;
                draw_node_marker(dl, ImVec2(px, py), r, s.node_marker, col, edge);
                if (plot_h_ov) {
                    const float dx = px - io.MousePos.x;
                    const float dy = py - io.MousePos.y;
                    const float d2 = dx * dx + dy * dy;
                    if (d2 < best_d2) { best_d2 = d2; best_s = si; best_i = i; }
                }
            }
        }
        if (best_s >= 0) {
            const PlotSeriesInput& s = series_in[(size_t)best_s];
            const float px = X(s.points[(size_t)best_i * 2]);
            const float py = Y(s.points[(size_t)best_i * 2 + 1]);
            dl->AddCircle(ImVec2(px, py), r + 3.0f, IM_COL32(255, 255, 255, 230), 16, 1.5f);
            dl->AddCircle(ImVec2(px, py), r + 3.0f, IM_COL32(0, 0, 0, 160), 16, 3.0f);
        }
        dl->PopClipRect();

        if (best_s >= 0) {
            const PlotSeriesInput& s = series_in[(size_t)best_s];
            ImGui::BeginTooltip();
            if (!s.label.empty()) {
                const ImVec4 c4 = series_color(s);
                ImGui::TextColored(ImVec4(c4.x, c4.y, c4.z, 1.0f), "%s", s.label.c_str());
            }
            if (s.point_tags && s.point_tag_count > 0) {
                for (int k = 0; k < s.point_tag_count; ++k) {
                    const std::string nm =
                        ((size_t)k < point_tag_names.size() && !point_tag_names[(size_t)k].empty())
                            ? point_tag_names[(size_t)k]
                            : ("tag" + std::to_string(k));
                    ImGui::Text("%s = %.6g", nm.c_str(),
                                s.point_tags[(size_t)best_i * s.point_tag_count + k]);
                }
            } else {
                // Сырые координаты — запасной вариант, когда caller тегов не
                // дал. Если в буфере лежит log10(y), об этом говорит имя оси:
                // подпись там уже вида "log10 t, us".
                ImGui::TextDisabled("%s = %.6g",
                    x_axis.name.empty() ? "x" : x_axis.name.c_str(),
                    s.points[(size_t)best_i * 2]);
                ImGui::TextDisabled("%s = %.6g",
                    y_axis.name.empty() ? "y" : y_axis.name.c_str(),
                    s.points[(size_t)best_i * 2 + 1]);
            }
            ImGui::EndTooltip();
        }
    }

    dl->AddRect(img_pos, ImVec2(img_pos.x + plot_w, img_pos.y + plot_h),
        plot_col_border(), 0.0f, 0, 1.0f);

    // Legend — DRAW-проход (визуал поверх линий данных, включая imdraw_lines
    // путь custom line style). InvisibleButton'ы уже поданы в Interact-проходе
    // выше — здесь только dl-> отрисовка. hover highlight через
    // IsMouseHoveringRect (в отличие от IsItemHovered из Interact-прохода).
    if (legend_on) {
        // &legend_rclick и здесь: в Draw-проходе клики не ловятся, указатель
        // служит признаком «меню цвета есть» — по нему рисуется рамка-подсказка
        // на наведении цветного квадрата (см. plot_legend.h).
        draw_legend(dl, legend_frame, wp.legend_place, legend_entries, visible, global_visible,
                    owner_id, LegendPass::Draw, &legend_rclick);
    }

    // Названия осей: X — горизонтально, под тиками по центру плота.
    // Y — повёрнут на 90° против часовой, у левого края, по центру плота.
    {
        const char* xl = x_axis.name.empty() ? "x" : x_axis.name.c_str();
        const char* yl = y_axis.name.empty() ? "y" : y_axis.name.c_str();
        float font_h = plot_text_line_height();

        // X label: pos.y = низ плота + 2 (тики) + font_h (числа тиков) + 6 (зазор);
        // без чисел — сразу под плотом (см. plot_bottom_margin_for).
        if (show_x_label) {
            ImVec2 xs = plot_text_size(xl);
            float x_label_y = img_pos.y + plot_h + (show_x_ticks ? 2.0f + font_h + 6.0f : 4.0f);
            plot_text(dl, ImVec2(img_pos.x + (plot_w - xs.x) * 0.5f, x_label_y),
                      col_text, xl);
        }

        // Y label повёрнут на -90° (читается снизу вверх, mathematical convention): рендерим текст
        // горизонтально через AddText, затем поворачиваем все добавленные вершины вокруг pivot. На
        // ТОЧНО -90° матрица имеет целочисленные компоненты (cos=0, sin=-1), поэтому пиксельная
        // сетка глифов сохраняется и шрифт остаётся чётким — без AA-шума, который бывает на
        // произвольных углах. X-позиция считается ДИНАМИЧЕСКИ, за самыми широкими Y-тиками, иначе
        // подпись наезжает на длинные числа (например "0.09177").
        ImVec2 ts = plot_text_size(yl);
        if (show_y_label && ts.x > 0.0f && ts.y > 0.0f) {
            float max_tick_w = 0.0f;
            double vry = ey1 - ey0;
            if (!show_y_ticks) {
                // Чисел нет — имя оси встаёт к плоту (max_tick_w = 0).
            } else if (ylog) {
                // Лог-ось подписана главными тиками log_axis_ticks (draw_axis_y_grid).
                for (const LogAxisTick& t : log_axis_ticks(std::min(ey0, ey1), std::max(ey0, ey1),
                                                           (float)plot_h, false))
                    if (t.major) max_tick_w = std::max(max_tick_w, plot_text_size(fmt_log_tick(t.value).c_str()).x);
            } else if (std::abs(vry) >= 1e-30) {
                double lo = std::min(ey0, ey1);
                double hi = std::max(ey0, ey1);
                double sy = nice_step(std::abs(vry), 6);
                double ystart = std::ceil(lo / sy) * sy;
                int ny = (int)std::floor((hi - ystart) / sy + 1) + 1;
                for (int iy = 0; iy < ny; ++iy) {
                    std::string tl = fmt_tick(ystart + iy * sy, sy);
                    float w = plot_text_size(tl.c_str()).x;
                    if (w > max_tick_w) max_tick_w = w;
                }
            }
            // Pivot — позиция левого-верхнего угла текста ДО поворота, одновременно центр вращения.
            // После -90° (dx, dy) ↦ (dy, -dx): по X текст занимает [pivot.x, pivot.x + ts.y], по Y —
            // [pivot.y - ts.x, pivot.y]. Снапим к целым пикселям — критично для чёткости глифов.
            float pivot_x = std::floor(img_pos.x - max_tick_w - (show_y_ticks ? 8.0f : 6.0f) - ts.y);
            float pivot_y = std::floor(img_pos.y + (plot_h + ts.x) * 0.5f);
            ImVec2 pivot(pivot_x, pivot_y);

            int idx_start = dl->VtxBuffer.Size;
            plot_text(dl, pivot, col_text, yl);
            int idx_end = dl->VtxBuffer.Size;
            for (int i = idx_start; i < idx_end; ++i) {
                ImDrawVert& v = dl->VtxBuffer[i];
                float dx = v.pos.x - pivot.x;
                float dy = v.pos.y - pivot.y;
                v.pos.x = pivot.x + dy;
                v.pos.y = pivot.y - dx;
            }
        }
    }

    // Координаты под курсором — тултипом, пока курсор внутри плота: две строки
    // "<x_name> = <val>". Если имени оси нет (axis.name пуст) — 'x' / 'y'.
    if (plot_h_ov) {
        ImGuiIO& io = ImGui::GetIO();
        double dx = XW(sx0 + (double)(io.MousePos.x - img_pos.x) / (double)plot_w * (sx1 - sx0));
        double dy = YW(sy1 - (double)(io.MousePos.y - img_pos.y) / (double)plot_h * (sy1 - sy0));
        // Snap X к узлу, если caller выставил snap-конфиг (для 1D Bif/LLE/LS).
        // Если курсор вне param-диапазона — snap не срабатывает и dx остаётся
        // непрерывной (мы за пределами сетки движка).
        // Привязка к ФАКТИЧЕСКИМ значениям массива, а не к сетке, воссозданной
        // из конфига. Восстановление требует знать разом: диапазон (у
        // классического свипа он в текстовых полях, у continuation — в
        // снапшоте результата), флаг лога и конвенцию reverse/continuation —
        // и ошибка в любом из них давала узлы, которых в данных нет. Точки же
        // построены правильной формулой по определению.
        //
        // snap_x_to_grid здесь работает признаком «X — ось свипа»: у фазового
        // портрета столбцов нет, там ближайший по X смысла не имеет.
        bool x_on_node = false, col_has_point = false;
        const double span_s = sx1 - sx0;
        size_t total_pts = 0;
        for (const auto& s : series_in) total_pts += (size_t)std::max(0, s.n_points);
        // Верхняя граница на всякий случай: два прохода по серии на кадр
        // наведения дёшевы для Bif/LLE/LS, но не для многомиллионных наборов.
        if (snap_x_to_grid && span_s != 0.0) {
            const double cursor_px = (double)(io.MousePos.x - img_pos.x);
            auto to_px = [&](double w) {
                return (XS(w) - sx0) / span_s * (double)plot_w;
            };
            const auto x_at = [](const PlotSeriesInput& s, int i) { return s.points[(size_t)i * 2]; };
            const auto first_at_x = [&x_at](const PlotSeriesInput& s, double target) {
                const bool ascending = x_at(s, 0) <= x_at(s, s.n_points - 1);
                int first = 0, last = s.n_points;
                while (first < last) {
                    const int mid = first + (last - first) / 2;
                    const double x = x_at(s, mid);
                    if (ascending ? x < target : x > target) first = mid + 1;
                    else                                     last = mid;
                }
                return first;
            };
            // Ближайший X — в ЭКРАННОЙ метрике: на лог-оси «ближайший» должен
            // означать ближайший глазу, а не по разности значений.
            double best_px = 0.0;
            const double cursor_x = dx;
            const auto consider = [&](double x) {
                const double d = std::abs(to_px(x) - cursor_px);
                if (!x_on_node || d < best_px) { best_px = d; dx = x; x_on_node = true; }
            };
            if (snap_x_nodes && snap_x_node_count > 0) {
                // Узлы свипа, включая те, что не дали точек.
                for (int k = 0; k < snap_x_node_count; ++k) {
                    consider(snap_x_nodes[k]);
                }
            } else if (total_pts > 0 && total_pts <= 4000000) {
                // Узлов не дали — снапимся по самим точкам. Верхняя граница на
                // всякий случай: проход по многомиллионному набору на кадр
                // наведения уже дорог.
                for (size_t si = 0; si < series_in.size(); ++si) {
                    if (si < visible.size() && !visible[si]) continue;
                    const PlotSeriesInput& s = series_in[si];
                    if (!s.points || s.n_points <= 0) continue;
                    if (s.sorted_x && (!xlog || std::min(x_at(s, 0), x_at(s, s.n_points - 1)) > 0.0)) {
                        const int next = first_at_x(s, cursor_x);
                        if (next > 0) consider(x_at(s, next - 1));
                        if (next < s.n_points) consider(x_at(s, next));
                    } else {
                        for (int i = 0; i < s.n_points; ++i) consider(x_at(s, i));
                    }
                }
            }
            // Ближайшая точка В ЭТОМ столбце: сравнение точное — значения те же
            // самые double, что были прочитаны на первом проходе.
            if (x_on_node && total_pts <= 4000000) {
                double best_dy = 0.0, best_yv = 0.0;
                for (size_t si = 0; si < series_in.size(); ++si) {
                    if (si < visible.size() && !visible[si]) continue;
                    const PlotSeriesInput& s = series_in[si];
                    if (!s.points || s.n_points <= 0) continue;
                    const int first = s.sorted_x ? first_at_x(s, dx) : 0;
                    for (int i = first; i < s.n_points; ++i) {
                        if (x_at(s, i) != dx) {
                            if (s.sorted_x) break;
                            continue;
                        }
                        const double yv = s.points[(size_t)i * 2 + 1];
                        // В экранной метрике: на лог-Y «ближе» — ближе глазу.
                        const double d = std::abs(YS(yv) - YS(dy));
                        if (!col_has_point || d < best_dy) {
                            best_dy = d; best_yv = yv; col_has_point = true;
                        }
                    }
                }
                // Притягиваем Y, только когда точка реально рядом с курсором.
                // Без порога подпись переставала зависеть от вертикали вообще:
                // у LLE/LS в столбце ОДНА точка, и её значение показывалось на
                // всю высоту плота, а у БД — значение ближайшего края полосы,
                // когда курсор в пустоте между ветвями.
                const double py_per_w = (sy1 != sy0)
                    ? (double)plot_h / std::abs(sy1 - sy0) : 0.0;
                if (col_has_point && best_dy * py_per_w <= kTooltipSnapPx) dy = best_yv;
            }
        }

        const char* xn = x_axis.name.empty() ? "x" : x_axis.name.c_str();
        const char* yn = y_axis.name.empty() ? "y" : y_axis.name.c_str();
        // %.10g вместо %.6g: подпись обязана называть значение узла целиком,
        // иначе при зуме соседние узлы печатаются одинаково.
        ImGui::BeginTooltip();
        ImGui::Text("%s = %.10g", xn, dx);
        ImGui::Text("%s = %.10g", yn, dy);
        ImGui::EndTooltip();
    }

    // 8b. Crosshair gestures — MMB drag или Shift+LMB drag внутри плота каждый кадр вызывают
    // `on_left_drag(world_x)`, а release любого из них — `on_left_click(world_x)`. Чистый LMB
    // оставлен пану и drill-down НЕ запускает: голый клик просто для фокуса окна не должен
    // стартовать фазовый прогон.
    if (plot_h_ov && (on_left_drag || on_left_click)) {
        ImGuiIO& io = ImGui::GetIO();
        auto cursor_wx = [&]() -> double {
            double wx = XW(sx0 + (double)(io.MousePos.x - img_pos.x)
                                 / (double)plot_w * (sx1 - sx0));
            // Узлы от вызывающего — точнее любой реконструкции (см. snap_x_nodes).
            if (snap_x_to_grid && snap_x_nodes && snap_x_node_count > 0 && sx1 != sx0) {
                const double cursor_px = (double)(io.MousePos.x - img_pos.x);
                double best = 0.0; bool got = false;
                for (int k = 0; k < snap_x_node_count; ++k) {
                    const double spx = (XS(snap_x_nodes[k]) - sx0) / (sx1 - sx0) * (double)plot_w;
                    const double d = std::abs(spx - cursor_px);
                    if (!got || d < best) { best = d; wx = snap_x_nodes[k]; got = true; }
                }
                return wx;
            }
            if (snap_x_to_grid && snap_x_n > 1) {
                double lo = std::min(snap_x_min, snap_x_max);
                double hi = std::max(snap_x_min, snap_x_max);
                int ix; double sx;
                // log_scale обязателен и здесь: без него drag крестика садился
                // на линейный узел, которого при лог-свипе в данных нет
                // (readout выше этот флаг уже передавал). Ближайший узел, а не
                // пиксельная полоса: клик означает «вот эта посчитанная точка».
                if (NearestNode1D(wx, lo, hi, snap_x_n, x_axis.log_scale, ix, sx)) wx = sx;
            }
            return wx;
        };
        // Крест по Y (переставленные оси среза): отдаём мировой Y курсора.
        auto cursor_w = [&]() -> double {
            if (!crosshair_along_y) return cursor_wx();
            const double my = 1.0 - (double)(io.MousePos.y - img_pos.y) / (double)plot_h;
            return y_at(my);
        };
        bool crosshair_held = ImGui::IsMouseDown(ImGuiMouseButton_Middle)
                           || (ImGui::IsMouseDown(ImGuiMouseButton_Left) && io.KeyShift);
        if (crosshair_held && on_left_drag) on_left_drag(cursor_w());

        bool crosshair_released = ImGui::IsMouseReleased(ImGuiMouseButton_Middle)
                               || (ImGui::IsMouseReleased(ImGuiMouseButton_Left) && io.KeyShift);
        // Своя точка нажатия: пан каждый кадр сбрасывает MouseClickedPos, по ней сдвиг не виден.
        if (left_click_plain) {
            if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) left_press_pos = io.MousePos;
            if (ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
                const float mx = io.MousePos.x - left_press_pos.x, my = io.MousePos.y - left_press_pos.y;
                if (mx * mx + my * my < io.MouseDragThreshold * io.MouseDragThreshold) crosshair_released = true;
                left_press_pos = ImVec2(-1e6f, -1e6f);
            }
        }
        if (crosshair_released && on_left_click && !plot_dbl)
            on_left_click(cursor_w());
    }

    // 9. Двойные клики
    if (xax_dbl)   fit_x();
    if (yax_dbl)   fit_y();
    if (plot_dbl) {
        if (shared_x_range) fit_x(); // publish the new bounds to the other plot this frame
        view_valid = false;
    }

    // 10. Зум/пан внутри поля графика
    if (plot_h_ov || plot_a) {
        ImGuiIO& io = ImGui::GetIO();
        float mx = (io.MousePos.x - img_pos.x) / (float)plot_w;
        float my = 1.0f - (io.MousePos.y - img_pos.y) / (float)plot_h;
        double cx = XW(sx0 + mx * (sx1 - sx0));
        double cy = y_at(my);

        if (plot_h_ov && io.MouseWheel != 0.0f) {
            double scale = std::pow(0.85, io.MouseWheel);
            if (!x_axis.lock) zoom_x_about(cx, scale);
            if (!y_axis.lock) zoom_y_about(cy, scale);
        }
        // LMB pan — skip when Shift is held (that's a crosshair gesture).
        if (plot_a && !io.KeyShift
            && ImGui::IsMouseDragging(ImGuiMouseButton_Left, 0.0f)) {
            ImVec2 d = io.MouseDelta;
            if (!x_axis.lock) pan_x_by_px((double)d.x);
            if (!y_axis.lock) pan_y_by_px((double)d.y);
        }
    }

    // 11. Зум/пан по линейкам осей
    {
        ImGuiIO& io = ImGui::GetIO();
        if (xax_h && io.MouseWheel != 0.0f && !x_axis.lock) {
            float mx = (io.MousePos.x - img_pos.x) / (float)plot_w;
            double cx = XW(sx0 + mx * (sx1 - sx0));
            double scale = std::pow(0.85, io.MouseWheel);
            zoom_x_about(cx, scale);
        }
        if (yax_h && io.MouseWheel != 0.0f && !y_axis.lock) {
            float my = 1.0f - (io.MousePos.y - img_pos.y) / (float)plot_h;
            double cy = y_at(my);
            double scale = std::pow(0.85, io.MouseWheel);
            zoom_y_about(cy, scale);
        }
        if (xax_a && ImGui::IsMouseDragging(ImGuiMouseButton_Left, 0.0f) && !x_axis.lock) {
            pan_x_by_px((double)io.MouseDelta.x);
        }
        if (yax_a && ImGui::IsMouseDragging(ImGuiMouseButton_Left, 0.0f) && !y_axis.lock) {
            pan_y_by_px((double)io.MouseDelta.y);
        }
    }

    // 12. Rect-zoom + popup
    {
        ImGuiIO& io = ImGui::GetIO();
        float mx = (io.MousePos.x - img_pos.x) / (float)plot_w;
        float my = 1.0f - (io.MousePos.y - img_pos.y) / (float)plot_h;
        double cx = XW(sx0 + mx * (sx1 - sx0));
        double cy = y_at(my);

        // Тот же порог, что у карт: щелчок с дрожанием руки — меню, а не рамка.
        const float drag_threshold = plot_rmb_drag_threshold();

        if (!rect_zoom_pending_ && !rect_zoom_active_ &&
            ImGui::IsMouseClicked(ImGuiMouseButton_Right))
        {
            if (plot_h_ov || xax_h || yax_h) {
                rect_zoom_pending_ = true;
                rect_zoom_start_x_ = io.MousePos.x;
                rect_zoom_start_y_ = io.MousePos.y;
                if (xax_h) rect_zoom_mode_ = 1;
                else if (yax_h) rect_zoom_mode_ = 2;
                else            rect_zoom_mode_ = 0;
                rect_zoom_x0_ = cx; rect_zoom_y0_ = cy;
            }
        }
        if (rect_zoom_pending_ && ImGui::IsMouseDown(ImGuiMouseButton_Right)) {
            float dx = io.MousePos.x - rect_zoom_start_x_;
            float dy = io.MousePos.y - rect_zoom_start_y_;
            if (std::sqrt(dx * dx + dy * dy) > drag_threshold) {
                rect_zoom_active_ = true;
                rect_zoom_pending_ = false;
            }
        }
        if (rect_zoom_pending_ && ImGui::IsMouseReleased(ImGuiMouseButton_Right)) {
            rect_zoom_pending_ = false;
            char pop_id[48];
            if (rect_zoom_mode_ == 1) std::snprintf(pop_id, sizeof(pop_id), "##xaxis_menu_%d", owner_id);
            else if (rect_zoom_mode_ == 2) std::snprintf(pop_id, sizeof(pop_id), "##yaxis_menu_%d", owner_id);
            else                            std::snprintf(pop_id, sizeof(pop_id), "##plot_menu_%d", owner_id);
            ImGui::OpenPopup(pop_id);
        }
        if (rect_zoom_active_) {
            auto d2s = [&](double x, double y) -> ImVec2 {
                float sx = img_pos.x + (float)((XS(x) - sx0) / (sx1 - sx0)) * plot_w;
                float sy = img_pos.y + (float)((sy1 - YS(y)) / (sy1 - sy0)) * plot_h;
                return ImVec2(sx, sy);
                };
            ImVec2 p0, p1;
            const bool shared_x_only = rect_zoom_mode_ == 0 && shared_x_range && y_axis.lock;
            if (rect_zoom_mode_ == 0 && !shared_x_only) {
                p0 = d2s(rect_zoom_x0_, rect_zoom_y0_); p1 = d2s(cx, cy);
            }
            else if (rect_zoom_mode_ == 1 || shared_x_only) {
                p0 = ImVec2(d2s(rect_zoom_x0_, 0).x, img_pos.y);
                p1 = ImVec2(d2s(cx, 0).x, img_pos.y + plot_h);
            }
            else {
                p0 = ImVec2(img_pos.x, d2s(0, rect_zoom_y0_).y);
                p1 = ImVec2(img_pos.x + plot_w, d2s(0, cy).y);
            }
            ImVec2 rmin = ImVec2(std::min(p0.x, p1.x), std::min(p0.y, p1.y));
            ImVec2 rmax = ImVec2(std::max(p0.x, p1.x), std::max(p0.y, p1.y));
            dl->AddRectFilled(rmin, rmax, IM_COL32(100, 180, 255, 50));
            dl->AddRect(rmin, rmax, IM_COL32(100, 180, 255, 220), 0.0f, 0, 1.5f);

            if (ImGui::IsMouseReleased(ImGuiMouseButton_Right)) {
                double x0 = rect_zoom_x0_, y0 = rect_zoom_y0_;
                double x1 = cx, y1 = cy;
                if (x0 > x1) std::swap(x0, x1);
                if (y0 > y1) std::swap(y0, y1);
                // Рамка ПКМ СИЛЬНЕЕ блокировки оси — тот же принцип, что у Auto fit из
                // меню. Lock защищает от СЛУЧАЙНОГО сдвига (колесо, перетаскивание), а
                // растянутая рамка — явное указание, куда смотреть; раньше при Lock Y
                // она молча применялась наполовину, и это выглядело как сломанный зум.
                // Особенно на протяжке по самой оси Y: жест означает ровно «приблизь Y»,
                // а блокировка отменяла его целиком.
                // Сам флаг не снимаем: колесо и пан по этой оси по-прежнему не работают.
                if (rect_zoom_mode_ == 0 && !shared_x_only) {
                    x_axis.view_min = x0; x_axis.view_max = x1;
                    y_axis.view_min = y0; y_axis.view_max = y1;
                }
                else if (rect_zoom_mode_ == 1 || shared_x_only) {
                    x_axis.view_min = x0; x_axis.view_max = x1;
                }
                else {
                    y_axis.view_min = y0; y_axis.view_max = y1;
                }
                rect_zoom_active_ = false;
            }
        }
    }

    // 13. Контекстное меню
    char pop_id[48];
    std::snprintf(pop_id, sizeof(pop_id), "##plot_menu_%d", owner_id);
    // ПКМ по подписи в легенде — то же меню, что по самому плоту. Через
    // rect_zoom-ветку выше это не проходит: там условие plot_h_ov, а под
    // легендой hover принадлежит её кнопке, не плоту. OpenPopup здесь заодно
    // закрывает открытое меню цвета — popup'ы одного уровня взаимоисключающи.
    if (legend_rclick.row_other) ImGui::OpenPopup(pop_id);
    if (ImGui::BeginPopup(pop_id)) {
        if (ImGui::MenuItem("Auto fit (both)")) {
            x_axis.user_range = y_axis.user_range = false;   // явный Auto fit — и по ручным осям
            if (shared_x_range) fit_x();
            view_valid = false;
        }
        if (ImGui::MenuItem("Auto fit X"))      fit_x();
        if (ImGui::MenuItem("Auto fit Y"))      fit_y();
        ImGui::Separator();
        plot_toolbar_menu();   // элементы тулбара окна (plot_axis.h)
        // Легенда — галка окна (wp.legend), если вызывающий её вообще не выключил (show_legend).
        plot_show_menu(wp, (show_legend ? PlotShowLegend : 0u) | PlotShowAxes2D | PlotShowGrid |
                           (external_colorbar ? PlotShowColorbar : 0u));
        if (show_legend) plot_legend_menu(wp, true);
        ImGui::MenuItem("Lock X axis", nullptr, &x_axis.lock);
        ImGui::MenuItem("Lock Y axis", nullptr, &y_axis.lock);
        ImGui::Separator();
        if (ImGui::MenuItem("Invert X", nullptr, &x_axis.invert)) { wp.invert_x = x_axis.invert; ImGui::MarkIniSettingsDirty(); }
        if (ImGui::MenuItem("Invert Y", nullptr, &y_axis.invert)) { wp.invert_y = y_axis.invert; ImGui::MarkIniSettingsDirty(); }
        ImGui::Separator();
        if (ImGui::MenuItem("Copy image to clipboard")) {
            request_plot_screenshot(block_origin,
                ImVec2(block_origin.x + avail_size.x + screenshot_extra_right,
                       block_origin.y + avail_size.y));
        }
        // Caller-injected пункты (например, FastSync "Invert depth axis").
        if (popup_extras) {
            ImGui::Separator();
            popup_extras();
        }
        ImGui::EndPopup();
    }
    // Строка "Scale: lin / log" меню оси. Переключение снимает ручной диапазон и подгоняет ось
    // заново на следующем шаге render (pending_fit_*): VBO перезаливается в новом домене, а
    // прежний линейный вид мог уходить в <= 0, где лог-ось не включилась бы. forced — лог задан
    // сеткой свипа (AxisInfo::log_scale), его здесь не выключить.
    auto scale_row = [](AxisInfo& ax, const char* tag, bool forced, bool& pending) {
        const bool lg = forced || ax.display_log;
        ImGui::TextUnformatted("Scale:");
        ImGui::SameLine();
        if (forced) ImGui::BeginDisabled();
        char id[32];
        std::snprintf(id, sizeof(id), "lin##scale_%s", tag);
        if (ImGui::RadioButton(id, !lg) && lg) { ax.display_log = false; ax.user_range = false; pending = true; }
        ImGui::SameLine();
        std::snprintf(id, sizeof(id), "log##scale_%s", tag);
        if (ImGui::RadioButton(id, lg) && !lg) { ax.display_log = true; ax.user_range = false; pending = true; }
        if (forced) {
            ImGui::EndDisabled();
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
                ImGui::SetTooltip("The sweep grid is log-spaced (Log scale in the diagram settings).");
        } else if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Log display: points with a value <= 0 on this axis are not shown\n"
                              "and do not take part in Auto fit.");
        }
    };

    std::snprintf(pop_id, sizeof(pop_id), "##xaxis_menu_%d", owner_id);
    if (ImGui::BeginPopup(pop_id)) {
        if (ImGui::MenuItem("Auto fit X")) fit_x();
        ImGui::Separator();
        scale_row(x_axis, "x", x_axis.log_scale, pending_fit_x_);
        ImGui::Text("X range:");
        axis_range_inputs(x_axis, "x", x_axis.log_scale || x_axis.display_log);
        ImGui::Separator();
        ImGui::MenuItem("Custom X range", nullptr, &x_axis.user_range);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Set by the min / max fields: the view is not pulled back to the data\n"
                              "and survives new data. Auto fit X turns it off.");
        ImGui::MenuItem("Lock X axis", nullptr, &x_axis.lock);
        if (ImGui::MenuItem("Invert X", nullptr, &x_axis.invert)) { wp.invert_x = x_axis.invert; ImGui::MarkIniSettingsDirty(); }
        ImGui::EndPopup();
    }
    std::snprintf(pop_id, sizeof(pop_id), "##yaxis_menu_%d", owner_id);
    if (ImGui::BeginPopup(pop_id)) {
        if (ImGui::MenuItem("Auto fit Y")) fit_y();
        ImGui::Separator();
        scale_row(y_axis, "y", false, pending_fit_y_);
        ImGui::Text("Y range:");
        axis_range_inputs(y_axis, "y", y_axis.display_log);
        ImGui::Separator();
        ImGui::MenuItem("Custom Y range", nullptr, &y_axis.user_range);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Set by the min / max fields: the view is not pulled back to the data\n"
                              "and survives new data. Auto fit Y turns it off.");
        ImGui::MenuItem("Lock Y axis", nullptr, &y_axis.lock);
        if (ImGui::MenuItem("Invert Y", nullptr, &y_axis.invert)) { wp.invert_y = y_axis.invert; ImGui::MarkIniSettingsDirty(); }
        ImGui::EndPopup();
    }

    // 13b. Цвет серии — меню по ПКМ на квадрате легенды (legend_color_popup, общее с 3D).
    // Серии с per-segment colormap (FastSync colored trajectory) пропускаем: их линия рисуется
    // cmap_sample'ом, uniform-цвет не при делах, и меню меняло бы только квадратик в легенде.
    std::snprintf(pop_id, sizeof(pop_id), "##legend_color_%d", owner_id);
    const int color_target = legend_rclick.swatch_index;
    if (color_target >= 0 && color_target < (int)series_in.size() &&
        series_in[color_target].values == nullptr) {
        legend_color_target_ = series_in[color_target].label;
        ImGui::OpenPopup(pop_id);
    }
    {
        ImVec4 cur(1, 1, 1, 1);
        for (const PlotSeriesInput& s : series_in)
            if (s.label == legend_color_target_) { cur = series_color(s); break; }
        // Цвета — общие на окно и сохраняются в imgui.ini (PlotWindowPrefs::series_colors).
        const std::map<std::string, ImVec4> before = wp.series_colors;
        if (legend_color_popup(pop_id, legend_color_target_, wp.series_colors, cur))
            plot_series_color_spread(wp, legend_color_target_);
        plot_series_colors_changed(wp, before);
    }
    // Clamp view to data bounds — after ALL interactions this frame (wheel/pan
    // on plot & axes, rect-zoom, and popup min/max InputText). Mirrors the
    // one-call-at-end pattern from heatmap_view.cpp. Bounds & lock respected.
    clamp_view();
}
