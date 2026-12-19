#include "ucuda/plotting/heatmap_view.h"
#include "imgui_internal.h"   // MarkIniSettingsDirty (вид окна в imgui.ini)
#include "ucuda/domain/grid_snap.h"
#include "ucuda/domain/num_parse.h"   // parse_num для поля "Levels" (общий разбор выражений)
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

// Сторона 2D-текстуры ограничена GL_MAX_TEXTURE_SIZE (32768 у NVIDIA): glTexImage2D с большей
// стороной отказывает, и карта пропадала целиком при разрешении > 32768 по любой оси. Сетку
// больше лимита заливаем прореженной до лимита: текстура тянется на тот же диапазон
// параметров (UV не меняется), каждый тексель берёт ближайший к своему центру узел —
// то же, что GL_NEAREST делает на экране, где ячеек всё равно больше, чем пикселей.
static int heatmap_max_tex_side() {
    static GLint side = 0;
    if (side <= 0) {
        glGetIntegerv(GL_MAX_TEXTURE_SIZE, &side);
        if (side <= 0) side = 4096;   // гарантированный минимум GL 3.3 — 1024; 4096 есть везде
    }
    return (int)side;
}

// Узел исходной сетки (n_src), ближайший к центру текселя t текстуры из n_tex текселей.
static int heatmap_src_index(int t, int n_src, int n_tex) {
    if (n_tex >= n_src) return t;
    return (int)(((long long)t * 2 + 1) * (long long)n_src / (2LL * (long long)n_tex));
}

HeatmapView::~HeatmapView() {
    if (data_tex_) glDeleteTextures(1, &data_tex_);
    if (overlay_tex_) glDeleteTextures(1, &overlay_tex_);
}

void HeatmapView::upload_overlay(int nx, int ny, const unsigned char* mask) {
    const int tw = std::min(nx, heatmap_max_tex_side());
    const int th = std::min(ny, heatmap_max_tex_side());
    if (overlay_tex_ == 0 || overlay_tex_w_ != nx || overlay_tex_h_ != ny) {
        if (overlay_tex_) { glDeleteTextures(1, &overlay_tex_); overlay_tex_ = 0; }
        glGenTextures(1, &overlay_tex_);
        glBindTexture(GL_TEXTURE_2D, overlay_tex_);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, tw, th, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        overlay_tex_w_ = nx; overlay_tex_h_ = ny;
    }
    // Маска приходит в координатах данных. После swap ширина визуальной сетки
    // равна высоте исходной, и ячейка (ix, iy) берётся из исходной (iy, ix) —
    // та же перестановка, что у values в render().
    auto inside = [&](int ix, int iy) -> bool {
        if (ix < 0 || iy < 0 || ix >= nx || iy >= ny) return false;
        return swap_axes ? mask[(size_t)ix * (size_t)ny + (size_t)iy] != 0
                         : mask[(size_t)iy * (size_t)nx + (size_t)ix] != 0;
    };
    // Контур толщиной w — ячейки области не дальше w шагов (по четырём
    // соседям) от ячейки снаружи. Расстояние — BFS сразу от всех внешних
    // ячеек, обрезанный на w: работа O(nx*ny) при любой толщине. Край СЕТКИ
    // источником не служит: что за пределами посчитанного диапазона, неизвестно,
    // и область, упёршаяся в край карты, контура там не получает.
    const size_t n = (size_t)nx * (size_t)ny;
    const int w = std::max(0, overlay_edge_width);
    overlay_dist_.assign(n, std::numeric_limits<int>::max());
    std::vector<int> frontier, next;
    if (w > 0) {
        for (int iy = 0; iy < ny; ++iy)
            for (int ix = 0; ix < nx; ++ix)
                if (!inside(ix, iy)) {
                    overlay_dist_[(size_t)iy * (size_t)nx + (size_t)ix] = 0;
                    frontier.push_back(iy * nx + ix);
                }
        for (int d = 1; d <= w && !frontier.empty(); ++d) {
            next.clear();
            for (int id : frontier) {
                const int ix = id % nx, iy = id / nx;
                const int nb[4][2] = { { ix - 1, iy }, { ix + 1, iy }, { ix, iy - 1 }, { ix, iy + 1 } };
                for (const auto& q : nb) {
                    if (q[0] < 0 || q[1] < 0 || q[0] >= nx || q[1] >= ny) continue;
                    const size_t k = (size_t)q[1] * (size_t)nx + (size_t)q[0];
                    if (overlay_dist_[k] <= d) continue;
                    overlay_dist_[k] = d;
                    next.push_back(q[1] * nx + q[0]);
                }
            }
            frontier.swap(next);
        }
    }
    overlay_buf_.assign(n, 0u);
    for (int iy = 0; iy < ny; ++iy)
        for (int ix = 0; ix < nx; ++ix) {
            if (!inside(ix, iy)) continue;
            const size_t k = (size_t)iy * (size_t)nx + (size_t)ix;
            overlay_buf_[k] = (overlay_dist_[k] <= w) ? overlay_edge_color : overlay_fill_color;
        }
    // IM_COL32 кладёт R в младший байт, то есть в памяти little-endian байты
    // идут R, G, B, A — ровно GL_RGBA / GL_UNSIGNED_BYTE.
    const unsigned* tex_src = overlay_buf_.data();
    if (tw != nx || th != ny) {
        overlay_tex_buf_.resize((size_t)tw * (size_t)th);
        for (int ty = 0; ty < th; ++ty) {
            const size_t row = (size_t)heatmap_src_index(ty, ny, th) * (size_t)nx;
            for (int tx = 0; tx < tw; ++tx)
                overlay_tex_buf_[(size_t)ty * (size_t)tw + (size_t)tx]
                    = overlay_buf_[row + (size_t)heatmap_src_index(tx, nx, tw)];
        }
        tex_src = overlay_tex_buf_.data();
    }
    glBindTexture(GL_TEXTURE_2D, overlay_tex_);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, tw, th, GL_RGBA, GL_UNSIGNED_BYTE, tex_src);
    glBindTexture(GL_TEXTURE_2D, 0);
}

namespace {
// Attractor classes of the LyapClass layer, index = class + 1 (-1 .. 4); colours are
// HeatmapView::class_colors. Same names as the LyapClass reference.
const char* const kClassNames[6] = {
    "No data", "Regular", "Quasiattractor", "Pseudohyperbolic attractor",
    "Hyperbolicity candidate", "Undecided"
};
// Short names for the legend; the tooltips keep the full ones.
const char* const kClassShort[6] = {
    "No data", "Regular", "Quasiattractor", "Pseudohyperbolic",
    "Hyperbolicity cand.", "Undecided"
};
// What each class means (LyapClass reference): p splits E^cu from E^ss, q counts the positive
// exponents without the flow direction.
const char* const kClassNotes[6] = {
    "The orbit diverged, or the covariant vectors (CLV) failed on a chaotic orbit. "
    "The spectrum is kept.",
    "No positive exponent apart from the flow direction (q = 0): equilibrium, cycle or torus.",
    "Chaotic (q > 0), but the angle between E^cu and E^ss falls below lc_angle: "
    "tangencies, no pseudohyperbolicity.",
    "Chaotic. E^cu and E^ss stay apart (angle >= lc_angle) and E^cu expands volume, "
    "but the stricter hyperbolicity test fails.",
    "Pseudohyperbolic, and the angles at q (and q+1 for autonomous flows) stay >= "
    "max(lc_angle, lc_angle_hyp) with no extra neutral exponent. "
    "A numerical test, not a proof of hyperbolicity.",
    "Chaotic, but the test is not reliable: p = 0, gap at p below lc_gap, spectrum not "
    "converged (unsorted), or E^cu of a manual lc_p does not expand volume."
};
// Explanation text wrapped at a readable width (tooltips have no width of their own).
void class_note(int i) {
    ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + 30.0f * ImGui::GetFontSize());
    ImGui::TextDisabled("%s", kClassNotes[i]);
    ImGui::PopTextWrapPos();
}
int class_index(double v) {
    const int k = (int)std::lround(v);
    return (v == (double)k && k >= -1 && k <= 4) ? k + 1 : -1;
}
const char* class_name(double v) {
    const int i = class_index(v);
    return i >= 0 ? kClassNames[i] : nullptr;
}
// Legend rows of the classes present on the map (present[i] for class i - 1), in class order.
std::vector<LegendEntry> class_legend_entries(const bool* present, std::vector<int>& classes) {
    std::vector<LegendEntry> e;
    classes.clear();
    for (int i = 0; i < 6; ++i) {
        if (!present[i]) continue;
        const float* rgb = HeatmapView::class_colors + 3 * i;
        e.push_back({ kClassShort[i], ImVec4(rgb[0], rgb[1], rgb[2], 1.0f) });
        classes.push_back(i);
    }
    return e;
}
} // namespace

void HeatmapView::ensure_tex(int src_w, int src_h) {
    const int w = std::min(src_w, heatmap_max_tex_side());
    const int h = std::min(src_h, heatmap_max_tex_side());
    tex_src_w_ = src_w; tex_src_h_ = src_h;
    if (w == tex_w_ && h == tex_h_ && data_tex_) return;
    if (data_tex_) { glDeleteTextures(1, &data_tex_); data_tex_ = 0; }
    glGenTextures(1, &data_tex_);
    glBindTexture(GL_TEXTURE_2D, data_tex_);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_R32F, w, h, 0, GL_RED, GL_FLOAT, nullptr);
    // Без интерполяции: каждая ячейка — параметр (i,j), визуальная честность
    // важнее гладкости.
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glBindTexture(GL_TEXTURE_2D, 0);
    tex_w_ = w; tex_h_ = h;
}

void HeatmapView::upload_data(int nx, int ny, const double* values,
                              const std::function<bool(int, int)>& not_computed) {
    if (!data_tex_) return;
    // Текстура tex_w_ × tex_h_ (ensure_tex) — сетка nx × ny, прореженная до GL_MAX_TEXTURE_SIZE.
    const int tw = tex_w_, th = tex_h_;
    upload_buf_.resize((size_t)tw * (size_t)th);
    // diverged/spec-значения engine помечает как ±999; заменяем на FLT_MAX,
    // шейдер увидит >=1e30 и нарисует тёмно-серым (а не верхним концом
    // colormap'а). Недосчитанные по Stop — -FLT_MAX: шейдер рисует их средне-серым.
    const double DIV_MARK = 999.0;
    for (int ty = 0; ty < th; ++ty) {
        const int iy = heatmap_src_index(ty, ny, th);
        for (int tx = 0; tx < tw; ++tx) {
            const int ix = heatmap_src_index(tx, nx, tw);
            const double v = values[(size_t)iy * (size_t)nx + (size_t)ix];
            float& out = upload_buf_[(size_t)ty * (size_t)tw + (size_t)tx];
            if (not_computed && not_computed(ix, iy))
                out = -std::numeric_limits<float>::max();
            else if (!std::isfinite(v) || v == DIV_MARK || v == -DIV_MARK)
                out = std::numeric_limits<float>::max();
            else
                out = (float)v;
        }
    }
    glBindTexture(GL_TEXTURE_2D, data_tex_);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, tw, th, GL_RED, GL_FLOAT,
                    upload_buf_.data());
    glBindTexture(GL_TEXTURE_2D, 0);
}

void HeatmapView::do_autofit(double lo_x, double hi_x, double lo_y, double hi_y) {
    x_axis.view_min = lo_x;
    x_axis.view_max = hi_x;
    y_axis.view_min = lo_y;
    y_axis.view_max = hi_y;
    view_valid = true;
}

// cmap_sample / HeatmapColormap перемещены в plot_renderer.h/.cpp —
// используется ещё для colored trajectory в plot_view_2d.cpp.

// Общий colorbar (см. heatmap_view.h). Вынесен из HeatmapView::render, чтобы
// FastSync mode-0 рисовал ровно ту же шкалу, а не свою копию.
static std::vector<ColorbarTick> colorbar_ticks(float vmin, float vmax, int n_discrete, int max_discrete_ticks) {
    std::vector<ColorbarTick> out;
    const double range = (double)vmax - (double)vmin;
    if (n_discrete > 0) {
        const double rvmin = std::round((double)vmin);
        const double rvmax = std::round((double)vmax);
        const bool integer_like = std::abs(rvmin - (double)vmin) < 1e-6
                               && std::abs(rvmax - (double)vmax) < 1e-6
                               && rvmax - rvmin == n_discrete - 1;
        if (integer_like || range > 0.0) {
            const int count = std::min(n_discrete, std::max(2, max_discrete_ticks));
            out.reserve(count);
            for (int i = 0; i < count; ++i) {
                const int k = count == 1 ? 0 : (int)((long long)i * (n_discrete - 1) / (count - 1));
                const double frac = ((double)k + 0.5) / n_discrete;
                out.push_back({ integer_like ? (double)vmin + k : vmin + frac * range, (float)frac });
            }
        }
    } else if (range > 0.0) {
        const double step = nice_step(range, 5);
        if (step > 0.0) {
            const double start = std::ceil((double)vmin / step) * step;
            for (double v = start; v <= (double)vmax + step * 0.5; v += step)
                out.push_back({ v, (float)((v - (double)vmin) / range) });
        }
    }
    if (out.empty()) out.push_back({ (double)vmin, 0.5f });
    return out;
}

std::vector<ColorbarTick> colorbar_ticks(float vmin, float vmax, int n_discrete) {
    return colorbar_ticks(vmin, vmax, n_discrete, n_discrete);
}

float colorbar_total_width(const std::vector<ColorbarTick>& ticks) {
    float max_tick_w = 0.0f;
    for (const auto& t : ticks)
        max_tick_w = std::max(max_tick_w, plot_text_size(fmt_tick(t.label).c_str()).x);
    return kColorbarWidth + kColorbarGap + kColorbarTickLen + kColorbarTextGap
           + max_tick_w + 6.0f;
}

void draw_colorbar(ImDrawList* dl, ImVec2 top_left, float height,
                   float vmin, float vmax, HeatmapColormap cmap,
                   bool reverse, int n_discrete,
                   const std::vector<ColorbarTick>& ticks) {
    if (!dl || height <= 0.0f) return;
    // Шкала короче отведённой высоты на 2.5% сверху и снизу: подпись крайнего тика стоит по
    // центру штриха и иначе на полстроки вылезала за верх/низ блока (и за кадр Copy image).
    const float inset = 0.025f * height;
    const float cb_x = top_left.x, cb_y = top_left.y + inset, cb_h = height - 2.0f * inset;
    const ImU32 col_text = plot_col_text();
    const float font_h   = plot_text_line_height();

    // При субпиксельных полосах берём цвет уровня в центре каждого экранного
    // отрезка. Квантование самой карты остаётся по всем n_discrete уровням.
    const int n_strips = n_discrete > 0 ? std::min(n_discrete, (int)std::ceil(cb_h)) : 256;
    for (int i = 0; i < n_strips; ++i) {
        const float t0 = (float)i       / (float)n_strips;
        const float t1 = (float)(i + 1) / (float)n_strips;
        // Верх шкалы = vmax (t=1), низ = vmin (t=0).
        const float y0 = cb_y + cb_h * (1.0f - t1);
        const float y1 = cb_y + cb_h * (1.0f - t0);
        // В discrete-режиме сэмплим так же, как шейдер (edge-aligned
        // k/(N-1)), чтобы крайние полосы точно совпали с непрерывными
        // концами. В непрерывном — центр полосы.
        float t_samp = (t0 + t1) * 0.5f;
        if (n_discrete > 0) {
            const int band = (int)(((2ll * i + 1) * n_discrete) / (2ll * n_strips));
            t_samp = n_discrete > 1 ? (float)band / (float)(n_discrete - 1) : 0.5f;
        }
        const ImU32 col = cmap_sample(reverse ? (1.0f - t_samp) : t_samp, cmap);
        dl->AddRectFilled(ImVec2(cb_x, y0), ImVec2(cb_x + kColorbarWidth, y1), col);
    }
    dl->AddRect(ImVec2(cb_x, cb_y), ImVec2(cb_x + kColorbarWidth, cb_y + cb_h),
                plot_col_border());

    const double range = (double)vmax - (double)vmin;
    // Не накладываем подписи, если после округления до пикселя места не хватило.
    const float label_gap_min = font_h * 1.4f;
    float last_label_y = -1e30f;
    for (const auto& t : ticks) {
        if (range <= 0.0) {
            // Вырожденный vmin == vmax: всё равно печатаем одну подпись по центру.
            const float y = axis_px(cb_y + cb_h * 0.5f, cb_y, cb_h);
            plot_text(dl, ImVec2(cb_x + kColorbarWidth + kColorbarTickLen + kColorbarTextGap,
                                 px_center(y) - font_h * 0.5f),
                      col_text, fmt_tick(t.label).c_str());
            continue;
        }
        float frac = t.frac;
        if (frac < -1e-4f || frac > 1.0f + 1e-4f) continue;
        frac = std::min(std::max(frac, 0.0f), 1.0f);
        const float y = axis_px(cb_y + cb_h * (1.0f - frac), cb_y, cb_h);
        fill_row_px(dl, y, cb_x + kColorbarWidth,
                    cb_x + kColorbarWidth + kColorbarTickLen, col_text);
        if (std::abs(y - last_label_y) < label_gap_min) continue;
        last_label_y = y;
        plot_text(dl, ImVec2(cb_x + kColorbarWidth + kColorbarTickLen + kColorbarTextGap,
                             px_center(y) - font_h * 0.5f),
                  col_text, fmt_tick(t.label).c_str());
    }
}

void HeatmapView::render(PlotRenderer& renderer,
                         ImVec2 block_origin, ImVec2 avail_size,
                         int owner_id,
                         int data_generation,
                         int nx, int ny,
                         const double* values,
                         double param_lo_x, double param_hi_x,
                         double param_lo_y, double param_hi_y,
                         double engine_vmin, double engine_vmax,
                         bool fit_request)
{
    // Вид окна (Axes display, Colorbar, Toolbar) — общий на окно, сохраняется в imgui.ini
    // (plot_axis.h). Оси экранные: при Swap axes «X» — горизонтальная ось картинки.
    PlotWindowPrefs& wp = plot_window_prefs_current();
    const bool show_x_label = wp.x_label, show_x_ticks = wp.x_ticks;
    const bool show_y_label = wp.y_label, show_y_ticks = wp.y_ticks;
    // Swap и инверсия — тоже вид окна (переживают перезапуск, хранятся в раскладках окон).
    swap_axes     = wp.swap_axes;
    x_axis.invert = wp.invert_x;
    y_axis.invert = wp.invert_y;
    const bool show_colorbar = wp.colorbar && !class_palette;

    // Одноразовый (см. heatmap_view.h): забираем сразу, чтобы он не пережил вызов ни на одном пути.
    const std::function<const char*(int, int)> regime_of = std::move(cell_regime);
    const std::function<bool(int, int)> not_computed_data = std::move(cell_not_computed);
    const char* const value_nm   = value_name ? value_name : "lambda";
    const bool        value_code = value_is_regime_code;
    cell_regime          = nullptr;
    cell_not_computed    = nullptr;
    value_name           = nullptr;
    value_is_regime_code = false;
    if (nx <= 0 || ny <= 0 || !values) {
        overlay_mask = nullptr;   // одноразовый и на этом пути
        ImGui::Dummy(avail_size);
        return;
    }

    // 0. Swap-axes. Транспонируем values + меняем nx/ny и param-ranges; всё
    // дальнейшее работает с этой "пост-swap" раскладкой как с исходной. При
    // переключении флага форсируем re-upload (другая раскладка пикселей) и
    // autofit (визуальный X теперь соответствует исходному data Y).
    if (swap_axes != swap_axes_cached_) {
        data_gen_cached = -1;
        overlay_gen_cached_ = -1;
        view_valid = false;
        swap_axes_cached_ = swap_axes;
    }
    // Транспонированная копия values строится только при заливке текстуры (ниже), не на каждом
    // кадре: на 10000² это ~1 с на кадр. Подсказка читает одну ячейку прямо из values.
    const int data_nx = nx, data_ny = ny;
    if (swap_axes) {
        std::swap(nx, ny);
        std::swap(param_lo_x, param_lo_y);
        std::swap(param_hi_x, param_hi_y);
    }
    // Визуальные имена осей — каллер пишет в x_axis.name то, что относится
    // к "data X". При swap_axes визуальный горизонтальный (= "post-swap X")
    // = data Y → берём y_axis.name. И симметрично для визуального Y.
    const std::string& vis_x_name = swap_axes ? y_axis.name : x_axis.name;
    const std::string& vis_y_name = swap_axes ? x_axis.name : y_axis.name;
    // log_scale — свойство ДАННЫХ (как движок разложил узлы), поэтому свапается вместе с nx/ny и
    // param-диапазонами. А view_min/view_max и invert — свойства ВИЗУАЛЬНОЙ оси (пан/зум/разворот)
    // и остаются на месте. Раньше swap переставлял диапазоны, а флаги лога нет: на лог-оси после
    // swap тики, tooltip, снап курсора и крест считались линейной формулой по лог-сетке, т.е.
    // показывали узлы, которых движок не считал.
    // Вид сетки оси: 0 — линейная, 1 — log, 2 — ±log бассейнов (AxisInfo::symlog). Свапается так же.
    auto axis_kind = [](const AxisInfo& a) { return a.symlog ? 2 : (a.log_scale ? 1 : 0); };
    const int vis_log_x = swap_axes ? axis_kind(y_axis) : axis_kind(x_axis);
    const int vis_log_y = swap_axes ? axis_kind(x_axis) : axis_kind(y_axis);

    // 1. Текстура из снапшота (lazy upload по generation).
    const bool needs_upload = data_generation != data_gen_cached ||
                              nx != tex_src_w_ || ny != tex_src_h_ || !data_tex_;
    if (needs_upload) {
        ensure_tex(nx, ny);
        std::vector<double> swap_buf;
        const double* eff_values = values;
        if (swap_axes) {
            swap_buf.resize((size_t)data_nx * (size_t)data_ny);
            for (int j = 0; j < data_ny; ++j)
                for (int i = 0; i < data_nx; ++i)
                    swap_buf[(size_t)i * (size_t)data_ny + (size_t)j]
                        = values[(size_t)j * (size_t)data_nx + (size_t)i];
            eff_values = swap_buf.data();
        }
        // Маска — в координатах данных, а сетка здесь уже пост-swap: (ix, iy) после swap — это (iy, ix).
        std::function<bool(int, int)> not_computed;
        if (not_computed_data)
            not_computed = swap_axes ? std::function<bool(int, int)>([&](int ix, int iy) { return not_computed_data(iy, ix); })
                                     : not_computed_data;
        upload_data(nx, ny, eff_values, not_computed);
        data_gen_cached = data_generation;
    }

    // Применяем discrete_default один раз — на первом рендере с реальными
    // данными. Идёт после upload'а, чтобы если caller взвёл discrete_default
    // ЛЕНИВО (не в конструкторе), оно всё равно подхватилось. После apply
    // пользовательский toggle через popup работает как обычно.
    if (!discrete_default_applied_) {
        if (discrete_default) discrete = true;
        discrete_default_applied_ = true;
    }

    if (!view_valid || fit_request) {
        do_autofit(param_lo_x, param_hi_x, param_lo_y, param_hi_y);
    }

    // 2. Нормализация цвета — считаем до layout'а, чтобы заранее знать ширину
    //    подписей на colorbar'е и уместить их в margin_right.
    float vmin, vmax;
    if (autoscale) {
        vmin = (float)engine_vmin;
        vmax = (float)engine_vmax;
    } else {
        vmin = manual_vmin;
        vmax = manual_vmax;
    }
    // Вырожденный диапазон (все значения равны) нормировать нельзя — раздвигаем. Но число
    // дискретных полос обязано считаться по ИСХОДНОМУ диапазону: раньше span брался уже после
    // раздвижки, и единственный кластер бассейнов рисовался как два (span 1 -> 2), а цвет
    // траектории в портрете (basins_id_color) считался по исходному и с картой не совпадал.
    const float vmin_raw = vmin, vmax_raw = vmax;
    if (vmax <= vmin) vmax = vmin + 1.0f;
    shown_vmin = vmin;
    shown_vmax = vmax;

    // 3. Layout. margin_right считается динамически под фактическую ширину
    //    числовых подписей colorbar'а — иначе тики типа "1.234e-05" вылезают
    //    за пределы avail_size и обрезаются.
    // Левый — под фактические подписи оси Y, измеренные прошлым кадром
    // (см. left_margin_px_). Нижний держит тики + имя оси X, поэтому растёт
    // вместе с кеглем подписей.
    // Скрытые в меню («Axes display») подписи, числа и colorbar место не держат — см. Plot2DView.
    // Крайние подписи Y и colorbar'а выходят на полстроки за верх и низ плота. Верх и право —
    // постоянные: тики Y не меняют высоту карты, тики X — ширину (рамки соседних окон совпадают).
    // Fit to pane (вид окна): каждое поле узкое, если ему нечего держать — ось X держит низ и
    // запас слева/справа под крайние числа, ось Y — лево и запас сверху/снизу, colorbar — право и
    // запас сверху/снизу под свои крайние числа. Без Fit — прежние поля.
    const bool fit = wp.fit_pane;
    const bool x_shown = show_x_ticks || show_x_label;
    const bool y_shown = show_y_ticks || show_y_label;
    const float compact = plot_compact_margin();
    float margin_left   = (!fit || x_shown || y_shown) ? left_margin_px_ : compact;
    float margin_top    = (!fit || y_shown || show_colorbar) ? 20.0f : compact;
    float margin_bottom = (!fit || x_shown || y_shown || show_colorbar)
                              ? std::max(plot_bottom_margin_for(show_x_ticks, show_x_label),
                                         show_colorbar ? plot_text_line_height() * 0.5f + 4.0f : 0.0f)
                              : compact;
    // Геометрия colorbar'а — kColorbar* в heatmap_view.h (шарится с FastSync).

    // Resolve the active number of discrete bands. discrete_levels overrides
    // auto-detection; otherwise span vmin..vmax inclusive at integer steps.
    int n_disc = 0;
    if (discrete) {
        if (discrete_levels > 0) n_disc = discrete_levels;
        else {
            // Именно raw: см. комментарий у vmin_raw/vmax_raw выше.
            const double span = std::round((double)vmax_raw - (double)vmin_raw) + 1.0;
            const int max_levels = std::numeric_limits<int>::max();
            n_disc = span >= max_levels ? max_levels : span > 1.0 ? (int)span : 1;
        }
    }

    // Тики и ширина блока colorbar'а — общие хелперы (heatmap_view.h). Диапазон исходный, как и у
    // n_disc: colorbar_ticks считает подписи «целочисленными», только если span совпадает с числом
    // полос, а с раздвинутым диапазоном единственная полоса не проходила эту проверку, уходила в
    // непрерывную ветку и подписывалась серединой — 1.5 вместо 1.
    const int plot_h = std::max(64, (int)(avail_size.y - margin_top - margin_bottom));
    const int max_ticks = (int)(0.95f * plot_h / std::max(1.0f, 1.4f * plot_text_line_height()));
    const auto tick_vals = show_colorbar ? colorbar_ticks(vmin_raw, vmax_raw, n_disc, max_ticks)
                                         : std::vector<ColorbarTick>{};
    float margin_right = show_colorbar ? colorbar_total_width(tick_vals)
                       : (!fit || x_shown) ? 20.0f : compact;
    // Class layer: the classes are named in a legend like the series of a 2D plot (same
    // placement, box and menu); an outside location takes its room from the margins.
    const bool legend_on = class_palette && wp.legend;
    std::vector<LegendEntry> legend_entries;
    std::vector<int> legend_classes;   // class index (class + 1) of each legend row
    ImVec2 legend_sz(0.0f, 0.0f);
    if (class_palette && values && (class_present_gen_ != data_generation
                                    || class_present_n_ != (size_t)nx * (size_t)ny)) {
        // Which classes the map shows: scanned once per data generation, not per frame.
        class_present_gen_ = data_generation;
        class_present_n_   = (size_t)nx * (size_t)ny;
        std::fill(class_present_, class_present_ + 6, false);
        for (size_t k = 0; k < class_present_n_; ++k) {
            const int i = class_index(values[k]);
            class_present_[i >= 0 ? i : 0] = true;   // anything else is drawn as no data
        }
    }
    if (legend_on) {
        legend_entries = class_legend_entries(class_present_, legend_classes);
        legend_sz = legend_size(legend_entries, std::vector<bool>(legend_entries.size(), true),
                                wp.legend_place.columns);
        float plot_h_margin_top = margin_top, plot_h_margin_bottom = margin_bottom;
        legend_reserve_margins(wp.legend_place.location, legend_sz,
                               margin_left, plot_h_margin_top, margin_right, plot_h_margin_bottom);
        margin_top = plot_h_margin_top; margin_bottom = plot_h_margin_bottom;
    }

    int plot_w = std::max(64, (int)(avail_size.x - margin_left - margin_right));

    ImGui::Dummy(avail_size);
    // На целом пикселе — см. Plot2DView: дробный origin размывает картинку
    // FBO и смещает рамку с тиками относительно неё.
    ImVec2 img_pos = ImVec2(std::floor(block_origin.x + margin_left),
                            std::floor(block_origin.y + margin_top));

    // 4. Маппинг view → UV данных. data range — фиксированные границы из
    //    engine'а; view может быть произвольным после zoom/pan.
    double data_rx = param_hi_x - param_lo_x;
    double data_ry = param_hi_y - param_lo_y;
    if (std::abs(data_rx) < 1e-30) data_rx = 1.0;
    if (std::abs(data_ry) < 1e-30) data_ry = 1.0;
    double view_min_x = x_axis.view_min, view_max_x = x_axis.view_max;
    double view_min_y = y_axis.view_min, view_max_y = y_axis.view_max;

    // Node step (расстояние между соседними узлами). Values хранятся в N узлах на data range
    // [param_lo, param_hi]: узел k в позиции param_lo + k*step. Renderer рисует ровно N пикселей
    // текстуры GL_NEAREST, значит визуальная ширина пикселя должна равняться step_node, а не
    // data_range/N — иначе тики не выровнены по центрам пикселей и tooltip показывает не тот узел,
    // что визуально закрашен под курсором.
    // Решение: рендерим текстуру с полупиксельным паддингом с каждой стороны, оси и tooltip
    // работают в этом «visual»-диапазоне, а внутреннее x_axis.view_min/max остаётся в
    // node-координатах — pan/zoom/rect-zoom конвертят между vis и node на входе/выходе.
    double step_x = (nx > 1) ? data_rx / (double)(nx - 1) : 0.0;
    double step_y = (ny > 1) ? data_ry / (double)(ny - 1) : 0.0;
    double vis_view_min_x = view_min_x - step_x * 0.5;
    double vis_view_max_x = view_max_x + step_x * 0.5;
    double vis_view_min_y = view_min_y - step_y * 0.5;
    double vis_view_max_y = view_max_y + step_y * 0.5;
    double vis_data_rx    = data_rx + step_x;   // == N*step_x при nx>1
    double vis_data_ry    = data_ry + step_y;
    double vis_param_lo_x = param_lo_x - step_x * 0.5;
    double vis_param_lo_y = param_lo_y - step_y * 0.5;

    // Значение узла k по оси. При лог-сетке узлы движка лежат на 10^(l0 + k*(l1-l0)/(n-1))
    // (getValueByIdx_log), а НЕ на param_lo + k*step. Индекс пикселя ix от этого не зависит —
    // ячейки на экране равномерны в обоих режимах, — а обратный перевод индекса в значение зависит.
    // Guard >0: live-чекбокс лога мог быть включён до Run с неположительной границей, log10(0) =
    // -inf дал бы NaN, поэтому там деградируем на линейный узел.
    // Раньше формула стояла ТОЛЬКО в hover-tooltip, а crosshair-drag и drill-down собирали значение
    // линейно: подсказка показывала верное, а в параметры портретов и признаков уходило линейное —
    // на оси 0.1..14 вместо 1.67222 записывалось 8.023.
    //
    // Обратное к node_value: положение мирового значения в ВИЗУАЛЬНОМ домене. Ячейки выкладываются
    // равномерно по индексу узла, поэтому при лог-сетке значение сначала переводится в дробный
    // индекс, а уже он — в линейную vis-координату. Без этого оверлеи (крест) ставились по прямому
    // линейному маппингу и уезжали относительно своей же ячейки: на оси 0.1..14 значение 1.09868
    // попадало в 7% высоты вместо ~50%. Не-лог путь — тождество, линейные карты не меняются.
    // ±log (kind 2): узел k — ucuda_node_value_symlog, m = n/2 узлов на полуось, первая половина
    // -hi..-lo, вторая +lo..+hi. Дробный индекс отрицательного значения — по первой половине,
    // положительного — по второй; ноль сетке не принадлежит и ставится на стык половин.
    auto symlog_ok = [](int n, double lo, double hi) { return lo > 0.0 && hi > 0.0 && n >= 4; };
    auto vis_pos = [symlog_ok](double v, int n, double lo, double hi, int kind, double step) {
        if (kind == 2 && symlog_ok(n, lo, hi) && std::isfinite(v)) {
            const int m = n / 2;
            const double l0 = std::log10(lo), l1 = std::log10(hi);
            double kf = (double)m - 0.5;
            if (v < 0.0)      kf = (std::log10(-v) - l1) * (double)(m - 1) / (l0 - l1);
            else if (v > 0.0) kf = (double)m + (std::log10(v) - l0) * (double)(m - 1) / (l1 - l0);
            return lo + kf * step;
        }
        if (kind == 1 && lo > 0.0 && hi > 0.0 && n > 1 && v > 0.0) {
            const double l0 = std::log10(lo), l1 = std::log10(hi);
            const double kf = (std::log10(v) - l0) / ((l1 - l0) / (double)(n - 1));
            return lo + kf * step;
        }
        return v;
    };

    // Обратное к vis_pos: мировое значение по позиции в визуальном домене. Нужно тикам лог-оси —
    // view_min/max хранятся в node-координатах, а подписывать надо параметр.
    auto vis_world = [&symlog_ok](double p, int n, double lo, double hi, int kind, double step) {
        if (kind == 2 && symlog_ok(n, lo, hi) && step > 0.0)
            return ucuda_node_symlog_d((p - lo) / step, n, lo, hi);
        if (kind == 1 && lo > 0.0 && hi > 0.0 && n > 1 && step > 0.0) {
            const double l0 = std::log10(lo), l1 = std::log10(hi);
            const double kf = (p - lo) / step;
            return std::pow(10.0, l0 + kf * (l1 - l0) / (double)(n - 1));
        }
        return p;
    };

    // Значение узла — ОБЩАЯ с ядром реализация (ucuda_node_value* в configCUDA.h). Раньше здесь
    // стояла своя пара формул: линейная через lo + k*step и лог с умножением до деления — и то, и
    // другое расходилось с getValueByIdx в последних битах, а на правом конце оси заметнее.
    // `step` больше не участвует: параметр оставлен, чтобы не трогать четыре места вызова
    // (crosshair-drag, drill-down, tooltip).
    auto node_value = [&symlog_ok](int k, int n, double lo, double hi, int kind, double step) {
        (void)step;
        if (kind == 2 && symlog_ok(n, lo, hi))
            return (double)ucuda_node_value_symlog(k, n, (numb)lo, (numb)hi);
        if (kind == 1 && lo > 0.0 && hi > 0.0 && n > 1)
            return (double)ucuda_node_value_log(k, n, (numb)lo, (numb)hi);
        return (double)ucuda_node_value(k, n, (numb)lo, (numb)hi);
    };

    // Тики ±log-оси: на каждой половине — декадные тики модуля (log_axis_ticks) по ВИДИМОЙ части
    // половины, со своим знаком. Возвращает (позиция в vis-домене, тик со знаковым значением).
    // e0, e1 — видимые границы vis-домена, px — длина оси в пикселях.
    auto symlog_ticks = [&](double e0, double e1, int n, double lo, double hi, double step,
                            float px, bool horizontal) {
        std::vector<std::pair<double, LogAxisTick>> out;
        if (!symlog_ok(n, lo, hi) || step <= 0.0) return out;
        const int m = n / 2;
        const double k0 = (std::min(e0, e1) - lo) / step, k1 = (std::max(e0, e1) - lo) / step;
        const double half = (double)m - 0.5;          // стык половин
        const double ktot = std::max(k1 - k0, 1e-12);
        for (int side = 0; side < 2; ++side) {
            const double a = side == 0 ? std::max(k0, -0.5) : std::max(k0, half);
            const double b = side == 0 ? std::min(k1, half) : std::min(k1, (double)n - 0.5);
            if (!(b > a)) continue;
            const double wa = std::abs(ucuda_node_symlog_d(a, n, lo, hi));
            const double wb = std::abs(ucuda_node_symlog_d(b, n, lo, hi));
            const float  span_px = (float)((b - a) / ktot) * px;
            for (LogAxisTick t : log_axis_ticks(std::min(wa, wb), std::max(wa, wb), span_px, horizontal)) {
                if (side == 0) t.value = -t.value;
                out.emplace_back(vis_pos(t.value, n, lo, hi, 2, step), t);
            }
        }
        return out;
    };

    // Эффективные визуальные границы с учётом AxisInfo::invert: evis_x0 — значение у ЛЕВОГО края
    // плота, evis_x1 — у правого; evis_y0 — у НИЖНЕГО, evis_y1 — у верхнего. При invert границы
    // меняются местами, span становится отрицательным, и ВСЕ маппинги screen<->world ниже (UV,
    // курсор, тики, crosshair, rect-zoom, pan) разворачиваются сами. Тот же приём, что
    // axis_effective() в plot_axis.h у Plot2DView — до этого HeatmapView поля lock/invert общей
    // структуры AxisInfo просто игнорировал.
    const double evis_x0 = x_axis.invert ? vis_view_max_x : vis_view_min_x;
    const double evis_x1 = x_axis.invert ? vis_view_min_x : vis_view_max_x;
    const double evis_y0 = y_axis.invert ? vis_view_max_y : vis_view_min_y;
    const double evis_y1 = y_axis.invert ? vis_view_min_y : vis_view_max_y;

    float uv_off_x   = (float)((evis_x0 - vis_param_lo_x) / vis_data_rx);
    float uv_scale_x = (float)((evis_x1 - evis_x0) / vis_data_rx);
    float uv_off_y   = (float)((evis_y0 - vis_param_lo_y) / vis_data_ry);
    float uv_scale_y = (float)((evis_y1 - evis_y0) / vis_data_ry);

    // FBO хранит только картинку. Оси, курсор и подсказки остаются в ImDrawList.
    const HeatmapColormap cmap_eff = colormap_override ? (HeatmapColormap)colormap_override : colormap;
    float br, bg, bb, ba;
    plot_bg_color(br, bg, bb, ba);
    unsigned long long key = 1469598103934665603ull;
    const auto mix = [&key](const auto& value) {
        const auto* bytes = reinterpret_cast<const unsigned char*>(&value);
        for (size_t i = 0; i < sizeof(value); ++i) {
            key ^= bytes[i];
            key *= 1099511628211ull;
        }
    };
    mix(this); mix(owner_id); mix(data_tex_); mix(data_generation);
    mix(br); mix(bg); mix(bb); mix(ba);
    mix(uv_off_x); mix(uv_off_y); mix(uv_scale_x); mix(uv_scale_y);
    mix(vmin); mix(vmax); mix(cmap_eff); mix(n_disc); mix(class_palette);
    mix(reverse_colormap); mix(nodata_color); mix(wp.smooth);
    mix(oor_custom);
    if (oor_custom) { mix(oor_below); mix(oor_above); }
    if (key == 0) key = 1;

    if (needs_upload || renderer.content_key() != key ||
        renderer.width() != plot_w || renderer.height() != plot_h) {
        renderer.begin_frame(plot_w, plot_h, br, bg, bb, ba);
        renderer.draw_heatmap(data_tex_, vmin, vmax, (int)cmap_eff,
                              uv_off_x, uv_off_y, uv_scale_x, uv_scale_y,
                              n_disc, reverse_colormap, nodata_color,
                              oor_custom ? oor_below : nullptr,
                              oor_custom ? oor_above : nullptr, wp.smooth && !class_palette,
                              class_palette ? class_colors : nullptr);
        renderer.end_frame();
        renderer.set_content_key(key);
    }

    // 6. Вставка FBO-картинки. AddImage(uv_min, uv_max) — uv_min маппится в
    //    p_min (верхний-левый угол на экране). Чтобы row 0 текстуры (iy=0 =
    //    param_lo_y) оказалась внизу плота (мат. оси Y↑), берём uv_min=(0,1) и
    //    uv_max=(1,0) — экранный верх соответствует UV.y=1 (top FBO = param_hi_y).
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddImage((ImTextureID)(intptr_t)renderer.texture_id(),
                 img_pos, ImVec2(img_pos.x + plot_w, img_pos.y + plot_h),
                 ImVec2(0, 1), ImVec2(1, 0));

    // 6b. Слой-маска. Рисуется прямо в draw list поверх FBO-картинки тем же
    //     маппингом view -> UV, что у основной текстуры: доля t ширины плота
    //     смотрит в u = uv_off + t*uv_scale. Прямоугольник данных (u, v в
    //     [0, 1]) обрезается по плоту аналитически, а не clip-rect'ом: при
    //     сильном зуме его экранные углы уходили бы на миллионы пикселей, где
    //     float-вершины теряют точность и ячейки слоя съезжали бы с ячеек карты.
    if (overlay_mask) {
        if (overlay_generation != overlay_gen_cached_ || overlay_tex_ == 0
            || overlay_tex_w_ != nx || overlay_tex_h_ != ny
            || overlay_fill_color != overlay_fill_cached_
            || overlay_edge_color != overlay_edge_cached_
            || overlay_edge_width != overlay_edge_width_cached_) {
            upload_overlay(nx, ny, overlay_mask);
            overlay_gen_cached_  = overlay_generation;
            overlay_fill_cached_ = overlay_fill_color;
            overlay_edge_cached_ = overlay_edge_color;
            overlay_edge_width_cached_ = overlay_edge_width;
        }
        // t-диапазон, который занимают данные по оси, пересечённый с [0, 1].
        auto span = [](float off, float scale, float& t_lo, float& t_hi) -> bool {
            if (scale == 0.0f) return false;
            const float a = (0.0f - off) / scale, b = (1.0f - off) / scale;
            t_lo = std::max(0.0f, std::min(a, b));
            t_hi = std::min(1.0f, std::max(a, b));
            return t_hi > t_lo;
        };
        float tx0, tx1, ty0, ty1;
        if (span(uv_off_x, uv_scale_x, tx0, tx1) && span(uv_off_y, uv_scale_y, ty0, ty1)) {
            // Экранный Y растёт вниз, t_y — вверх: верх прямоугольника — ty1.
            const ImVec2 p_min(img_pos.x + tx0 * (float)plot_w, img_pos.y + (1.0f - ty1) * (float)plot_h);
            const ImVec2 p_max(img_pos.x + tx1 * (float)plot_w, img_pos.y + (1.0f - ty0) * (float)plot_h);
            const ImVec2 uv_min(uv_off_x + tx0 * uv_scale_x, uv_off_y + ty1 * uv_scale_y);
            const ImVec2 uv_max(uv_off_x + tx1 * uv_scale_x, uv_off_y + ty0 * uv_scale_y);
            dl->AddImage((ImTextureID)(intptr_t)overlay_tex_, p_min, p_max, uv_min, uv_max);
        }
    }
    overlay_mask = nullptr;   // одноразовый: см. heatmap_view.h

    // 6c. Class legend, interaction pass: before the plot button, so the legend gets its clicks
    //     and drags. A click does not hide a class (the map has no per-class visibility).
    LegendFrame legend_frame;
    legend_frame.plot_min  = img_pos;
    legend_frame.plot_max  = ImVec2(img_pos.x + plot_w, img_pos.y + plot_h);
    legend_frame.block_min = block_origin;
    legend_frame.block_max = ImVec2(block_origin.x + avail_size.x, block_origin.y + avail_size.y);
    std::vector<bool> legend_vis(legend_entries.size(), true);
    const std::vector<bool> legend_all(legend_entries.size(), true);
    if (legend_on)
        draw_legend(dl, legend_frame, wp.legend_place, legend_entries, legend_vis, legend_all,
                    owner_id, LegendPass::Interact);

    // 7. Hit-test'ы — отдельные кнопки для плота и для зон осей. Pan по X / Y
    //    через drag ЛКМ в самой оси (как у Plot2DView), общий pan/zoom — ЛКМ
    //    drag / колесо в самом плоте, rect-zoom — drag ПКМ.
    char id_buf[64];

    ImGui::SetCursorScreenPos(img_pos);
    std::snprintf(id_buf, sizeof(id_buf), "##hm_plot_%d", owner_id);
    ImGui::InvisibleButton(id_buf, ImVec2((float)plot_w, (float)plot_h),
                           ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight);
    if (plot_probe_enabled()) {   // UI tests: data -> screen of this frame's view (plot_axis.h)
        const float pw = (float)plot_w, ph = (float)plot_h;
        plot_probe_note(ImGui::GetItemID(), [=](double x, double y) {
            const double vx = vis_pos(x, nx, param_lo_x, param_hi_x, vis_log_x, step_x);
            const double vy = vis_pos(y, ny, param_lo_y, param_hi_y, vis_log_y, step_y);
            return ImVec2(img_pos.x + (float)((vx - evis_x0) / (evis_x1 - evis_x0)) * pw,
                          img_pos.y + (float)((evis_y1 - vy) / (evis_y1 - evis_y0)) * ph);
        });
    }
    bool plot_hov = ImGui::IsItemHovered();
    bool plot_dbl = plot_hov && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left);

    // Right-click context menu on the heatmap area: discrete-mode toggle.
    // Open manually (instead of BeginPopupContextItem) so a RMB drag — used
    // for rect-zoom — does NOT trigger the menu. Threshold is the same as
    // ImGui's mouse-drag threshold so the gesture matches the rest of the UI.
    char ctx_id[64];
    std::snprintf(ctx_id, sizeof(ctx_id), "##hm_ctx_%d", owner_id);
    // Щелчок, а не протяжка: рамка приближения так и не появилась (см. 8c).
    if (plot_hov && ImGui::IsMouseReleased(ImGuiMouseButton_Right) && rect_zoom_pending_ != 0)
        ImGui::OpenPopup(ctx_id);
    if (ImGui::BeginPopup(ctx_id)) {
        // Блок осей — тот же набор, что в Plot2DView (plot_view_2d.cpp, «12. Rect-zoom + popup»).
        // Раньше у хитмапы этих пунктов не было вовсе: одна и та же диаграмма в 1D-режиме умела
        // Lock/Invert/Auto fit, а в 2D — нет. Auto fit намеренно игнорирует lock: явная команда из
        // меню сильнее защиты от случайного зума мышью (как у Plot2DView).
        if (ImGui::MenuItem("Auto fit (both)")) view_valid = false;
        if (ImGui::MenuItem("Auto fit X")) {
            x_axis.view_min = param_lo_x; x_axis.view_max = param_hi_x;
        }
        if (ImGui::MenuItem("Auto fit Y")) {
            y_axis.view_min = param_lo_y; y_axis.view_max = param_hi_y;
        }
        ImGui::Separator();
        ImGui::MenuItem("Lock X axis", nullptr, &x_axis.lock);
        ImGui::MenuItem("Lock Y axis", nullptr, &y_axis.lock);
        ImGui::Separator();
        if (ImGui::MenuItem("Invert X", nullptr, &x_axis.invert)) { wp.invert_x = x_axis.invert; ImGui::MarkIniSettingsDirty(); }
        if (ImGui::MenuItem("Invert Y", nullptr, &y_axis.invert)) { wp.invert_y = y_axis.invert; ImGui::MarkIniSettingsDirty(); }
        ImGui::Separator();
        plot_toolbar_menu();   // элементы тулбара окна (plot_axis.h)
        plot_show_menu(wp, class_palette ? (PlotShowLegend | PlotShowAxes2D)
                                         : (PlotShowColorbar | PlotShowAxes2D | PlotShowSmooth));
        if (class_palette) plot_legend_menu(wp, false);
        ImGui::Separator();
        ImGui::Checkbox("Discrete colorbar", &discrete);
        if (discrete) {
            ImGui::SetNextItemWidth(80.0f);
            // Раньше здесь стоял InputInt: он не пропускает CallbackHistory, и ↑/↓ в этом поле не
            // делали ничего, хотя во всех остальных числовых полях шагают разряд под курсором.
            // Теперь это обычный InputText с тем же digit_step_input_callback — заодно поле
            // понимает выражения ("4*2") через общий parse_num.
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%s", discrete_levels_text.c_str());
            if (ImGui::InputText("Levels (0=auto)", buf, sizeof(buf),
                                 ImGuiInputTextFlags_CallbackCharFilter |
                                 ImGuiInputTextFlags_CallbackHistory,
                                 digit_step_input_callback)) {
                discrete_levels_text = buf;
                const double v = parse_num(discrete_levels_text, 0.0);
                discrete_levels = (v > 0.0 && v < 1.0e6) ? (int)v : 0;
            }
            // Пока поле в фокусе, источник истины — текст (иначе он затирался бы
            // на каждом кадре и ввод было бы не набрать). Вне фокуса наоборот:
            // подтягиваем текст из discrete_levels, чтобы значение, пришедшее
            // не из этого поля, отображалось.
            if (!ImGui::IsItemActive()) {
                char cur[32];
                std::snprintf(cur, sizeof(cur), "%d", discrete_levels);
                discrete_levels_text = cur;
            }
        }
        ImGui::Checkbox("Reverse colormap", &reverse_colormap);
        ImGui::Separator();
        if (ImGui::MenuItem("Copy image to clipboard")) {
            request_plot_screenshot(block_origin,
                ImVec2(block_origin.x + avail_size.x, block_origin.y + avail_size.y));
        }
        // Caller-injected items (e.g. "Export data..."). Mirrors the same
        // hook on Plot2DView so both view types share the right-click pattern.
        if (popup_extras) {
            ImGui::Separator();
            popup_extras();
        }
        ImGui::EndPopup();
    }

    ImGui::SetCursorScreenPos(ImVec2(img_pos.x, img_pos.y + plot_h));
    std::snprintf(id_buf, sizeof(id_buf), "##hm_xax_%d", owner_id);
    ImGui::InvisibleButton(id_buf, ImVec2((float)plot_w, margin_bottom),
                           ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight);
    bool xax_hov = ImGui::IsItemHovered();
    bool xax_dbl = xax_hov && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left);

    ImGui::SetCursorScreenPos(ImVec2(img_pos.x - margin_left, img_pos.y));
    std::snprintf(id_buf, sizeof(id_buf), "##hm_yax_%d", owner_id);
    ImGui::InvisibleButton(id_buf, ImVec2(margin_left, (float)plot_h),
                           ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight);
    bool yax_hov = ImGui::IsItemHovered();
    bool yax_dbl = yax_hov && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left);

    // Per-axis context menu на зонах осей — паритет с Plot2DView (там ПКМ по
    // оси даёт Auto fit / Lock / Invert только для неё). Открываем вручную, как
    // и меню плота: ПКМ-drag по оси — это rect-zoom по одной оси (mode 2/3), и
    // он не должен всплывать меню.
    {
        auto axis_menu = [&](bool hovered, const char* tag, AxisInfo& ax,
                             double fit_lo, double fit_hi) {
            char aid[64];
            std::snprintf(aid, sizeof(aid), "##hm_%s_menu_%d", tag, owner_id);
            if (hovered && ImGui::IsMouseReleased(ImGuiMouseButton_Right) && rect_zoom_pending_ != 0)
                ImGui::OpenPopup(aid);
            if (ImGui::BeginPopup(aid)) {
                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "Auto fit %s", tag);
                if (ImGui::MenuItem(lbl)) { ax.view_min = fit_lo; ax.view_max = fit_hi; }
                ImGui::Separator();
                std::snprintf(lbl, sizeof(lbl), "Lock %s axis", tag);
                ImGui::MenuItem(lbl, nullptr, &ax.lock);
                std::snprintf(lbl, sizeof(lbl), "Invert %s", tag);
                ImGui::MenuItem(lbl, nullptr, &ax.invert);
                ImGui::EndPopup();
            }
        };
        axis_menu(xax_hov, "X", x_axis, param_lo_x, param_hi_x);
        axis_menu(yax_hov, "Y", y_axis, param_lo_y, param_hi_y);
    }

    ImGuiIO& io = ImGui::GetIO();
    // Хелпер: мировые координаты под текущей позицией курсора (учитывает Y↑). Работает в
    // vis-домене — визуально левый край плота соответствует vis_view_min_x = view_min_x - step_x/2,
    // чтобы центр пикселя визуально совпадал с позицией узла. Для нижестоящих операций (rect-zoom,
    // wheel-zoom) это надо конвертить обратно в node-домен (view_min = vis - step/2 и симметрично
    // для max) там, где обновляем x_axis.view_min/view_max.
    // Единственный маппинг экран → мир: до этого та же формула была продублирована в четырёх местах
    // (mouse_world, crosshair-drag, tooltip, on_left_click), что делало добавление invert
    // трудноуловимым.
    auto screen_to_world = [&](ImVec2 pos, double& wx, double& wy) {
        double tx = (double)(pos.x - img_pos.x) / (double)plot_w;
        double ty = 1.0 - (double)(pos.y - img_pos.y) / (double)plot_h;
        wx = evis_x0 + tx * (evis_x1 - evis_x0);
        wy = evis_y0 + ty * (evis_y1 - evis_y0);
    };
    auto mouse_world = [&](double& wx, double& wy) {
        screen_to_world(io.MousePos, wx, wy);
    };
    // Хелпер: клампим view в пределы расчётных данных. Применяем после ВСЕХ
    // изменений view (pan, wheel-zoom, rect-zoom) — пользователь не может
    // случайно «уплыть» в пустую область.
    auto clamp_view = [&]() {
        // Если view стал шире данных (zoom out больше data) — обрезаем строго
        // до диапазона данных.
        double rx = x_axis.view_max - x_axis.view_min;
        if (rx >= param_hi_x - param_lo_x) {
            x_axis.view_min = param_lo_x;
            x_axis.view_max = param_hi_x;
        } else {
            if (x_axis.view_min < param_lo_x) {
                x_axis.view_min = param_lo_x;
                x_axis.view_max = x_axis.view_min + rx;
            }
            if (x_axis.view_max > param_hi_x) {
                x_axis.view_max = param_hi_x;
                x_axis.view_min = x_axis.view_max - rx;
            }
        }
        double ry = y_axis.view_max - y_axis.view_min;
        if (ry >= param_hi_y - param_lo_y) {
            y_axis.view_min = param_lo_y;
            y_axis.view_max = param_hi_y;
        } else {
            if (y_axis.view_min < param_lo_y) {
                y_axis.view_min = param_lo_y;
                y_axis.view_max = y_axis.view_min + ry;
            }
            if (y_axis.view_max > param_hi_y) {
                y_axis.view_max = param_hi_y;
                y_axis.view_min = y_axis.view_max - ry;
            }
        }
    };

    // Снапшот заблокированных осей: AxisInfo::lock означает «интеракция эту ось
    // не двигает». Проще и надёжнее один раз восстановить её после ВСЕХ мутаций
    // (wheel / pan / double-click), чем расставлять проверки в каждой ветке.
    // Восстановление — перед clamp_view() ниже.
    //
    // Исключение — рамка ПКМ: она сильнее lock (см. plot_view_2d.cpp), поэтому
    // применив её, снапшот ОБНОВЛЯЕМ, и восстановление становится для этих осей
    // пустой операцией. Снапшот поэтому не const.
    double lock_x_min = x_axis.view_min, lock_x_max = x_axis.view_max;
    double lock_y_min = y_axis.view_min, lock_y_max = y_axis.view_max;

    // 8a. Wheel zoom (вокруг курсора) — оставляем только в плоте.
    if (plot_hov && io.MouseWheel != 0.0f) {
        float zoom_factor = (io.MouseWheel > 0) ? 1.0f / 1.2f : 1.2f;
        double tx = (double)(io.MousePos.x - img_pos.x) / (double)plot_w;
        double ty = 1.0 - (double)(io.MousePos.y - img_pos.y) / (double)plot_h;
        // Zoom вокруг курсора в vis-домене, чтобы пиксель под курсором
        // визуально оставался под ним. Затем возвращаемся в node-домен для
        // обновления x_axis.view_min/view_max. Работаем в effective-границах,
        // поэтому при invert зум так же остаётся «вокруг курсора».
        double world_x = evis_x0 + tx * (evis_x1 - evis_x0);
        double world_y = evis_y0 + ty * (evis_y1 - evis_y0);
        double new_rx = (evis_x1 - evis_x0) * (double)zoom_factor;
        double new_ry = (evis_y1 - evis_y0) * (double)zoom_factor;
        double a_x = world_x - tx * new_rx, b_x = a_x + new_rx;
        double a_y = world_y - ty * new_ry, b_y = a_y + new_ry;
        // node-домен всегда min<max (invert живёт только в маппинге, не в
        // хранимом view), поэтому нормализуем порядок.
        x_axis.view_min = std::min(a_x, b_x) + step_x * 0.5;
        x_axis.view_max = std::max(a_x, b_x) - step_x * 0.5;
        y_axis.view_min = std::min(a_y, b_y) + step_y * 0.5;
        y_axis.view_max = std::max(a_y, b_y) - step_y * 0.5;
    }

    // 8b. Pan ЛКМ — в плоте по обеим осям, в оси — только этой оси. Delta считаем в vis-домене
    // (тогда 1 экранный пиксель → сдвиг ровно на один визуальный пиксель); сама операция —
    // симметричный сдвиг view_min/max, поэтому vis- и node-домен смещаются одинаково.
    // Жесты креста (Custom-tab): MMB drag ИЛИ Shift+LMB drag двигают fix_x/y. Чистый LMB drag
    // остаётся паном, как в Parametric, чтобы зумленный вид можно было двигать. Тяжёлый пересчёт
    // отложен до release (см. блок on_left_click ниже).
    {
        ImGuiIO& io = ImGui::GetIO();
        bool crosshair_gesture = on_left_drag && step_x > 0.0 && step_y > 0.0 &&
            (ImGui::IsMouseDown(ImGuiMouseButton_Middle) ||
             (ImGui::IsMouseDown(ImGuiMouseButton_Left) && io.KeyShift));
        if (plot_hov && crosshair_gesture) {
            double dx, dy; mouse_world(dx, dy);
            int ix = (int)std::floor((dx - vis_param_lo_x) / step_x);
            int iy = (int)std::floor((dy - vis_param_lo_y) / step_y);
            if (ix >= 0 && ix < nx && iy >= 0 && iy < ny) {
                double snap_x = node_value(ix, nx, param_lo_x, param_hi_x, vis_log_x, step_x);
                double snap_y = node_value(iy, ny, param_lo_y, param_hi_y, vis_log_y, step_y);
                // Наружу — В КООРДИНАТАХ ДАННЫХ, а не визуальных: caller про swap_axes ничего не
                // знает и кладёт первый аргумент в fix_x. При swap визуальный X — это data Y,
                // поэтому пары меняем обратно. Раньше при включённом swap drill-down уезжал в чужую
                // точку: в fix_x попадало значение оси Y и наоборот.
                if (swap_axes) on_left_drag(iy, ix, snap_y, snap_x);
                else           on_left_drag(ix, iy, snap_x, snap_y);
            }
            // Consume any accumulated LMB drag delta so the pan branch below
            // (if it fires on Shift+LMB) stays a no-op.
            ImGui::ResetMouseDragDelta(ImGuiMouseButton_Left);
        }
        // LMB pan — as before, unless Shift is held (that's a crosshair
        // gesture). Applies regardless of on_left_drag (Parametric parity).
        // Span берём в effective-границах: при invert он отрицательный, и
        // направление pan'а разворачивается вместе с картинкой.
        if (plot_hov && !io.KeyShift &&
            ImGui::IsMouseDragging(ImGuiMouseButton_Left, 0.0f)) {
            ImVec2 delta = ImGui::GetMouseDragDelta(ImGuiMouseButton_Left, 0.0f);
            double dwx = -(double)delta.x / (double)plot_w * (evis_x1 - evis_x0);
            double dwy =  (double)delta.y / (double)plot_h * (evis_y1 - evis_y0);
            x_axis.view_min += dwx;  x_axis.view_max += dwx;
            y_axis.view_min += dwy;  y_axis.view_max += dwy;
            ImGui::ResetMouseDragDelta(ImGuiMouseButton_Left);
        }
    }
    if (xax_hov && ImGui::IsMouseDragging(ImGuiMouseButton_Left, 0.0f)) {
        ImVec2 delta = ImGui::GetMouseDragDelta(ImGuiMouseButton_Left, 0.0f);
        double dwx = -(double)delta.x / (double)plot_w * (evis_x1 - evis_x0);
        x_axis.view_min += dwx;  x_axis.view_max += dwx;
        ImGui::ResetMouseDragDelta(ImGuiMouseButton_Left);
    }
    if (yax_hov && ImGui::IsMouseDragging(ImGuiMouseButton_Left, 0.0f)) {
        ImVec2 delta = ImGui::GetMouseDragDelta(ImGuiMouseButton_Left, 0.0f);
        double dwy =  (double)delta.y / (double)plot_h * (evis_y1 - evis_y0);
        y_axis.view_min += dwy;  y_axis.view_max += dwy;
        ImGui::ResetMouseDragDelta(ImGuiMouseButton_Left);
    }

    // 8c. Rect-zoom ПКМ. Начало drag'а — запоминаем стартовую точку в мире и режим (плот / X / Y);
    // на release назначаем новый view по выделенной зоне; во время drag'а рисуем рамку (ниже).
    // wx/wy приходят из mouse_world в vis-домене → на release конвертим в node-домен для
    // x_axis.view_min/max: view = vis + step/2 для min и view = vis - step/2 для max.
    // Рамка не сразу: сначала ПКМ «нажата», и только когда мышь ушла дальше порога, начинается
    // протяжка. Иначе щелчок с дрожанием руки и открывал меню, и приближал к крошечной рамке.
    bool rmb_down = ImGui::IsMouseDown(ImGuiMouseButton_Right);
    if (rect_zoom_mode_ == 0 && rect_zoom_pending_ == 0 && ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
        double wx, wy; mouse_world(wx, wy);
        if (plot_hov)      { rect_zoom_pending_ = 1; rect_zoom_x0_ = wx; rect_zoom_y0_ = wy; }
        else if (xax_hov)  { rect_zoom_pending_ = 2; rect_zoom_x0_ = wx; }
        else if (yax_hov)  { rect_zoom_pending_ = 3; rect_zoom_y0_ = wy; }
        rect_zoom_press_ = ImGui::GetIO().MousePos;
    }
    if (rect_zoom_pending_ != 0) {
        const ImVec2 m = ImGui::GetIO().MousePos;
        const float dx = m.x - rect_zoom_press_.x, dy = m.y - rect_zoom_press_.y;
        if (!rmb_down) {
            rect_zoom_pending_ = 0;   // щелчок — меню уже открыто выше
        } else if (dx * dx + dy * dy > plot_rmb_drag_threshold() * plot_rmb_drag_threshold()) {
            rect_zoom_mode_ = rect_zoom_pending_;
            rect_zoom_pending_ = 0;
        }
    }
    if (rect_zoom_mode_ != 0 && !rmb_down) {
        double wx, wy; mouse_world(wx, wy);
        // Применяем только если выделение не вырожденное (не точка).
        if (rect_zoom_mode_ == 1) {
            double xa = std::min(rect_zoom_x0_, wx), xb = std::max(rect_zoom_x0_, wx);
            double ya = std::min(rect_zoom_y0_, wy), yb = std::max(rect_zoom_y0_, wy);
            if (xb - xa > 1e-12 && yb - ya > 1e-12) {
                x_axis.view_min = xa + step_x * 0.5; x_axis.view_max = xb - step_x * 0.5;
                y_axis.view_min = ya + step_y * 0.5; y_axis.view_max = yb - step_y * 0.5;
                // Рамка сильнее lock — переносим снапшот на выбранный участок.
                lock_x_min = x_axis.view_min; lock_x_max = x_axis.view_max;
                lock_y_min = y_axis.view_min; lock_y_max = y_axis.view_max;
            }
        } else if (rect_zoom_mode_ == 2) {
            double xa = std::min(rect_zoom_x0_, wx), xb = std::max(rect_zoom_x0_, wx);
            if (xb - xa > 1e-12) {
                x_axis.view_min = xa + step_x * 0.5; x_axis.view_max = xb - step_x * 0.5;
                lock_x_min = x_axis.view_min; lock_x_max = x_axis.view_max;
            }
        } else if (rect_zoom_mode_ == 3) {
            double ya = std::min(rect_zoom_y0_, wy), yb = std::max(rect_zoom_y0_, wy);
            if (yb - ya > 1e-12) {
                y_axis.view_min = ya + step_y * 0.5; y_axis.view_max = yb - step_y * 0.5;
                lock_y_min = y_axis.view_min; lock_y_max = y_axis.view_max;
            }
        }
        rect_zoom_mode_ = 0;
    }

    // 8d. Double-click — fit. В плоте обе оси, в оси только эта.
    if (plot_dbl)      do_autofit(param_lo_x, param_hi_x, param_lo_y, param_hi_y);
    else if (xax_dbl) { x_axis.view_min = param_lo_x; x_axis.view_max = param_hi_x; }
    else if (yax_dbl) { y_axis.view_min = param_lo_y; y_axis.view_max = param_hi_y; }

    // 8d-bis. Восстановление заблокированных осей — отменяет всё, что могли
    // изменить wheel / pan / double-click выше (см. снапшот). Для рамки ПКМ
    // операция пустая: снапшот уже перенесён на выбранный участок.
    if (x_axis.lock) { x_axis.view_min = lock_x_min; x_axis.view_max = lock_x_max; }
    if (y_axis.lock) { y_axis.view_min = lock_y_min; y_axis.view_max = lock_y_max; }

    // 8e. После всех изменений view — клампим в пределы данных. Render с
    //    новыми UV произойдёт в следующем кадре; для интерактивности 1-кадра
    //    задержки незаметна, а tick-labels/tooltip ниже уже читают из
    //    x_axis/y_axis напрямую и показывают актуальное состояние.
    clamp_view();

    // Гибрид тиков: без зума (view == весь диапазон данных) показываем «красивые» круглые числа
    // обычным nice_step — они почти всегда совпадают с границами данных, выглядят привычно и не
    // зависят от того, насколько неровно N делит диапазон. При зуме отдельные узлы становятся
    // визуально различимы (один узел — несколько экранных пикселей), и тики привязываем к сетке,
    // чтобы они не плавали между цветовыми полосами. clamp_view() выше форсит view_min/max в ТОЧНОЕ
    // равенство param_lo/hi, когда пользователь зумит дальше данных, поэтому сравнение на равенство
    // (без эпсилон) надёжно отличает «без зума».
    bool x_full_view = (nx <= 1) || (x_axis.view_min == param_lo_x && x_axis.view_max == param_hi_x);
    bool y_full_view = (ny <= 1) || (y_axis.view_min == param_lo_y && y_axis.view_max == param_hi_y);

    // 9. Тики осей БЕЗ grid-сетки: короткие штрихи 5px за пределами плота +
    //    числовые подписи. Без линий через весь плот — они отвлекают от
    //    цветового поля.
    ImU32 col_text = plot_col_text();
    ImU32 col_axis = plot_col_border();
    // Тики: формула числа тиков и проверки overshoot/clip — те же, что в plot_axis.cpp
    // (draw_axis_x_grid/y_grid), но без сетки через плот. Хелпер собирает список tick-значений в
    // [lo, hi] с nice-step, округлённым к кратному step_node (когда step_node > 0 и n_nodes > 1),
    // плюс форс-включение крайних узлов (param_lo / param_hi), если они в кадре и не слишком близко
    // к соседнему тику. Так тики всегда падают на узлы (нет промежуточных значений между цветовыми
    // пикселями) и крайнее значение диапазона всегда отрисовано (например "30" не пропадает при
    // выборе mult, не делящего N-1).
    auto compute_axis_ticks = [](double lo, double hi, int target_count,
                            double step_node, double node_origin, int n_nodes,
                            double force_lo, double force_hi,
                            float span_px, bool horizontal)
                        -> std::vector<double>
    {
        std::vector<double> out;
        double vr = hi - lo;
        if (std::abs(vr) < 1e-30) return out;
        double sx = nice_step(std::abs(vr), target_count);
        // К узлам сетки шаг притягивается только пока они различимы (node_snap_visible),
        // а ширина подписей меряется ПОСЛЕ снапа: узловые значения длиннее
        // круглых («10.732» против «10.8»). См. plot_axis.h.
        if (!node_snap_visible(step_node, std::abs(vr), span_px)) step_node = 0.0;
        double xstart;
        if (step_node > 0.0 && n_nodes > 1) {
            int mult = (int)std::lround(sx / step_node);
            mult = fit_node_step(step_node, node_origin, mult, lo, hi, span_px,
                                 horizontal, xstart);
            sx = (double)mult * step_node;
        } else {
            sx = horizontal ? fit_tick_step_x(sx, lo, hi, span_px)
                            : fit_tick_step_y(sx, std::abs(vr), span_px);
            xstart = std::ceil(lo / sx) * sx;
        }
        int nt = (int)std::floor((hi - xstart) / sx + 1e-9) + 1;
        if (nt < 0) nt = 0;
        for (int i = 0; i < nt; ++i) {
            double v = xstart + i * sx;
            if (v > hi + sx * 1e-6 || v < lo - sx * 1e-6) continue;
            out.push_back(v);
        }
        // Форс-включение крайних узлов сетки (snap-режим при зуме). Порог "не
        // слишком близко" = 40% от sx — подписи не будут наезжать друг на
        // друга при обычных диапазонах.
        // «Не слишком близко» решают сами подписи (tick_label_fits): доля от
        // sx не знает ни их ширины, ни масштаба, а при зуме подпись границы —
        // самая длинная на оси.
        auto fits = [&](double v, double neighbor) {
            return tick_label_fits(v, neighbor, lo, hi, span_px, horizontal);
        };
        if (step_node > 0.0 && n_nodes > 1) {
            double first_node = node_origin;
            double last_node  = node_origin + (double)(n_nodes - 1) * step_node;
            if (last_node >= lo - step_node * 0.5 && last_node <= hi + step_node * 0.5) {
                if (out.empty() || fits(last_node, out.back())) {
                    out.push_back(last_node);
                }
            }
            if (first_node >= lo - step_node * 0.5 && first_node <= hi + step_node * 0.5) {
                if (out.empty() || fits(first_node, out.front())) {
                    out.insert(out.begin(), first_node);
                }
            }
        }
        // Форс-включение истинных границ диапазона (force_lo/force_hi) --
        // ВСЕГДА, а не только в snap-режиме. Без этого край мог пропасть,
        // если он не кратен "красивому" nice_step шагу (напр. 0.001 при шаге
        // 0.005) -- баг, репортнутый для h-свипа в линейном масштабе.
        if (force_hi >= lo - 1e-12 && force_hi <= hi + 1e-12) {
            if (out.empty() || fits(force_hi, out.back())) out.push_back(force_hi);
        }
        if (force_lo >= lo - 1e-12 && force_lo <= hi + 1e-12) {
            if (out.empty() || fits(force_lo, out.front())) out.insert(out.begin(), force_lo);
        }
        return out;
    };

    // Фактическая ширина самой длинной подписи по Y за этот кадр — из неё
    // считается левый отступ следующего кадра (см. left_margin_px_).
    float y_tick_w_max = 0.0f;
    auto draw_x_ticks = [&]() {
        // Log-масштаб: ячейки равномерны по ИНДЕКСУ узла, а узлы лог-распределены — значит по
        // экрану ось логарифмическая, и декадные тики (log_axis_ticks) на ней законны. Раньше
        // подписывались только концы view, причём прямо в node-координатах: под зумом это уже не
        // параметр, а линейная позиция ячейки. Здесь и значения, и позиции идут через vis_world /
        // vis_pos — те же формулы, по которым ставится крест.
        const bool sym_x = vis_log_x == 2 && symlog_ok(nx, param_lo_x, param_hi_x);
        if ((sym_x || (vis_log_x == 1 && param_lo_x > 0.0 && param_hi_x > 0.0 && nx > 1)) &&
            std::abs(evis_x1 - evis_x0) > 1e-30) {
            std::vector<std::pair<double, LogAxisTick>> lt;
            if (sym_x) {
                lt = symlog_ticks(evis_x0, evis_x1, nx, param_lo_x, param_hi_x, step_x, (float)plot_w, true);
            } else {
                const double w0 = vis_world(evis_x0, nx, param_lo_x, param_hi_x, 1, step_x);
                const double w1 = vis_world(evis_x1, nx, param_lo_x, param_hi_x, 1, step_x);
                for (const LogAxisTick& t : log_axis_ticks(std::min(w0, w1), std::max(w0, w1),
                                                           (float)plot_w, true))
                    lt.emplace_back(vis_pos(t.value, nx, param_lo_x, param_hi_x, 1, step_x), t);
            }
            const ImU32 col_minor = dim_grid_col(col_axis);
            // У ±log две половины прорежены порознь, и на стыке и у краёв подписи сталкиваются:
            // идём слева направо и пропускаем подпись, налезающую на предыдущую (засечка остаётся).
            if (sym_x)
                std::sort(lt.begin(), lt.end(), [&](const auto& p, const auto& q) {
                    return (p.first - evis_x0) / (evis_x1 - evis_x0) < (q.first - evis_x0) / (evis_x1 - evis_x0); });
            float last_right = -1e30f;
            for (const auto& [vp, t] : lt) {
                float px = axis_px(img_pos.x + (float)((vp - evis_x0) / (evis_x1 - evis_x0)) * plot_w,
                                   img_pos.x, (float)plot_w);
                fill_col_px(dl, px, img_pos.y + plot_h,
                            img_pos.y + plot_h + (t.major ? 5.0f : 3.0f),
                            t.major ? col_axis : col_minor);
                if (!t.major) continue;
                std::string lbl = fmt_log_tick(t.value);
                ImVec2 ts = plot_text_size(lbl.c_str());
                const float left = px_center(px) - ts.x * 0.5f;
                if (sym_x) {
                    if (left < last_right + 6.0f) continue;
                    last_right = left + ts.x;
                }
                plot_text(dl, ImVec2(left, img_pos.y + plot_h + 7.0f), col_text, lbl.c_str());
            }
            return;
        }
        // vis_view_min/max_x расширяют view на полшага ЛИНЕЙНОЙ сетки, чтобы цветовые ячейки
        // центрировались на узлах.
        double emin = evis_x0;
        double emax = evis_x1;
        double vrx = emax - emin;
        if (std::abs(vrx) < 1e-30) return;
        double lo = std::min(emin, emax), hi = std::max(emin, emax);
        std::vector<double> ticks =
            x_full_view ? compute_axis_ticks(lo, hi, 8, 0.0, 0.0, 0, param_lo_x, param_hi_x, (float)plot_w, true)
                        : compute_axis_ticks(lo, hi, 8, step_x, param_lo_x, nx, param_lo_x, param_hi_x, (float)plot_w, true);
        for (double xv : ticks) {
            float px = axis_px(img_pos.x + (float)((xv - emin) / vrx) * plot_w,
                               img_pos.x, (float)plot_w);
            fill_col_px(dl, px, img_pos.y + plot_h, img_pos.y + plot_h + 5.0f, col_axis);
            std::string lbl = fmt_tick(xv);
            ImVec2 ts = plot_text_size(lbl.c_str());
            plot_text(dl, ImVec2(px_center(px) - ts.x * 0.5f, img_pos.y + plot_h + 7.0f),
                      col_text, lbl.c_str());
        }
    };
    auto draw_y_ticks = [&]() {
        // См. draw_x_ticks выше про vis_view-паддинг и log-масштаб.
        const bool sym_y = vis_log_y == 2 && symlog_ok(ny, param_lo_y, param_hi_y);
        if ((sym_y || (vis_log_y == 1 && param_lo_y > 0.0 && param_hi_y > 0.0 && ny > 1)) &&
            std::abs(evis_y1 - evis_y0) > 1e-30) {
            std::vector<std::pair<double, LogAxisTick>> lt;
            if (sym_y) {
                lt = symlog_ticks(evis_y0, evis_y1, ny, param_lo_y, param_hi_y, step_y, (float)plot_h, false);
            } else {
                const double w0 = vis_world(evis_y0, ny, param_lo_y, param_hi_y, 1, step_y);
                const double w1 = vis_world(evis_y1, ny, param_lo_y, param_hi_y, 1, step_y);
                for (const LogAxisTick& t : log_axis_ticks(std::min(w0, w1), std::max(w0, w1),
                                                           (float)plot_h, false))
                    lt.emplace_back(vis_pos(t.value, ny, param_lo_y, param_hi_y, 1, step_y), t);
            }
            const ImU32 col_minor = dim_grid_col(col_axis);
            // См. draw_x_ticks: у ±log подписи идут сверху вниз и не налезают друг на друга.
            if (sym_y)
                std::sort(lt.begin(), lt.end(), [&](const auto& p, const auto& q) {
                    return (evis_y1 - p.first) / (evis_y1 - evis_y0) < (evis_y1 - q.first) / (evis_y1 - evis_y0); });
            float last_bottom = -1e30f;
            for (const auto& [vp, t] : lt) {
                float py = axis_px(img_pos.y + (float)((evis_y1 - vp) / (evis_y1 - evis_y0)) * plot_h,
                                   img_pos.y, (float)plot_h);
                fill_row_px(dl, py, img_pos.x - (t.major ? 5.0f : 3.0f), img_pos.x,
                            t.major ? col_axis : col_minor);
                if (!t.major) continue;
                std::string lbl = fmt_log_tick(t.value);
                ImVec2 ts = plot_text_size(lbl.c_str());
                const float top = px_center(py) - ts.y * 0.5f;
                if (sym_y) {
                    if (top < last_bottom + 2.0f) continue;
                    last_bottom = top + ts.y;
                }
                y_tick_w_max = std::max(y_tick_w_max, ts.x);
                plot_text(dl, ImVec2(img_pos.x - 8.0f - ts.x, top), col_text, lbl.c_str());
            }
            return;
        }
        double emin = evis_y0;
        double emax = evis_y1;
        double vry = emax - emin;
        if (std::abs(vry) < 1e-30) return;
        double lo = std::min(emin, emax), hi = std::max(emin, emax);
        std::vector<double> ticks =
            y_full_view ? compute_axis_ticks(lo, hi, 6, 0.0, 0.0, 0, param_lo_y, param_hi_y, (float)plot_h, false)
                        : compute_axis_ticks(lo, hi, 6, step_y, param_lo_y, ny, param_lo_y, param_hi_y, (float)plot_h, false);
        for (double yv : ticks) {
            float py = axis_px(img_pos.y + (float)((emax - yv) / vry) * plot_h,
                               img_pos.y, (float)plot_h);
            fill_row_px(dl, py, img_pos.x - 5.0f, img_pos.x, col_axis);
            std::string lbl = fmt_tick(yv);
            ImVec2 ts = plot_text_size(lbl.c_str());
            y_tick_w_max = std::max(y_tick_w_max, ts.x);
            plot_text(dl, ImVec2(img_pos.x - 8.0f - ts.x, px_center(py) - ts.y * 0.5f),
                      col_text, lbl.c_str());
        }
    };
    // Скрытые числа — без засечек и подписей (y_tick_w_max тогда 0, и левый отступ сожмётся).
    if (show_x_ticks) draw_x_ticks();
    if (show_y_ticks) draw_y_ticks();
    dl->AddRect(img_pos, ImVec2(img_pos.x + plot_w, img_pos.y + plot_h),
                plot_col_border(), 0.0f, 0, 1.0f);

    // Визуальная рамка rect-zoom во время drag'а ПКМ. Для оси (mode 2/3) —
    // полоса на всю ширину/высоту плота. Координаты в мире → экран.
    if (rect_zoom_mode_ != 0 && ImGui::IsMouseDown(ImGuiMouseButton_Right)) {
        double cur_wx, cur_wy; mouse_world(cur_wx, cur_wy);
        auto W2S_x = [&](double w) {
            return img_pos.x + (float)((w - evis_x0) / (evis_x1 - evis_x0)) * plot_w;
        };
        auto W2S_y = [&](double w) {
            return img_pos.y + (float)((evis_y1 - w) / (evis_y1 - evis_y0)) * plot_h;
        };
        ImU32 col_fill = IM_COL32(255, 220, 80, 40);
        ImU32 col_edge = IM_COL32(255, 220, 80, 200);
        if (rect_zoom_mode_ == 1) {
            float x0 = W2S_x(rect_zoom_x0_), x1 = W2S_x(cur_wx);
            float y0 = W2S_y(rect_zoom_y0_), y1 = W2S_y(cur_wy);
            ImVec2 a(std::min(x0, x1), std::min(y0, y1));
            ImVec2 b(std::max(x0, x1), std::max(y0, y1));
            dl->AddRectFilled(a, b, col_fill);
            dl->AddRect(a, b, col_edge);
        } else if (rect_zoom_mode_ == 2) {
            float x0 = W2S_x(rect_zoom_x0_), x1 = W2S_x(cur_wx);
            ImVec2 a(std::min(x0, x1), img_pos.y);
            ImVec2 b(std::max(x0, x1), img_pos.y + plot_h);
            dl->AddRectFilled(a, b, col_fill);
            dl->AddRect(a, b, col_edge);
        } else if (rect_zoom_mode_ == 3) {
            float y0 = W2S_y(rect_zoom_y0_), y1 = W2S_y(cur_wy);
            ImVec2 a(img_pos.x,         std::min(y0, y1));
            ImVec2 b(img_pos.x + plot_w, std::max(y0, y1));
            dl->AddRectFilled(a, b, col_fill);
            dl->AddRect(a, b, col_edge);
        }
    }

    // Crosshair overlay — thin lines at world coords (crosshair_x, crosshair_y).
    // NaN disables the corresponding axis; both NaN → nothing drawn (zero cost).
    // Used by the Custom-tab to visualise fix_x/fix_y slider positions.
    if (std::isfinite(crosshair_x) || std::isfinite(crosshair_y)) {
        // Double-stroke: dark halo (3px) + coloured core (1.5px). The halo
        // keeps the line visible on any colormap band; the core encodes
        // which sweep-axis the line belongs to (see crosshair_*_color).
        ImU32 col_halo = IM_COL32(0, 0, 0, 220);
        double range_x = evis_x1 - evis_x0;
        double range_y = evis_y1 - evis_y0;
        // crosshair_x/_y приходят от caller'а в КООРДИНАТАХ ДАННЫХ (это fix_x/fix_y), поэтому при
        // swap_axes вертикальную линию рисуем по data-Y, а горизонтальную по data-X. Цвета
        // переставляем вместе со значениями: они кодируют, к какой ОСИ СВИПА относится линия
        // (crosshair_*_color), и должны совпадать с крестом на 1D-срезе той же оси. Без
        // перестановки крест при swap показывал не на свою ячейку.
        const double ch_src_x = swap_axes ? crosshair_y : crosshair_x;
        const double ch_src_y = swap_axes ? crosshair_x : crosshair_y;
        const unsigned ch_col_x = swap_axes ? crosshair_y_color : crosshair_x_color;
        const unsigned ch_col_y = swap_axes ? crosshair_x_color : crosshair_y_color;
        // Мировое значение → vis-домен (при лог-сетке через дробный индекс),
        // иначе крест уедет относительно ячейки, в которую он показывает.
        const double cx_vis = vis_pos(ch_src_x, nx, param_lo_x, param_hi_x, vis_log_x, step_x);
        const double cy_vis = vis_pos(ch_src_y, ny, param_lo_y, param_hi_y, vis_log_y, step_y);
        if (std::isfinite(cx_vis) && std::abs(range_x) > 1e-30
            && cx_vis >= std::min(evis_x0, evis_x1)
            && cx_vis <= std::max(evis_x0, evis_x1)) {
            float px = img_pos.x + (float)((cx_vis - evis_x0) / range_x) * plot_w;
            ImVec2 a(px, img_pos.y), b(px, img_pos.y + plot_h);
            dl->AddLine(a, b, col_halo, 3.0f);
            dl->AddLine(a, b, (ImU32)ch_col_x, 1.5f);
        }
        if (std::isfinite(cy_vis) && std::abs(range_y) > 1e-30
            && cy_vis >= std::min(evis_y0, evis_y1)
            && cy_vis <= std::max(evis_y0, evis_y1)) {
            float py = img_pos.y + (float)((evis_y1 - cy_vis) / range_y) * plot_h;
            ImVec2 a(img_pos.x, py), b(img_pos.x + plot_w, py);
            dl->AddLine(a, b, col_halo, 3.0f);
            dl->AddLine(a, b, (ImU32)ch_col_y, 1.5f);
        }
    }

    // 8. Названия осей (как в Plot2DView). Используем vis_x_name/vis_y_name —
    // они учитывают swap_axes без мутации x_axis.name / y_axis.name.
    const char* xl = vis_x_name.empty() ? "x" : vis_x_name.c_str();
    const char* yl = vis_y_name.empty() ? "y" : vis_y_name.c_str();
    float font_h = plot_text_line_height();
    if (show_x_label) {
        ImVec2 xs = plot_text_size(xl);
        float x_label_y = img_pos.y + plot_h + (show_x_ticks ? 2.0f + font_h + 6.0f : 4.0f);
        plot_text(dl, ImVec2(img_pos.x + (plot_w - xs.x) * 0.5f, x_label_y), col_text, xl);
    }

    // Y-метка повёрнута на -90° (читается снизу вверх, mathematical convention): рендерим
    // горизонтально через AddText, затем поворачиваем все добавленные вершины вокруг pivot. На
    // ТОЧНО -90° матрица имеет целочисленные компоненты (cos=0, sin=-1), пиксельная сетка глифов
    // сохраняется и шрифт остаётся чётким (AA-шум бывает только на произвольных углах). X-позиция
    // считается ДИНАМИЧЕСКИ за самыми широкими тиками, иначе подпись наезжает на длинные числа.
    const ImVec2 ts_yl = show_y_label ? plot_text_size(yl) : ImVec2(0.0f, 0.0f);
    if (ts_yl.x > 0.0f && ts_yl.y > 0.0f) {
        float max_tick_w = 0.0f;
        // Считаем через тот же compute_axis_ticks, что и draw_y_ticks — иначе
        // при snap-to-node фактические подписи ("-19.8", "10.8") оказываются
        // длиннее оценки по nice_step ("-20", "10") и Y-название наезжает
        // на цифры. Работает в vis-домене (как и сам рендер тиков).
        double vry_v = vis_view_max_y - vis_view_min_y;
        if (show_y_ticks && std::abs(vry_v) >= 1e-30) {
            double lo = std::min(vis_view_min_y, vis_view_max_y);
            double hi = std::max(vis_view_min_y, vis_view_max_y);
            auto ticks = y_full_view
                ? compute_axis_ticks(lo, hi, 6, 0.0, 0.0, 0, param_lo_y, param_hi_y, (float)plot_h, false)
                : compute_axis_ticks(lo, hi, 6, step_y, param_lo_y, ny, param_lo_y, param_hi_y, (float)plot_h, false);
            for (double yv : ticks) {
                std::string tl = fmt_tick(yv);
                float w = plot_text_size(tl.c_str()).x;
                if (w > max_tick_w) max_tick_w = w;
            }
        }
        // Pivot — позиция левого-верхнего угла ДО поворота, она же центр вращения. После -90°
        // (dx, dy) ↦ (dy, -dx): по X текст займёт [pivot.x, pivot.x + ts_yl.y], по Y —
        // [pivot.y - ts_yl.x, pivot.y]. Снапим к целым пикселям для чёткости глифов.
        // label_gap — доп. зазор между самым широким тиком и Y-подписью: без него текст вплотную
        // касается цифр (оба span'а стыкуются в точке img_pos.x - max_tick_w - 8).
        const float label_gap = 6.0f;
        // Оба измерения тиков: своё (compute_axis_ticks в vis-домене) и
        // фактическое из draw_y_ticks. Берём большее — имя оси не должно
        // наехать на цифры, даже если генераторы разошлись на краю диапазона.
        max_tick_w = std::max(max_tick_w, y_tick_w_max);
        float pivot_x = std::floor(img_pos.x - (show_y_ticks ? max_tick_w + 8.0f + label_gap : 6.0f)
                                   - ts_yl.y);
        float pivot_y = std::floor(img_pos.y + (plot_h + ts_yl.x) * 0.5f);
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

    // Левый отступ на следующий кадр — по тому, что реально нарисовано сейчас.
    // Безусловно: без имени оси блок выше пропускается, но отступ под цифры
    // всё равно нужен.
    left_margin_px_ = plot_left_margin_for_width(y_tick_w_max, ts_yl.x > 0.0f);

    // 9. Colorbar справа — общая реализация (см. draw_colorbar). tick_vals те
    //    же, по которым выше зарезервирован margin_right.
    if (show_colorbar)
        draw_colorbar(dl, ImVec2(img_pos.x + plot_w + kColorbarGap, img_pos.y),
                      (float)plot_h, vmin, vmax, cmap_eff,
                      reverse_colormap, n_disc, tick_vals);

    // 10a. Class legend hover: what every class means.
    bool legend_hov = false;
    if (legend_on && legend_sz.x > 0.0f) {
        const ImVec2 o = legend_origin(wp.legend_place.location, wp.legend_place, legend_sz, legend_frame);
        legend_hov = ImGui::IsWindowHovered(ImGuiHoveredFlags_AllowWhenBlockedByActiveItem)
                  && ImGui::IsMouseHoveringRect(o, ImVec2(o.x + legend_sz.x, o.y + legend_sz.y))
                  && !ImGui::IsMouseDown(ImGuiMouseButton_Left);
        if (legend_hov) {
            ImGui::BeginTooltip();
            for (size_t r = 0; r < legend_classes.size(); ++r) {
                const int i = legend_classes[r];
                const float* rgb = class_colors + 3 * i;
                const float sz = ImGui::GetTextLineHeight();
                const ImVec2 q = ImGui::GetCursorScreenPos();
                ImGui::GetWindowDrawList()->AddRectFilled(q, ImVec2(q.x + sz, q.y + sz),
                    ImGui::ColorConvertFloat4ToU32(ImVec4(rgb[0], rgb[1], rgb[2], 1.0f)));
                ImGui::GetWindowDrawList()->AddRect(q, ImVec2(q.x + sz, q.y + sz), IM_COL32(0, 0, 0, 90));
                ImGui::Dummy(ImVec2(sz, sz));
                ImGui::SameLine();
                ImGui::Text("%d  %s", i - 1, kClassNames[i]);
                ImGui::Indent(sz + ImGui::GetStyle().ItemSpacing.x);
                class_note(i);
                ImGui::Unindent(sz + ImGui::GetStyle().ItemSpacing.x);
                if (r + 1 < legend_classes.size()) ImGui::Spacing();
            }
            ImGui::EndTooltip();
        }
    }

    // 10. Hover-tooltip: (p1, p2, λ) по позиции курсора.
    if (plot_hov && !legend_hov && step_x > 0.0 && step_y > 0.0) {
        // Курсор в vis-домене: тот же маппинг, что у UV/ticks выше (учитывает
        // invert, см. screen_to_world).
        double dx, dy; mouse_world(dx, dy);
        // Индекс пикселя = floor((dx - vis_param_lo) / step). Пиксель k
        // визуально центрирован на позиции узла param_lo + k*step. Показываем
        // именно эту (узловую) координату и значение узла k.
        int ix = (int)std::floor((dx - vis_param_lo_x) / step_x);
        int iy = (int)std::floor((dy - vis_param_lo_y) / step_y);
        if (ix >= 0 && ix < nx && iy >= 0 && iy < ny) {
            // Тот же node_value, что у crosshair-drag и drill-down (см. его
            // определение) — иначе подсказка и записанное значение расходятся.
            double snap_x = node_value(ix, nx, param_lo_x, param_hi_x, vis_log_x, step_x);
            double snap_y = node_value(iy, ny, param_lo_y, param_hi_y, vis_log_y, step_y);
            // values — в раскладке данных: после swap визуальный (ix, iy) — это ячейка (iy, ix).
            double v = swap_axes ? values[(size_t)ix * (size_t)data_nx + (size_t)iy]
                                 : values[(size_t)iy * (size_t)nx + (size_t)ix];
            const char* xn = vis_x_name.empty() ? "x" : vis_x_name.c_str();
            const char* yn = vis_y_name.empty() ? "y" : vis_y_name.c_str();
            // Режим — по индексам ДАННЫХ: после swap визуальный (ix, iy) — это (iy, ix).
            const char* regime = !regime_of ? nullptr
                               : (swap_axes ? regime_of(iy, ix) : regime_of(ix, iy));
            const bool special = !std::isfinite(v) || v == 999.0 || v == -999.0;
            ImGui::BeginTooltip();
            const char* cls = class_palette && !special ? class_name(v) : nullptr;
            if (cls) {
                ImGui::Text("%s = %.6g\n%s = %.6g\n%s %d: %s", xn, snap_x, yn, snap_y, value_nm,
                            (int)std::lround(v), cls);
                class_note(class_index(v));
            }
            else if (regime && value_code && !special)
                ImGui::Text("%s = %.6g\n%s = %.6g\n%s (%.6g)", xn, snap_x, yn, snap_y, regime, v);
            else if (special && regime)
                ImGui::Text("%s = %.6g\n%s = %.6g\n%s", xn, snap_x, yn, snap_y, regime);
            else if (special)
                ImGui::Text("%s = %.6g\n%s = %.6g\n%s: %s", xn, snap_x, yn, snap_y, value_nm,
                            regime_of ? "no value" : "diverged");
            else if (regime)
                ImGui::Text("%s = %.6g\n%s = %.6g\n%s = %.6g\n%s", xn, snap_x, yn, snap_y,
                            value_nm, v, regime);
            else
                ImGui::Text("%s = %.6g\n%s = %.6g\n%s = %.6g", xn, snap_x, yn, snap_y, value_nm, v);
            ImGui::EndTooltip();
        }
    }

    // 10b. Drill-down / crosshair-commit callback. Срабатывает ТОЛЬКО на release жеста креста (MMB
    // или Shift+LMB): сам drag был живым крестом, release значит «зафиксировать и пересчитать».
    // Чистый LMB зарезервирован под пан; голый клик LMB крест больше не двигает (это удивляло при
    // простом клике для фокуса окна).
    if (plot_hov && on_left_click && step_x > 0.0 && step_y > 0.0
        && !ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
        ImGuiIO& io = ImGui::GetIO();
        bool trigger = false;
        // Shift+LMB release — modifier gesture.
        if (ImGui::IsMouseReleased(ImGuiMouseButton_Left) && io.KeyShift)
            trigger = true;
        // MMB release — end of middle-button crosshair drag.
        if (ImGui::IsMouseReleased(ImGuiMouseButton_Middle))
            trigger = true;
        // Своя точка нажатия: пан каждый кадр сбрасывает MouseClickedPos, по ней сдвиг не виден.
        if (left_click_plain) {
            if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) left_press_pos = io.MousePos;
            if (ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
                const float mx = io.MousePos.x - left_press_pos.x, my = io.MousePos.y - left_press_pos.y;
                if (mx * mx + my * my < io.MouseDragThreshold * io.MouseDragThreshold) trigger = true;
                left_press_pos = ImVec2(-1e6f, -1e6f);
            }
        }
        if (trigger) {
            double dx, dy; mouse_world(dx, dy);
            int ix = (int)std::floor((dx - vis_param_lo_x) / step_x);
            int iy = (int)std::floor((dy - vis_param_lo_y) / step_y);
            if (ix >= 0 && ix < nx && iy >= 0 && iy < ny) {
                double snap_x = node_value(ix, nx, param_lo_x, param_hi_x, vis_log_x, step_x);
                double snap_y = node_value(iy, ny, param_lo_y, param_hi_y, vis_log_y, step_y);
                // Data-координаты, не визуальные — см. on_left_drag выше.
                if (swap_axes) on_left_click(iy, ix, snap_y, snap_x);
                else           on_left_click(ix, iy, snap_x, snap_y);
            }
        }
    }

    // 11. Двойной клик внутри плота — autofit (повторно). Сидит на отдельной
    // ветке кода чтобы не мешать tooltip.
    if (plot_hov && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
        do_autofit(param_lo_x, param_hi_x, param_lo_y, param_hi_y);
    }

    // 12. Class legend, drawing pass: last, on top of the map, its frame and overlays.
    if (legend_on)
        draw_legend(dl, legend_frame, wp.legend_place, legend_entries, legend_vis, legend_all,
                    owner_id, LegendPass::Draw);
}
