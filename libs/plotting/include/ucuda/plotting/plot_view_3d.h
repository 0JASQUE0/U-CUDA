#pragma once
#include "ucuda/plotting/plot_axis.h"
#include "ucuda/plotting/plot_legend.h"
#include "ucuda/plotting/gpu_line_series_3d.h"
#include "ucuda/plotting/plot_renderer.h"
#include "ucuda/plotting/plot_camera_3d.h"
#include <vector>
#include <string>
#include <map>
#include <functional>

struct PlotSeriesInput3D {
    const float* points = nullptr;   // n_points * 3 float (x,y,z подряд)
    int          n_points = 0;
    ImVec4       color = ImVec4(1, 1, 1, 1);
    std::string  label;
    // Окраска по колормапе (как PlotSeriesInput::values в 2D): values — n_points float,
    // цвет вершины = colormap((v - cmin)/(cmax - cmin)), reverse переворачивает шкалу,
    // color.w — альфа. Такая серия всегда рисуется толстой линией (line_thickness_px).
    const float* values   = nullptr;
    int          colormap = 0;
    float        cmin = 0.0f, cmax = 1.0f;
    bool         cmap_reverse = false;
};

class Plot3DView {
public:
    // Имена осей (идут в подписи на концах осей)
    std::string x_name = "x", y_name = "y", z_name = "z";

    // Легенда
    bool show_legend = true;
    // Прозрачность серии в легенду не уходит — см. Plot2DView.
    bool show_axes = true;
    bool view_valid = false;
    int  series_generation = -1;

    // Толщина линий данных (не осей). Аналогично Plot2DView::line_thickness_px.
    // По умолчанию 1.5f — совпадает со старым хардкодом, регрессии нет.
    // NB: в OpenGL core profile glLineWidth может клампиться драйвером до 1
    // (что и наблюдалось). Реальная толщина обеспечивается путём
    // custom_line_style=true → PlotRenderer::draw_line_3d(..., thick_style=true),
    // который проходит через geometry shader и рисует screen-aligned quads.
    float line_thickness_px = 1.5f;

    // true → серии данных рисуются через thick-path (GS quads + BLEND).
    // При false — старый быстрый путь (GL_LINE_STRIP + glLineWidth). Оси
    // координат ВСЕГДА идут по старому пути, независимо от этого флага.
    bool custom_line_style = false;

    // Draw with GL_POINTS instead of a polyline - see Plot2DView::points_mode.
    // Discrete maps need it: there is nothing to join consecutive iterates with.
    bool  points_mode   = false;
    // Вместе с points_mode: под точками ещё и линия (Points + Custom line style), как
    // Plot2DView::points_with_lines.
    bool  points_with_lines = false;
    float point_size_px = 2.0f;
    // Своя прозрачность точек (Points при Custom line style), < 0 — альфа серии. См. Plot2DView.
    float point_alpha = -1.0f;
    // Форма маркера в points_mode (PointMarker); -1 — прежний сплошной квадрат.
    int   point_marker = -1;
    // Колорбар рядом рисует вызывающий — см. Plot2DView::external_colorbar.
    bool  external_colorbar = false;

    // Автоподгонка камеры при новых данных (пункт меню «Auto fit on new data»). Выключена —
    // перерасчёт и смена данных вид не трогают; «Auto fit» из меню и двойной клик работают всегда.
    bool auto_fit = true;

    // Масштаб по переменным состояния (меню «Axis scale»). Без fit_axes_to_window оси в единицах
    // данных (узкий по x, y аттрактор в широком окне остаётся узким); с ним — диапазон z
    // растягивается на высоту, x и y — на ширину окна (по его соотношению сторон). Поверх —
    // ручные множители по каждой оси. Данные не трогаются: масштаб входит в MVP.
    // Источник — PlotWindowPrefs::fit3d / scale3d окна (imgui.ini); здесь копия на кадр.
    bool  fit_axes_to_window = false;
    float axis_scale[3] = { 1.0f, 1.0f, 1.0f };

    // Пользовательские цвета серий — PlotWindowPrefs::series_colors окна (plot_axis.h), см.
    // Plot2DView.

    // Локальная видимость серий (переключается кликом по легенде).
    std::vector<bool> visible;

    // Опционально: callback для добавления custom-пунктов в right-click popup
    // (после стандартных Auto fit / Show legend / Show axes / Copy image).
    // Caller выставляет лямбду перед каждым render(); view вызывает её внутри
    // своего BeginPopup/EndPopup. Зеркалит Plot2DView::popup_extras и
    // HeatmapView::popup_extras — нужен, чтобы "Export data..." был доступен
    // и на 3D-проекциях, а не только на 2D/TimeDomain.
    std::function<void()> popup_extras;
    // Ширина справа от блока, которую тоже берёт «Copy image» (колорбар вызывающего). См. Plot2DView.
    float screenshot_extra_right = 0.0f;

    // Камера — публичное поле: до неё дотягивается меню («reset view» и т.п.).
    PlotCamera3D camera;

    // Прямоугольник картинки, которым отработал последний render (для колорбара вызывающего).
    ImVec2 last_img_pos  = ImVec2(0, 0);
    ImVec2 last_img_size = ImVec2(0, 0);
    // MVP последнего render() в координатах ДАННЫХ (масштаб осей уже внутри): с project_to_screen
    // и last_img_pos/size переводит точку данных в пиксели (FastSync: выбор точки щелчком).
    float last_mvp[16] = { 1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1 };

    void render(PlotRenderer& renderer,
        ImVec2 avail_pos, ImVec2 avail_size,
        int owner_id,
        int data_generation,
        const std::vector<PlotSeriesInput3D>& series_in,
        const std::vector<bool>& init_visible,
        const std::vector<bool>& global_visible,
        bool fit_request = false);

private:
    GpuLineSeriesSet3D series_cache_;
    GpuLineSeriesSet3D axis_cache_; // 3 линии: X, Y, Z (по 2 точки каждая)
    float axis_bbox_[6] = { 0,0,0,0,0,0 }; // bbox, по которому собран axis_cache_
    float scale_[3] = { 1.0f, 1.0f, 1.0f }; // действующий масштаб осей (последний кадр)
    float aspect_ = 1.0f;                   // соотношение сторон поля последнего кадра
    // Действующий масштаб осей при данном соотношении сторон поля (fit_axes_to_window × axis_scale).
    void effective_scale(float aspect, float out[3]) const;
    std::string legend_color_target_;      // подпись серии в меню цвета (живёт между кадрами)

    void do_autofit();
    void rebuild_axis_cache(); // строит/пересобирает 3 линии-оси по текущему bbox
};
