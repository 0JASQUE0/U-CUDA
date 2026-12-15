#pragma once
#include "ucuda/plotting/plot_axis.h"
#include "ucuda/plotting/plot_legend.h"
#include "ucuda/plotting/gpu_line_series.h"
#include "ucuda/plotting/plot_renderer.h"
#include <array>
#include <vector>
#include <string>
#include <map>
#include <functional>
#include <limits>

// Марджины блока Plot2DView (место под тики и подписи осей вокруг самой
// картинки). Вынесены наружу, потому что FastSync mode-0 рисует colorbar
// РЯДОМ с Plot2DView и обязан знать, где кончается плот: раньше он держал
// свою копию этих чисел, и она молча разъезжалась при правке лэйаута.
void plot_2d_margins(float& left, float& top, float& right, float& bottom);

// То же, но левый отступ — под фактические подписи оси Y (plot_y_axis_margin).
// Именно эту версию зовёт render; вариант выше остался для вызывающих, у
// которых оси под рукой нет, и отдаёт прежний отступ «под худший случай».
void plot_2d_margins_for(const AxisInfo& y, const char* y_name,
                         float& left, float& top, float& right, float& bottom);

struct PlotSeriesInput {
    // Координаты — АБСОЛЮТНЫЕ и 64-битные. Приведение к float делается ровно в одном
    // месте, при заливке в VBO, и уже после вычитания начала координат (подробно —
    // в шапке gpu_line_series.h). Раньше здесь стоял const float*, и точность
    // терялась в каждом из трёх десятков мест упаковки: при сильном приближении
    // шаг свипа оказывался меньше ULP float, и тысяча точек рисовалась четырьмя
    // десятками столбцов.
    //
    // Тип именно double, а не numb: numb — точность СЧЁТА (и когда-то был float),
    // а здесь нужна точность представления координат. Хранить float-результат в
    // 64-битном буфере ничего не теряет, обратное — теряет.
    const double* points = nullptr;
    int           n_points = 0;
    ImVec4       color = ImVec4(1, 1, 1, 1);
    std::string  label;

    // Per-segment colored mode (опционально). Когда values != nullptr И imdraw_lines
    // включён в Plot2DView, каждый сегмент i рисуется цветом cmap_sample(t, colormap)
    // где t = clamp((values[i] - cmin) / (cmax - cmin), 0, 1). Длина values = n_points.
    // Используется для FastSynchro colored trajectory. При nullptr — старое поведение
    // (uniform color = `color`). points_mode и shader-line режим игнорируют это поле.
    const float*    values = nullptr;
    HeatmapColormap colormap = kDefaultColormap;
    float           cmin = 0.0f;
    float           cmax = 1.0f;

    // Optional painter's-algorithm draw order for line segments (только в
    // imdraw_lines режиме). Длина = n_points - 1; segment_order[k] = индекс
    // segment'а, который должен быть нарисован k-м (0 = первый = задний,
    // последний = передний). Используется FastSync для depth-sorting по
    // непоказываемой оси (трёхмерный аттрактор спроецированный на XY).
    // При nullptr — рисуем в порядке возрастания индекса (как раньше).
    const int*      segment_order = nullptr;

    // Per-series override для Plot2DView::points_mode. -1 (дефолт) — следовать
    // флагу вью (прежнее поведение, ни один существующий caller не меняется).
    // 0 — принудительно линия, 1 — принудительно GL_POINTS с маркером ниже.
    // Нужно фазовым портретам по бассейнам: бассейны-равновесия рисуются одной
    // точкой, осциллирующие — линией, и оба вида обязаны сосуществовать в ОДНОМ
    // плоте, чего флаг уровня вью выразить не может.
    int   points_override = -1;
    int   point_marker    = -1;    // PointMarker; только при points_override == 1
    float point_size_px   = 0.0f;  // <= 0 → point_size_px вью

    // Форма маркера узла для режима Plot2DView::point_markers (маркеры ПОВЕРХ
    // линии, см. ниже). -1 — кружок, как было. Отдельно от point_marker выше:
    // тот относится к точечному GL-режиму, где линии нет вовсе, а здесь форма
    // нужна как второй, независимый от цвета признак принадлежности кривой —
    // три кривые одной вкладки (min/avg/max) различаются оттенком одного тона,
    // и на тонкой сетке оттенка не хватает.
    int   node_marker     = -1;

    // Необязательные величины «за точкой» для всплывающей подсказки при
    // наведении (см. Plot2DView::point_markers). Раскладка ПОТОЧЕЧНАЯ:
    // point_tags[i * point_tag_count + k] — k-я величина i-й точки, имена даёт
    // Plot2DView::point_tag_names. Длина массива = n_points * point_tag_count.
    //
    // Нужны там, где на осях лежат не те числа, о которых хочется спросить.
    // На диаграмме производительности таких сразу три: шага h на осях нет
    // вовсе, ось X — выбранный источник ошибки, а по Y в лог-режиме лежит
    // log10(t), а не само время. nullptr — подсказка покажет сырые координаты.
    const double* point_tags      = nullptr;
    int           point_tag_count = 0;

    // Пунктир линии в px экрана: период и длина штриха; период 0 — сплошная. Работает на
    // GL-ломаной (draw_polyline_2d): обычная линия или imdraw_lines + gpu_thick_lines.
    float dash_period_px = 0.0f;
    float dash_on_px     = 0.0f;

    // Positive width draws filled bars from zero. Each point is (bin center, height).
    double bar_width = 0.0;
    // Finite X coordinates in monotonic order (ascending or descending).
    bool sorted_x = false;
};

// Optional labelled interval on the X axis, in world coordinates.
struct PlotXBand {
    double begin = 0.0, end = 0.0;
    ImVec4 color;
    std::string label, short_label, tooltip;
};

class Plot2DView {
public:
    AxisInfo x_axis;
    AxisInfo y_axis;

    // Марджины, которыми пользовался последний render(). Левый зависит от
    // длины подписей, поэтому наружу отдаётся именно использованное значение:
    // colorbar в FastSync стоит рядом с плотом и обязан знать, где тот
    // кончился ИМЕННО в этом кадре.
    float last_margin_left   = 78.0f;
    float last_margin_top    = 20.0f;
    float last_margin_right  = 20.0f;
    float last_margin_bottom = 46.0f;
    // Данные -> экран по виду последнего render() (тот же расчёт, что у плота). Нужен вызывающему,
    // чтобы выбрать точку щелчком и пометить её (FastSync: история ошибки точки).
    ImVec2 data_to_screen(double x, double y) const;
    // Прямоугольник поля данных последнего render().
    ImVec2 last_plot_min = ImVec2(0, 0), last_plot_max = ImVec2(0, 0);
    float shared_margin_left = 0.0f; // optional aligned layout for stacked plots

    bool show_legend = true;
    // Прозрачность серии в легенду не уходит НИКОГДА — см. render(). Раньше
    // это был флаг legend_ignore_series_alpha, который выставляли по одному
    // виду (Phase, TimeDomain, Phase 3D, пики), и про остальные забывали:
    // Alpha у точек бифуркационной диаграммы гасила ярлыки в легенде.

    // Пользовательские цвета серий (ПКМ по квадрату легенды -> legend_color_popup) живут в
    // PlotWindowPrefs::series_colors окна (plot_axis.h): общие на окно и сохраняются в imgui.ini.
    // Ключ — PlotSeriesInput::label, а НЕ индекс: серии сдвигаются, когда в time domain прячут
    // переменную или в окно параметрики добавляют диаграмму, и цвет обязан остаться на СВОЕЙ
    // кривой. Alpha сюда не входит — ею рулят слайдеры Alpha у caller'а.

    bool view_valid = false;
    int  series_generation = -1;

    // Как автоподбор трактует оси (влияет на границы вида):
    //  pad_*       — добавить 5% запаса по оси при автоподборе.
    //  show_zero_* — рисовать линию нуля (x=0 вертикальная, y=0 горизонтальная).
    // 2D-портрет: всё true. Time domain: по X ни запаса, ни нуля (pad_x/show_zero_x=false).
    bool pad_x = true;
    bool pad_y = true;
    // Доля размаха, добавляемая с каждой стороны при pad_* (0.05 = 5%, как было).
    double pad_frac = 0.05;
    // Вырожденный линейный размах (все точки на одном значении): false — ±1, как было;
    // true — ±pad_frac·|значение| (±1 только у нуля). Для облаков признаков, где
    // значения бывают и ~1e-3, и ~1e3, и единица то схлопывает, то раздувает ось.
    bool pad_degenerate_rel = false;
    bool show_zero_x = true;
    bool show_zero_y = true;

    // Принудительный X-диапазон для autofit. Если x_fit_use_explicit=true,
    // do_autofit/fit_x возьмут (x_fit_min, x_fit_max) вместо bbox данных.
    // Ставит его Order; 1D-свипы — нет: их X подгоняется по данным.
    bool   x_fit_use_explicit = false;
    double x_fit_min = 0.0;
    double x_fit_max = 1.0;
    // То же по Y — у среза с переставленными осями (параметр свипа идёт по вертикали).
    bool   y_fit_use_explicit = false;
    double y_fit_min = 0.0;
    double y_fit_max = 1.0;
    // The caller supplies the current X range for stacked plots. A local data
    // refresh must preserve it; explicit fit commands still reset it.
    bool shared_x_range = false;

    // true: рисуем через GL_POINTS (для 1D-диаграмм).
    // false (по умолчанию): GL_LINE_STRIP, как для всех остальных графиков.
    bool points_mode = false;
    // Вместе с points_mode: под точками рисуется и линия серии (Points + Custom line style).
    // Линия — в FBO до точек: при imdraw_lines толстая (draw_line_thick_2d, line_thickness_px),
    // иначе обычная GL-линия. Серии с points_override == 1 остаются точками без линии.
    bool points_with_lines = false;
    // Своя прозрачность точек (Points при Custom line style): >= 0 — альфа точек вместо альфы серии
    // (линия остаётся со своей), и точки идут шейдерным путём со смешиванием. < 0 — альфа серии.
    // Серии с points_override (маркеры, заданные вызывающим) её не берут.
    float point_alpha = -1.0f;
    float point_size_px = 2.0f;
    // Форма маркера в points_mode (PointMarker). -1 (дефолт) — прежний
    // сплошной квадратный GL-пойнт без alpha-блендинга.
    int  point_marker = -1;
    // Толщина линий данных (когда points_mode=false). По умолчанию 1.5px —
    // совпадает со старым хардкодом, регрессии нет.
    float line_thickness_px = 1.5f;

    // true: линии рисуются через ImDrawList::AddPolyline (umеет толщину >1px
    // через триангуляцию + проходит ПОСЛЕ осей/сетки, поэтому данные оказываются
    // ПОВЕРХ). Включаем для LLE/LS, где `glLineWidth` бесполезен — драйверы
    // в core OpenGL клампят его до 1.0. false (default): GL_LINE_STRIP внутри
    // FBO, как раньше (Bif/Phase). points_mode игнорируется этим флагом — оно
    // для точечных режимов остаётся через GL.
    bool imdraw_lines = false;
    // Вместе с imdraw_lines: одноцветные серии (без values и segment_order) рисуются толстой
    // GL-линией в FBO (draw_line_thick_2d), а не посегментно через ImDrawList. ImDrawList на
    // траекториях в сотни тысяч точек каждый кадр строит по 4 вершины на сегмент и тормозит
    // интерфейс; цена — данные оказываются под сеткой, как и у обычного GL-пути.
    // Ставится для Custom line style фазовых проекций (draw_proj_line_style).
    bool gpu_thick_lines = false;
    // Рядом с плотом колорбар рисует вызывающий (FastSync): в меню «Show» есть пункт Colorbar,
    // а вызывающий сам читает plot_window_prefs_current().colorbar и не держит под него место.
    bool external_colorbar = false;

    // Snap X-координаты курсора к узлам параметрической сетки (для 1D-графиков
    // Bif/LLE/LS, где значение считалось в N узлах на [snap_x_min, snap_x_max]).
    // Активируется при snap_x_to_grid && snap_x_n > 1. Y-координата остаётся
    // непрерывной. Если курсор вне [min, max] — snap отключается для этой
    // конкретной точки. Заполнять поля должен caller ПЕРЕД render'ом.
    bool   snap_x_to_grid = false;

    // Узлы сетки свипа ЦЕЛИКОМ — заполняет вызывающий той же функцией, что
    // строит точки (sweep_value_at). Нужны, потому что узел мог посчитаться и
    // не дать ни одной точки (режим не колебательный, λ не финитна) — привязка
    // по одному лишь массиву точек такие узлы теряет, и курсор перепрыгивал
    // через них. Заодно снимает вопрос о формуле: ни лог-флаг, ни конвенция
    // continuation/reverse виду больше не нужны.
    // Память живёт у вызывающего и должна пережить render() этого кадра.
    const double* snap_x_nodes      = nullptr;
    int           snap_x_node_count = 0;
    double snap_x_min = 0.0;
    double snap_x_max = 1.0;
    int    snap_x_n   = 0;

    // В каком виде X лежит в залитом VBO: при лог-оси там log10(x) (см.
    // XS/XW в render). Входит в условие перезаливки наравне с
    // data_generation — иначе переключение чекбокса Log scale не меняло бы
    // уже залитый буфер, и график молча остался бы в старых координатах.
    bool series_xlog_cached = false;
    // То же для Y: лог-отображение оси Y (AxisInfo::display_log), в VBO лежит log10(y).
    bool series_ylog_cached = false;

    // Локальная видимость серий в этом плоте (переключается кликом по легенде).
    std::vector<bool> visible;

    // Опционально: callback для добавления custom-пунктов в right-click popup
    // (после стандартных Auto fit / Lock / Invert axis). Caller выставляет
    // лямбду перед каждым render(); plot view вызывает её внутри своего
    // BeginPopup/EndPopup. Используется, например, FastSync для "Invert depth
    // axis" пункта без необходимости open'ить отдельный popup.
    std::function<void()> popup_extras;
    // «Copy image to clipboard» захватывает ещё столько пикселей справа от блока: там
    // вызывающий рисует свой колорбар (FastSync), иначе картинка уходила без шкалы.
    float screenshot_extra_right = 0.0f;

    // Crosshair-commit callback: fires on release of a crosshair gesture
    // (MMB or Shift+LMB) inside the plot, unless it was a double-click.
    // Argument is the world X under the cursor (snapped if snap_x_to_grid).
    // Plain LMB is reserved for pan and does NOT trigger this — the
    // Parametric habit of clicking a series to focus it must not enqueue
    // a phase run in Custom. Used by the Custom-tab 1D slice to drill
    // into Phase at the released parameter value.
    std::function<void(double world_x)> on_left_click;
    // Простой клик ЛКМ без сдвига тоже зовёт on_left_click; без флага ЛКМ только панорамирует.
    bool left_click_plain = false;
    ImVec2 left_press_pos{-1e6f, -1e6f};

    // Live-drag callback for the crosshair gesture (MMB or Shift+LMB).
    // Fires every frame while the button is held inside the plot, with
    // the current cursor's world X (snapped if snap_x_to_grid). Used by
    // the Custom-tab so the fix_x / fix_y crosshair on 1D plots follows
    // the cursor during a drag while the heavy recompute waits for
    // release (on_left_click).
    std::function<void(double world_x)> on_left_drag;
    // Крест — горизонтальная линия (параметр свипа по Y): on_left_drag / on_left_click
    // получают мировой Y курсора, привязки к узлам по X нет.
    bool crosshair_along_y = false;

    // Vertical/horizontal crosshair overlay drawn on top of the data.
    // NaN disables the corresponding axis; both NaN (default) → nothing
    // drawn, zero cost. Used by the Custom-tab to mark the fix_x sweep
    // position on 1D slice plots (like ImPlot::PlotInfLines did before).
    // Double-stroked (black halo + coloured core). Default core colours
    // match the Custom-tab convention: vertical = X-sweep (blue),
    // horizontal = Y-sweep (orange) — so the same colour on a heatmap
    // and its slice tells you which axis the crosshair belongs to.
    // Callers can override the ImU32 colours per view before render().
    double crosshair_x = std::numeric_limits<double>::quiet_NaN();
    double crosshair_y = std::numeric_limits<double>::quiet_NaN();
    // ARGB (0xAA_RR_GG_BB) — matches IM_COL32 default layout on Windows.
    unsigned crosshair_x_color = 0xFF50A0FFu;  // blue-ish (X sweep)
    unsigned crosshair_y_color = 0xFFFF9028u;  // orange   (Y sweep)

    // Окружность радиуса hover_circle_r (в ЕДИНИЦАХ ДАННЫХ, не в пикселях)
    // вокруг курсора, пока он внутри плота. NaN (дефолт) или <= 0 — ничего не
    // рисуется, нулевая цена. Нужна для подбора DBSCAN eps: диаграмма
    // признаков и scatter бассейнов живут ровно в тех координатах, где ядро
    // сравнивает sqrt(dx^2+dy^2) с eps (distance/dbscan и CUDA_dbscan_kernel
    // в cudaLibrary.cu), поэтому накрытые кружком точки — это и есть
    // ε-окрестность курсора, т.е. то, что кластеризатор сольёт в один кластер.
    // На экране это ЭЛЛИПС, и это нормально: оси масштабируются независимо
    // друг от друга, поэтому радиус в пикселях по каждой оси свой.
    double   hover_circle_r     = std::numeric_limits<double>::quiet_NaN();
    unsigned hover_circle_color = 0xFFE0E0E0u;  // ARGB, как crosshair_*_color

    // Маркеры узлов ПОВЕРХ линий + подсказка по наведению. Отдельный флаг, а не
    // points_mode: тот переключает линию НА точки, а здесь нужно и то и другое —
    // линия показывает тренд, маркеры показывают, где реальные замеры.
    // Рисуются через ImDrawList (не через VBO): режим рассчитан на графики
    // в десятки узлов, поэтому серии длиннее point_markers_max молча остаются
    // без маркеров — иначе один фазовый портрет залил бы плот кружками
    // и утопил бы кадр.
    bool  point_markers     = false;
    float point_marker_px   = 3.5f;
    int   point_markers_max = 512;
    // Подписи величин из PlotSeriesInput::point_tags, по одной на столбец.
    // Недостающие имена показываются как "tag<k>".
    std::vector<std::string> point_tag_names;

    // render:
    //  global_visible — внешний фильтр (галочки вкладки: показывать серию вообще),
    //                   строки с false в легенду не попадают совсем.
    //  Локальное гашение (клик по легенде) живёт в поле visible.
    //  Итог: серия видна = global_visible[k] && visible[k].
    //  init_visible — с чего начать локальное состояние при смене числа серий.
    void render(PlotRenderer& renderer,
        ImVec2 avail_pos, ImVec2 avail_size,
        int owner_id,
        int data_generation,
        const std::vector<PlotSeriesInput>& series_in,
        const std::vector<bool>& init_visible,
        const std::vector<bool>& global_visible,
        bool fit_request = false,
        const std::vector<PlotXBand>* x_bands = nullptr);

private:
    // Вид последнего render() для data_to_screen: экранные границы (после лог-переноса).
    double last_sx0_ = 0, last_sx1_ = 1, last_sy0_ = 0, last_sy1_ = 1;
    bool   last_xlog_ = false, last_ylog_ = false;
    GpuLineSeriesSet series_cache_;
    // Ломаная серии для PlotRenderer::draw_polyline_2d: тройки (x, y, s) — точки, прорежённые в
    // экранных координатах (ближе 0.75 px к предыдущей оставленной — пропуск), в координатах VBO,
    // s — длина дуги в px; first/count — куски между нечисловыми точками. Пересчёт — только при
    // смене данных, вида или размера.
    struct LineIdxCache {
        unsigned long long key = 0;
        bool built = false;
        std::vector<float> xys;
        std::vector<int> first, count;
    };
    std::vector<LineIdxCache> line_idx_cache_;
    // Начало координат, в котором залит series_cache_ (см. gpu_line_series.h).
    // Выбирается при перезаливке по центру данных и живёт ровно столько же: матрица
    // проекции обязана строиться в ТОМ ЖЕ начале, иначе серия уедет относительно осей.
    // Поэтому оно и запоминается, а не берётся каждый кадр из текущего вида — тот
    // меняется зумом и панорамированием, а VBO переливается только по data_generation.
    double series_origin_x_ = 0.0;
    double series_origin_y_ = 0.0;
    // При лог-отображении точка с координатой <= 0 заливается в VBO заглушкой (-300 в лог-домене,
    // далеко за краем). bbox GpuLineSeriesSet её учитывает, и автоподгонка ушла бы к 1e-300, поэтому
    // на лог-осях границы данных берутся отсюда: по сериям, в координатах VBO, без заглушек.
    // own_bbox_ — ими пользоваться (лог по Y или пользовательский лог по X); у лог-сетки свипа без
    // display_log остаётся прежний bbox, чтобы её автоподгонка не изменилась ни на бит.
    std::vector<std::array<double, 4>> series_bbox_;   // xmin, xmax, ymin, ymax; NaN — нет точек
    bool own_bbox_ = false;
    // Переключение lin/log в меню оси: подогнать ось заново, но только ПОСЛЕ перезаливки VBO в
    // новом домене (это следующий render), иначе fit считал бы по старым координатам.
    bool pending_fit_x_ = false;
    bool pending_fit_y_ = false;
    bool data_bbox(double& xmin, double& xmax, double& ymin, double& ymax) const;
    // Подпись серии, чей цвет правит меню легенды (legend_color_popup). ImGui immediate mode —
    // жить между кадрами обязано здесь, а не в локальных переменных render().
    std::string legend_color_target_;
    // Эффективная видимость серий на текущий кадр (visible[k] && global_visible[k]).
    // Обновляется в начале render(); do_autofit/fit_x/fit_y используют её,
    // чтобы НЕ включать скрытые серии в авто-диапазон.
    std::vector<bool> render_visible_mask_;
    // Snapshot of the previous frame's mask — compared each frame to detect
    // legend toggles. Any change (either on or off) fires an autofit so the
    // newly-visible series come into view instead of staying outside the
    // clamped-in range set by whatever was visible before.
    std::vector<bool> render_visible_mask_prev_;

    bool   rect_zoom_pending_ = false;
    bool   rect_zoom_active_ = false;
    double rect_zoom_x0_ = 0, rect_zoom_y0_ = 0;
    int    rect_zoom_mode_ = 0;
    float  rect_zoom_start_x_ = 0;
    float  rect_zoom_start_y_ = 0;

    void do_autofit();
    void fit_x();
    void fit_y();
};
