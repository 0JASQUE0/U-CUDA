#pragma once
#include <glad/glad.h>
#include <cstdint>
#include <string>
#include <vector>
#include "imgui.h"   // ImU32 для cmap_sample

// 2D scalar → RGB colormap. Раньше жил в heatmap_view.h; перемещён сюда, потому что
// PlotRenderer::draw_heatmap уже принимает int colormap_id, а plot_view_2d.cpp использует то же
// сэмплирование для per-segment colored trajectory.
// Id колормапа — int, и ЖИВЫХ значений ровно одно семейство: 1001..1200, карты slanCM
// (kSlanCmIdBase ниже). Тип остался enum'ом, потому что им типизированы HeatmapView::colormap и
// PlotSeriesInput::colormap, а перечисленные ниже константы — таблица миграции, не выбор. Всё, что
// приходит из конфигов и сессий, прогоняется через colormap_id_or().
enum class HeatmapColormap : int {
    // 0-8 — ЛЕГАСИ, только для чтения старых конфигов и сессий; новые значения сюда не пишутся.
    // 0-3 были полиномиальными приближениями matplotlib-таблиц прямо в шейдере, 4-8 — пятью
    // LUT-картами в текстуре 256x5. Все девять есть в slanCM под своими именами, поэтому в пикере
    // не дублируются: colormap_id_or() переводит каждое в соответствующий slanCM-id.
    // Для 4-8 замена побитовая (проверено при генерации colormap_slancm_data.h). Для 0-3 — с
    // точностью до качества старого полиномиального fit'а: gray совпадает точно, viridis расходится
    // максимум на 4/255, inferno на 9/255, turbo на 32/255 в тёмном конце. Это не потеря, а
    // исправление — таблица slanCM и есть эталон, который полиномы приближали.
    LegacyViridis      = 0,
    LegacyInferno      = 1,
    LegacyTurbo        = 2,
    LegacyGray         = 3,
    LegacyGistStern    = 4,
    LegacyGnuPlot      = 5,
    LegacyGistRainbow  = 6,
    LegacyNipySpectral = 7,
    LegacyGistNcar     = 8,
};

// slanCM — 200 колормап (Zhaoxu Liu, MATLAB File Exchange #120088). Таблица
// цветов лежит в colormap_slancm_data.h и включается только в
// plot_renderer.cpp; наружу выходят имена, категории и сэмплирование.
constexpr int kSlanCmCount = 200;
// Id карты slanCM = kSlanCmIdBase + N, где N — её РОДНОЙ номер 1..200 из
// библиотеки (именно N видит пользователь в пикере и в Settings). Смещение
// нужно, чтобы не пересечься с уже сохранёнными id 0..8 в _app_config.json,
// сессиях и per-config colormap_idx.
constexpr int kSlanCmIdBase = 1000;          // валидные id: 1001..1200
constexpr int kSlanCmCategoryCount = 9;

// Дефолт для полей типа HeatmapColormap: #168 turbo — та же карта, что у
// бассейнов и FastSync, хорошо разделяет соседние значения.
constexpr HeatmapColormap kDefaultColormap = (HeatmapColormap)(kSlanCmIdBase + 168);

constexpr bool is_slancm_id(int id) {
    return id > kSlanCmIdBase && id <= kSlanCmIdBase + kSlanCmCount;
}
// N (1..200) <-> id. slancm_number валиден только если is_slancm_id(id).
constexpr int  slancm_number(int id) { return id - kSlanCmIdBase; }
constexpr int  slancm_id(int n)      { return kSlanCmIdBase + n; }

// n = 1..200. Вне диапазона — "" / -1, чтобы вызывающему не надо было
// дублировать проверку.
const char* slancm_name(int n);
int         slancm_category(int n);            // индекс в slancm_category_name
const char* slancm_category_name(int cat);

// Подпись для UI: "151  gist_stern". Указатель живёт до конца работы
// приложения (строки строятся один раз).
const char* colormap_label(int id);

// Единственная точка валидации id, пришедшего снаружи (конфиг, сессия, per-diagram colormap_idx).
// Возвращает сам id, если он валиден; slanCM-эквивалент, если это легаси 0..8; иначе fallback
// (тоже провалидированный, а если и он мусор — #1 viridis). Отрицательный id означает «не задано»
// и уходит в fallback, что сохраняет прежнюю семантику `cfg >= 0 ? cfg : def`.
int colormap_id_or(int id, int fallback);

// Набор карт, включённых пользователем (чекбоксы в Settings)
// Маска из kSlanCmCount символов '0'/'1', символ i — карта #(i+1). Хранится
// в _app_config.json; set_enabled_slancm зовётся на bootstrap'е и на каждое
// изменение в Settings — ровно как set_tick_precision() у осей.
void set_enabled_slancm(const std::string& mask);
// Дефолт: девять карт, которые были доступны до появления Settings, — четыре
// бывшие встроенные (#1 viridis, #3 inferno, #168 turbo, #28 gray) и пять
// бывших LUT-карт (#151 gist_stern, #152 gnuplot, #162 gist_rainbow,
// #170 nipy_spectral, #171 gist_ncar). Первый запуск выглядит как раньше.
std::string default_enabled_slancm();

// Готовый список id для пикера: включённые карты slanCM в порядке их номеров.
// Может быть пустым (пользователь снял все галочки) — пикер это переживает,
// показывая текущую карту отдельной строкой. Пересобирается только в
// set_enabled_slancm.
const std::vector<int>& picker_colormap_ids();

// Форма маркера для точечного (points_mode) 2D-рендера. -1 в draw_points /
// Plot2DView::point_marker = «без маски», т.е. дефолтный сплошной квадратный
// GL-пойнт — старый путь остаётся пиксель-в-пиксель прежним.
enum class PointMarker : int {
    Circle       = 0,
    Square       = 1,
    Diamond      = 2,
    TriangleUp   = 3,
    TriangleDown = 4,
    Cross        = 5,
    Plus         = 6,
};

// Общий список имён для ImGui::Combo — единственный источник истины (раньше
// было по копии в каждом combo по коду).
extern const char* const kPointMarkerNames[7];
constexpr int kPointMarkerCount = 7;

// CPU-side колормап: линейная интерполяция между соседними элементами 256-элементной таблицы
// slanCM. Визуально идентично GPU-пути (там та же таблица сэмплится билинейно), но не
// гарантированно bit-exact. Легаси-id 0-8 сначала мигрируют через colormap_id_or; t клампится в
// [0,1]. Возвращает ImU32 (ImDrawList).
ImU32 cmap_sample(float t, HeatmapColormap m);
// Тот же сэмплер для int-id (в UI id таскаются как int, а не как enum).
ImU32 cmap_sample_id(float t, int colormap_id);

class PlotRenderer {
public:
    PlotRenderer();
    ~PlotRenderer();
    PlotRenderer(const PlotRenderer&) = delete;
    PlotRenderer& operator=(const PlotRenderer&) = delete;

    // with_depth=true заводит depth-attachment и включает GL_DEPTH_TEST.
    // Нужен только 3D. Для 2D оставляем false (значение по умолчанию).
    void begin_frame(int w, int h, float clear_r, float clear_g, float clear_b, float clear_a,
        bool with_depth = false);

    // Рисует 2D-линию (vbo с float[2] на вершину).
    void draw_line(GLuint vbo, int point_count, const float mvp[16],
        const float color[4], float line_width);
    // Толстая 2D-линия (geometry shader, как у draw_line_3d) с alpha-блендингом: внутри FBO,
    // поэтому точки, нарисованные после, ложатся поверх. Нет программы — draw_line.
    void draw_line_thick_2d(GLuint vbo, int point_count, const float mvp[16],
        const float color[4], float line_width);
    // Непрозрачная 2D-линия одним проходом прямо из vbo: капсулы со скруглёнными стыками,
    // обычное смешивание (у непрозрачной линии наложения не видны). Нет программы — false.
    bool draw_line_capsules_2d(GLuint vbo, int point_count, const float mvp[16],
        const float color[4], float line_width);
    // Ломаная 2D со скруглёнными стыками (капсулы). xys — тройки (x, y, s) в координатах VBO
    // серии (т. е. до u_mvp), s — длина дуги в px; куски ломаной — [first[i], first[i]+count[i]).
    // Перекрытие участков, близких по дуге (стык, излом), — одно покрытие, далёких (кривая
    // прошла по себе дальше gap px по дуге) — второе: полупрозрачная линия темнеет только там.
    // false — программ нет (вызывающий берёт draw_line_thick_2d).
    // dash_period_px > 0 — пунктир по длине дуги: штрих dash_on_px, затем пробел до периода.
    bool draw_polyline_2d(const std::vector<float>& xys, const std::vector<int>& first,
        const std::vector<int>& count, const float mvp[16], const float color[4],
        float line_width, float dash_period_px = 0.0f, float dash_on_px = 0.0f);

    // Рисует 2D-точки (vbo с float[2] на вершину) через GL_POINTS; этим же путём рисуются точки
    // 1D-бифуркационных диаграмм. marker < 0 — старый путь: сплошной квадрат, GL-состояние не
    // трогается. marker >= 0 (PointMarker) — шейдерная маска формы + alpha-блендинг (color[3]
    // перестаёт игнорироваться).
    void draw_points(GLuint vbo, int point_count, const float mvp[16],
        const float color[4], float point_size, int marker = -1);

    // Хитмапа: рендерит fullscreen-quad внутри текущего FBO (begin_frame), сэмплит R32F-текстуру
    // tex и применяет colormap.
    //   colormap_id: 1001..1200 — карта slanCM. Значение прогоняется через colormap_id_or() прямо
    //     здесь, поэтому легаси 0..8 и мусор из старых сессий безопасны для любого вызывающего.
    //   uv_off/uv_scale: маппинг fullscreen-quad UV [0,1] в UV данных
    //     (uv_data = v_uv * uv_scale + uv_off) для zoom/pan: view ⊂ data ставит scale<1 + offset>0;
    //     при view ⊃ data UV вылезет за [0,1] и CLAMP_TO_BORDER (ensure_tex в HeatmapView) даст
    //     тёмный фон, чтобы пользователь видел границы.
    //   n_discrete: 0 = continuous shading, N>0 = квантование в N цветовых полос.
    //   reverse: t := 1-t перед сэмплированием colormap'а (после discrete-квантования).
    // Спец-значения: ячейки со значением >= 1e30, NaN или Inf шейдер отображает отдельным цветом
    // (используется engine'ом для diverged/spec). nodata_rgb — указатель на float[3] с этим
    // цветом; nullptr = тёмно-серый по умолчанию (0.12/0.12/0.14).
    // Значения вне [vmin, vmax] по умолчанию прижимаются к краю палитры. below_rgb/above_rgb
    // (float[3], оба или ни одного) вместо этого красят v < vmin и v > vmax своим цветом — так
    // рисуется область устойчивости «как в статье»: неустойчивое белое, а не чёрное.
    // smooth: сглаживание — в пикселе усредняются цвета сетки точек (2x2..8x8 по числу ячеек
    // на пиксель), а не значения: на категориальных картах не появляется несуществующих режимов.
    void draw_heatmap(GLuint tex, float vmin, float vmax, int colormap_id,
                      float uv_off_x, float uv_off_y,
                      float uv_scale_x, float uv_scale_y,
                      int n_discrete = 0, bool reverse = false,
                      const float* nodata_rgb = nullptr,
                      const float* below_rgb = nullptr,
                      const float* above_rgb = nullptr,
                      bool smooth = false, const float* class_colors = nullptr);

    // Рисует 3D-линию (vbo с float[3] на вершину). thick_style=false — старый быстрый путь:
    // program_3d_ + glLineWidth (в core-profile драйвер обычно клампит до 1px, α не блендится).
    // thick_style=true — раскрываем сегменты в screen-aligned quads через geometry shader и
    // включаем BLEND для честного alpha compositing. Depth test работает в обоих случаях.
    void draw_line_3d(GLuint vbo, int point_count, const float mvp[16],
        const float color[4], float line_width, bool thick_style = false);

    // 3D points (vbo with float[3] per vertex) via GL_POINTS. Same program as
    // draw_line_3d (VS_3D writes gl_PointSize), so the depth test behaves the
    // same. Needed by discrete maps: consecutive iterates are not joined.
    // marker >= 0 (PointMarker) — форма маркера шейдерной маской; < 0 — сплошной квадрат.
    void draw_points_3d(GLuint vbo, int point_count, const float mvp[16],
        const float color[4], float point_size, int marker = -1);

    // Толстая 3D-линия, окрашенная колормапой по значению в вершине (vbo_val — float на
    // вершину; значение интерполируется вдоль сегмента). colormap_id — как у draw_heatmap,
    // reverse: t := 1-t. NaN/Inf — верхний край шкалы. Нет geometry shader — не рисует.
    void draw_line_3d_cmap(GLuint vbo, GLuint vbo_val, int point_count, const float mvp[16],
        int colormap_id, float vmin, float vmax, bool reverse, float alpha, float line_width);

    // Порядко-независимая прозрачность (weighted blended OIT) для 3D-кадра с глубиной. Между
    // begin_oit и end_oit draw_line_3d / draw_points_3d / draw_line_3d_cmap не пишут в кадр,
    // а копят цвет с весом по глубине и покрытие в float-накопители; end_oit сводит их поверх
    // уже нарисованного непрозрачного (его глубина закрывает накопители). Так полупрозрачные
    // серии перекрывают друг друга по глубине, а не по порядку рисования. z_near/z_far —
    // оконная глубина [0,1] ближней и дальней точки сцены (вес считается вдоль неё).
    // false — OIT недоступен (нет глубины / FBO не собрался): рисовать как раньше.
    bool begin_oit(float z_near, float z_far);
    void end_oit();

    void end_frame();

    // Ключ содержимого текстуры: вызывающий ставит его после end_frame, begin_frame сбрасывает
    // в 0. Совпал ключ — текстура уже содержит нужный кадр, перерисовку можно пропустить.
    unsigned long long content_key() const { return content_key_; }
    void set_content_key(unsigned long long k) { content_key_ = k; }

    GLuint texture_id() const { return color_tex_; }
    int width()  const { return fbo_w_; }
    int height() const { return fbo_h_; }

private:
    void ensure_fbo(int w, int h, bool with_depth);
    void compile_shaders();
    void destroy_fbo();
    // Одна 256x200 RGB8-текстура на все карты slanCM: строка N-1 = карта #N.
    // Заливается напрямую из kSlanCmLut (layout совпадает), создаётся один
    // раз в конструкторе, как и шейдеры. 150 КБ VRAM на всю библиотеку.
    void ensure_lut_texture();
    bool ensure_oit();
    void destroy_oit();
    void set_oit_uniforms(GLint loc_oit, GLint loc_zrange) const;

    GLuint oit_fbo_ = 0;
    GLuint oit_accum_tex_ = 0;    // RGBA32F: sum(rgb * w), sum(w)
    GLuint oit_reveal_tex_ = 0;   // R32F: sum(-log(1 - alpha))
    bool   oit_active_ = false;
    GLboolean oit_was_blend_ = GL_FALSE;
    float  oit_zrange_[2] = { 0.0f, 1.0f };
    GLuint program_oit_composite_ = 0;
    GLint  loc_oit_accum_ = -1, loc_oit_reveal_ = -1;
    GLint  loc_oit_3d_ = -1, loc_zrange_3d_ = -1;
    GLint  loc_oit_3d_thick_ = -1, loc_zrange_3d_thick_ = -1;
    GLint  loc_oit_3d_cmap_ = -1, loc_zrange_3d_cmap_ = -1;
    GLuint program_points_3d_ = 0;   // VS_3D + FS_POINT_3D (маска маркера, OIT)
    GLint  loc_mvp_points_3d_ = -1, loc_color_points_3d_ = -1, loc_size_points_3d_ = -1,
           loc_marker_points_3d_ = -1, loc_oit_points_3d_ = -1, loc_zrange_points_3d_ = -1,
           loc_aa_pad_points_3d_ = -1;
    unsigned long long content_key_ = 0;

    GLuint fbo_ = 0;
    GLuint color_tex_ = 0;
    GLuint depth_rbo_ = 0;
    bool   fbo_has_depth_ = false;
    int    fbo_w_ = 0;
    int    fbo_h_ = 0;

    GLuint program_2d_ = 0;
    GLuint program_points_ = 0;   // VS_2D + FS_POINT (маска формы маркера)
    GLuint program_3d_ = 0;
    GLuint program_3d_thick_ = 0;
    GLuint program_2d_thick_ = 0;   // VS_2D + GS_2D_THICK_ROUND + FS_2D_THICK_ROUND (запасной: GS_3D_THICK + FS)
    GLint  loc_mvp_2d_thick_ = -1, loc_color_2d_thick_ = -1,
           loc_viewport_2d_thick_ = -1, loc_thickness_2d_thick_ = -1,
           loc_round_2d_thick_ = -1,   // -1 — запасная программа, круглых стыков нет
           loc_trans_out_2d_thick_ = -1;   // FS пишет пропускание 1 − α·покрытие (draw_line_capsules_2d)
    GLuint program_3d_cmap_ = 0;    // VS_3D_VAL + GS_3D_THICK_VAL + FS_CMAP
    GLint  loc_mvp_3d_cmap_ = -1, loc_viewport_3d_cmap_ = -1, loc_thickness_3d_cmap_ = -1,
           loc_lut_3d_cmap_ = -1, loc_cmap_3d_cmap_ = -1, loc_vmin_3d_cmap_ = -1,
           loc_vmax_3d_cmap_ = -1, loc_reverse_3d_cmap_ = -1, loc_alpha_3d_cmap_ = -1;
    GLuint program_heatmap_ = 0;
    GLint  loc_mvp_2d_ = -1, loc_color_2d_ = -1, loc_point_size_2d_ = -1;
    GLint  loc_point_size_3d_ = -1;
    GLint  loc_mvp_points_ = -1, loc_color_points_ = -1,
           loc_point_size_points_ = -1, loc_marker_points_ = -1, loc_aa_pad_points_ = -1;
    GLint  loc_mvp_3d_ = -1, loc_color_3d_ = -1;
    GLint  loc_mvp_3d_thick_ = -1, loc_color_3d_thick_ = -1,
           loc_viewport_3d_thick_ = -1, loc_thickness_3d_thick_ = -1;
    GLint  loc_heatmap_tex_ = -1, loc_heatmap_vmin_ = -1,
           loc_heatmap_vmax_ = -1, loc_heatmap_cmap_ = -1,
           loc_heatmap_uv_off_ = -1, loc_heatmap_uv_scale_ = -1,
           loc_heatmap_discrete_n_ = -1, loc_heatmap_lut_ = -1,
           loc_heatmap_reverse_ = -1, loc_heatmap_nodata_ = -1,
           loc_heatmap_oor_ = -1, loc_heatmap_below_ = -1, loc_heatmap_above_ = -1,
           loc_heatmap_smooth_ = -1;
    GLuint heatmap_vbo_ = 0;     // ленивая инициализация fullscreen quad
    GLuint lut_tex_ = 0;         // 256x200 RGB8, см. ensure_lut_texture()

    GLuint vao_ = 0;
    // Полноэкранный прямоугольник (NDC, GL_TRIANGLE_STRIP) — композит толстой 2D-линии
    // (draw_line_thick_2d): цвет кладётся один раз на пиксель по накопленному покрытию.
    GLuint quad_vbo_ = 0;
    // draw_polyline_2d: вершины (x, y, s) кадра, три программы и два вспомогательных
    // плота размера FBO — R32F (s_min пикселя) и RG8 (покрытие двух групп проходов).
    GLuint pl_vbo_ = 0;
    GLuint prog_pl_smin_ = 0, prog_pl_cluster_ = 0, prog_pl_compose_ = 0, prog_pl_trans_ = 0;
    GLuint pl_smin_fbo_ = 0, pl_smin_tex_ = 0, pl_smin2_fbo_ = 0, pl_smin2_tex_ = 0;   // ping-pong слоёв
    GLuint pl_cov_fbo_ = 0, pl_cov_tex_ = 0, pl_trans_fbo_ = 0, pl_trans_tex_ = 0;
    GLuint pl_bits_fbo_ = 0, pl_bits_tex_ = 0;   // RGBA32UI: маска корзин хвоста слоёв
    GLuint prog_pl_rem_bits_ = 0, prog_pl_rem_trans_ = 0;
    // GL_ANY_SAMPLES_PASSED по слою: есть ли он (условная отрисовка, без ожидания процессора).
    static constexpr int kPolylineMaxLayers = 10;
    GLuint pl_queries_[kPolylineMaxLayers] = {};
    int    pl_aux_w_ = 0, pl_aux_h_ = 0;
    bool   ensure_polyline_aux(int w, int h);
    void   destroy_polyline_aux();
    // Альфа фона текущего кадра (begin_frame): draw_line_thick_2d использует альфа-канал
    // FBO как черновик покрытия и возвращает его к этому значению.
    float  frame_clear_alpha_ = 1.0f;

    GLint  saved_viewport_[4]{};
    GLint  saved_fbo_ = 0;
    GLboolean saved_depth_test_ = GL_FALSE;
};
