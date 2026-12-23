#pragma once
// parametric_engine — фасад для параметрического анализа через NVRTC.
//
// Цель: изолировать остальной проект (GUI, AppModel, session_io) от внутренностей
// cudaLibrary.cu и шаблонов ядер — здесь стабильный проектный API.
//
// Архитектура:
//   1. Adapter (этот файл + .cpp): стабильный API run_bifurcation_1d/2d/lle/etc. и реализация
//      через NVRTC.
//   2. Шаблоны ядер kernels/*.template.cu — текстовые файлы, копируются Post-Build Event в OutDir
//      рядом с exe; NVRTC грузит их и подставляет КРС-тело + размерность.
//   3. Кэш PTX по хэшу (КРС + размерность), чтобы не перекомпилировать при смене только
//      параметров анализа.

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "ucuda/domain/configCUDA.h"   // typedef numb, REGIME_*, BF_* feature codes, mult_avg_* defaults
#include "ucuda/domain/export_snapshot.h"  // snapshot structs embedded into *Result for right-click export
#include "ucuda/domain/adaptive_settings.h" // UcudaAdaptParams: адаптивный шаг в свипах

// PeakConfig — knobs configCUDA.h, настраиваемые из GUI (вкладка Settings).
// В NVRTC-сборке инжектятся как #define ПЕРЕД текстом configCUDA.h (тот оборачивает свои дефолты
// в #ifndef), поэтому смена любого поля означает другой PTX; инвалидацию всех кэшей модулей
// обеспечивает peak_config_epoch(), входящий в cache-key (hash_key в parametric_engine.cpp).
// Дефолты берутся из configCUDA.h с ::-квалификацией: без неё имя нашло бы одноимённое поле этой
// же структуры. Debug/legacy сборка (main_NonLinAnal.cu) сюда не заглядывает и работает на
// constexpr-дефолтах configCUDA.h.
struct PeakConfig {
    bool   do_calculate_peaks   = ::doCalculatePeaks;
    bool   do_interpolate_peaks = ::doInterpolatePeaks;
    double eps_fixed_point      = (double)::eps_fixed_point;
    double eps_peak_delta       = (double)::eps_peak_delta;
    double eps_interPeak_delta  = (double)::eps_interPeak_delta;
    double peak_threshold       = (double)::peak_threshold;
    int    max_amount_of_peaks  = ::max_amount_of_peaks;
};

// Границы max_amount_of_peaks. Потолок нужен и в UI, и при чтении конфига с
// диска: значение задаёт размер device-буферов пиков/интервалов на каждую
// точку свипа. (Прежняя формулировка про per-thread массивы в dbscan_optimized
// устарела — те ядра удалены как мёртвые, см. cudaLibrary.cu.)
constexpr int kPeakCountMin = 16;
constexpr int kPeakCountMax = 20000;

// Приводит поля к допустимому диапазону. Вызывать после любого внешнего ввода
// (виджеты Settings, _app_config.json).
inline void clamp_peak_config(PeakConfig& c) {
    if (c.max_amount_of_peaks < kPeakCountMin) c.max_amount_of_peaks = kPeakCountMin;
    if (c.max_amount_of_peaks > kPeakCountMax) c.max_amount_of_peaks = kPeakCountMax;
    if (c.eps_fixed_point     < 0.0) c.eps_fixed_point     = 0.0;
    if (c.eps_peak_delta      < 0.0) c.eps_peak_delta      = 0.0;
    if (c.eps_interPeak_delta < 0.0) c.eps_interPeak_delta = 0.0;
}

// Потокобезопасны: пишет UI-поток, читает worker во время компиляции/счёта.




// FMA-контракция (--fmad) для NVRTC. ОДНА настройка на всё приложение — в этом весь смысл: карта
// (bif/LLE/LS/basins, parametric_engine) и фазовый портрет по её ячейке (nvrtc_engine) обязаны
// считать одинаковой арифметикой. Разъехавшись, они на фрактальной границе бассейнов уводят
// траекторию в другой аттрактор — ровно это и было, пока портрет компилировался с --fmad=false,
// а карты с дефолтным true.
//   true (дефолт) — a*b+c сворачивается в FMA: одно округление, быстрее, так работает
//                   nvcc/NVRTC по умолчанию.
//   false         — умножение и сложение округляются раздельно; ближе к CPU-ветке (MSVC сам не
//                   контрактит) и к сторонним референсам вроде MATLAB.
// Смена значения = другой PTX при том же КРС. Инвалидацию кэшей обеспечивают hash_key() в
// parametric_engine.cpp (подмешивает флаг в ключ модуля) и ключ кэша в NvrtcEngine::compile —
// без этого настройка молча не применялась бы до перезапуска.



// Раздельная компиляция NVRTC: библиотека собирается без КРС и переиспользуется между сменами
// схемы, шаг линкуется к ней отдельным модулем (см. build_module). По умолчанию включена;
// выключение возвращает сборку одной единицей трансляции.



// Ширина блока запуска (threads/block) для расчётных ядер. В отличие от PeakConfig и --fmad,
// на PTX не влияет вовсе — это только аргумент cuLaunchKernel, поэтому смена значения НЕ
// инвалидирует кэши модулей и применяется со следующего Run без перекомпиляции.
//
// Зачем настройка, а не константа: оптимум зависит от карты (число SM, регистров на SM) и от
// размера сетки, а замерить это можно только на месте. Ширина НЕ влияет на результат счёта —
// только на скорость.
//
// Значение — ЗАПРОС, а не приказ: каждый запуск дополнительно режет его под свой бюджет
// динамической shared-памяти (launch_block_size в parametric_engine.cpp), иначе широкая
// система не влезла бы в 48 КБ на блок и запуск падал бы на CUDA_ERROR_INVALID_VALUE.
constexpr int kGpuBlockSizeMin     = 32;
constexpr int kGpuBlockSizeMax     = 1024;
// 32 — измеренный оптимум, а не наследство. Замер (RTX 2060 sm_75, 30 SM, Рёсслер RK4,
// LLE/LS/слитая бифуркация, сетки 1e3..6.4e4 точек, ширины 32..256):
//   - на КРУПНОЙ сетке (>= 6.4e4) все ширины в пределах +-7%, то есть безразличны;
//   - на МЕЛКОЙ (1e3) широкий блок проигрывает до 2.5x: сетка из nPts/block блоков просто
//     не покрывает 30 SM (при 256 это 4 блока на 30 мультипроцессоров);
//   - потолок занятости здесь задают РЕГИСТРЫ (76-85 на поток -> ~26 варпов/SM), а не лимит
//     блоков на SM, поэтому расширение блока и не может ничего выиграть.
// Менять имеет смысл на другой карте — для того настройка и выведена в Settings.
constexpr int kGpuBlockSizeDefault = 32;

// Приводит к кратному варпу и в допустимый диапазон. Вызывать после любого внешнего ввода
// (виджет Settings, _app_config.json) — set_gpu_block_size делает это сам.
inline int clamp_gpu_block_size(int threads) {
    threads = (threads / 32) * 32;
    if (threads < kGpuBlockSizeMin) threads = kGpuBlockSizeMin;
    if (threads > kGpuBlockSizeMax) threads = kGpuBlockSizeMax;
    return threads;
}

// Потокобезопасны: пишет UI-поток (Settings), читают worker'ы при запуске ядер.



// Единая индикация режимов (REGIME_* в configCUDA.h): -1 = fixed point, 0 = unbound,
// 1 = oscillation. Контракт flags[] по типам расчёта:
//   Bif1D / Bif2D / DFT  — СЫРОЙ выход peakFinder / DBSCAN: -1 = FP, 0 = unbound,
//                          N > 0 = число пиков (период).
//   LLE / LS             — -1 = FP (сейчас не производится: ветка детекта в LLEKernelCUDA
//                          намеренно выключена, FP считается как обычная точка), 0 = unbound,
//                          1 = oscillation.
//   Basins helpful_array — ровно -1 / 0 / 1.
// Во всех них -2 (REGIME_CANCELLED) — точка, которую не досчитал Stop (частичный результат).
// regime_code() приводит любой из них к каноническим -1 / 0 / 1 / -2.
inline int regime_code(int flag) {
    return flag == REGIME_CANCELLED ? REGIME_CANCELLED
         : flag < 0 ? REGIME_FIXED_POINT
                    : (flag == 0 ? REGIME_UNBOUND : REGIME_OSCILLATION);
}
inline bool regime_is_oscillation(int flag) { return flag >  0; }
inline bool regime_is_fixed_point(int flag) { return flag <  0 && flag != REGIME_CANCELLED; }
inline bool regime_is_unbound    (int flag) { return flag == 0; }
inline bool regime_is_cancelled  (int flag) { return flag == REGIME_CANCELLED; }
// Подпись режима в UI — одна на все диаграммы (подсказки хитмап, сводки, легенды). Принимает и
// сырые флаги, как regime_code(). "Diverged" сюда не входит: отдельного кода расходимости нет,
// nan/inf ядра пишут в unbound.
inline const char* regime_label(int flag) {
    return flag == REGIME_CANCELLED ? "Not computed (stopped)"
         : flag < 0 ? "Equilibrium" : (flag == 0 ? "Unbound" : "Oscillation");
}

// Адаптивный шаг в свипах (ядра kernels/adaptive_part.cu). enabled == false — прежний
// путь без изменений. Тела — AdaptiveCode схемы, params — adaptive_build_params. h
// запроса — шаг вывода равномерной сетки; на узлах шага (raw_nodes) не участвует.
// Ось свипа может менять не систему, а настройку шага: axis_kind[i] — код оси
// (по порядку осей X, Y запроса), диапазон — тот же param_lo/hi(_2).
enum AdaptiveAxisKind {
    kAdAxisSystem = 0,    // параметр / НУ, как у постоянного шага
    kAdAxisRtol   = 2,
    kAdAxisAtol   = 3,    // один atol на все переменные
    kAdAxisTol    = 4,    // rtol = v, atol = v * tol_ratio
    kAdAxisCtrl   = 10,   // + k: k-й параметр регулятора
};
// Коды уходят в ядро как есть (axisKind) — обязаны совпадать с UCUDA_AXIS_* (ucuda_adaptive.cuh).
static_assert(kAdAxisSystem == UCUDA_AXIS_SYSTEM && kAdAxisRtol == UCUDA_AXIS_RTOL && kAdAxisAtol == UCUDA_AXIS_ATOL
              && kAdAxisTol == UCUDA_AXIS_TOL && kAdAxisCtrl == UCUDA_AXIS_CTRL, "adaptive axis codes out of sync");
struct AdaptiveRequest {
    bool   enabled = false;
    bool   raw_nodes = false;
    int    peak_interp = 2;              // узлы шага: 0 — узел, 1 — парабола, 2 — Эрмит по f
    std::string rhs, emb, dprep, deval;  // тела AdaptiveCode
    std::string ctrl_body;               // C body пользовательского регулятора, иначе пусто
    // #define'ы перед текстом модуля (и прелюдия CPU-DLL). У BDF 1-5 — UCUDA_BDF_DRIVER, UCUDA_BDF_NX,
    // UCUDA_BDF_KIDX: драйвер свипов — многошаговый (kernels/ucuda_bdf.cuh), rhs = [f; g], dprep — якобиан.
    // У DAE Rodas4 — UCUDA_AD_DAE_NX (проекция z0 точки и клонов в драйвере).
    std::string prefix;
    // Переменные, которые тела добавляют к состоянию системы (BDF индекса 3: множители GGL mu, старт 0).
    // Запрос свипа берёт amountOfX + extra_x и НУ с нулями в хвосте; результаты — по прежним индексам.
    int extra_x = 0;
    UcudaAdaptParams params{};
    int    axis_kind[2] = { kAdAxisSystem, kAdAxisSystem };
    double tol_ratio = 1e-2;
    int    lyap_renorm = 0;              // LLE/LS: 0 — ровно в k*NT, 1 — в первом узле после
    // Ошибка сборки на стороне UI (не та схема, неразборный rtol...): движок вернёт
    // её вместо расчёта.
    std::string setup_error;
    std::string desc;                    // для _config.csv: регулятор и допуски (fill_adaptive_request)
};

struct Bifurcation1DRequest {
    // КРС
    std::string krs_body;                    // тело calculateDiscreteModel из codegen
    int amountOfX = 0;                       // размерность системы (число переменных)

    // Начальные условия и базовые значения параметров системы
    std::vector<double> initial_conditions;  // длина == amountOfX
    std::vector<double> base_values;         // все параметры системы

    // Изменяемый параметр (sweep target). По умолчанию свип идёт по параметру (par_or_var = 1):
    // param_index — 1-based индекс в base_values (a[0] зарезервирован). При sweep_over_var = true
    // (par_or_var = 0) свип идёт по начальному условию: var_sweep_index — 0-based индекс в
    // initial_conditions.
    // param_index == 0 — свип по самому a[0], коэффициенту симметрии s (его читают
    // CD / Complex CD / Complex CD4 / CCD4 (o4s3) / CCD4 (o4s4) / SEMP / SIMP).
    // Отдельного флага для этого нет:
    // слот a[0] ничем не отличается от остальных, поэтому валидаторы просто
    // пропускают 0 (раньше он отвергался как "зарезервированный").
    int  param_index    = 0;
    bool sweep_over_var = false;
    int  var_sweep_index = 0;
    // dt-sweep: свипуется h вместо param/IC (взаимоисключающе с sweep_over_var).
    // Диапазон переиспользует param_lo/param_hi. t_max/transient_time остаются
    // фиксированными -- число шагов пересчитывается на GPU из h per-thread, а
    // буфер данных/пиков выделяется под худший случай (минимальный h).
    bool sweep_over_h = false;
    // Log-масштаб сетки (любой sweep target). Требует param_lo>0 и param_hi>0.
    bool log_scale = false;
    // Continuation: каждая новая точка параметра стартует с конечного x[] предыдущей (вместо
    // сброса на initial_conditions). Игнорируется при sweep_over_var или sweep_over_h (валидатор
    // отказывает). continuation_reverse: false → forward (lo→hi), true → backward (hi→lo, для
    // гистерезиса).
    bool continuation = false;
    bool continuation_reverse = false;
    // Считать continuation на CPU вместо GPU. Осмысленно только вместе с continuation: GPU-ветка
    // гоняет весь свип в ОДНОМ потоке (иначе нельзя — точки зависят друг от друга), и обычное
    // CPU-ядро на такой зависимой цепочке кратно быстрее. Классический свип массово параллелен —
    // там CPU-реализации нет и флаг игнорируется.
    bool use_cpu = false;
    double param_lo = 0.0;
    double param_hi = 1.0;
    int n_pts = 1000;                        // разрешение по параметру

    // Запись результата
    int writable_var = 0;                    // индекс X-переменной, которую пишем

    // Интегрирование
    double h = 0.01;                         // шаг
    double transient_time = 0.0;             // burn-in (отбрасывается)
    double t_max = 0.0;                      // время записи после transient
    int pre_scaller = 1;                     // писать каждую pre_scaller-тую точку

    // Защита от расхождения
    double max_value = 1.0e6;

    // Plot every recorded iterate instead of only the peaks. A discrete map
    // wants each x_n: the peak filter would drop the lower branch of every
    // period-2 orbit, halve the period-doubling cascade and blank the
    // period-1 windows. Ignored by the continuation path.
    bool emit_all_samples = false;

    // Адаптивный шаг (см. AdaptiveRequest). Классика — ядро на точку; continuation — ядро в одну
    // нить (GPU) или цепочка в cl.exe-DLL (CPU); классика на CPU — та же DLL кусками по потокам.
    AdaptiveRequest adaptive;

    // Если не пусто — engine запишет CSV с результатами по тому же формату,
    // что и NonLinAnal::bifurcation1D (для publication-quality пост-процессинга).
    // Пустая строка = ничего не пишем (только в памяти).
    std::string csv_output_path;

    // Cooperative cancellation token. Shared between caller (session) and
    // worker thread; engine checks it between kernel launches and aborts
    // with cancelled=true if set. nullptr = no cancellation.
    // Bif / LLE / LS / DFT / Metrics: Stop after the first launch keeps what was
    // computed — the result comes back with ok = true AND cancelled = true, and the
    // points Stop cut off are flagged REGIME_CANCELLED (values NaN). ok = false with
    // cancelled = true is still "nothing to show" (stopped before the first launch).
    std::shared_ptr<std::atomic<bool>> cancel;

    // Progress reporting (0.0 .. 1.0). Engine writes after each chunk;
    // GUI reads each frame to drive a progress bar. nullptr = no reporting.
    std::shared_ptr<std::atomic<float>> progress;
};

// Частичный результат по Stop (см. cancel выше): что-то посчитано и это стоит показать.
// Пусто (все точки REGIME_CANCELLED) — то же, что отмена до запуска: прежняя картинка остаётся.
inline bool partial_result_worth_showing(bool ok, const std::vector<int>& flags) {
    if (!ok) return false;
    for (int f : flags) if (f != REGIME_CANCELLED) return true;
    return false;
}

// Only the screen copy is rounded to double. These files retain the computed values.
struct PrecisionOutput {
    std::string mode;
    std::string csv;
    bool compiled = false;  // Full-width vector CSV layout
    bool cuda = false;      // Integration actually ran on the device
    std::string save_error;  // Optional CSV copy failed, original remains available.
};

struct Bifurcation1DResult {
    bool ok = false;
    bool cancelled = false;
    std::string error;

    // Снапшот режима continuation на момент Run — GUI использует флаг для
    // корректного построения X точек (reverse → x = hi - (hi-lo)*i/(n-1)).
    bool continuation_reverse = false;
    // Снапшот диапазона — чтобы GUI считал X для continuation одинаково,
    // не завися от правок текстовых полей после Run.
    double param_lo = 0.0;
    double param_hi = 1.0;
    int n_pts = 0;
    int record_steps = 0;

    // bifurcation_points[i] — значения writable_var для i-го значения параметра.
    // Длина каждого внутреннего вектора == record_steps.
    std::vector<std::vector<double>> bifurcation_points;

    // peak_times[i] — межпиковые интервалы (timeOfPeaks в NonLinAnal).
    // peak_times[i][j] = время от j-го пика до (j+1)-го для параметра i.
    // Та же длина, что и bifurcation_points[i].
    std::vector<std::vector<double>> peak_times;

    // flags[i] — СЫРОЙ выход peakFinder: -1 = fixed point, 0 = unbound,
    // N > 0 = число найденных пиков (режим — oscillation). Нормализация к
    // -1/0/1 — regime_code(); экспорт читает N как есть (data_export.cpp).
    std::vector<int> flags;

    // Адаптивный шаг: на точку по 4 числа — принятые, отвергнутые, вынужденные
    // шаги и средний h. Пусто при постоянном шаге.
    std::vector<double> ad_stats;

    // Snapshot of the request fields needed to reproduce the _config.csv
    // header on right-click export from the GUI. Filled by engine in
    // run_bif1d() before any CSV write; consumed by data_export::export_bif1d.
    data_export::Bif1DSnapshot snapshot;
    PrecisionOutput precision_output;
};

// 1D DFT — параметрическое дискретное преобразование Фурье. Для каждой точки свипа (параметр или
// IC, как в Bifurcation1D) считает decimated-траекторию writable_var, накладывает окно Ханна и
// находит nFreq косинус/синус коэффициентов (AkCOS/BkSIN) в диапазоне [freq_lo, freq_hi] через
// kernel DFT_custom (cudaLibrary.cuh). Порт bifurcation_DFT_1D на NVRTC-пайплайн: classical-ветка
// переиспользует тот же kernel_traj, что и Bifurcation1D (calculateDiscreteModelCUDA),
// continuation — bifurcation1dContinuationKernel как есть. Оба уже пишут сырую траекторию в
// d_data, DFT_custom просто второй проход по тем же данным.

struct Dft1DRequest {
    std::string krs_body;
    int amountOfX = 0;

    std::vector<double> initial_conditions;  // длина == amountOfX
    std::vector<double> base_values;         // все параметры системы

    // Sweep target — см. Bifurcation1DRequest.
    int  param_index    = 0;
    bool sweep_over_var = false;
    int  var_sweep_index = 0;
    // dt-свип: свипуется h вместо параметра/НУ (см. Bifurcation1DRequest).
    // Число сэмплов блока и окно пересчитываются под шаг каждой точки.
    bool sweep_over_h = false;
    // Log-сетка по ОСИ ПАРАМЕТРА (не путать с freq_log_scale — та по частоте).
    // Требует param_lo>0 и param_hi>0.
    bool log_scale = false;
    // Continuation — см. Bifurcation1DRequest. Как и там, требует
    // sweep_over_var = false (валидатор отказывает иначе).
    bool continuation = false;
    bool continuation_reverse = false;
    // Считать на CPU. Для continuation — реальный выбор устройства (GPU-ветка
    // там однопоточная); для классического свипа — счёт без GPU и сверка ядер.
    bool use_cpu = false;
    double param_lo = 0.0;
    double param_hi = 1.0;
    int n_pts = 1000;                        // разрешение по параметру (Resolution X)

    int writable_var = 0;                    // индекс X-переменной для DFT

    // Интегрирование — см. Bifurcation1DRequest.
    double h = 0.01;
    double transient_time = 0.0;
    double t_max = 0.0;
    int pre_scaller = 1;
    double max_value = 1.0e6;

    // DFT-специфика: число частот (Resolution Y) и диапазон частот.
    int    n_freq  = 200;
    double freq_lo = 0.0;
    double freq_hi = 10.0;
    // Лог-сетка по частоте (Y ось) — см. BifurcationDiagramConfig::log_scale.
    // Требует freq_lo>0 и freq_hi>0 (валидатор отказывает иначе).
    bool   freq_log_scale = false;

    // Оконная функция, применяемая к сэмплам перед DFT (см. cpu_build_window в
    // parametric_engine.cpp): 0=None (rectangular), 1=Hanning (default,
    // совпадает с активной строкой в hostLibrary.cu::bifurcation_DFT_1D),
    // 2=Hamming, 3=Blackman, 4=Blackman-Harris. Окно нормируется на единичное
    // среднее, поэтому абсолютная амплитуда спектра не зависит от выбора окна.
    int window_type = 1;

    // Если не пусто — engine пишет <path>_config.csv / _AkCOS.csv / _BkSIN.csv
    // (см. data_export::export_dft1d, формат совместим с hostLibrary.cu).
    std::string csv_output_path;

    // See Bifurcation1DRequest::cancel.
    std::shared_ptr<std::atomic<bool>> cancel;

    // See Bifurcation1DRequest::progress.
    std::shared_ptr<std::atomic<float>> progress;
};

struct Dft1DResult {
    bool ok = false;
    bool cancelled = false;
    std::string error;

    bool continuation_reverse = false;
    double param_lo = 0.0;
    double param_hi = 1.0;
    int n_pts  = 0;
    int n_freq = 0;
    double freq_lo = 0.0;
    double freq_hi = 0.0;

    // Row-major, param-major/freq-minor: ak_cos[pt*n_freq + f]. Совпадает с
    // layout'ом h_AkCOS/h_BkSIN в hostLibrary.cu (MATLAB-совместимость).
    std::vector<double> ak_cos;
    std::vector<double> bk_sin;

    // flags[i] — REGIME_*: -1 = fixed point, 0 = unbound, 1 = oscillation.
    // Та же семантика, что у checkerArray на входе DFT_custom (cudaLibrary.cu).
    std::vector<int> flags;

    // Snapshot for right-click GUI export — see Bifurcation1DResult::snapshot.
    data_export::Dft1DSnapshot snapshot;
    PrecisionOutput precision_output;
};

// LLE (Largest Lyapunov Exponent) 1D — свип параметра, λ(param).
// Алгоритм: Wolf/Benettin с малым возмущением. Реализован в NonLinAnal
// (cudaLibrary.cu:LLEKernelCUDA), engine подключает его через NVRTC и
// шаблон kernels/lle1d.template.cu.

struct LLE1DRequest {
    std::string krs_body;
    int amountOfX = 0;

    std::vector<double> initial_conditions;  // длина == amountOfX
    std::vector<double> base_values;         // все параметры системы (с a[0]=0)

    // Sweep target. По умолчанию param-свип (par_or_var=1):
    //   param_index — 1-based индекс в base_values.
    // При sweep_over_var=true (par_or_var=0) свип идёт по начальному условию:
    //   var_sweep_index — 0-based индекс в initial_conditions.
    bool sweep_over_var = false;
    int  var_sweep_index = 0;
    // dt-sweep: свипуется h вместо param/IC (взаимоисключающе с sweep_over_var).
    // Диапазон переиспользует param_lo/param_hi. transient_time/t_max/NT остаются
    // фиксированными -- число шагов пересчитывается на GPU из h per-thread.
    bool sweep_over_h = false;
    bool log_scale = false;  // требует param_lo>0 и param_hi>0
    int param_index = 0;                     // индекс в base_values (1-based)
    // Continuation: следующая точка параметра стартует с состояния предыдущей, а не со сброса на
    // initial_conditions. В отличие от Bifurcation1D переносится НЕ ТОЛЬКО траектория x[], но и
    // вектор возмущения («щуп»): он уже развёрнут вдоль направления максимального растяжения,
    // поэтому кривая λ(param) выходит глаже. Требует param-свипа (не IC и не dt).
    // continuation_reverse: false → forward (lo→hi), true → backward (hi→lo, для гистерезиса).
    // Реализация только CPU: свип последователен по построению и на GPU шёл бы в одном потоке.
    bool continuation = false;
    bool continuation_reverse = false;
    // Считать КЛАССИЧЕСКИЙ (не continuation) свип на CPU вместо GPU. GPU здесь
    // массово параллелен и быстрее — флаг нужен для счёта без GPU и для сверки
    // CPU-ядра с GPU. При continuation = true игнорируется (там всегда CPU).
    bool use_cpu = false;
    double param_lo = 0.0;
    double param_hi = 1.0;
    int n_pts = 500;

    // Интегрирование (как в bif1d).
    double h = 0.01;
    double transient_time = 0.0;
    double t_max = 100.0;

    // LLE-специфика: длина одного блока интегрирования между ренормализациями
    // в единицах времени (NT), и размер возмущения (eps).
    double NT  = 1.0;
    double eps = 1.0e-4;
    double vector_transient = 0.0;   // транзиент касательных векторов (время, кратно NT), 0 — нет

    // Защита от расхождения.
    double max_value = 1.0e6;

    // Адаптивный шаг (см. AdaptiveRequest): шаг выбирает регулятор по базовой траектории,
    // клоны делают тот же шаг; h не используется. Классика на GPU — ядро на точку; continuation
    // (GPU — ядро в одну нить) и CPU — ucuda_lyap_chain / ucuda_lyap_classic_range (run_lyap_ad_seq).
    AdaptiveRequest adaptive;

    // Опциональный CSV.
    std::string csv_output_path;

    // See Bifurcation1DRequest::cancel.
    std::shared_ptr<std::atomic<bool>> cancel;

    // See Bifurcation1DRequest::progress.
    std::shared_ptr<std::atomic<float>> progress;
};

struct LLE1DResult {
    bool ok = false;
    bool cancelled = false;
    std::string error;

    int n_pts = 0;
    // Снапшот свип-диапазона на момент Run — чтобы GUI рисовал точки именно по
    // тем X, для которых считалось. Иначе при правке param_lo/hi в панели
    // график «прыгает» до следующего Run.
    double param_lo = 0.0;
    double param_hi = 1.0;
    // Снапшот направления continuation (см. Bifurcation1DResult): при backward
    // точка k соответствует param_hi - (hi-lo)*k/(n-1), а не lo + ...
    bool   continuation_reverse = false;
    // lyapunov[i] — оценка λ для i-го значения параметра. Единственное спец-значение — NaN: точка
    // не посчиталась (kernel-флаги 999/-999 «сошёл с аттрактора» / «разошёлся за maxValue»
    // конвертируются в NaN сразу при readback в run_lle_1d) либо численная проблема. Сырые 999
    // наружу НЕ попадают: по типу это валидное λ, и потребитель, забывший сверить flags[], рисовал
    // выброс, тогда как NaN отсекается штатным !isfinite. Причину смотреть в flags[].
    std::vector<double> lyapunov;
    // flags[i] — REGIME_*: 1 = oscillation, 0 = unbound. FP отдельно не
    // детектируется (см. комментарий к regime_code выше), поэтому -1 здесь
    // не появляется.
    std::vector<int>    flags;
    // Адаптивный шаг: [i*4] — принятые, отвергнутые, вынужденные шаги, средний h.
    std::vector<double> ad_stats;

    // Snapshot for right-click GUI export — see Bifurcation1DResult::snapshot.
    data_export::LLE1DSnapshot snapshot;
    PrecisionOutput precision_output;
};

// LS (Lyapunov Spectrum) 1D — на каждую точку параметра N экспонент (по числу
// переменных). Алгоритм: Wolf/Benettin + Gram-Schmidt. Реализован в NonLinAnal
// (cudaLibrary.cu:LSKernelCUDA). Поля Request — копия LLE1DRequest (тот же
// набор управляющих параметров, eps и NT). Result — матрица nPts × amountOfX.

enum class LSPlane {
    Class, P, Pseudo, HypQ, HypQ1, Expansion, Speed,
    Below, Nonexp1, Nonexp4, Nonexp16, MinRate, Count
};

struct LS1DRequest {
    std::string krs_body;
    int amountOfX = 0;
    std::vector<double> initial_conditions;
    std::vector<double> base_values;
    // См. LLE1DRequest — те же поля sweep target'а.
    bool sweep_over_var = false;
    int  var_sweep_index = 0;
    bool sweep_over_h = false;  // см. LLE1DRequest::sweep_over_h
    // Continuation + выбор устройства — семантика полностью как в LLE1DRequest
    // (переносятся траектория и ВСЕ N векторов возмущения; только CPU).
    bool continuation = false;
    bool continuation_reverse = false;
    bool use_cpu = false;
    bool log_scale = false;     // требует param_lo>0 и param_hi>0
    int param_index = 0;
    double param_lo = 0.0;
    double param_hi = 1.0;
    int    n_pts = 500;
    double h = 0.01;
    double transient_time = 0.0;
    double t_max = 100.0;
    double NT  = 1.0;
    double eps = 1.0e-4;
    double vector_transient = 0.0;   // транзиент касательных векторов (время, кратно NT), 0 — нет
    double max_value = 1.0e6;
    AdaptiveRequest adaptive;   // см. LLE1DRequest::adaptive
    std::string csv_output_path;

    // See Bifurcation1DRequest::cancel.
    std::shared_ptr<std::atomic<bool>> cancel;

    // See Bifurcation1DRequest::progress.
    std::shared_ptr<std::atomic<float>> progress;
    bool classify = false;
    LyapClassOptions lc;
    std::string lc_axis;
};

struct LS1DResult {
    bool ok = false;
    bool cancelled = false;
    std::string error;

    int n_pts = 0;
    int n_exponents = 0;   // = amountOfX
    // Снапшот диапазона свипа на момент Run (см. LLE1DResult).
    double param_lo = 0.0;
    double param_hi = 1.0;
    // Снапшот направления continuation (см. LLE1DResult).
    bool   continuation_reverse = false;

    // spectrum[i][k] — k-я экспонента для i-й точки параметра. Длина внутреннего
    // вектора == n_exponents. Спец-значения 999 / -999 — kernel-флаги ошибки.
    std::vector<std::vector<double>> spectrum;
    // flags[i] — REGIME_* (общий на все экспоненты): 1 = oscillation,
    // 0 = unbound. FP отдельно не детектируется, см. regime_code.
    std::vector<int> flags;
    std::vector<double> ad_stats;   // адаптивный шаг: [i*4], см. LLE1DResult

    // Snapshot for right-click GUI export — see Bifurcation1DResult::snapshot.
    data_export::LS1DSnapshot snapshot;
    std::vector<double> classification;  // LSPlane-major, same cell order as the spectrum
    PrecisionOutput precision_output;
};

// LLE 2D — λ(p1, p2) на квадратной сетке n_pts × n_pts. Алгоритм тот же (LLEKernelCUDA): kernel
// принимает runtime-аргументы dimension=2, ranges[4] и indicesOfMutVars[2]. par_or_var
// (compile-time): 1 — оба свипа по параметрам, 0 — оба по начальным условиям, 2 — смешанный
// (ось 1 / X в kernel'е по IC, ось 2 / Y по param).
// Сетка квадратная — ограничение getValueByIdx: idx∈[0,n²), pointIdx_x = idx%n,
// pointIdx_y = idx/n. Разное разрешение по осям без правок NonLinAnal невозможно.
//
// Engine принимает любую комбинацию sweep_over_var/_2 без отдельного флага "mixed".
// Маппинг (user X/Y → kernel-ось 1/2):
//   - sweep_over_var == sweep_over_var_2 → par_or_var=0|1, оси один в один;
//   - var=true, var_2=false → par_or_var=2, оси один в один;
//   - var=false, var_2=true → par_or_var=2 + внутренний своп: indicesOfMutVars/ranges подаются в
//     kernel перевёрнуто (X↔Y), а полученный flat-массив транспонируется на хосте, так что наружу
//     result по-прежнему row-major idx=iy*n+ix в системе пользователя.

struct LLE2DRequest {
    std::string krs_body;
    int amountOfX = 0;
    std::vector<double> initial_conditions;
    std::vector<double> base_values;

    // Sweep target по обеим осям. По умолчанию оба по параметру (par_or_var=1).
    bool sweep_over_var  = false;  // ось X
    bool sweep_over_var_2 = false; // ось Y
    // dt-sweep для каждой оси (взаимоисключающе с sweep_over_var/_2 своей оси,
    // и обе оси одновременно = true не допускаются -- см. run_lle_2d). Диапазон
    // переиспользует param_lo/hi (_2). transient_time/t_max/NT фиксированы.
    bool sweep_over_h    = false;  // ось X свипует h
    bool sweep_over_h_2  = false;  // ось Y свипует h
    bool log_scale       = false;  // ось X: требует param_lo>0 и param_hi>0
    bool log_scale_2     = false;  // ось Y: требует param_lo_2>0 и param_hi_2>0
    // Индексы целей свипа. При sweep_over_var_*=true берётся var_sweep_index_*
    // (0-based в initial_conditions); иначе param_index_* (1-based в base_values).
    int  param_index      = 0;
    int  var_sweep_index  = 0;
    int  param_index_2    = 0;
    int  var_sweep_index_2 = 0;

    double param_lo   = 0.0;
    double param_hi   = 1.0;
    double param_lo_2 = 0.0;
    double param_hi_2 = 1.0;
    int    n_pts      = 200;     // одно значение — сетка квадратная

    // Интегрирование (как в LLE1D).
    double h              = 0.01;
    double transient_time = 0.0;
    double t_max          = 100.0;
    double NT             = 1.0;
    double eps            = 1.0e-4;
    double vector_transient = 0.0;   // транзиент касательных векторов (время, кратно NT), 0 — нет
    double max_value      = 1.0e6;

    // Адаптивный шаг (см. LLE1DRequest::adaptive); axis_kind — по осям X, Y запроса.
    AdaptiveRequest adaptive;

    std::string csv_output_path;

    // See Bifurcation1DRequest::cancel.
    std::shared_ptr<std::atomic<bool>> cancel;

    // See Bifurcation1DRequest::progress.
    std::shared_ptr<std::atomic<float>> progress;
};

struct LLE2DResult {
    bool ok = false;
    bool cancelled = false;
    std::string error;

    int n_pts = 0;                 // сторона сетки (всего n_pts² ячеек)
    // Снапшот диапазонов на момент Run (как у LLE1DResult).
    double param_lo   = 0.0;
    double param_hi   = 1.0;
    double param_lo_2 = 0.0;
    double param_hi_2 = 1.0;

    // values[iy*n_pts + ix] = λ для (p1(ix), p2(iy)). Размер n_pts² целиком,
    // включая ячейки, где kernel вернул спец-значение (999 — нет аттрактора,
    // -999 — разошлось, NaN/inf — численная проблема). Render отфильтрует.
    std::vector<double> values;
    std::vector<int>    flags;     // REGIME_*: 1=oscillation, 0=unbound (FP не детектируется)
    std::vector<double> ad_stats;  // адаптивный шаг: [cell*4], см. Bifurcation2DResult

    // Авто-нормализация для colormap'а: min/max по валидным значениям
    // (без 999/-999/nan/inf). Если валидных нет — обе 0.
    double min_val = 0.0;
    double max_val = 0.0;

    // Snapshot for right-click GUI export — see Bifurcation1DResult::snapshot.
    data_export::LLE2DSnapshot snapshot;
    PrecisionOutput precision_output;
};

// Bifurcation 2D — «период»(p1, p2) на квадратной сетке n_pts × n_pts. Порт bifurcation2D из
// hostLibrary.cu: три ядра на каждый чанк —
//   calculateDiscreteModelCUDA (dimension=2, par_or_var compile-time)
//   → peakFinderCUDA (пики амплитуд + межпиковые интервалы)
//   → dbscanCUDA (число кластеров = период системы в ячейке)
// par_or_var (compile-time): 1 — обе оси по параметрам, 0 — обе по начальным условиям,
// 2 — смешанный (ось 1 / X kernel по IC, ось 2 / Y по param). Маппинг sweep_over_var/_2 →
// par_or_var и логика свопа/транспонирования — та же, что у LLE-2D (см. LLE2DRequest выше).

struct Bifurcation2DRequest {
    std::string krs_body;
    int amountOfX = 0;
    std::vector<double> initial_conditions;
    std::vector<double> base_values;

    // Ось X (первая).
    bool sweep_over_var  = false;
    // dt-sweep для этой оси (взаимоисключающе с sweep_over_var своей оси; обе
    // оси = true одновременно не допускаются — см. run_bif2d). Диапазон —
    // param_lo/hi(_2). t_max/transient_time фиксированы.
    bool sweep_over_h    = false;
    bool log_scale       = false;   // требует param_lo>0 и param_hi>0
    int  var_sweep_index = 0;
    int  param_index     = 0;       // 1-based в base_values

    // Ось Y (вторая).
    bool sweep_over_var_2  = false;
    bool sweep_over_h_2    = false; // см. sweep_over_h
    bool log_scale_2       = false; // требует param_lo_2>0 и param_hi_2>0
    int  var_sweep_index_2 = 0;
    int  param_index_2     = 0;

    double param_lo   = 0.0;
    double param_hi   = 1.0;
    double param_lo_2 = 0.0;
    double param_hi_2 = 1.0;
    int    n_pts      = 200;        // квадратная сетка n_pts²

    int    writable_var   = 0;      // индекс переменной для peak-finding
    double h              = 0.01;
    double transient_time = 0.0;
    double t_max          = 100.0;
    int    pre_scaller    = 1;
    double max_value      = 1.0e6;

    // Plot every recorded iterate instead of only the peaks. A discrete map
    // wants each x_n: the peak filter would drop the lower branch of every
    // period-2 orbit, halve the period-doubling cascade and blank the
    // period-1 windows. Ignored by the continuation path.
    bool emit_all_samples = false;

    // DBSCAN-порог: радиус эпсилон для кластеризации пиков.
    // Тот же смысл, что eps в bifurcation2D NonLinAnal (hostLibrary.cu:912).
    double eps_dbscan = 0.1;

    // Множители осей признаков перед кластеризацией: X = значение пика, Y = межпиковый интервал
    // (см. dbscan в cudaLibrary.cu). Кластеризация идёт по евклидову расстоянию, поэтому множители
    // задают, какая из осей вообще влияет на период: mult_interval = 0 (дефолт configCUDA.h)
    // схлопывает Y и кластеризует ТОЛЬКО по амплитуде пиков. Дефолты совпадают с константами
    // configCUDA.h. Само облако точек видно в Feature diagram (ProjType::FeatureDiagram).
    double mult_peak     = (double)::mult_peak;
    double mult_interval = (double)::mult_interval;

    // Адаптивный шаг (см. AdaptiveRequest); axis_kind — по осям X, Y запроса.
    AdaptiveRequest adaptive;

    std::string csv_output_path;

    // See Bifurcation1DRequest::cancel.
    std::shared_ptr<std::atomic<bool>> cancel;

    // See Bifurcation1DRequest::progress.
    std::shared_ptr<std::atomic<float>> progress;
};

struct Bifurcation2DResult {
    bool ok = false;
    bool cancelled = false;
    std::string error;

    int n_pts = 0;                   // сторона сетки (всего n_pts² ячеек)
    double param_lo   = 0.0;
    double param_hi   = 1.0;
    double param_lo_2 = 0.0;
    double param_hi_2 = 1.0;

    // values[iy*n_pts + ix] = (double)dbscan_result — период (число кластеров пиков).
    // Спец-значения совпадают с REGIME_*: -1.0 = fixed point, 0.0 = unbound.
    // (Раньше комментарий приписывал -1 расхождению, а 0 — фикс. точке; коды
    // были ровно наоборот, и host заодно помечал unbound как валидную ячейку.)
    std::vector<double> values;
    // flags[] — СЫРОЙ выход dbscanCUDA: -1 = fixed point, 0 = unbound,
    // N > 0 = период. Нормализация — regime_code().
    std::vector<int>    flags;
    // Адаптивный шаг: [cell*4] — принятые, отвергнутые, вынужденные шаги, средний h.
    std::vector<double> ad_stats;

    // Авто-нормализация для colormap (без -1/nan).
    double min_val = 0.0;
    double max_val = 0.0;

    // Snapshot for right-click GUI export — see Bifurcation1DResult::snapshot.
    data_export::Bif2DSnapshot snapshot;
    PrecisionOutput precision_output;
};

// LS 2D — полный спектр N экспонент в каждой ячейке сетки n_pts × n_pts. Алгоритм тот же
// (LSKernelCUDA), kernel принимает runtime-аргументы dimension=2, ranges[4], indicesOfMutVars[2];
// par_or_var (compile-time) — три значения, как у LLE-2D. Отличие от LLE-2D: на ячейку kernel
// возвращает N экспонент, не одну — D2H копирует cur_limiter * N значений и распаковывает по
// плоскостям-экспонентам.

struct LS2DRequest {
    std::string krs_body;
    int amountOfX = 0;
    std::vector<double> initial_conditions;
    std::vector<double> base_values;

    bool sweep_over_var  = false;  // ось X
    bool sweep_over_var_2 = false; // ось Y
    // См. LLE2DRequest — dt-sweep для каждой оси, те же ограничения.
    bool sweep_over_h    = false;  // ось X свипует h
    bool sweep_over_h_2  = false;  // ось Y свипует h
    bool log_scale       = false;  // ось X: требует param_lo>0 и param_hi>0
    bool log_scale_2     = false;  // ось Y: требует param_lo_2>0 и param_hi_2>0
    int  param_index      = 0;
    int  var_sweep_index  = 0;
    int  param_index_2    = 0;
    int  var_sweep_index_2 = 0;

    double param_lo   = 0.0;
    double param_hi   = 1.0;
    double param_lo_2 = 0.0;
    double param_hi_2 = 1.0;
    int    n_pts      = 200;

    double h              = 0.01;
    double transient_time = 0.0;
    double t_max          = 100.0;
    double NT             = 1.0;
    double eps            = 1.0e-4;
    double vector_transient = 0.0;   // транзиент касательных векторов (время, кратно NT), 0 — нет
    double max_value      = 1.0e6;

    AdaptiveRequest adaptive;   // см. LLE2DRequest::adaptive

    std::string csv_output_path;

    // See Bifurcation1DRequest::cancel.
    std::shared_ptr<std::atomic<bool>> cancel;

    // See Bifurcation1DRequest::progress.
    std::shared_ptr<std::atomic<float>> progress;
    bool classify = false;
    LyapClassOptions lc;
    std::string lc_axis, lc_axis_y;
};

struct LS2DResult {
    bool ok = false;
    bool cancelled = false;
    std::string error;

    int n_pts       = 0;            // сторона сетки (всего n_pts² ячеек)
    int n_exponents = 0;            // == amountOfX
    double param_lo   = 0.0;
    double param_hi   = 1.0;
    double param_lo_2 = 0.0;
    double param_hi_2 = 1.0;

    // Layout: values[k * n_pts * n_pts + iy * n_pts + ix] = k-я экспонента в
    // ячейке (ix, iy). Группировка по экспонентам (не по ячейкам) — даёт
    // contiguous-плоскость на отрисовку HeatmapView: &values[k*n*n] передаётся
    // без копирования. Спец-значения 999/-999/NaN — как в LS1DResult.
    std::vector<double> values;
    // flags[iy*n + ix] — общий per-cell REGIME_* (1=oscillation, 0=unbound).
    std::vector<int>    flags;
    std::vector<double> ad_stats;   // адаптивный шаг: [cell*4], см. Bifurcation2DResult

    // Авто-нормализация per-plane (по валидным значениям, без 999/-999/nan).
    // Размер == n_exponents; если валидных нет — обе 0.
    std::vector<double> min_val;
    std::vector<double> max_val;

    // Snapshot for right-click GUI export — see Bifurcation1DResult::snapshot.
    data_export::LS2DSnapshot snapshot;
    std::vector<double> classification;  // LSPlane-major, same cell order as the spectrum
    PrecisionOutput precision_output;
};

// Basins of Attraction — карта классификации траекторий на сетке n_pts × n_pts начальных условий
// (axis_x_var, axis_y_var). На каждую ячейку считается флаг классификации (-1=FP / 0=Unbound /
// 1=Osc) через calculateDiscreteModelCUDA, avgPeak и avgInterval через avgPeakFinderCUDA (с
// множителями mult_avg_*) и cluster id через CUDA_dbscan (host-цикл из 3 kernel'ов).
// Свип ВСЕГДА по двум IC — par_or_var=0 жёстко зашит в шаблоне.

struct BasinsRequest {
    std::string krs_body;
    int amountOfX = 0;
    std::vector<double> initial_conditions;   // default IC для не-axis переменных
    std::vector<double> base_values;

    int axis_x_var = 0;       // 0-based индекс переменной по X
    int axis_y_var = 1;       // 0-based индекс по Y
    double axis_x_lo = -10.0, axis_x_hi = 10.0;
    double axis_y_lo = -10.0, axis_y_hi = 10.0;
    // ±log-сетка по оси (ucuda_node_value_symlog, порт легаси basinsOfAttraction_logAxes):
    // |x| лог-равномерно на [lo, hi] по обе стороны от нуля. Требует lo, hi > 0 и чётного n_pts >= 4.
    bool   axis_x_symlog = false;
    bool   axis_y_symlog = false;
    int    n_pts = 200;

    int    writable_var   = 0;
    double h              = 0.01;
    double t_max          = 1000.0;
    double transient_time = 10000.0;
    int    pre_scaller    = 1;
    double max_value      = 1.0e6;
    double eps_dbscan     = 0.5;

    // avgPeakFinderCUDA feature dispatch: какие фичи писать в outAvgPeaks/
    // AvgTimeOfPeaks (см. BF_* в configCUDA.h) + множители ПОСЛЕ фич для
    // подстройки масштаба DBSCAN. Дефолты дают pre-feature-selection поведение.
    int  feature1 = BF_FEATURE1_DEFAULT;
    int  feature2 = BF_FEATURE2_DEFAULT;
    numb mult1    = mult_avg_peak;
    numb mult2    = mult_avg_interval;

    // Адаптивный шаг (оси бассейна всегда НУ, axis_kind не читается).
    AdaptiveRequest adaptive;

    std::string csv_output_path;

    // See Bifurcation1DRequest::cancel.
    std::shared_ptr<std::atomic<bool>> cancel;

    // See Bifurcation1DRequest::progress. For basins the engine RESETS
    // `progress` to 0 between phases and bumps `progress_phase` (1 = sim,
    // 2 = cluster), so the GUI shows a per-phase 0..1 bar with a phase label.
    std::shared_ptr<std::atomic<float>> progress;
    std::shared_ptr<std::atomic<int>>   progress_phase;
};

struct BasinsResult {
    bool ok = false;
    bool cancelled = false;
    std::string error;

    int n_pts = 0;
    double axis_x_lo = 0.0, axis_x_hi = 0.0;
    double axis_y_lo = 0.0, axis_y_hi = 0.0;
    int axis_x_var = 0, axis_y_var = 1;
    bool axis_x_symlog = false, axis_y_symlog = false;   // как в BasinsRequest
    // Узлы осей НУ, посчитанные ядром (ucudaBasinsAxisNodes), по n_pts на ось: ровно те значения,
    // с которых стартовали ячейки. Пусто, если ядро их не отдало: тогда — basins_grid_value.
    std::vector<double> axis_x_nodes, axis_y_nodes;
    // Keep the worker's coordinates for the nested Phase run. Display nodes can lose low bits.
    std::vector<std::string> axis_x_text, axis_y_text;

    // Все four-поля размер n_pts² row-major (iy*n + ix):
    std::vector<int>    basin_idx;       // ≥1 = Osc cluster; ≤-1 = FP cluster; 0 = Unbound
    std::vector<double> avg_peaks;       // 999 = no peaks / unbound, NaN→999
    std::vector<double> avg_intervals;
    std::vector<int>    helpful_array;   // -1=FP, 0=Unbound, 1=Osc
    std::vector<double> ad_stats;        // адаптивный шаг: [cell*4], см. Bifurcation2DResult

    // Сводки для отрисовки.
    int    n_clusters = 0;               // max(basin_idx); min подсчитывается отдельно
    int    min_cluster_idx = 0;          // самый отрицательный (для FP cluster id)
    double avg_peaks_min     = 0.0, avg_peaks_max     = 0.0;
    double avg_intervals_min = 0.0, avg_intervals_max = 0.0;

    // Snapshot for right-click GUI export — see Bifurcation1DResult::snapshot.
    data_export::BasinsSnapshot snapshot;
    PrecisionOutput precision_output;
};

// Basins recluster — DBSCAN-only прогон поверх кэшированных фич (avg_peaks / avg_intervals /
// helpful_array из предыдущего run_basins). Используется кнопкой "Clustering" в GUI: меняешь
// eps_dbscan, не пересчитывая траекторно-feature часть (≈99% времени основного run_basins).
// DBSCAN считается на CPU, GPU и модуль бассейнов не нужны; krs_body + amountOfX только
// проверяются на непустоту (контракт прежней GPU-версии, которой нужен был кэш-ключ модуля).
struct BasinsReclusterRequest {
    std::string krs_body;
    int amountOfX = 0;
    int n_pts = 0;                        // total_cells = n_pts * n_pts
    double eps_dbscan = 0.5;
    std::vector<double> avg_peaks;        // size = n_pts²; mults уже применены
    std::vector<double> avg_intervals;    // size = n_pts²
    std::vector<int>    helpful_array;    // size = n_pts²; -1=FP, 0=Unbound, 1=Osc
    std::shared_ptr<std::atomic<bool>>  cancel;
    std::shared_ptr<std::atomic<float>> progress;
};

struct BasinsReclusterResult {
    bool ok = false;
    bool cancelled = false;
    std::string error;
    int n_pts = 0;
    std::vector<int> basin_idx;           // size = n_pts²
    int n_clusters = 0;
    int min_cluster_idx = 0;
};

// Fast Synchro — анализ возвратной синхронизации. Два режима:
//   mode 0 ("On Attractor") — интегрируем master trajectory, в каждой её точке запускаем cycle
//     synchro → ошибка per-point. Результат: массив точек (traj_x, traj_y) + sync_error длиной
//     nPts (после decimator'а).
//   mode 1 ("On Grid") — свип по двум IC (n_pts × n_pts), per-cell sync error, результат — 2D
//     heatmap.
// type_of_synch / error_estim / fs_error_trs — knobs из configCUDA.h, override'имые через NVRTC
// #define (поэтому PTX-кэш ключ включает их).

struct FastSyncRequest {
    std::string krs_body;
    int amountOfX = 0;
    std::vector<double> values;       // параметры системы (amountOfValues = values.size())

    int mode = 0;                     // 0 = On Attractor, 1 = On Grid

    // Общие параметры алгоритма.
    double h               = 0.01;
    int    iter_of_synchr  = 100;
    int    pre_scaller     = 1;
    double max_value       = 1e6;
    std::vector<double> k_forward;    // length = amountOfX
    std::vector<double> k_backward;   // length = amountOfX
    std::vector<double> ic_master;    // length = amountOfX
    std::vector<double> ic_slave;     // length = amountOfX

    // НУ второй системы — общий knob обоих режимов.
    // false (legacy) — ic_slave фиксированы на весь расчёт.
    // true           — вторая система стартует не из своих НУ, а от точки
    //                  первой (уже на аттракторе, после транзиента) со
    //                  случайным отступом в кубе [-ic_eps, +ic_eps] по каждой
    //                  координате:
    //                    mode 0 — от точки мастера в начале окна каждого потока;
    //                    mode 1 — от точки свипуемой стороны в каждой ячейке
    //                             (кто свипуемый, решает grid_swap_master_slave;
    //                             транзиент фиксированной стороны не считается).
    // ic_seed фиксирует последовательность: тот же seed — тот же результат
    // бит-в-бит, независимо от разбиения сетки на чанки.
    bool               ic_random_offset = false;
    double             ic_eps           = 1e-3;
    unsigned long long ic_seed          = 12345;

    // error_estim == 7 (Беннеттин): сколько первых циклов НЕ идёт в среднее.
    // Стартовый базис не совпадает с доминирующим направлением, и без отброса
    // это смещение вымывается из среднего лишь как O(1/m). ic_eps здесь —
    // величина возмущения клонов (ic_random_offset на оценщик 7 не влияет).
    int                gs_warmup        = 0;

    // mode == 0 (On Attractor):
    double t_max          = 100.0;
    double transient_time = 0.0;
    numb   window         = (numb)50.0;  // окно синхронизации (numb для ABI-consistency с kernel-аргументами)

    // mode == 1 (On Grid):
    int    axis_x_var = 0;
    int    axis_y_var = 1;
    double axis_x_lo = -10.0, axis_x_hi = 10.0;
    double axis_y_lo = -10.0, axis_y_hi = 10.0;
    int    n_pts = 200;
    // false (default) — grid перебирает НУ мастера, НУ слейва фикс.
    // true            — grid перебирает НУ слейва, НУ мастера фикс.
    bool   grid_swap_master_slave = false;
    // Транзиент слейва. Мастеру в этом режиме служит общее поле transient_time
    // (в режиме On Attractor оно же досаживает master-траекторию). Свипуемая
    // сетка сторона отрабатывает свой TT в каждой ячейке, фиксированная — из
    // своей единственной точки; кто есть кто, решает grid_swap_master_slave.
    double transient_time_slave = 0.0;

    // Runtime knobs (substituted via NVRTC #define перед include configCUDA.h).
    int    type_of_synch = 0;
    int    error_estim   = 2;
    double fs_error_trs  = 1e-12;
    // Переменная ошибки синхронизации для оценщиков 0..6: -1 — норма по всем
    // переменным, j >= 0 — только |Xm_j − Xs_j|. Не #define: __device__-переменная
    // g_fsErrVar модуля, смена не пересобирает модуль.
    int    err_var       = -1;
    // Метод (= вкладка):
    //   0 — PID_TRS: цикл вперёд-назад, диагональная связь K[i]·(Xm_i − Xs_i);
    //   1 — GN_observer: старт окна по одной наблюдаемой методом Гаусса–Ньютона
    //       (только mode 0; не используются ic_slave, k_*, type_of_synch, Андерсон, ПИД);
    //   2 — BFN_vecK: цикл PID_TRS, но связь одной наблюдаемой gn_obs вектором K:
    //       в i-е уравнение идёт K[i]·(Xm_o − Xs_o). Только unidirectional, без ПИД;
    //   3 — TRS_Riccati: цикл вперёд-назад по наблюдаемой gn_obs с коэффициентом из
    //       уравнения Риккати (rc_q, rc_p0, разностный якобиан gn_fd). Только mode 0,
    //       unidirectional, без ПИД и Андерсона; k_* не используются.
    int    method        = 0;
    int    gn_obs        = 0;      // наблюдаемая переменная (методы 1, 2, 3)
    int    gn_k          = 5;      // кандидатов из банка, 1..8
    int    gn_p          = 8;      // отсчётов в поиске по банку
    int    gn_iters      = 15;     // итераций Гаусса–Ньютона на кандидата
    double gn_bank_time  = 50.0;   // длина банка (после transient_time)
    double gn_fd         = 1e-7;   // относительный шаг разностного якобиана (методы 1, 3)
    double rc_q          = 1000.0; // TRS_Riccati: подкачка неуверенности Q (r = 1)
    double rc_p0         = 100.0;  // TRS_Riccati: стартовая P = P0·I
    double rc_p_turn     = 0.0;    // TRS_Riccati: подкачка на развороте P += rc_p_turn·I, 0 — выкл.
    // TRS_Riccati: якобиан шага из символьного df/dX (codegen_rhs_jacobian) вместо
    // разностей gn_fd. rc_jac_body — тело J[i*N + j] = ...; пусто — недоступно
    // (причина в rc_jac_error), тогда при rc_analytic_jac расчёт отказывает.
    bool        rc_analytic_jac = false;
    std::string rc_jac_body;
    std::string rc_jac_error;
    std::vector<double> gn_bank_ic;   // старт банка, length = amountOfX
    // Ускорение Андерсона для цикла вперёд-назад (тоже #define в NVRTC).
    // anderson_m — глубина истории 1..5, 0 = выключено. Движок сам выключает его
    // при bidirectional и при error_estim == 7. anderson_tau — смешивание
    // включается, только когда ||G(x) - x|| < tau. См. FsAnderson в fastsync.cuh.
    int    anderson_m    = 0;
    double anderson_beta = 1.0;
    double anderson_tau  = 1.0;
    // ПИД-связь: k_forward / k_backward — это Kp; при pid == true к ним добавляются
    // Ki (интеграл ошибки за проход) и Kd (производная ошибки по времени прохода).
    // Пустые векторы — нули. См. calculateDiscreteModelforFastSynchroPID.
    bool   pid = false;
    std::vector<double> ki_forward, ki_backward;   // length = amountOfX или пусто
    std::vector<double> kd_forward, kd_backward;

    // CSV вывод — пустая строка отключает запись.
    std::string csv_output_path;
    // var-names для шапки CSV (mode 0 attractor). Совпадает по длине с amountOfX.
    std::vector<std::string> var_names;

    // История ошибки одной точки (mode 0, методы 0, 2, 3): trace_point >= 0 — вместо
    // общего расчёта только окно этой точки, залитое из её состояния trace_x0
    // (FastSyncResult::traj_full прошлого расчёта), и ||Xm − Xs|| на каждом шаге каждого
    // прохода (FastSyncResult::trace). Окно мастера совпадает с окном общего расчёта
    // бит-в-бит: тот же шаг модели из того же состояния.
    int                 trace_point = -1;
    std::vector<double> trace_x0;     // length = amountOfX

    // Cancel + progress — мирорят Bifurcation*Request.
    std::shared_ptr<std::atomic<bool>>  cancel;
    std::shared_ptr<std::atomic<float>> progress;
};

// История ошибки синхронизации одной точки аттрактора (FastSyncRequest::trace_point).
struct FastSyncTrace {
    bool ok = false;
    std::string error;
    int    point  = -1;    // индекс точки в traj_full / sync_error
    int    method = 0;
    int    cycles = 0;     // iter_of_synchr
    int    lw     = 0;     // точек в окне
    double h      = 0.0;
    int    err_var = -1;   // -1 — норма по всем переменным
    std::vector<double> x0;    // состояние мастера в точке
    // err[(2m + dir) * lw + i] — ||Xm − Xs|| в точке i окна (время i*h) на проходе m,
    // dir 0 — вперёд (i = 0 → lw−1), 1 — назад (i = lw−1 → 0). NaN — не посчитано.
    std::vector<double> err;
    // Только TRS_Riccati: v[...] в той же раскладке — V = eᵀP⁻¹e по всем переменным
    // (ошибка в единицах неуверенности P, монотонна у фильтра Калмана). Иначе пусто.
    std::vector<double> v;
};

struct FastSyncResult {
    bool ok = false;
    bool cancelled = false;
    std::string error;
    int  mode = 0;

    // mode == 0: trajectory + per-point sync error.
    // traj_full — row-major n_pts_traj × amountOfX_traj (полный вектор X в
    // каждой decimated-точке). Позволяет GUI пересобирать (X, Y) проекции при
    // смене axis_*_var БЕЗ повторного запуска расчёта.
    int n_pts_traj = 0;
    int amountOfX_traj = 0;
    std::vector<double> traj_full;
    std::vector<double> sync_error;        // length = n_pts_traj
    // GN_TRS (method == 1): шагов схемы на окно (без поиска по банку).
    int method = 0;
    std::vector<double> gn_work;           // length = n_pts_traj

    // mode == 1: heatmap n_pts × n_pts row-major (iy*n + ix).
    int n_pts_grid = 0;
    double axis_x_lo = 0.0, axis_x_hi = 0.0;
    double axis_y_lo = 0.0, axis_y_hi = 0.0;
    int axis_x_var = 0, axis_y_var = 1;
    std::vector<double> heatmap;

    // mode == 1: сколько ячеек разлетелось (по maxValue либо по nan/inf) из
    // total_cells. Ячейка-диверг несёт в heatmap NaN, то есть в min/max не
    // попадает и рисуется тёмно-серым; счётчик нужен, чтобы пустая карта не
    // выглядела как «расчёт не пошёл».
    int diverged_cells = 0;
    int total_cells    = 0;

    // Min/max валидных значений sync_error/heatmap для autoscale colorbar.
    double min_val = 0.0;
    double max_val = 0.0;

    // Snapshot for right-click GUI export — see Bifurcation1DResult::snapshot.
    data_export::FastSyncSnapshot snapshot;

    // Ответ на запрос с trace_point >= 0 (остальные поля тогда пусты).
    FastSyncTrace trace;
    PrecisionOutput precision_output;
};

// ---------------------------------------------------------------------------
// Order — оценка порядка точности схемы (вкладка Order, kernels/order.template.cu).
//
// Оценщик — Эйткен/Ричардсон по ТРЁМ решениям одной задачи шагами h, h/2, h/4,
// сравниваемым на грубой сетке (прореживание 2 и 4):
//   E1 = max|y_h - y_h/2|,  E2 = max|y_h/2 - y_h/4|,  p = log2(E1/E2).
// Опорное решение не нужно: при y_h = y* + C h^p отношение равно ровно 2^p.
// Вариант «обе разности мерить против h/4» даёт log2(2^p + 1) — смещение
// +0.58 на p=1 и +0.32 на p=2, то есть ровно там, где схемы и исследуются.
//
// Одна и та же структура обслуживает все три диаграммы вкладки; различает их
// только выбор осей:
//   p(h)             — axis_x = H,   axis_y = None
//   p(параметр)      — axis_x = Value, axis_y = None
//   p(пар1, пар2)    — обе оси Value (или одна H — это тоже работает)

enum class OrderAxisKind {
    None  = 0,
    H     = 1,   // свип по шагу интегрирования
    Value = 2,   // свип по элементу a[]: index 0 = symmetry s, 1..M = параметры системы
};

struct OrderAxis {
    OrderAxisKind kind  = OrderAxisKind::None;
    int           index = 0;        // для kind == Value: индекс в a[]
    double        lo    = 1.0e-4;
    double        hi    = 1.0e-1;
    bool          log_scale = false;
    int           n_pts = 200;
};

struct OrderRequest {
    std::string krs_body;
    int amountOfX = 0;

    std::vector<double> initial_conditions;   // [amountOfX]
    std::vector<double> values;               // a[], values[0] = symmetry s

    OrderAxis axis_x;
    OrderAxis axis_y;                         // kind == None -> одномерная диаграмма

    double h       = 0.01;    // базовый шаг, когда ни одна ось не свипует h
    double t_max   = 10.0;

    // Подгонять h к t_max/N с целым N. Без этого число шагов = floor(t_max/h),
    // фактическое конечное время «плавает» от узла к узлу, и на кривую ошибки
    // садится паразитный вклад O(h) — он забивает всё, что имеет порядок > 1.
    bool snap_steps = true;

    // Сравнивать только в конечной точке, а не максимум по всей траектории.
    bool endpoint_only = false;

    double max_value = 1.0e6;

    // Эталонное решение: четвёртая копия траектории, которую ведёт ДРУГОЙ метод
    // (по умолчанию DOPRI78) с шагом h/ref_substeps, в локстепе с грубой копией.
    // Даёт E_ref = max|y_h - y_ref| — не ричардсоновскую оценку, а саму ошибку
    // метода на шаге h. Пустое тело или ref_substeps <= 0 выключают эталон
    // НА КОМПИЛЯЦИИ: ветки в ядре тогда нет вовсе (см. order.template.cu).
    std::string ref_krs_body;
    int         ref_substeps = 0;

    // Точность CPU-арифметики: 0 = double, 1 = double-double (~32 цифры),
    // 2 = quad-double (~62). Коды совпадают с kOrderPrec* из order_session.h.
    // Только для CPU-ветки: GPU-путь поле игнорирует, ядро собирается в
    // обычном numb. Нужно там, где схема высокого порядка упирается в полку
    // округления раньше, чем выходит на асимптотику.
    int cpu_prec = 0;

    // See Bifurcation1DRequest::cancel / ::progress.
    std::shared_ptr<std::atomic<bool>>  cancel;
    std::shared_ptr<std::atomic<float>> progress;
};

// Коды в OrderResult::status. p/E1/E2 пишутся ВСЕГДА, кроме Diverged: полка
// округления и потеря устойчивости — это посчитанные числа, и именно их
// провалы на диаграмме и есть искомый ответ. NaN здесь значит «не посчитано».
enum OrderStatus {
    ORDER_ST_OK          = 0,
    ORDER_ST_DIVERGED    = 1,   // nan/inf или |X| > max_value
    ORDER_ST_FLOOR       = 2,   // E2 утонуло в машинной точности решения
    ORDER_ST_NOCONTRACT  = 3,   // E2 >= E1, то есть p <= 0
};

struct OrderResult {
    bool ok = false;
    bool cancelled = false;
    std::string error;

    int n_pts_x = 0;
    int n_pts_y = 0;            // 1 для одномерной диаграммы

    // Фактические узлы сеток (уже с учётом lin/log) — по ним строятся оси.
    std::vector<double> axis_x_vals;
    std::vector<double> axis_y_vals;

    OrderAxis axis_x, axis_y;

    // Всё размера n_pts_x * n_pts_y, row-major (iy*n_pts_x + ix).
    std::vector<double> p;        // оценка порядка
    std::vector<double> e1;       // max|y_h - y_h/2|
    std::vector<double> e2;       // max|y_h/2 - y_h/4|
    std::vector<double> e_ref;    // max|y_h - y_ref|; всё NaN, если эталон не считался
    std::vector<double> h_eff;    // фактический шаг ячейки (после snap)
    std::vector<int>    status;

    int n_ok = 0, n_diverged = 0, n_floor = 0, n_nocontract = 0;

    // Диапазоны по ячейкам со status == OK — для autoscale осей/колорбара.
    // Ячейки floor/nocontract в них НЕ входят: иначе одна вылетевшая точка
    // растягивает шкалу так, что полка перестаёт читаться.
    double p_min = 0.0,  p_max = 0.0;
    double e1_min = 0.0, e1_max = 0.0;
    double eref_min = 0.0, eref_max = 0.0;
    PrecisionOutput precision_output;
};

// ---------------------------------------------------------------------------
// Performance — замер времени счёта (третья вкладка графика на Order).
//
// По той же одномерной сетке узлов, что и Order, но меряется НЕ ошибка, а
// время: на каждом узле запускается perfIntegrateKernel, который интегрирует
// одну траекторию шагом этого узла, repeats раз подряд. В зачёт идёт только
// сам запуск — cudaEvent стоят вплотную вокруг cuLaunchKernel, загрузки H2D
// сделаны до цикла, выгрузка D2H — после, компиляция модуля не входит в замер
// по определению (модуль общий с Order и к этому моменту уже готов).
//
// Ошибки E1/E2 для оси X берутся из ОТДЕЛЬНОГО, не засекаемого прогона
// orderEstimateKernel по той же сетке: на графике «время vs ошибка» это ровно
// та ошибка, ради которой заплачено измеренное время.
struct PerfRequest {
    std::string krs_body;
    int amountOfX = 0;

    std::vector<double> initial_conditions;   // [amountOfX]
    std::vector<double> values;               // a[], values[0] = symmetry s

    OrderAxis axis;           // всегда одномерная: H или Value

    double h       = 0.01;
    double t_max   = 10.0;
    bool   snap_steps    = true;
    bool   endpoint_only = false;
    double max_value = 1.0e6;

    int repeats  = 20;   // засекаемых запусков на узел
    int warmup   = 2;    // прогревочных запусков вне зачёта (первый тянет загрузку кода)
    int replicas = 1;    // одинаковых потоков в замеряемом запуске

    // Эталон для оси X (см. OrderRequest::ref_krs_body). На замер времени не
    // влияет никак: считается в том же не засекаемом order-проходе, что E1/E2.
    std::string ref_krs_body;
    int         ref_substeps = 0;

    // См. OrderRequest::cpu_prec. Здесь он меняет и ось времени: в расширенной
    // точности меряется стоимость программной арифметики, а не double.
    int cpu_prec = 0;

    // ---- «Точность — затраты» (этап 7 адаптивного шага) ----
    // Ошибка в конечной точке E(T) = max_i |y_i(T) - y*_i(T)| против эталона высокой
    // точности: DOP853 постоянным шагом на CPU в dd (1) или qd (2), число шагов удваивается,
    // пока два последних решения не сойдутся; 0 — без эталона. Считает order_session
    // (run_performance_any), движку поля не нужны.
    int         end_ref_prec = 0;
    std::string end_ref_body;             // КРС DOP853 для эталона
    double      rhs_per_step = 0;         // вычислений f на шаг схемы, 0 — неизвестно

    // Адаптивный шаг: узлы — tol, лог-сетка tol_lo..tol_hi из tol_n точек; rtol = tol,
    // atol_i = tol * (atol_i / rtol) исходных настроек. GPU — ядро endpoint_kernel_ad, CPU — тот же
    // драйвер в cl.exe-DLL (AdaptiveCpuModule); ошибки E1/E2/Eref здесь нет — только E(T).
    bool        adaptive = false;
    std::string ad_rhs, ad_emb, ad_ctrl_body;
    UcudaAdaptParams ad_params{};
    double      tol_lo = 1e-3, tol_hi = 1e-13;
    int         tol_n = 11;
    std::string ad_desc;                  // регулятор и допуски — в _config.csv экспорта (PerfResult::ad_desc)
    std::string setup_error;              // ошибка сборки запроса на стороне UI

    std::shared_ptr<std::atomic<bool>>  cancel;
    std::shared_ptr<std::atomic<float>> progress;
};

struct PerfResult {
    bool ok = false;
    bool cancelled = false;
    std::string error;

    int n_pts = 0;
    OrderAxis axis;
    std::vector<double> axis_vals;

    // Из order-прохода (та же раскладка, что в OrderResult, но всегда 1D).
    std::vector<double> e1, e2, e_ref, p, h_eff;
    std::vector<int>    status;

    // Время ОДНОГО запуска в микросекундах, по repeats замерам на узел.
    std::vector<double>    t_min, t_max, t_avg;
    std::vector<long long> n_steps;   // шагов в замеряемом запуске

    int repeats = 0, warmup = 0, replicas = 0;

    // Диапазоны по узлам, у которых есть и время, и конечная положительная
    // ошибка — по ним автоскейлится график «время vs ошибка».
    double e1_min = 0.0, e1_max = 0.0;
    double e2_min = 0.0, e2_max = 0.0;
    double eref_min = 0.0, eref_max = 0.0;
    double t_lo   = 0.0, t_hi   = 0.0;

    int n_ok = 0, n_diverged = 0, n_floor = 0, n_nocontract = 0;

    // ---- «Точность — затраты» ----
    bool adaptive = false;                // узлы — tol (axis_vals), а не h
    std::string ad_desc;                  // настройки шага этого прогона (PerfRequest::ad_desc)
    std::vector<std::vector<double>> y_end;   // y(T) узла, [n_pts][amountOfX]; пусто — нет
    std::vector<double> e_end;            // E(T) против эталона; пусто — эталона не было
    std::vector<double> n_rhs;            // вычислений f за запуск (NaN — неизвестно)
    std::vector<double> n_rej;            // отвергнутых попыток (адаптивный), иначе 0
    double    ref_err = 0.0;              // оценка ошибки эталона (разность N и 2N шагов)
    long long ref_steps = 0;              // шагов эталона
    int       ref_prec = 0;               // PerfRequest::end_ref_prec
    PrecisionOutput precision_output;
};

// ---------------------------------------------------------------------------
// Stability — область устойчивости схемы на двумерной задаче Дальквиста
// (см. stabilityRegionKernel в kernels/order.template.cu).
//
// Сетка всегда двумерная и всегда линейная: по X — sigma, по Y — omega, то
// есть вещественная и мнимая части собственных чисел тестовой матрицы. Сама
// матрица в каждом узле строится из (sigma, omega, k, r) так, чтобы спектр
// был ровно sigma +- i*omega, кладётся в a[] по индексам idx_* и прогоняется
// ОДИН шаг схемы от двух базисных векторов. Результат ячейки — rho =
// max|lambda| матрицы усиления; граница области там, где rho = 1.
//
// Тело КРС приходит то же самое, что на остальных расчётах вкладки, поэтому
// анализ работает для любой схемы из списка, включая кастомные. Система
// обязана быть именно двумерным линейным тестом (library/Dahlquist 2D):
// amountOfX != 2 движок отвергает.
struct StabilityRequest {
    std::string krs_body;
    int amountOfX = 0;                        // обязан быть 2

    std::vector<double> values;               // a[], values[0] = symmetry s

    // Куда в a[] класть элементы матрицы. Для library/Dahlquist 2D это 1..4,
    // но индексы явные: переименовать или переставить параметры системы
    // пользователю никто не запрещает.
    int idx_a = 1, idx_b = 2, idx_c = 3, idx_d = 4;

    double k = 1.0;    // коэффициент несимметричности; k = -1 запрещён
    double r = -1.0;   // отношение недиагоналей; обязан быть < 0, иначе c мнимое
    double h = 1.0;    // шаг, чей оператор перехода диагонализуется

    double sigma_lo = -4.1, sigma_hi = 0.1;
    double omega_lo = -2.75, omega_hi = 2.65;
    int    n_pts = 256;                       // ОБЩЕЕ на обе оси: карта n x n

    // Точность CPU-ветки, коды kOrderPrec* из order_session.h. GPU игнорирует.
    int cpu_prec = 0;

    std::shared_ptr<std::atomic<bool>>  cancel;
    std::shared_ptr<std::atomic<float>> progress;
};

enum StabilityStatus {
    STAB_ST_OK  = 0,
    STAB_ST_BAD = 1,   // матрица не построилась или шаг дал nan/inf
};

struct StabilityResult {
    bool ok = false;
    bool cancelled = false;
    std::string error;

    int n_pts_x = 0, n_pts_y = 0;
    std::vector<double> sigma_vals, omega_vals;
    double sigma_lo = 0.0, sigma_hi = 0.0, omega_lo = 0.0, omega_hi = 0.0;

    double k = 0.0, r = 0.0, h = 0.0;

    // Размера n_pts_x * n_pts_y, row-major (iy*n_pts_x + ix).
    std::vector<double> rho;
    std::vector<int>    status;

    // Относительная ошибка одного шага против точного оператора перехода:
    //   err = ||e^{hA} - R||_2 / ||e^{hA}||_2
    // (спектральная норма, см. stability_step_error). Размер и раскладка те же,
    // что у rho; непосчитанная ячейка — NaN, ячейка, где точная экспонента
    // ушла в ноль или бесконечность, — +inf. Области предпочтительности
    // (Fedoseev, Karimov, Legat, Butusov, Mathematics 10:4327, 2022) — это
    // ячейки с rho <= 1 и err <= tol. Допуск в результат НЕ входит: он
    // применяется при отрисовке, и его можно крутить без пересчёта.
    std::vector<double> err;

    int n_ok = 0, n_bad = 0;
    int n_stable = 0;                 // ячеек с rho <= 1
    double rho_min = 0.0, rho_max = 0.0;   // только по ячейкам со status OK
    double err_min = 0.0, err_max = 0.0;   // только по конечным err ячеек со status OK
    PrecisionOutput precision_output;
};

// ---------------------------------------------------------------------------
// Error(t) — ошибка схемы во временной области против референса (четвёртый
// расчёт вкладки Order, только CPU: траектория одна).
//
// Испытуемая схема идёт шагом h (после подгонки к t_max/N), референс — в
// локстепе подшагами: либо та же схема шагом h/2 (ref_krs_body пустое,
// ref_substeps = 2), либо другая схема шагом h/m. Поэтому сетки совпадают
// ТОЧНО в узлах t_k = k*h и интерполяция не нужна. Разность d_i(t_k) =
// x_h,i - x_ref,i сворачивается в норму L-inf (max_i |d_i|) или L2.
//
// Для референса h/2 и известного порядка p добавляется оценка Ричардсона
// ошибки самой x_h: |x_h - x_h/2| * 2^p / (2^p - 1).
constexpr int kErrTimeNormInf = 0;
constexpr int kErrTimeNormL2  = 1;

struct ErrTimeRequest {
    std::string krs_body;
    int amountOfX = 0;
    std::vector<double> initial_conditions;   // [amountOfX]
    std::vector<double> values;               // a[], values[0] = symmetry s

    double h = 0.01, t_max = 10.0;
    bool   snap_steps = true;
    double max_value = 1.0e6;
    int    cpu_prec = 0;                      // kOrderPrec*

    // Пустое тело — та же схема шагом h/ref_substeps (для h/2 подшагов два).
    std::string ref_krs_body;
    int         ref_substeps = 2;
    bool        ref_is_half = true;           // референс = та же схема, h/2
    int         order_p = 0;                  // для Ричардсона; 0 — не считать
    int         norm = kErrTimeNormInf;
    // Сколько точек отдавать на график. Узлов больше — точки сворачиваются в
    // корзины по максимуму (огибающая не теряет пиков); max и RMS считаются
    // по ВСЕМ узлам, не по корзинам.
    int         max_points = 20000;

    std::shared_ptr<std::atomic<bool>>  cancel;
    std::shared_ptr<std::atomic<float>> progress;
};

struct ErrTimeResult {
    bool ok = false;
    bool cancelled = false;
    std::string error;

    bool   ref_is_half = true;
    int    order_p = 0;
    int    norm = kErrTimeNormInf;
    int    ref_substeps = 2;
    double h_eff = 0.0;
    long long n_steps = 0;                    // узлов сравнения (шагов h)
    int    stride = 1;                        // узлов в одной точке графика

    // Точки графика: t — конец корзины, значения — максимум по корзине.
    std::vector<double> t;
    std::vector<double> e_norm;               // ||x_h - x_ref||
    std::vector<double> e_rich;               // оценка Ричардсона; пусто — не считалась
    std::vector<std::vector<double>> e_var;   // [amountOfX][точки] |d_i|

    // Итог по всем узлам (0 < t <= t_end).
    double max_norm = 0.0, t_at_max = 0.0, rms_norm = 0.0;
    double max_rich = 0.0, rms_rich = 0.0;
    std::vector<double> max_var, rms_var;

    bool   diverged = false;                  // траектория улетела; данные до t_end
    double t_end = 0.0;
    PrecisionOutput precision_output;
};

// Ячейка области предпочтительности: посчитана, устойчива (rho <= 1) и
// ошибка шага не больше допуска. Одно определение на карту, счётчик и экспорт.
inline bool stability_cell_preferred(const StabilityResult& res, size_t i, double tol) {
    if (i >= res.rho.size() || i >= res.err.size()) return false;
    if (i < res.status.size() && res.status[i] != STAB_ST_OK) return false;
    return res.rho[i] <= 1.0 && res.err[i] <= tol;   // NaN даёт false в обоих
}
inline int stability_count_preferred(const StabilityResult& res, double tol) {
    int n = 0;
    for (size_t i = 0; i < res.rho.size(); ++i)
        if (stability_cell_preferred(res, i, tol)) ++n;
    return n;
}

// ---------------------------------------------------------------------------
// Network — сеть связанных осцилляторов (см. kernels/network.template.cu).
//
// Топология приходит УЖЕ развёрнутой в CSR по узлу-приёмнику: движок графов не
// знает, он получает дуги. Двунаправленное ребро — две дуги, вес каждой уже
// умножен на глобальный множитель связи.
//
// Параметры у каждого узла свои: values[i * amountOfValues + k]. Тело связи —
// готовый C-код из codegen_coupling (набор case-веток switch по номеру закона),
// ровно как krs_body — готовый код шага.

// Потолок числа узлов: сеть считается одним блоком, узел = поток, и состояние
// всей сети держится в shared. Больше — это уже другой раскладкой ядра.
constexpr int kMaxNetworkNodes = 256;

struct NetworkRequest {
    std::string krs_body;
    std::string coupling_body;      // case-ветки switch(law); пусто = сеть без связи
    int amountOfX = 0;              // размерность ОДНОГО узла
    int n_nodes   = 0;

    std::vector<double> values;     // [n_nodes * amountOfValues], a[0] = symmetry s
    int amountOfValues = 0;
    std::vector<double> initial_conditions;  // [n_nodes * amountOfX]

    // CSR по приёмнику: edge_start[n_nodes+1], остальное [n_arcs].
    std::vector<int>    edge_start;
    std::vector<int>    edge_src;
    std::vector<double> edge_w;
    std::vector<int>    edge_law;

    double h = 0.01;
    double t_max = 100.0;
    double transient = 0.0;
    int    pre_scaller = 1;         // писать каждую pre_scaller-ю точку
    int    max_points = 20000;      // потолок точек по времени; движок поднимет
                                    // pre_scaller, если при заданном не влезает
    double max_value = 1.0e6;

    // Optional chunk cap for reproducibility tests / headless runs. 0 keeps the
    // existing automatic TDR budget; a positive value can only shorten it.
    long long steps_per_launch = 0;
    // CUDA event timing around kernel launches only; opt-in, no events by default.
    bool measure_gpu_time = false;

    // See Bifurcation1DRequest::cancel / ::progress.
    std::shared_ptr<std::atomic<bool>>  cancel;
    std::shared_ptr<std::atomic<float>> progress;
};

// Статусы узла; совпадают с NET_* в шаблоне ядра.
enum NetworkNodeStatus {
    NET_ST_OK       = 0,
    NET_ST_DIVERGED = 1,
};

struct NetworkResult {
    bool ok = false;
    bool cancelled = false;
    std::string error;

    int n_nodes = 0, n_vars = 0, n_points = 0;
    double h = 0.0;
    double t0 = 0.0;                // время первой записанной точки
    double dt = 0.0;                // шаг по времени между точками = h * pre_scaller
    int pre_scaller = 1;            // ФАКТИЧЕСКИЙ (движок мог поднять под max_points)

    // [point][node][var], плоско: data[(p * n_nodes + i) * n_vars + k].
    // Точки после разлёта — NaN: расчёт сети останавливается целиком, как
    // только разлетелся хоть один узел.
    std::vector<double> data;
    std::vector<int>    status;     // [n_nodes], NetworkNodeStatus
    int n_diverged = 0;

    double gpu_ms = 0.0;            // sum of kernel event intervals (when requested)
    int launch_count = 0;

    // Диапазоны по переменной, по КОНЕЧНЫМ значениям — для автоскейла кривых
    // и раскраски графа.
    std::vector<double> vmin, vmax;
    PrecisionOutput precision_output;
};

// Signal metrics — числовые характеристики записанного сигнала writable_var на
// каждой точке свипа (1D-отрезок или 2D-сетка), вкладка Parametric -> Metrics.
// Ядро calculateDiscreteModelMetricsCUDA (kernels/signal_metrics.template.cu)
// интегрирует и считает всё на лету, траекторию не хранит.
//
// Номер метрики = строка выходного буфера ядра: порядок обязан совпадать с
// SIGM_* в signal_metrics.template.cu.
enum SignalMetric : int {
    SIGM_MAX = 0,            // максимум сигнала на окне записи
    SIGM_MIN,                // минимум
    SIGM_RANGE,              // max - min
    SIGM_MEAN,               // среднее
    SIGM_MEAN_FREQ,          // средняя частота: mean(1/T_i) по межпиковым интервалам
    SIGM_MEDIAN_FREQ,        // медианная частота: 1/median(T_i)
    SIGM_VARIANCE,         // var(y) = Hjorth activity
    SIGM_HJORTH_MOBILITY,    // sqrt(var(y')/var(y)), рад/время
    SIGM_HJORTH_COMPLEXITY,  // mobility(y')/mobility(y)
    // Межпиковые интервалы T_i (те же, что у частот). Номера — в конец, чтобы
    // не сдвинуть сохранённые win.metric / metric_mask.
    SIGM_INT_MAX,            // max(T_i)
    SIGM_INT_MIN,            // min(T_i)
    SIGM_INT_RANGE,          // max(T_i) - min(T_i)
    SIGM_INT_MEAN,           // mean(T_i)
    SIGM_VOLUME,             // prod_i (max x_i - min x_i) по всем переменным состояния
    SIGM_COUNT
};
// Порядок показа (табы, CSV): номера метрик — это раскладка буфера ядра, а не
// порядок, в котором их удобно читать.
constexpr int kSignalMetricDisplayOrder[SIGM_COUNT] = {
    SIGM_MAX, SIGM_MIN, SIGM_RANGE, SIGM_MEAN, SIGM_VOLUME,
    SIGM_INT_MAX, SIGM_INT_MIN, SIGM_INT_RANGE, SIGM_INT_MEAN,
    SIGM_MEAN_FREQ, SIGM_MEDIAN_FREQ,
    SIGM_VARIANCE, SIGM_HJORTH_MOBILITY, SIGM_HJORTH_COMPLEXITY,
};
constexpr int kSignalMetricAllMask = (1 << SIGM_COUNT) - 1;

// Короткое имя для таба/легенды и подпись оси (с единицами). Для отображений,
// где время — это номер итерации (дискретные отображения), единицы те же по смыслу.
inline const char* signal_metric_name(int m) {
    switch (m) {
        case SIGM_MAX:               return "Max";
        case SIGM_MIN:               return "Min";
        case SIGM_RANGE:             return "Max - Min";
        case SIGM_MEAN:              return "Mean";
        case SIGM_MEAN_FREQ:         return "Mean freq";
        case SIGM_MEDIAN_FREQ:       return "Median freq";
        case SIGM_VARIANCE:   return "Variance";
        case SIGM_HJORTH_MOBILITY:   return "Mobility";
        case SIGM_HJORTH_COMPLEXITY: return "Complexity";
        case SIGM_INT_MAX:           return "Int. max";
        case SIGM_INT_MIN:           return "Int. min";
        case SIGM_INT_RANGE:         return "Int. max - min";
        case SIGM_INT_MEAN:          return "Int. mean";
        case SIGM_VOLUME:            return "Volume";
        default:                     return "?";
    }
}

inline const char* signal_metric_axis_label(int m) {
    switch (m) {
        case SIGM_MAX:               return "max(x)";
        case SIGM_MIN:               return "min(x)";
        case SIGM_RANGE:             return "max(x) - min(x)";
        case SIGM_MEAN:              return "mean(x)";
        case SIGM_MEAN_FREQ:         return "mean freq, 1/t";
        case SIGM_MEDIAN_FREQ:       return "median freq, 1/t";
        case SIGM_VARIANCE:   return "variance = var(x)";
        case SIGM_HJORTH_MOBILITY:   return "Hjorth mobility, rad/t";
        case SIGM_HJORTH_COMPLEXITY: return "Hjorth complexity";
        case SIGM_INT_MAX:           return "max(T), t";
        case SIGM_INT_MIN:           return "min(T), t";
        case SIGM_INT_RANGE:         return "max(T) - min(T), t";
        case SIGM_INT_MEAN:          return "mean(T), t";
        case SIGM_VOLUME:            return "volume = prod(max x_i - min x_i)";
        default:                     return "";
    }
}

struct SignalMetricsRequest {
    std::string krs_body;
    int amountOfX = 0;

    std::vector<double> initial_conditions;  // длина == amountOfX
    std::vector<double> base_values;         // все параметры системы (с a[0])

    // 1 — отрезок по оси X (n_pts точек), 2 — квадратная сетка n_pts × n_pts.
    int dimension = 1;

    // Ось X — см. Bifurcation1DRequest.
    int  param_index     = 0;
    bool sweep_over_var  = false;
    int  var_sweep_index = 0;
    bool sweep_over_h    = false;
    bool log_scale       = false;
    double param_lo = 0.0;
    double param_hi = 1.0;
    // Ось Y (только dimension == 2) — см. Bifurcation2DRequest.
    int  param_index_2     = 0;
    bool sweep_over_var_2  = false;
    int  var_sweep_index_2 = 0;
    bool sweep_over_h_2    = false;
    bool log_scale_2       = false;
    double param_lo_2 = 0.0;
    double param_hi_2 = 1.0;
    int n_pts = 500;

    // Continuation (только 1D, свип по параметру или h): точка стартует с
    // конечного x[] предыдущей; reverse — обход hi -> lo (гистерезис).
    bool continuation = false;
    bool continuation_reverse = false;
    // Считать на CPU (только 1D). Для continuation это реальный выбор: GPU-ветка
    // там однопоточная, и ядро процессора на цепочке быстрее.
    bool use_cpu = false;

    int writable_var = 0;                    // -1 = x0 + pi*x1 + e*x2, как у БД

    double h = 0.01;
    double transient_time = 0.0;
    double t_max = 0.0;
    int pre_scaller = 1;
    double max_value = 1.0e6;

    // Биты SignalMetric. Считаются всегда все (суммы почти бесплатны), маска
    // решает, что отдать наружу и нужен ли буфер интервалов под медиану —
    // единственную метрику, которой мало потоковых сумм.
    int metric_mask = kSignalMetricAllMask;

    // Адаптивный шаг (см. AdaptiveRequest): равномерная сетка или узлы шага (raw_nodes;
    // средние по времени, экстремумы и пики — интерполяцией между узлами, см.
    // metrics_adaptive_part.cu); Хьорт при нём не считается (NaN).
    AdaptiveRequest adaptive;
    // min/max по интерполированным экстремумам и при постоянном шаге (при
    // адаптивном — всегда).
    bool minmax_interp = false;

    // Если не пусто — <path>_config.csv + <path>_<metric>.csv на каждую метрику.
    std::string csv_output_path;

    std::shared_ptr<std::atomic<bool>>  cancel;
    std::shared_ptr<std::atomic<float>> progress;
};

struct SignalMetricsResult {
    bool ok = false;
    bool cancelled = false;
    std::string error;

    int dimension = 1;
    int n_pts = 0;
    // Снапшот диапазонов на момент Run — X/Y точек считаются по ним, а не по
    // полям GUI (иначе график «прыгает» при правке до следующего Run).
    double param_lo   = 0.0;
    double param_hi   = 1.0;
    double param_lo_2 = 0.0;
    double param_hi_2 = 1.0;
    bool   log_scale   = false;
    bool   log_scale_2 = false;
    int    metric_mask = 0;
    // Снапшот continuation: точка k лежит в ucuda_node_value_cont(k, reverse).
    bool   continuation = false;
    bool   continuation_reverse = false;

    // values[m] — метрика m: n_pts значений (1D) или n_pts² (2D, [iy*n_pts + ix]).
    // Пусто, если бит m не стоял в маске. NaN — «не измерить» (см. ядро).
    std::vector<double> values[SIGM_COUNT];
    // REGIME_*: 1 = oscillation, -1 = fixed point, 0 = unbound.
    std::vector<int> flags;
    // Адаптивный шаг: [cell*4] — принятые, отвергнутые, вынужденные шаги, средний h.
    std::vector<double> ad_stats;
    // Автошкала по конечным значениям каждой метрики (обе 0, если таких нет).
    double min_val[SIGM_COUNT] = {};
    double max_val[SIGM_COUNT] = {};
    PrecisionOutput precision_output;
};

// --- Оценка времени счёта траекторий (см. time_estimate.h) ---------------------------------
// Цена шага — взвешенное число арифметических инструкций типа numb в PTX тела КРС (IEEE-деление
// и корень ~8, остальное по 1). Медленные ветви libm (редукция больших аргументов sin/cos) живут
// в отдельных .func и в счёт не входят.
struct KrsStepCost {
    double ops   = 0.0;    // на один вызов шага
    bool   loops = false;  // есть цикл (Ньютон неявных схем, итерации CD FP): посчитан один проход
};

// Калибровка карты: два калибровочных шага (Эйлер и RK4 Лоренца) в цикле, повторяющем
// loopCalculateDiscreteModel_int, блоки по варпу, на двух загрузках SM. Модель времени:
//   steps * max(w * ns_thr * (ops + c0_thr), ns_lat * (ops + c0_lat)), w — варпов на SM;
// c0 — постоянная добавка шага (цикл, shared, запись траектории) в тех же операциях.
struct GpuCalibration {
    std::string device;
    int    sm_count   = 0;
    int    numb_bytes = 0;     // калибровка float и double — разные числа
    double calib_ops  = 0.0;   // цена калибровочного RK4 (для справки)
    double ns_thr = 0.0;       // нс на операцию на варп при насыщенном SM (32 варпа)
    double c0_thr = 0.0;
    double ns_lat = 0.0;       // нс на операцию, когда в SM один варп (латентность цепочки)
    double c0_lat = 0.0;
    // Во сколько раз настоящие ядра свипов медленнее калибровочного на ту же операцию (регистры,
    // занятость, запись траектории в большой массив). Стартовое значение замерено на RTX 2060
    // (Basins / LLE, Лоренц, Euler..DOPRI78: 1.2-1.6), дальше уточняется по завершённым
    // расчётам (TrajTimeEstimator::learn).
    double kernel_factor = 1.3;
};
