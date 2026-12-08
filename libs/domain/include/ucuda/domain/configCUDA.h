#pragma once
// math_constants.h нужен только за CUDART_*-макросами, а их в проекте не
// использует никто, поэтому подключаем его лишь там, где он заведомо доступен
// без лишних ключей — в offline-сборке nvcc. Двум другим потребителям этого
// заголовка он ломал бы жизнь:
//   NVRTC        — требует -I CUDA_PATH\include; параметрический движок такую
//                  опцию подаёт, а фазовый портрет (nvrtc_engine.cpp) собирает
//                  исходник вообще без -I;
//   голый cl.exe — так собирается DLL пользовательской КРС (krs_cpu.cpp),
//                  и тащить туда CUDA-пути ради неиспользуемых макросов незачем.
// Обе стороны получают из этого файла numb, pi, AMOUNTOFX и ucmplx — то есть
// одинаковую среду для тела схемы.
#if defined(__CUDACC__) && !defined(__CUDACC_RTC__)
#include <math_constants.h>
#endif

// numb переопределяется макросом ДО include — тем же приёмом, что AMOUNTOFX
// ниже. Так CPU-ветка вкладки Order собирает то же тело КРС в double-double
// (kernels/ucuda_hp.h): в обычном double ричардсоновская разность E1 = |y_h -
// y_h/2| садится на полку округления раньше, чем схема выходит на асимптотику.
#ifdef UCUDA_NUMB_TYPE
typedef UCUDA_NUMB_TYPE numb;
#else
typedef double numb;
#endif

// AMOUNTOFX оборачивается в #ifndef, чтобы NVRTC-вызывающие проекты могли
// переопределить размерность системы через #define AMOUNTOFX N перед include.
// Обычная nvcc-сборка ничего не определяет — поведение прежнее.
#ifndef AMOUNTOFX
constexpr int AMOUNTOFX = 3;
#endif
constexpr int CHECK_INTERVAL = 100;

// REGIME CODES — единая индикация режима траектории для ВСЕХ расчётов
//   -1 — fixed point (схлопнулась в неподвижную точку, |Δx| < eps_fixed_point)
//    0 — unbound     (nan/inf или |x| > maxValue)
//    1 — oscillation (нормальный колебательный режим)
//   -2 — cancelled   (точку прервал Stop: данных нет; по Stop диаграмма показывает
//                     посчитанное, а такие точки — пустыми)
// Источник — loopCalculateDiscreteModel_int; коды живут в maxValueCheckerArray /
// helpfulArray / *Result::flags. Там, где flags[] хранит СЫРОЙ выход
// peakFinder / DBSCAN, N > 0 — это число пиков (период), т.е. OSCILLATION;
// нормализация — regime_code() в parametric_engine.h.
constexpr int REGIME_FIXED_POINT = -1;
constexpr int REGIME_UNBOUND     =  0;
constexpr int REGIME_OSCILLATION =  1;
constexpr int REGIME_CANCELLED   = -2;
// Значение-заглушка прерванной точки там, где ядро пишет число, а не код режима
// (LLE/LS, DFT, метрики): рядом с 999 = «разошлось». Хост превращает её в NaN.
constexpr int UCUDA_CANCELLED_VALUE = 998;

// Calculate peaks
// 1 -- Yes;
// 0 -- No
// Здесь и ниже (все knobs, настраиваемые из GUI/Settings) — #ifndef, чтобы
// NVRTC-сборка могла переопределить через #define перед include configCUDA.h.
// Обычная nvcc-сборка (Debug / legacy main_NonLinAnal.cu) ничего не определяет
// и получает прежние дефолты.
#ifndef doCalculatePeaks
constexpr bool doCalculatePeaks = 1;
#endif

// --- Parabolic interpolation of Peaks and InterPeaks
// 1 -- Yes
// 0 -- No
#ifndef doInterpolatePeaks
constexpr bool doInterpolatePeaks = 1;
#endif

// CHOOSE CLASSICAL OR CONTINUATION BIFURCATION DIAGRAM
// 1 -- yes; 
// 0 -- no (only for 1D bifurcation and DFT diagram)
constexpr bool continuation_bif1D = 0;

// CHOOSE PARAMETER OR VARIABLE ANALYSIS
// 2 -- variable and parameter analysis (first variable, second parameter)
// 1 -- parameter analysis;
// 0 -- variable analysis
// Обёрнуто в #ifndef, чтобы NVRTC-template мог переопределить через #define.
#ifndef par_or_var
constexpr int par_or_var = 1;
#endif

// FAST SYNCHRO knobs (NVRTC-overridable)
// Wrapped в #ifndef чтобы NVRTC-template мог переопределить через #define
// перед #include "ucuda/domain/configCUDA.h" — даём GUI настраивать per-run. Без override
// (Debug / legacy main_NonLinAnal.cu) — старые дефолты.
#ifndef type_of_synch
// 0 = unidirectional synchro; 1 = bidirectional synchro
constexpr int type_of_synch = 0;
#endif
#ifndef error_estim
// 0 = RMS of ||e|| over the last synchro window; 1 = #iters to reach FS_error_trs;
// 2 = ||e|| at the last point of the last forward pass;
// 4 = err_stop / err_start, 5 = log10(err_stop / err_start), где err_start и
//     err_stop — ||e|| в стартовой точке окна до и после iterOfSynchr проходов
//     вперёд-назад. Только в этих двух вариантах последний обратный проход идёт
//     в зачёт: он и возвращает slave в стартовую точку;
// 6 = то же, что 5, но делённое на iterOfSynchr — скорость ЗА ЦИКЛ (log10(ratio)
//     растёт как m*log10 ρ, сравнима с линеаризацией только после деления);
// 7 = log10 ρ за цикл по схеме Беннеттина: AMOUNTOFX клонов на eps от мастера,
//     Грам-Шмидт и ренормировка после каждого цикла. Даёт спектральный радиус
//     оператора цикла напрямую, без крапа и без насыщения. Только unidirectional.
// ||e|| здесь — евклидова норма по переменным, sqrt(sum_j (Xm_j - Xs_j)^2), БЕЗ
// деления на их количество (то есть норма, а не среднеквадратичное по
// переменным). Единственное усреднение — по времени и только в варианте 0.
constexpr int error_estim = 2;
#endif
#ifndef FS_error_trs
constexpr numb FS_error_trs = 1e-12;
#endif
// Ускорение Андерсона для цикла вперёд-назад (только unidirectional, оценщики 0..6).
// Цикл — отображение G: Xs(t0) -> Xs(t0), мастер — его неподвижная точка; обычный FS —
// итерация x <- G(x). Андерсон смешивает последние m значений G по малой задаче
// наименьших квадратов. Здесь только флаг: 0 = выключено (прежнее поведение
// бит-в-бит), 1 = код ускорения собран. Глубина m, множитель β и порог τ — не
// #define, а __device__-переменные g_fsAa* (fastsync.cuh): движок пишет их перед
// запуском, и смена этих чисел не пересобирает модуль.
#ifndef FS_anderson
constexpr int FS_anderson = 0;
#endif
// ПИД-связь слейва с мастером (fastsync.cuh, calculateDiscreteModelforFastSynchroPID):
// 0 = обычная П-связь (прежнее поведение бит-в-бит), 1 = собран код И и Д.
// Ki и Kd лежат в буферах K за Kp: [Kp | Ki | Kd], их смена модуль не пересобирает.
#ifndef FS_pid
constexpr int FS_pid = 0;
#endif

// CALCULATE ADDITIONALLY MEAN AND MEDIAN FREQUENCY?
// 1 -- yes; 
// 0 -- no (only for 1D bifurcation diagram)
constexpr bool calculate_mean_med_freq = 0; 

// CALCULATE ADDITIONALLY MEAN AND VARIANCE OF CHOOSEN VARIABLE?
// 1 -- yes; 
// 0 -- no (only for 1D bifurcation diagram)
constexpr bool calculate_mean_and_variance = 0; 

// CALCULATE GLOBAL PEAK VALUE?
// 1 -- yes; 
// 0 -- no (only for 2D bifurcation diagram)
constexpr bool calculate_global_peak = 0;

// THRESHOLDs FOR ESTIMATION
// Все пять настраиваются из GUI (Settings) — см. #ifndef-комментарий выше.
#ifndef eps_fixed_point
constexpr numb eps_fixed_point = 1e-6;		// Minimal diffrence between two last points to mark it fixed point regime
#endif
#ifndef eps_peak_delta
constexpr numb eps_peak_delta = 1e-14;		// minimal differnece between two neibor points to mark it peak
#endif
#ifndef eps_interPeak_delta
constexpr numb eps_interPeak_delta = 0.0;	// minimal interspike interval between two peak points (0 = фильтр выключен)
#endif
#ifndef peak_threshold
constexpr numb peak_threshold = -1e25;	// threshold for peakfinder
#endif
#ifndef max_amount_of_peaks
// Потолок числа пиков, которые peakFinder оставляет на одну точку свипа. Раньше здесь стояло
// предупреждение про local memory: значение задавало размер per-thread массивов next[] / labels[]
// в dbscan_optimized. Те ядра удалены как мёртвые, рабочий путь (dbscanCUDA -> dbscan) локальных
// массивов не держит, так что occupancy это больше не задевает — влияние осталось только на размер
// device-буферов пиков и интервалов.
constexpr int max_amount_of_peaks = 2500;	// max amount of peaks for estimation for peakfinder
#endif

// MULTIPLIERS FOR DBSCAN (2D bifurcation diagrams)
constexpr numb mult_peak  = 1.0; // multiplier for peak values for DBSCAN //1000
constexpr numb mult_interval = 0.0; // multiplier for interval values for DBSCAN //4

// MULTIPLIERS FOR DBSCAN (Basins of attraction)
// Дефолты для mult1/mult2 в avgPeakFinderCUDA. Используются как default args
// kernel'а, в headless call site (hostLibrary.cu) и как initial value для
// UI-полей mult_feature1_text / mult_feature2_text в BasinsConfig.
constexpr numb mult_avg_peak = 1.0; // multiplier for average peak values for DBSCAN (basins of attraction)
constexpr numb mult_avg_interval = 1.0; // multiplier for average interval values for DBSCAN (basins of attraction)

// avgPeakFinderCUDA — feature codes. Источник истины для switch'а внутри kernel'а И для headless
// callers (без UI), которые должны явно указать, какие фичи писать в outAvgPeaks / AvgTimeOfPeaks.
// Host-side mirror — enum class BasinFeature в analysis_session.h (значения совпадают,
// static_assert'ы в analysis_session.cpp ловят drift).
// Значения features:
//   AVG       — mean(peaks/intervals)
//   RMS       — sqrt(mean(x²))
//   STDEV     — sqrt(mean(x²) - mean(x)²)
//   LOG_AVG   — sign(mean) * log10(|mean|), 0 при mean==0
//   LOG_RMS   — log10(RMS), -999 при RMS==0
//   LOG_STDEV — log10(StDev), -999 при StDev==0
//   SLOG_AVG  — sign(mean) * log10(max(|mean|, 1e-12) / 1e-12): тот же шаг по логарифму, что
//               у LOG_AVG (eps DBSCAN работает так же на аттракторах любого масштаба), но
//               монотонная и однозначная: у LOG_AVG +0.05 и -20 давали одно и то же -1.3
constexpr int BF_AVG_PEAKS            = 0;
constexpr int BF_AVG_INTERVALS        = 1;
constexpr int BF_RMS_PEAKS            = 2;
constexpr int BF_RMS_INTERVALS        = 3;
constexpr int BF_STDEV_PEAKS          = 4;
constexpr int BF_STDEV_INTERVALS      = 5;
constexpr int BF_LOG_AVG_PEAKS        = 6;
constexpr int BF_LOG_AVG_INTERVALS    = 7;
constexpr int BF_LOG_RMS_PEAKS        = 8;
constexpr int BF_LOG_RMS_INTERVALS    = 9;
constexpr int BF_LOG_STDEV_PEAKS      = 10;
constexpr int BF_LOG_STDEV_INTERVALS  = 11;
constexpr int BF_SLOG_AVG_PEAKS       = 12;
constexpr int BF_FEATURE_COUNT        = 13;

// Пол модуля для BF_SLOG_AVG_PEAKS: |mean| ниже него даёт 0.
constexpr double BF_SLOG_FLOOR        = 1e-12;

// Дефолты — семантически равны pre-feature-selection поведению (mean пиков,
// mean интервалов). Подставляются как default args kernel'а, в UI и в
// initial value BasinsConfig::feature1 / feature2.
constexpr int BF_FEATURE1_DEFAULT = BF_AVG_PEAKS;
constexpr int BF_FEATURE2_DEFAULT = BF_AVG_INTERVALS;

constexpr int blockSize_setup = 32; // default blockSize value
constexpr int set_precision  = 15; // precision of numbers in writng final csv files

// ---  ---  ---  --- Fast Synchro ---  ---  ---  ---
// type_of_synch / error_estim / FS_error_trs объявлены выше (в #ifndef-блоках),
// чтобы NVRTC-template мог их переопределить через #define перед include.

constexpr int amount_GPU = 1920; // precision of numbers in writng final csv files
// Значения тоже переопределяемы: в расширенной точности double-литерал обрезал
// бы константу до 17 цифр, и весь выигрыш терялся бы на первом же pi в правой
// части. Прелюдия krs_cpu подставляет сюда dd-константы из ucuda_hp.h.
#ifndef UCUDA_PI
#define UCUDA_PI 3.1415926535897932384626433832795
#endif
#ifndef UCUDA_EULER
#define UCUDA_EULER 2.7182818284590452353602874713527
#endif
constexpr numb pi	 = UCUDA_PI;
constexpr numb euler = UCUDA_EULER;
//constexpr int blockSize_fixed = 1024;

// ЗНАЧЕНИЕ УЗЛА ПАРАМЕТРИЧЕСКОЙ СЕТКИ — ЕДИНСТВЕННАЯ РЕАЛИЗАЦИЯ
//
// Ровно эта арифметика определяет, в какой точке параметра посчитана ячейка
// карты. Раньше формула была написана от руки в ВОСЬМИ местах и в ЧЕТЫРЁХ
// алгебраически эквивалентных, но численно различных формах:
//   ядро (getValueByIdx)                   (1-t)*lo + t*hi
//   host-копия для CSV (parametric_engine) lo + (hi-lo)*k/(n-1)
//   heatmap (snap/tooltip/drill-down)      lo + k*step, step=(hi-lo)/(n-1)
//   grid_snap, sweep_value_at              снова свои
// и в логарифмических вариантах ещё и порядок умножения/деления отличался:
// ядро делит шаг ДО умножения на k, копии — после.
//
// Формы расходятся не только в последнем бите: при k = n-1 lerp даёт РОВНО hi,
// а lo + (hi-lo)*k/(n-1) — не обязательно. Практическое следствие: snap по
// пикселю отдавал в фазовый портрет и в 1D-срезы значение параметра, в котором
// эта ячейка никогда не считалась.
//
// Конвенция continuation-свипов (lo + (hi-lo)*t, плюс reverse) — ДРУГАЯ и
// остаётся своей: она живёт в kernels/*_cont.template.cu и в cont_sweep_value
// (parametric_engine.cpp). Те шаблоны configCUDA.h не включают, поэтому здесь
// её нет — вызывающий обязан выбрать функцию под то ядро, которое считало данные.
//
// UCUDA_HD: MSVC не понимает __host__ __device__, а nvcc/NVRTC обязаны их
// видеть. Этот заголовок парсится и тем, и другим (и копируется в kernels/
// post-build'ом), поэтому квалификаторы — через макрос.
// NVRTC определяет __CUDACC_RTC__ автоматически (см. cudaMacros.cuh); проверяем
// оба макроса, чтобы квалификаторы гарантированно попали и в runtime-сборку —
// иначе device-код звал бы host-функцию, и это вылезло бы только при Run.
#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
#define UCUDA_HD __host__ __device__
#else
#define UCUDA_HD
#endif
// pow/log10: под NVRTC они builtin, файловые заголовки там не нужны и подтянуть
// CRT-шный math.h в device-режиме нельзя — тот же гард, что у host-only
// includes в cudaLibrary.cu / cudaMacros.cuh.
#ifndef __CUDACC_RTC__
#include <math.h>
#endif

// Shared-memory stride (in numb) of one thread's {X[], a[]} slice in
// calculateDiscreteModelCUDA. Padded to an odd number of 64-bit words: with an
// even stride every thread of a half-warp lands on the same bank pair, so the
// integrator's hottest access (X[] and a[] on every RHS evaluation) serialises
// 2- to 8-way. Host and kernel MUST agree — the launch's dynamic shared size is
// computed from this.
UCUDA_HD inline int ucuda_shared_stride(int amountOfX, int amountOfValues)
{
	const int s = amountOfX + amountOfValues;
	return (s & 1) ? s : s + 1;
}

// ---------- Комплексная арифметика (схемы с комплексными шагами) ----------
//
// Нужна ровно одной схеме — Complex CD (codegen.cpp::scheme_complex_cd), где
// h1 = s*h + i*h*sqrt(3)/6 и h2 = (1-s)*h - i*h*sqrt(3)/6: шаг целиком
// считается в C, наружу пишется Re. Тип живёт здесь, а не в отдельном
// заголовке, потому что
// configCUDA.h уже копируется post-build'ом в kernels/ — он виден NVRTC,
// обычной nvcc-сборке и host-коду. Последнее принципиально: CPU-интегратор
// (integrator.cpp::step_complex_cd) обязан считать ТЕМИ ЖЕ формулами, что и
// ядро, иначе CPU- и GPU-траектории разойдутся, как это уже было с log10/pow
// (см. ucuda_node_log10_d ниже).
//
// Готовые библиотеки не подошли: std::complex host-only (NVRTC не подтянет
// <complex>), cuComplex.h — C-API без операторов и без трансцендентных функций
// (кодген печатает инфиксные выражения), cuda::std::complex и thrust::complex
// тянут libcudacxx, который NVRTC здесь не находит — ровно поэтому шаблоны в
// kernels/ перехватывают curand_kernel.h.
//
// Конструктор из numb — ЯВНЫЙ, смешанные операции покрыты отдельными
// перегрузками. Неявное приведение сделало бы ucmplx кандидатом в КАЖДОМ
// выражении вида double+double во всех TU, куда попадает этот заголовок
// (встроенный оператор выиграет, но лишний кандидат в overload set — источник
// неожиданных неоднозначностей). Побочный плюс: чисто вещественные
// подвыражения (a[1] * 2.0) остаются вещественными и не платят за комплексное
// умножение.
struct ucmplx {
    numb re, im;
    UCUDA_HD ucmplx() : re(0), im(0) {}
    UCUDA_HD explicit ucmplx(numb r) : re(r), im(0) {}
    UCUDA_HD ucmplx(numb r, numb i) : re(r), im(i) {}
};

UCUDA_HD inline ucmplx operator-(ucmplx a) { return ucmplx(-a.re, -a.im); }
UCUDA_HD inline ucmplx operator+(ucmplx a, ucmplx b) { return ucmplx(a.re + b.re, a.im + b.im); }
UCUDA_HD inline ucmplx operator+(ucmplx a, numb b)   { return ucmplx(a.re + b, a.im); }
UCUDA_HD inline ucmplx operator+(numb a, ucmplx b)   { return ucmplx(a + b.re, b.im); }
UCUDA_HD inline ucmplx operator-(ucmplx a, ucmplx b) { return ucmplx(a.re - b.re, a.im - b.im); }
UCUDA_HD inline ucmplx operator-(ucmplx a, numb b)   { return ucmplx(a.re - b, a.im); }
UCUDA_HD inline ucmplx operator-(numb a, ucmplx b)   { return ucmplx(a - b.re, -b.im); }
UCUDA_HD inline ucmplx operator*(ucmplx a, ucmplx b) {
    return ucmplx(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re);
}
UCUDA_HD inline ucmplx operator*(ucmplx a, numb b) { return ucmplx(a.re * b, a.im * b); }
UCUDA_HD inline ucmplx operator*(numb a, ucmplx b) { return ucmplx(a * b.re, a * b.im); }
// Деление — алгоритм Смита: делим на большую по модулю компоненту знаменателя,
// поэтому |b|^2 нигде не вычисляется и не переполняется (не схлопывается в 0)
// там, где сам результат представим. При вещественном знаменателе (b.im == 0)
// вырождается ровно в два деления a.re/b.re и a.im/b.re, без лишних операций.
UCUDA_HD inline ucmplx operator/(ucmplx a, ucmplx b) {
    if (fabs(b.re) >= fabs(b.im)) {
        const numb r = b.im / b.re, d = b.re + b.im * r;
        return ucmplx((a.re + a.im * r) / d, (a.im - a.re * r) / d);
    }
    const numb r = b.re / b.im, d = b.re * r + b.im;
    return ucmplx((a.re * r + a.im) / d, (a.im * r - a.re) / d);
}
UCUDA_HD inline ucmplx operator/(ucmplx a, numb b) { return ucmplx(a.re / b, a.im / b); }
UCUDA_HD inline ucmplx operator/(numb a, ucmplx b) { return ucmplx(a, 0) / b; }

UCUDA_HD inline numb ucmplx_abs(ucmplx z) { return hypot(z.re, z.im); }
UCUDA_HD inline numb ucmplx_arg(ucmplx z) { return atan2(z.im, z.re); }

// Элементарные функции. Имена намеренно совпадают с вещественными: кодген
// печатает вызов как есть (emit(), case Node::Call), и перегрузка выбирается по
// типу аргумента. Вещественный вызов внутри этих тел уходит в builtin —
// explicit-конструктор ucmplx не даёт ucmplx-перегрузке стать кандидатом, так
// что рекурсии тут нет.
UCUDA_HD inline ucmplx exp(ucmplx z) {
    const numb e = exp(z.re);
    return ucmplx(e * cos(z.im), e * sin(z.im));
}
UCUDA_HD inline ucmplx log(ucmplx z)   { return ucmplx(log(ucmplx_abs(z)), ucmplx_arg(z)); }
UCUDA_HD inline ucmplx log10(ucmplx z) { return log(z) / (numb)2.30258509299404568402; }
UCUDA_HD inline ucmplx log2(ucmplx z)  { return log(z) / (numb)0.69314718055994530942; }
// sqrt в устойчивой форме: большая по модулю компонента считается через
// sqrt((|z| + |re|)/2), меньшая — делением на неё. Прямая формула
// sqrt((|z| - |re|)/2) теряет значащие разряды на катастрофическом вычитании
// при |im| << |re| — а в Complex CD мнимые части как раз малы.
UCUDA_HD inline ucmplx sqrt(ucmplx z) {
    if (z.re == (numb)0 && z.im == (numb)0) return ucmplx(0, 0);
    const numb t = sqrt((numb)0.5 * (ucmplx_abs(z) + fabs(z.re)));
    if (z.re >= (numb)0) return ucmplx(t, (numb)0.5 * z.im / t);
    return ucmplx((numb)0.5 * fabs(z.im) / t, z.im >= (numb)0 ? t : -t);
}
UCUDA_HD inline ucmplx sin(ucmplx z)  { return ucmplx(sin(z.re) * cosh(z.im),  cos(z.re) * sinh(z.im)); }
UCUDA_HD inline ucmplx cos(ucmplx z)  { return ucmplx(cos(z.re) * cosh(z.im), -sin(z.re) * sinh(z.im)); }
UCUDA_HD inline ucmplx tan(ucmplx z)  { return sin(z) / cos(z); }
UCUDA_HD inline ucmplx sinh(ucmplx z) { return ucmplx(sinh(z.re) * cos(z.im), cosh(z.re) * sin(z.im)); }
UCUDA_HD inline ucmplx cosh(ucmplx z) { return ucmplx(cosh(z.re) * cos(z.im), sinh(z.re) * sin(z.im)); }
UCUDA_HD inline ucmplx tanh(ucmplx z) { return sinh(z) / cosh(z); }
UCUDA_HD inline ucmplx asin(ucmplx z) {
    const ucmplx i(0, 1);
    return -i * log(i * z + sqrt(ucmplx(1, 0) - z * z));
}
UCUDA_HD inline ucmplx acos(ucmplx z) { return ucmplx(1.57079632679489661923, 0) - asin(z); }
UCUDA_HD inline ucmplx atan(ucmplx z) {
    const ucmplx i(0, 1);
    return (i * (numb)0.5) * (log(ucmplx(1, 0) - i * z) - log(ucmplx(1, 0) + i * z));
}
// Целые небольшие степени — повторным умножением: точнее exp(p*log z) и не
// уводит на главную ветвь при отрицательном Re z. Тот же приём, что в
// codegen::emit для вещественного pow с показателем 2..4.
UCUDA_HD inline ucmplx pow(ucmplx z, numb p) {
    const int n = (int)p;
    if ((numb)n == p && n >= -8 && n <= 8) {
        ucmplx r(1, 0);
        const int k = n < 0 ? -n : n;
        for (int j = 0; j < k; ++j) r = r * z;
        return n < 0 ? (ucmplx(1, 0) / r) : r;
    }
    if (z.re == (numb)0 && z.im == (numb)0) return ucmplx(p == (numb)0 ? 1 : 0, 0);
    return exp(log(z) * p);
}
UCUDA_HD inline ucmplx pow(ucmplx z, ucmplx w) {
    if (w.im == (numb)0) return pow(z, w.re);
    if (z.re == (numb)0 && z.im == (numb)0) return ucmplx(0, 0);
    return exp(w * log(z));
}
UCUDA_HD inline ucmplx pow(numb b, ucmplx w) { return pow(ucmplx(b, 0), w); }
// При нулевой мнимой части — ровно вещественный cbrt (в т.ч. отрицательный
// корень из отрицательного числа), иначе главная ветвь z^(1/3). Ветвление
// намеренное: вещественный cbrt(-8) = -2 не является главным значением, и без
// этой ветки схема меняла бы результат на системах с кубическим корнем.
UCUDA_HD inline ucmplx cbrt(ucmplx z) {
    if (z.im == (numb)0) return ucmplx(cbrt(z.re), 0);
    return exp(log(z) / (numb)3.0);
}
// Модуль. Как и вещественный fabs, функция не аналитическая; при im == 0
// совпадает с fabs(x). Комплексных аналогов fmod/atan2 здесь нет намеренно —
// codegen отказывается генерировать Complex CD для систем, где они встречаются
// (cd_check_complex_safe), с внятным сообщением вместо ошибки NVRTC.
UCUDA_HD inline ucmplx fabs(ucmplx z) { return ucmplx(ucmplx_abs(z), 0); }
UCUDA_HD inline ucmplx abs(ucmplx z)  { return fabs(z); }
// floor/ceil кусочно-постоянны: вблизи нецелой точки их аналитическое
// продолжение — та же константа, поэтому берётся вещественная часть, мнимая
// обнуляется. При im == 0 совпадает с вещественной функцией; CPU-интерпретатор
// (SystemEvaluator) зовёт эти же перегрузки.
UCUDA_HD inline ucmplx floor(ucmplx z) { return ucmplx(floor(z.re), 0); }
UCUDA_HD inline ucmplx ceil(ucmplx z)  { return ucmplx(ceil(z.re), 0); }
// Производная fabs в якобиане неявных схем — copysign(1, u) (pn_diff в codegen.cpp).
// У Complex Implicit Euler u комплексный: знак берётся по Re u, как у fabs при
// im == 0. Якобиан ньютону нужен лишь приближённый (невязка считается с точным
// fabs(z) = |z|), а мнимая часть состояния — порядка шага. Та же функция
// работает в CPU-байткоде (apply_func2 в codegen.cpp), так что CPU и GPU
// считают один и тот же ньютон.
UCUDA_HD inline ucmplx copysign(numb a, ucmplx b) { return ucmplx(copysign(a, b.re), 0); }

// Линейная сетка: узел k из nPts на [lo, hi], inclusive по обоим концам.
// Вырожденные случаи повторяют прежний getValueByIdx (nPts == 1 -> hi): это то,
// что ядро реально симулирует. Host-копии возвращали здесь lo и расходились
// с расчётом на односегментной сетке.
//
// Сложение — ЯВНЫЙ fma(t, hi, (1-t)*lo). Ровно в это NVRTC с --fmad=true (умолчание) сжимал
// прежнюю запись (1-t)*lo + t*hi, а MSVC не сжимает никогда: хост и ядро расходились на 1-2 ulp
// примерно в трети узлов (замер 2026-11-18: 3565 из 10665, после правки 0 из 24804). Хост
// восстанавливал по индексу ячейки НЕ то НУ, которое считало ядро, и на фрактальной границе
// бассейнов портрет уходил в чужой аттрактор. fma округляется один раз и на хосте, и на
// устройстве, так что от --fmad результат больше не зависит; при --fmad=true узлы ядра не
// изменились ни на бит.
template <class T> UCUDA_HD inline T ucuda_node_fma(T a, T b, T c) { return a * b + c; }   // dd/qd
template <> UCUDA_HD inline double ucuda_node_fma<double>(double a, double b, double c) { return fma(a, b, c); }
template <> UCUDA_HD inline float  ucuda_node_fma<float>(float a, float b, float c)     { return fmaf(a, b, c); }

UCUDA_HD inline numb ucuda_node_value(int k, int nPts, numb lo, numb hi) {
    if (nPts <= 0) return lo;
    if (nPts == 1) return hi;
    const numb t = (numb)k / (numb)(nPts - 1);
    return ucuda_node_fma<numb>(t, hi, ((numb)1.0 - t) * lo);
}

// ---------- Детерминированные log10 и 10^x для узлов лог-сеток ----------
//
// log10/pow из libdevice (CUDA) и из CRT хоста — разные приближения: IEEE 754 требует точного
// округления только от + - * / sqrt fma, и на одном и том же аргументе библиотеки законно дают
// разный последний бит (замер 2026-11-18: pow(10, x) при одинаковом x — 5229 из 24804, log10 —
// ещё больше). Узел лог-оси, восстановленный на хосте по индексу пикселя (крестик, drill-down,
// параметр среза, CSV), поэтому не совпадал с тем, при котором ядро считало ячейку.
// Здесь обе функции собраны только из точно округляемых операций, и результат одинаков на GPU,
// на хосте и в CPU-DLL схем при любом --fmad. Чтобы NVRTC не сворачивал a*b + c в fma (он делает
// это и через границу операторов), на устройстве умножения и сложения идут интринсиками
// __dmul_rn / __dadd_rn, которые не сжимаются; явные fma стоят там, где они нужны алгоритму.
// Хост-компиляторы проекта сами не сжимают (MSVC /fp:precise; c++ -O2 под x86-64 без -march).
// Точность — до 1-2 ulp; цена ~100 операций FP64 на узел, узел считается раз на точку сетки.
UCUDA_HD inline double ucuda_dt_add(double a, double b) {
#ifdef __CUDA_ARCH__
    return __dadd_rn(a, b);
#else
    return a + b;
#endif
}
UCUDA_HD inline double ucuda_dt_sub(double a, double b) {
#ifdef __CUDA_ARCH__
    return __dsub_rn(a, b);
#else
    return a - b;
#endif
}
UCUDA_HD inline double ucuda_dt_mul(double a, double b) {
#ifdef __CUDA_ARCH__
    return __dmul_rn(a, b);
#else
    return a * b;
#endif
}

// log10(x) по схеме fdlibm e_log10.c (FreeBSD): x = m*2^k, m в [sqrt(1/2), sqrt(2)), log(m) через
// s = f/(2+f) и минимаксный полином Lg1..Lg7, перевод в log10 с hi/lo-разбиением 1/ln10 и log10(2).
// frexp точна и одинакова везде. Не-положительные, inf и NaN уходят в библиотечный log10:
// узлам они не нужны (границы лог-осей > 0 проверяются до запуска).
UCUDA_HD inline double ucuda_log10_det(double x) {
    if (!(x > 0.0) || x > 1.7976931348623157e308) return log10(x);
    const double ivln10hi  = 0.4342944818781689;      // 0x3fdbcb7b15200000, 32 значащих бита
    const double ivln10lo  = 2.5082946711645275e-11;  // 0x3dbb9438ca9aadd5
    const double log10_2hi = 0.30102999566361177;     // 0x3fd34413509f6000, 40 значащих бит
    const double log10_2lo = 3.694239077158931e-13;   // 0x3d59fef311f12b36
    const double Lg1 = 0.6666666666666735, Lg2 = 0.3999999999940942, Lg3 = 0.2857142874366239,
                 Lg4 = 0.22222198432149784, Lg5 = 0.1818357216161805, Lg6 = 0.15313837699209373,
                 Lg7 = 0.14798198605116586;
    int e = 0;
    double m = frexp(x, &e);                               // m в [0.5, 1), точно
    if (m < 0.70710678118654752440) { m = m + m; e -= 1; } // m в [sqrt(1/2), sqrt(2))
    const double k    = (double)e;
    const double f    = m - 1.0;                           // точно (Sterbenz)
    const double hfsq = ucuda_dt_mul(0.5, ucuda_dt_mul(f, f));
    const double s    = f / ucuda_dt_add(2.0, f);
    const double z    = ucuda_dt_mul(s, s);
    const double w    = ucuda_dt_mul(z, z);
    const double t1 = ucuda_dt_mul(w, ucuda_dt_add(Lg2, ucuda_dt_mul(w, ucuda_dt_add(Lg4, ucuda_dt_mul(w, Lg6)))));
    const double t2 = ucuda_dt_mul(z, ucuda_dt_add(Lg1, ucuda_dt_mul(w, ucuda_dt_add(Lg3,
                          ucuda_dt_mul(w, ucuda_dt_add(Lg5, ucuda_dt_mul(w, Lg7)))))));
    const double r  = ucuda_dt_mul(s, ucuda_dt_add(hfsq, ucuda_dt_add(t2, t1)));
    // hi — f - hfsq, урезанный до 21 значащего бита (разбиение Вельткампа вместо обнуления младших
    // 32 бит у fdlibm): hi*ivln10hi и k*log10_2hi тогда точны.
    const double h0 = ucuda_dt_sub(f, hfsq);
    const double c  = ucuda_dt_mul(4294967297.0, h0);      // 2^32 + 1
    const double hi = ucuda_dt_sub(c, ucuda_dt_sub(c, h0));
    const double lo = ucuda_dt_add(ucuda_dt_sub(ucuda_dt_sub(f, hi), hfsq), r);
    const double val_hi = ucuda_dt_mul(hi, ivln10hi);
    const double y2     = ucuda_dt_mul(k, log10_2hi);
    double val_lo = ucuda_dt_add(ucuda_dt_add(ucuda_dt_mul(k, log10_2lo),
                                              ucuda_dt_mul(ucuda_dt_add(lo, hi), ivln10lo)),
                                 ucuda_dt_mul(lo, ivln10hi));
    const double sum = ucuda_dt_add(y2, val_hi);
    val_lo = ucuda_dt_add(val_lo, ucuda_dt_add(ucuda_dt_sub(y2, sum), val_hi));
    return ucuda_dt_add(val_lo, sum);
}

// 10^y = 2^n * e^r: y*ln10 в двойной точности (hi + lo, ошибка произведения — через fma),
// n = round(y*ln10/ln2), r = y*ln10 - n*ln2 (n*ln2hi точно: у ln2hi 32 значащих бита, |n| < 2^11),
// e^r на |r| <= ~0.35 — ряд Тейлора до r^14 схемой Горнера (остаток < 1e-17), 2^n — ldexp (точно).
// За пределами диапазона double (переполнение, денормали) — библиотечный pow: узлам не нужно.
UCUDA_HD inline double ucuda_exp10_det(double y) {
    if (!(y > -307.0 && y < 308.0)) return pow(10.0, y);
    if (y == 0.0) return 1.0;
    const double LN10_HI = 2.302585092994046, LN10_LO = -2.1707562233822494e-16;
    const double LN2_HI  = 0.6931471803691238;   // 0x3fe62e42fee00000 (fdlibm)
    const double LN2_LO  = 1.9082149292705877e-10;
    const double INV_LN2 = 1.4426950408889634;
    const double t  = ucuda_dt_mul(y, LN10_HI);
    const double tl = ucuda_dt_add(fma(y, LN10_HI, -t), ucuda_dt_mul(y, LN10_LO));
    const double n  = floor(ucuda_dt_add(ucuda_dt_mul(t, INV_LN2), 0.5));
    const double r  = ucuda_dt_add(ucuda_dt_sub(ucuda_dt_sub(t, ucuda_dt_mul(n, LN2_HI)),
                                                ucuda_dt_mul(n, LN2_LO)), tl);
    const double c[15] = { 1.0, 1.0, 0.5, 0.16666666666666666, 0.041666666666666664,
                           0.008333333333333333, 0.001388888888888889, 0.0001984126984126984,
                           2.48015873015873e-05, 2.7557319223985893e-06, 2.755731922398589e-07,
                           2.505210838544172e-08, 2.08767569878681e-09, 1.6059043836821613e-10,
                           1.1470745597729725e-11 };
    double p = c[14];
    for (int i = 13; i >= 0; --i) p = ucuda_dt_add(ucuda_dt_mul(p, r), c[i]);
    return ldexp(p, (int)n);
}

// Внутренняя лог-арифметика — ВСЕГДА в double, независимо от numb (при numb = float host и device
// выбирали разные перегрузки log10/pow). Шаг делится ДО умножения на k; сложение — явный fma,
// ровно то, во что NVRTC с --fmad=true сжимал прежнюю запись l0 + k*step.
UCUDA_HD inline double ucuda_node_log10_d(int k, int nPts, double lo, double hi) {
    const double l0 = ucuda_log10_det(lo);
    if (nPts <= 1) return l0;
    const double step = ucuda_dt_sub(ucuda_log10_det(hi), l0) / (double)(nPts - 1);
    return fma((double)k, step, l0);
}

// Лог-сетка, значение В log10-МАСШТАБЕ — в нём работает getValueByIdxLog и в
// нём же лежат X-координаты лог-осей в VBO.
UCUDA_HD inline numb ucuda_node_value_log10(int k, int nPts, numb lo, numb hi) {
    return (numb)ucuda_node_log10_d(k, nPts, (double)lo, (double)hi);
}

// Лог-сетка, значение в исходном масштабе. Требует lo, hi > 0 — проверяется на
// host-стороне до запуска ядра (при lo <= 0 вызывающий деградирует на линейную
// сетку, см. grid_snap.h / heatmap_view.cpp).
// Концы — ровно введённые lo и hi (10^log10(x) возвращает x не всегда), как у линейной сетки.
UCUDA_HD inline numb ucuda_node_value_log(int k, int nPts, numb lo, numb hi) {
    if (nPts <= 1 || k <= 0) return lo;
    if (k >= nPts - 1) return hi;
    return (numb)ucuda_exp10_det(ucuda_node_log10_d(k, nPts, (double)lo, (double)hi));
}

// Симметричная лог-сетка бассейнов (±log), по мотивам getValueByIdx_forLogBains из легаси
// basinsOfAttraction_logAxes: |x| лог-равномерно на [lo, hi] по обе стороны от нуля, m = nPts/2
// узлов на полуось. Узлы те же, что в легаси, но порядок монотонный: первая половина
// -hi ... -lo, вторая +lo ... +hi (в легаси шло -lo..-hi, +hi..+lo, и на карте большие |x|
// оказывались в центре). Требует lo, hi > 0 и чётного nPts >= 4 — проверяется на host-стороне
// до запуска (run_basins). Дробный kf нужен осям heatmap: мировое значение между узлами.
// log10/10^x — детерминированные (ucuda_log10_det / ucuda_exp10_det), концы полуосей — ровно ±lo, ±hi.
UCUDA_HD inline double ucuda_node_symlog_d(double kf, int nPts, double lo, double hi) {
    const int m = nPts / 2;
    if (m <= 1) return kf < (double)m ? -hi : hi;
    if (kf == 0.0)                    return -hi;
    if (kf == (double)(m - 1))        return -lo;
    if (kf == (double)m)              return lo;
    if (kf == (double)(2 * m - 1))    return hi;
    const double l0 = ucuda_log10_det(lo), l1 = ucuda_log10_det(hi);
    if (kf < (double)m)
        return -ucuda_exp10_det(ucuda_dt_add(l1, ucuda_dt_mul(kf, ucuda_dt_sub(l0, l1)) / (double)(m - 1)));
    return ucuda_exp10_det(ucuda_dt_add(l0, ucuda_dt_mul(ucuda_dt_sub(kf, (double)m), ucuda_dt_sub(l1, l0))
                                                / (double)(m - 1)));
}

UCUDA_HD inline numb ucuda_node_value_symlog(int k, int nPts, numb lo, numb hi) {
    return (numb)ucuda_node_symlog_d((double)k, nPts, (double)lo, (double)hi);
}

// logAxisMask свипов: бит i — log-ось i, бит UCUDA_SYMLOG_SHIFT + i — ±log-ось i. ±log бывает
// только у осей НУ бассейнов; параметрические свипы старшие биты не ставят, и их узлы не меняются.
#define UCUDA_SYMLOG_SHIFT 2

// Continuation-свип: у него СВОЯ конвенция узлов, не совпадающая с классической (там lerp, здесь
// lo + (hi-lo)*t). Менять её нельзя — по ней посчитаны все continuation-диаграммы. Точка k цепочки:
// forward — lo + (hi-lo)*t, reverse (гистерезисный проход от hi к lo) — hi - (hi-lo)*t, где
// t = k/denom, denom = nPts > 1 ? nPts-1 : 1 (при nPts == 1 даёт lo/hi).
// Была тремя рукописными копиями: kernels/*_cont.template.cu (device), cont_sweep_value в
// parametric_engine.cpp (CPU-continuation + CSV) и cont-ветка sweep_value_at в gui.cpp (оси
// графиков). Копии совпадали в double-режиме и расходились во float: host считал в double,
// device — в numb. Линейная ветка идёт в numb (как в ядре), лог-ветка внутри в double — по той же
// причине, что ucuda_node_log10_d.
UCUDA_HD inline numb ucuda_node_value_cont(int k, int nPts, numb lo, numb hi,
                                           bool log_scale, bool reverse) {
    const numb denom = (numb)(nPts > 1 ? nPts - 1 : 1);
    const numb t = (numb)k / denom;
    if (log_scale) {
        // Детерминированные log10/10^x (см. ucuda_log10_det); концы цепочки — ровно lo и hi.
        if (k <= 0) return reverse ? hi : lo;
        if (nPts > 1 && k >= nPts - 1) return reverse ? lo : hi;
        const double l0 = ucuda_log10_det((double)lo), l1 = ucuda_log10_det((double)hi);
        const double td = (double)t, d = ucuda_dt_sub(l1, l0);
        return (numb)ucuda_exp10_det(reverse ? fma(-d, td, l1) : fma(d, td, l0));
    }
    // Явные fma — по той же причине, что в ucuda_node_value: NVRTC с --fmad=true сжимал прежнюю
    // запись ровно в эти fma, MSVC нет, и в ~42% точек оси графиков и CPU-continuation стояли не
    // в тех значениях, что считало ядро (замер 2026-11-18; после правки 0 из 24804 в обе стороны).
    const numb d = hi - lo;
    return reverse ? ucuda_node_fma<numb>(-d, t, hi) : ucuda_node_fma<numb>(d, t, lo);
}

// Шагов постоянного h на отрезок перенормировки span = NT у LLE/LS: LLEKernelCUDA / LSKernelCUDA
// (и их IC-версии), kernels/lle1d_cont / ls1d_cont, CPU-порты run_lle1d_cpu / run_ls1d_cpu и счёт
// прогресса на хосте — все берут число шагов отсюда, в свипе по h и без него одинаково.
// Округление к ближайшему: усечение (size_t)(NT/h) теряло бы шаг, когда NT/h в double чуть
// меньше целого, ceil в свипе по h добавлял его, когда чуть больше. Если NT не кратно h, блок
// длится k*h, а не NT, поэтому сумма логарифмов делится на проинтегрированное время nBlocks*k*h,
// а не на tMax. 0 — отрезок короче полушага или вырожденные h/NT: точка невычислима, а не молча
// считается с блоком другой длины.
//
// ВАЖНО: loopCalculateDiscreteModel_int и её CPU-порт cpu_loop_model после цикла делают ещё
// preScaller шагов (проверка на неподвижную точку), т.е. вызов с n итерациями — это n + 1 шаг.
// Поэтому блок из k шагов вызывается с k - 1 итерациями. Без этого каждый блок шёл k + 1 шаг,
// а учитывался как k: все показатели завышались в (k+1)/k раз (Лоренц, h = 0.005: сумма LS -14.35
// при NT = 0.1 и -17.08 при NT = 0.02 вместо -13.667).
UCUDA_HD inline long long ucuda_steps_per_block(numb span, numb h) {
    if (!(h > 0) || !(span > 0)) return 0;
    const double r = (double)span / (double)h;
    if (!(r >= 0.5) || !(r < 9.0e18)) return 0;
    return (long long)floor(r + 0.5);
}
