#pragma once
#include <atomic>
#include <string>
#include <vector>
#include "ucuda/domain/configCUDA.h"      // typedef numb — CPU считает в той же точности, что GPU
#include "ucuda_hp.h" // double-double для режима расширенной точности

// CPU-исполнение пользовательских КРС (custom KRS).
//
// На GPU тело КРС — сырой C/CUDA, который NVRTC подставляет в
// calculateDiscreteModel. CPU-путь (integrator.cpp) работает на
// SystemEvaluator — интерпретаторе ВЫРАЖЕНИЙ правых частей; операторы C
// (объявления, циклы, ветвления, локальные массивы) он не понимает, а
// реальные схемы в library/ ими пользуются вовсю (см. Chua Matreshka).
//
// Здесь тело компилируется в нативную функцию шага тем же способом, каким
// GPU компилирует его в kernel: генерируем исходник, отдаём компилятору,
// получаем указатель. Компилятор — cl.exe из установленной Visual Studio
// (той же, которой собирается проект), находится через vswhere + vcvars64.
// Компилируем как C++, а не как C: тогда abs(double), bool/true/false и
// объявления в любом месте блока работают ровно как в CUDA.

// Точность арифметики скомпилированного шага.
//   Double — numb как везде в проекте (совпадает с GPU бит в бит);
//   DD     — ucuda::dd, мантисса 106 бит (~32 цифры), eps 4.9e-32;
//   QD     — ucuda::qd, мантисса 212 бит (~62 цифры), eps 1.2e-63.
// Тело КРС и компилятор во всех трёх случаях одни и те же, подменён только
// тип: полка округления в оценке порядка опускается вместе с eps.
enum class KrsCpuPrec { Double = 0, DD = 1, QD = 2 };

// Диагностика по телу КРС. line — 1-based номер строки В ТЕЛЕ (0 = не
// привязано к строке).
struct KrsCpuDiag {
    int         line = 0;
    std::string message;
};

// Статическая проверка обращений X[k] / a[k] с КОНСТАНТНЫМ индексом.
//   amountOfX      — число переменных системы; валидно X[0..amountOfX-1].
//   amountOfValues — размер массива a: a[0] — symmetry s, a[1..M] — параметры,
//                    т.е. (число параметров + 1).
// Индексы-выражения (X[i], k[i][j]) не проверяются — их значение известно
// только в рантайме. Токенизация идёт по ЦЕЛЫМ идентификаторам, поэтому
// X1[0] и a_param не считаются обращением к X / a: в реальных схемах они
// встречаются на каждом шагу, и наивный поиск "X[" врал бы.
// Возвращает true, если ошибок нет.
bool krs_cpu_check_indices(const std::string& body,
                           int amountOfX, int amountOfValues,
                           std::vector<KrsCpuDiag>& diags);

// Доступен ли CPU-бэкенд (найден ли компилятор). При false в why_not
// кладётся причина — GUI показывает её пользователю.
bool krs_cpu_backend_available(std::string* why_not = nullptr);

// Скомпилированное тело КРС. Владеет загруженной DLL; указатель из fn()
// валиден, пока жив объект.
class KrsCpuStep {
public:
    // Сигнатура совпадает с calculateDiscreteModel на GPU — включая тип numb:
    // тело обязано считаться в той же точности, иначе CPU и GPU разъедутся уже
    // на уровне типа, а не на уровне порядка операций.
    using StepFn = void (*)(numb* X, const numb* a, numb h);
    // Тот же шаг в расширенной точности. h передаётся УКАЗАТЕЛЕМ: dd — это
    // 16-байтовый агрегат, и его передача по значению через границу DLL
    // зависит от соглашения вызова, а не от типа. Указатель убирает вопрос.
    using StepFnDD = void (*)(ucuda::dd* X, const ucuda::dd* a, const ucuda::dd* h);
    using StepFnQD = void (*)(ucuda::qd* X, const ucuda::qd* a, const ucuda::qd* h);

    KrsCpuStep() = default;
    ~KrsCpuStep();
    KrsCpuStep(KrsCpuStep&&) noexcept;
    KrsCpuStep& operator=(KrsCpuStep&&) noexcept;
    KrsCpuStep(const KrsCpuStep&) = delete;
    KrsCpuStep& operator=(const KrsCpuStep&) = delete;

    // Проверяет индексы, генерирует исходник, компилирует, грузит DLL.
    // Ошибки (наши и компиляторские, с номерами строк тела) складываются в
    // diags. false -> fn() остаётся nullptr.
    // Результат компиляции кэшируется на диске по хэшу тела: повторный Run
    // с той же схемой берёт готовую DLL и не платит за компиляцию.
    bool compile(const std::string& body, int amountOfX, int amountOfValues,
                 std::vector<KrsCpuDiag>& diags);
    // То же, но с выбором точности. Кэш у режимов раздельный (точность входит
    // в ключ), поэтому переключение туда-обратно не пересобирает.
    bool compile(const std::string& body, int amountOfX, int amountOfValues,
                 KrsCpuPrec prec, std::vector<KrsCpuDiag>& diags);

    // Непустым будет ровно один из трёх — тот, что отвечает точности сборки.
    StepFn   fn()    const { return fn_; }
    StepFnDD fn_dd() const { return fn_dd_; }
    StepFnQD fn_qd() const { return fn_qd_; }
    explicit operator bool() const {
        return fn_ != nullptr || fn_dd_ != nullptr || fn_qd_ != nullptr;
    }

    // Явное время t (тело ссылается на ucuda_t): шаг сам берёт t = n*h из номера шага n
    // (thread_local в DLL) и продвигает его, поэтому циклы CPU-путей не меняются — как на GPU,
    // где номер ведут циклы cudaLibrary.cu. Вызывающий ставит n в начале траектории (0) и
    // возвращает его клонам LLE/LS перед их блоком. step_index(v): v >= 0 — поставить;
    // возвращает прежнее значение. У автономного тела — 0 и ничего не делает.
    bool      has_time() const { return idx_ != nullptr; }
    long long step_index(long long v = -1) const { return idx_ ? idx_(v) : 0; }

private:
    using IndexFn = long long (*)(long long);
    void     release();
    void*    module_ = nullptr;   // HMODULE
    StepFn   fn_     = nullptr;
    StepFnDD fn_dd_  = nullptr;
    StepFnQD fn_qd_  = nullptr;
    IndexFn  idx_    = nullptr;
};

// Пользовательский регулятор шага (C body из библиотеки регуляторов, adaptive_settings.h)
// для CPU-драйвера адаптивного шага: тело оборачивается в функцию над раскладкой
// kernels/ucuda_adaptive.cuh — ту же, что ucuda_ctrl_custom на GPU, — и собирается cl.exe
// в DLL (кэш на диске, как у КРС). Номера строк в diags — в координатах тела.
struct UcudaCtlIn;
struct UcudaCtlMem;
struct UcudaCtlOut;
class CtrlCpuFn {
public:
    using Fn     = void (*)(const UcudaCtlIn*, UcudaCtlMem*, UcudaCtlOut*);
    using PrepFn = void (*)(const numb* c, int q, numb* k);   // раздел подготовки (DLL собрана с numb из configCUDA.h)
    CtrlCpuFn() = default;
    ~CtrlCpuFn();
    CtrlCpuFn(const CtrlCpuFn&) = delete;
    CtrlCpuFn& operator=(const CtrlCpuFn&) = delete;
    // body — раздел подготовки и тело, как их упаковывает adaptive_ctrl_pack.
    bool   compile(const std::string& body, std::vector<KrsCpuDiag>& diags);
    Fn     fn() const   { return fn_; }
    PrepFn prep() const { return prep_; }
private:
    void*  module_ = nullptr;   // HMODULE
    Fn     fn_     = nullptr;
    PrepFn prep_   = nullptr;
};

// Адаптивный шаг на CPU нативным кодом: адаптивные тела схемы (AdaptiveCode), регулятор
// (C body из библиотеки или пусто), kernels/adaptive_part.cu с драйвером ucuda_adaptive.cuh
// (вместе с разделом UCUDA_AD_LYAPUNOV) и PeakStream из cudaLibrary.cu собираются cl.exe в
// одну DLL (кэш на диске, как у КРС). Текст алгоритма — тот же, что у GPU-ядер, поэтому CPU
// и GPU сравнимы. Только double.
struct UcudaAdaptParams;
class AdaptiveCpuModule {
public:
    // y(T) от ic: y[n], stats[8] = nacc, nrej, nforced, nrhs, hmin, hmax, hmean, diverged.
    // cancel (nullptr — нет): смотрится раз в 1024 принятых шага, прерывает счёт.
    using EndpointFn = int (*)(const double* ic, const double* a, const UcudaAdaptParams* P, double T,
                               double* y, double* stats, const std::atomic<int>* cancel);
    // Свип LLE (ls = 0) / LS (ls = 1) цепочкой точек — ucuda_lyap_chain (continuation = 1)
    // или классически (0). result[nPts * NC] (NaN — разлёт), stats[nPts * 4].
    using LyapFn = void (*)(int ls, int continuation, int nPts, double lo, double hi, int reverse,
                            int logScale, int mutParamIdx, const double* baseValues, int amountOfValues,
                            const double* baseX, const UcudaAdaptParams* P, int axisKind, double tolRatio,
                            double tTr, double NT, int nBlocks, int nWarm, double eps, int renorm,
                            double maxValue, double* result, double* stats, const std::atomic<int>* cancel,
                            std::atomic<int>* progress);
    // БД 1D (то же, что calculateDiscreteModelPeaksAdCUDA / ...AdContCUDA). Классика
    // (continuation = 0) — точки [i0, i1) сетки nPts, строки выходов — с i0 (строка
    // idx - i0); continuation — цепочка всех nPts точек (i0, i1 не читаются). flags — число
    // пиков или код режима, stats[4] на точку. Возвращает 0 при отмене.
    using BifFn = int (*)(int continuation, int i0, int i1, int nPts, double lo, double hi, int reverse,
                          int logScale, int sweepVar, int mutIdx, const double* baseValues, int amountOfValues,
                          const double* baseX, const UcudaAdaptParams* P, int axisKind, double tolRatio,
                          int writableVar, double maxValue, double* outPeaks, double* timeOfPeaks, int* flags,
                          unsigned long long peakStride, int peakCapacity, double transientTime, double tRec,
                          double dtOut, int preScaller, unsigned long long iters, int raw, int interp,
                          double* stats, const std::atomic<int>* cancel, std::atomic<int>* progress);
    // LLE / LS классикой по куску точек [i0, i1) сетки nPts (ucuda_lyap_classic_range): выходы — с i0.
    using LyapRangeFn = void (*)(int ls, int i0, int i1, int nPts, double lo, double hi, int logScale,
                                 int mutParamIdx, const double* baseValues, int amountOfValues,
                                 const double* baseX, const UcudaAdaptParams* P, int axisKind, double tolRatio,
                                 double tTr, double NT, int nBlocks, int nWarm, double eps, int renorm,
                                 double maxValue, double* result, double* stats, const std::atomic<int>* cancel,
                                 std::atomic<int>* progress);
    // Метрики 1D (calculateDiscreteModelMetricsAdCUDA / signalMetricsContinuationAdKernel). Классика —
    // точки [i0, i1), outMetrics[m * (i1 - i0) + row], intervals — строка на точку по peakStride;
    // continuation — вся цепочка, outMetrics[m * nPts + j], intervals — одна строка. raw — узлы шага
    // (до transientTime + tRec, прореживание preScaller), иначе сетка dtOut. 0 — отмена.
    using MetricsFn = int (*)(int continuation, int i0, int i1, int nPts, double lo, double hi, int reverse,
                              int logScale, int parOrVar, int mutIdx, const double* baseValues,
                              int amountOfValues, const double* baseX, const UcudaAdaptParams* P, int axisKind,
                              double tolRatio, int writableVar, double maxValue, double* intervals,
                              unsigned long long peakStride, int peakCapacity, double* outMetrics,
                              int metricMask, int* flags, double transientTime, double tRec, double dtOut,
                              int preScaller, unsigned long long iters, int raw, int peakInterp,
                              double* stats, const std::atomic<int>* cancel,
                              std::atomic<int>* progress);
    // Фазовая траектория Analysis от одной НУ (phase_kernel_ad строка в строку): raw = 0 — сетка total
    // отсчётов через dt от t_skip, 1 — узлы шага (не больше max_pts, times). data[c * n + k], logs —
    // log_cap попыток по 4 числа, stats[9] как у ядра (+ truncated). Возвращает число точек.
    using PhaseFn = int (*)(const double* ic, const double* values, const UcudaAdaptParams* P, double t_skip,
                            double t_rec, double dt, int total, int raw, int max_pts, int log_cap, double* data,
                            double* times, double* logs, int* log_count, double* stats, double* final_h,
                            const std::atomic<int>* cancel);   // cancel — как у EndpointFn
    AdaptiveCpuModule() = default;
    ~AdaptiveCpuModule();
    AdaptiveCpuModule(const AdaptiveCpuModule&) = delete;
    AdaptiveCpuModule& operator=(const AdaptiveCpuModule&) = delete;
    // dprep / deval пустые — модуль без плотного выхода (UCUDA_AD_NO_DENSE) и без входа БД.
    // prelude — #define'ы перед configCUDA.h (настройки пиков: peak_config_defines движка).
    bool compile(const std::string& rhs, const std::string& emb, const std::string& dprep,
                 const std::string& deval, const std::string& ctrl_body, int amountOfX,
                 const std::string& prelude, std::vector<KrsCpuDiag>& diags);
    EndpointFn endpoint() const { return endpoint_; }
    LyapFn     lyap()     const { return lyap_; }
    BifFn      bif()      const { return bif_; }
    LyapRangeFn lyap_range() const { return lyap_range_; }
    MetricsFn  metrics()  const { return metrics_; }
    PhaseFn    phase()    const { return phase_; }    // только у модуля с плотным выходом
private:
    void*      module_   = nullptr;   // HMODULE
    EndpointFn endpoint_ = nullptr;
    LyapFn     lyap_     = nullptr;
    BifFn      bif_      = nullptr;
    LyapRangeFn lyap_range_ = nullptr;
    MetricsFn  metrics_  = nullptr;
    PhaseFn    phase_    = nullptr;
};
