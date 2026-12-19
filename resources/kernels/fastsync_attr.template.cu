// fastsync_attr.template.cu
// NVRTC-шаблон для Fast Synchro в режиме "On Attractor".
// Pipeline (host-оркестрация в parametric_engine::run_fastsync, mode=0):
//   1. integrateMasterTrajectoryFS — single-thread kernel, заливает d_timeDomain
//      полным вектором состояния X[AMOUNTOFX] на каждом шаге (через генерируемую
//      из KRS_BODY функцию calculateDiscreteModel). Сначала amountOfPointsForSkip
//      transient-шагов "вхолостую", потом amountOfPoints сохраняемых.
//      ВАЖНО: пишем полный X[], а не скалярную сводку, как делает
//      calculateDiscreteModelCUDA — последняя для bif/peakFinder и для FS не подходит.
//   2. calculateDiscreteModelforFastSynchroCUDA (из cudaLibrary.cu) — параллельно
//      на nPts threads читает окно amountOfNTPoints точек из timeDomain и
//      возвращает RMS-ошибку синхронизации в output[idx].
// Затем host копирует d_timeDomain (для отрисовки) и d_output (для colormap).
//
// Плейсхолдеры:
//   AMOUNT_OF_X     — размерность системы (int)
//   TYPE_OF_SYNCH   — 0 (unidir) | 1 (bidir)
//   ERROR_ESTIM     — 0|1|2 (см. configCUDA.h)
//   FS_ERROR_TRS    — float literal (порог ошибки)
//   FS_ANDERSON     — 0|1, собран ли код ускорения Андерсона (m, β, τ — g_fsAa*)
//   FS_PID          — 0|1, ПИД-связь (Ki, Kd — в буферах K за Kp)
//   KRS_BODY        — тело calculateDiscreteModel из codegen

#define AMOUNTOFX     {{AMOUNT_OF_X}}
#define type_of_synch {{TYPE_OF_SYNCH}}
#define error_estim   {{ERROR_ESTIM}}
#define FS_error_trs  {{FS_ERROR_TRS}}
#define FS_anderson   {{FS_ANDERSON}}
#define FS_pid        {{FS_PID}}

#ifdef __CUDACC_RTC__
typedef signed char        int8_t;
typedef unsigned char      uint8_t;
typedef short              int16_t;
typedef unsigned short     uint16_t;
typedef int                int32_t;
typedef unsigned int       uint32_t;
typedef long long          int64_t;
typedef unsigned long long uint64_t;
#endif

#ifdef __CUDACC_RTC__
#define CURAND_KERNEL_H_
#define CURAND_KERNEL_H
typedef struct { unsigned long long state; } curandState_t;
typedef curandState_t curandStateXORWOW_t;
__device__ __forceinline__ void curand_init(
    unsigned long long seed, unsigned long long, unsigned long long, curandState_t* s) {
    s->state = seed * 6364136223846793005ULL + 1442695040888963407ULL;
}
__device__ __forceinline__ float curand_uniform(curandState_t* s) {
    s->state = s->state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (float)(((s->state >> 40) & 0xFFFFFFULL) + 1ULL) / 16777216.0f;
}
#endif

#include "cudaLibrary.cuh"

__device__ __host__ __forceinline__
void calculateDiscreteModel(numb* X, UCUDA_TP(const numb ucuda_t) const numb* a, const numb h) {
{{KRS_BODY}}
}

#include "cudaLibrary.cu"

// Master trajectory filler (FS-specific)
// Single-thread интегратор master-системы: использует ИСКЛЮЧИТЕЛЬНО FS device
// function `calculateDiscreteModelforFastSynchro` с K=0 / S1=Xm (zero coupling
// = чистая интеграция master). Это полностью зеркалит то, что legacy host-side
// `FastSynchro()` в hostLibrary.cu делал CPU-loop'ом, и то, что
// `loopCalculateDiscreteModelForFastSynchro_2` делает inline в grid-mode.
//
// НЕ ИСПОЛЬЗУЕТ calculateDiscreteModelCUDA (та пишет скалярную сводку
// x[0]+pi*x[1]+e*x[2], а нам нужен полный вектор X[] на каждом шаге).
//
// Layout вывода:
//   timeDomain[i * AMOUNTOFX + j]  — j-я переменная на i-й итерации.
extern "C" __global__ void fillFSMasterTrajectory(
    const numb* values,
    const numb h,
    const numb* X0,
    const size_t amountOfPointsForSkip,
    const int amountOfPoints,
    numb* timeDomain,
    const volatile int* cancelFlag,
    int*  progressCounter)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    numb X[AMOUNTOFX];
    numb zeros[AMOUNTOFX];
    for (int i = 0; i < AMOUNTOFX; ++i) { X[i] = X0[i]; zeros[i] = 0; }

    // Transient — uncoupled forward (K=0, S1=X → coupling term зануляется).
    // size_t: transientTime/h переваливает за 2^31 при мелком h.
    for (size_t i = 0; i < amountOfPointsForSkip; ++i)
        calculateDiscreteModelforFastSynchro(X, X, zeros, values, h, 1);

    // Save full state at every integration step.
    for (int i = 0; i < amountOfPoints; ++i) {
        // Тик — точка окна мастера: ядро однопоточное, давки на атомике нет.
        if (cancelFlag != nullptr && *cancelFlag != 0) return;
        if (progressCounter != nullptr) atomicAdd(progressCounter, 1);
        for (int j = 0; j < AMOUNTOFX; ++j)
            timeDomain[(size_t)i * AMOUNTOFX + j] = X[j];
        calculateDiscreteModelforFastSynchro(X, X, zeros, values, h, 1);
    }
}

// ---------------------------------------------------------------------------
// История ошибки одной точки аттрактора (PID_TRS, BFN_vecK): тот же цикл
// вперёд-назад, что у calculateDiscreteModelforFastSynchroCUDA, в один поток.
// window — окно мастера этой точки (LW точек, залито fillFSMasterTrajectory из
// состояния точки), icCell — индекс точки (отступ Random IC тот же, что в общем
// расчёте). trace — 2 * cycles * LW, раскладка — см. loopCalculateDiscreteModelForFastSynchro.
extern "C" __global__ void fsTraceAttrCUDA(
    const int LW,
    const numb h,
    const numb* values,
    const numb* kF,
    const numb* kB,
    const int cycles,
    const numb maxValue,
    numb* window,
    const numb* initSlave,
    const int icRandomOffset,
    const numb icEps,
    const unsigned long long icSeed,
    const unsigned long long icCell,
    const int gsWarmup,
    numb* trace,
    const volatile int* cancelFlag,
    int*  progressCounter)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    loopCalculateDiscreteModelForFastSynchro(initSlave, values, h, kF, kB, (numb)cycles, LW, AMOUNTOFX,
        maxValue, window, 0, icRandomOffset, icEps, icSeed, icCell, gsWarmup,
        cancelFlag, progressCounter, trace);
}

// ---------------------------------------------------------------------------
// GN_TRS — восстановление старта окна по ОДНОЙ наблюдаемой переменной методом
// Гаусса–Ньютона (вкладка GN_TRS). Обратного прохода и связи нет.
//
// Окно мастера: M[i], i = 0..LW-1 (тот же timeDomain, что у FS). Приёмнику
// известна только переменная obs. Неизвестные — остальные m = AMOUNTOFX-1
// переменных старта; переменная obs старта берётся из сигнала точно.
//
//   1. Старт: k ближайших окон банка (независимая свободная траектория модели)
//      по первым p отсчётам переменной obs. Окна банка ближе p отсчётов друг к
//      другу — один и тот же участок (окно Тейлера): из них берётся лучшее.
//   2. Из каждого кандидата — Гаусс–Ньютон на всём окне. Невязка
//      r_i = M_obs[i] − X_obs[i]; якобиан по скрытым переменным — разностный
//      (m клонов со сдвигом δ_k = fdRel·max(1, |x_k|)), сразу в QR поворотами
//      Гивенса. Шаг делится пополам, пока невязка не упадёт (до 8 раз).
//   3. Победитель — кандидат с наименьшей невязкой переменной obs (ошибку
//      относительно мастера приёмник не знает).
//   4. Оценка — по error_estim (0, 1, 2, 4, 5, 6; см. шаг 3 в ядре), ошибка по
//      переменным g_fsErrVar (fsErrRange). NaN — ни один кандидат не дал
//      конечной невязки.
//
// outWork[idx] — число шагов схемы (все траектории, все кандидаты, без поиска).

#define GN_KMAX 8
#define GN_M    (AMOUNTOFX > 1 ? AMOUNTOFX - 1 : 1)
// NVRTC не знает макросов INFINITY/NAN (нет math.h). В float 1e300 даёт inf.
#define GN_INF  ((numb)1e300)

__device__ __forceinline__ void gnModelStep(numb* X, const numb* values, const numb h, numb* zeros)
{
    // Тот же вызов, что в fillFSMasterTrajectory: шаг модели совпадает с шагом
    // мастера бит-в-бит, и на точном старте невязка равна нулю.
    calculateDiscreteModelforFastSynchro(X, X, zeros, values, h, 1);
}

// Проход окна из старта x: сумма квадратов невязки переменной obs; при wantJ —
// ещё R и Qᵀr задачи min ||J d − r|| (Гивенс по строкам). inf — разлёт.
__device__ numb gnPass(const numb* x, const numb* M, const int LW, const int obs,
                       const int* hid, const numb* delta, const bool wantJ,
                       const numb* values, const numb h, const numb maxValue,
                       numb (*R)[GN_M], numb* qtr, double& work)
{
    numb X[AMOUNTOFX], zeros[AMOUNTOFX];
    numb C[GN_M][AMOUNTOFX];
    for (int j = 0; j < AMOUNTOFX; ++j) { X[j] = x[j]; zeros[j] = 0; }
    if (wantJ) {
        for (int k = 0; k < GN_M; ++k) {
            for (int j = 0; j < AMOUNTOFX; ++j) C[k][j] = x[j];
            C[k][hid[k]] += delta[k];
            qtr[k] = 0;
            for (int l = 0; l < GN_M; ++l) R[k][l] = 0;
        }
    }
    numb cost = 0;
    for (int i = 1; i < LW; ++i) {
        gnModelStep(X, values, h, zeros);
        work += 1.0;
        if (wantJ) {
            for (int k = 0; k < GN_M; ++k) gnModelStep(C[k], values, h, zeros);
            work += (double)GN_M;
        }
        if (fsStateDiverged(X, AMOUNTOFX, maxValue)) return GN_INF;
        numb r = M[(size_t)i * AMOUNTOFX + obs] - X[obs];
        cost += r * r;
        if (!wantJ) continue;
        numb row[GN_M];
        for (int k = 0; k < GN_M; ++k) row[k] = (C[k][obs] - X[obs]) / delta[k];
        for (int k = 0; k < GN_M; ++k) {
            const numb a = R[k][k], b = row[k];
            if (b == (numb)0) continue;
            const numb rad = hypot(a, b);
            const numb c = a / rad, s = b / rad;
            R[k][k] = rad;
            for (int l = k + 1; l < GN_M; ++l) {
                const numb t = R[k][l];
                R[k][l] = c * t + s * row[l];
                row[l]  = -s * t + c * row[l];
            }
            const numb t = qtr[k];
            qtr[k] = c * t + s * r;
            r      = -s * t + c * r;
        }
    }
    return isfinite(cost) ? cost : GN_INF;
}

// Ошибка старта окна ||x − M[0]|| по переменным g_fsErrRange — для оценщиков 1, 4–6.
__device__ __forceinline__ numb gnStartError(const numb* x, const numb* M)
{
    int lo, hi;
    fsErrRange(AMOUNTOFX, lo, hi);
    numb e2 = 0;
    for (int j = lo; j < hi; ++j) { const numb e = M[j] - x[j]; e2 += e * e; }
    return sqrt(e2);
}

// Гаусс–Ньютон из старта x (меняется на месте). Возвращает сумму квадратов
// невязки в найденной точке; itTotal — принятые итерации, itTrs — см. ниже.
__device__ numb gnSolve(numb* x, const numb* M, const int LW, const int obs, const int* hid,
                        const int maxIter, const numb fdRel, const numb tolCost,
                        const numb* values, const numb h, const numb maxValue, double& work,
                        int& itTotal, int& itTrs)
{
    numb R[GN_M][GN_M], qtr[GN_M], delta[GN_M], d[GN_M], trial[AMOUNTOFX];
    for (int k = 0; k < GN_M; ++k) delta[k] = fdRel * fmax((numb)1, fabs(x[hid[k]]));
    numb cost = gnPass(x, M, LW, obs, hid, delta, true, values, h, maxValue, R, qtr, work);
    // Оценщик 1: после скольких принятых итераций ошибка старта окна (по
    // переменным fsErrRange) впервые не выше FS_error_trs. 0 — уже на старте.
    itTotal = 0;
    itTrs = (gnStartError(x, M) <= (numb)FS_error_trs) ? 0 : -1;
    for (int it = 0; it < maxIter; ++it) {
        if (!(cost < GN_INF) || cost <= tolCost) break;
        numb rmax = 0;
        for (int k = 0; k < GN_M; ++k) rmax = fmax(rmax, fabs(R[k][k]));
        bool singular = !(rmax > (numb)0);
        for (int k = GN_M - 1; k >= 0 && !singular; --k) {
            numb s = qtr[k];
            for (int l = k + 1; l < GN_M; ++l) s -= R[k][l] * d[l];
            if (fabs(R[k][k]) <= (numb)1e-14 * rmax) { singular = true; break; }
            d[k] = s / R[k][k];
        }
        if (singular) break;
        numb alpha = 1;
        bool accepted = false;
        numb tc = cost;
        for (int hv = 0; hv < 8; ++hv) {
            for (int j = 0; j < AMOUNTOFX; ++j) trial[j] = x[j];
            for (int k = 0; k < GN_M; ++k) trial[hid[k]] += alpha * d[k];
            tc = gnPass(trial, M, LW, obs, hid, delta, false, values, h, maxValue, R, qtr, work);
            if (tc < cost) { accepted = true; break; }
            alpha *= (numb)0.5;
        }
        if (!accepted) break;
        for (int j = 0; j < AMOUNTOFX; ++j) x[j] = trial[j];
        for (int k = 0; k < GN_M; ++k) delta[k] = fdRel * fmax((numb)1, fabs(x[hid[k]]));
        cost = gnPass(x, M, LW, obs, hid, delta, true, values, h, maxValue, R, qtr, work);
        ++itTotal;
        if (itTrs < 0 && gnStartError(x, M) <= (numb)FS_error_trs) itTrs = itTotal;
    }
    return cost;
}

extern "C" __global__ void gnTrsAttrCUDA(
    const int nPts,
    const int LW,                 // точек в окне (amountOfNTPoints)
    const numb h,
    const numb* values,
    const numb* timeDomain,       // окна мастера, шаг между стартами — preScaller
    const int preScaller,
    const numb* bank,             // свободная траектория модели, bankLen точек
    const int bankLen,
    const int obs,                // наблюдаемая переменная
    const int pSearch,            // отсчётов в поиске по банку
    const int kNb,                // кандидатов из банка, 1..GN_KMAX
    const int maxIter,
    const numb fdRel,
    const numb maxValue,
    numb* output,
    numb* outWork,
    const volatile int* cancelFlag,
    int*  progressCounter)
{
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= nPts) return;
    if (cancelFlag != nullptr && *cancelFlag != 0) { output[idx] = fsDivergedError(); outWork[idx] = 0; return; }

    const numb* M = timeDomain + (size_t)idx * (size_t)preScaller * AMOUNTOFX;
    const int K = kNb < 1 ? 1 : (kNb > GN_KMAX ? GN_KMAX : kNb);
    int P = pSearch < 2 ? 2 : pSearch;
    if (P > LW) P = LW;

    // 1. k ближайших окон банка с окном Тейлера.
    numb bd[GN_KMAX]; int bi[GN_KMAX];
    for (int q = 0; q < GN_KMAX; ++q) { bd[q] = GN_INF; bi[q] = -1; }
    for (int b = 0; b + P <= bankLen; ++b) {
        numb dist = 0;
        for (int i = 0; i < P && dist < bd[K - 1]; ++i) {
            const numb e = bank[(size_t)(b + i) * AMOUNTOFX + obs] - M[(size_t)i * AMOUNTOFX + obs];
            dist += e * e;
        }
        if (!(dist < bd[K - 1])) {
            // Хуже худшего — но может быть лучше соседа по Тейлеру; такой случай
            // ниже требует dist < bd[near] <= bd[K-1], так что пропуск верен.
            continue;
        }
        int near = -1;
        for (int q = 0; q < K; ++q)
            if (bi[q] >= 0 && abs(bi[q] - b) < P) { near = q; break; }
        int slot;
        if (near >= 0) {
            if (!(dist < bd[near])) continue;
            slot = near;                         // заменяем соседа по участку
        } else {
            slot = K - 1;                        // вытесняем худшего
        }
        // Вставка с сохранением порядка по возрастанию bd.
        while (slot > 0 && bd[slot - 1] > dist) { bd[slot] = bd[slot - 1]; bi[slot] = bi[slot - 1]; --slot; }
        bd[slot] = dist; bi[slot] = b;
    }

    // 2. Гаусс–Ньютон из каждого кандидата.
    int hid[GN_M];
    {
        int k = 0;
        for (int j = 0; j < AMOUNTOFX && k < GN_M; ++j) if (j != obs) hid[k++] = j;
    }
    numb sigScale = 1;
    for (int i = 0; i < LW; ++i) sigScale = fmax(sigScale, fabs(M[(size_t)i * AMOUNTOFX + obs]));
    const numb epsN = (sizeof(numb) == 4) ? (numb)1.2e-7 : (numb)2.3e-16;
    const numb tolRms = (numb)4 * epsN * sigScale;   // ранняя остановка: невязка на уровне округления
    const numb tolCost = tolRms * tolRms * (numb)(LW - 1);

    double work = 0;
    numb bestCost = GN_INF;
    numb best[AMOUNTOFX], bestStart[AMOUNTOFX];
    int bestIt = 0, bestItTrs = -1;
    for (int j = 0; j < AMOUNTOFX; ++j) { best[j] = (numb)nan(""); bestStart[j] = (numb)nan(""); }
    for (int q = 0; q < K; ++q) {
        if (bi[q] < 0) break;
        numb x[AMOUNTOFX], x0[AMOUNTOFX];
        for (int j = 0; j < AMOUNTOFX; ++j) x[j] = bank[(size_t)bi[q] * AMOUNTOFX + j];
        x[obs] = M[obs];
        for (int j = 0; j < AMOUNTOFX; ++j) x0[j] = x[j];
        int itTotal = 0, itTrs = -1;
        const numb c = gnSolve(x, M, LW, obs, hid, maxIter, fdRel, tolCost, values, h, maxValue, work,
                               itTotal, itTrs);
        if (c < bestCost) {
            bestCost = c; bestIt = itTotal; bestItTrs = itTrs;
            for (int j = 0; j < AMOUNTOFX; ++j) { best[j] = x[j]; bestStart[j] = x0[j]; }
        }
        if (bestCost <= tolCost) break;          // точное попадание — дальше не нужно
    }

    // 3. Оценка победителя (error_estim, переменные — fsErrRange):
    //   0 — RMS ||e|| вдоль окна (точки 0..LW-2) при свободном прогоне из старта;
    //   1 — итераций Гаусса–Ньютона до ||e(t0)|| <= FS_error_trs (maxIter, если не дошёл);
    //   2 — ||e|| в точке LW-2 после свободного прогона;
    //   4 — err_stop / err_start, 5 — log10 того же, 6 — log10 / итераций, где
    //       err_start — ошибка старта из банка, err_stop — найденного старта (в t0).
    // 0 и 2 — log10 с полом FS_error_trs и потолком 3, как у PID_TRS.
    numb res;
    if (!(bestCost < GN_INF)) {
        res = fsDivergedError();
    } else if (error_estim == 1) {
        res = (numb)(bestItTrs >= 0 ? bestItTrs : maxIter);
    } else if (error_estim == 4 || error_estim == 5 || error_estim == 6) {
        const numb ratio = gnStartError(best, M) / gnStartError(bestStart, M);
        if (error_estim == 4)      res = ratio;
        else {
            res = log10(ratio);
            if (error_estim == 6) res = res / (numb)(bestIt > 0 ? bestIt : 1);
        }
    } else {
        numb X[AMOUNTOFX], zeros[AMOUNTOFX];
        for (int j = 0; j < AMOUNTOFX; ++j) { X[j] = best[j]; zeros[j] = 0; }
        int lo, hi;
        fsErrRange(AMOUNTOFX, lo, hi);
        numb acc = 0, e2 = 0;
        for (int i = 0; i <= LW - 2; ++i) {
            if (i > 0) gnModelStep(X, values, h, zeros);
            e2 = 0;
            for (int j = lo; j < hi; ++j) {
                const numb e = M[(size_t)i * AMOUNTOFX + j] - X[j];
                e2 += e * e;
            }
            acc += e2;
        }
        const numb err = (error_estim == 0) ? sqrt(acc / (numb)(LW - 1)) : sqrt(e2);
        if (err <= (numb)FS_error_trs) res = log10((numb)FS_error_trs);
        else                           res = log10(err);
        if (isinf(res) || isnan(res) || res >= 3) res = 3;
    }
    output[idx]  = res;
    outWork[idx] = (numb)work;
    if (progressCounter != nullptr) atomicAdd(progressCounter, 1);
}

// ---------------------------------------------------------------------------
// TRS_Riccati — цикл вперёд-назад, как у PID_TRS, но связь по ОДНОЙ наблюдаемой
// переменной obs с коэффициентом из уравнения Риккати (дискретный расширенный
// фильтр Калмана). На обратном проходе шаг модели идёт с −h, как у FS.
//
// Шаг (знак шага s = ±h):
//   Xp = Φ_s(X);  F = ∂Φ_s/∂X разностями (AMOUNTOFX клонов, δ_k = fdRel·max(1, |x_k|));
//   Pp = F P Fᵀ + Q|h|·I;  S = Pp[o][o] + r/|h|;  K = Pp[:,o] / S;
//   X = Xp + K (m − Xp[o]);  P = Pp − K Pp[o,:],
// m — отсчёт мастера в новой точке. При малом h это фильтр Калмана–Бьюси
// Ṗ = JP + PJᵀ − P hᵀh P / r + Q·I, K = P hᵀ / r. Масштаб задаёт только Q/r,
// поэтому r = 1. P переносится между проходами и циклами; старт P = P0·I.
// pTurn > 0 — подкачка на развороте: в начале каждого прохода, кроме самого
// первого, P <- P + pTurn·I (обратный проход стартует с заметным K).
//
// Слейв стартует так же, как у PID_TRS (Slave init или мастер + случайный
// отступ). Оценщики 0..6 — те же формулы и та же точка измерения, что у PID_TRS
// (ошибка по fsErrRange). 7 — Беннеттин по оператору цикла, линеаризованному
// вдоль мастера: на мастере невязка нулевая, и производная связи — это K(t),
// посчитанный уравнением Риккати вдоль мастера.

#define RC_R ((numb)1)

// Analytic Jacobian: тело rcRhsJacobian подставляет codegen_rhs_jacobian, A = df/dX.
// Якобиан шага F = I + s A + s²/2 A² с A в середине шага (X + Xp)/2: совпадает
// с якобианом CD до O(h³) и при s -> -s обратим с той же точностью.
#define RC_ANALYTIC_JAC {{RC_ANALYTIC_JAC}}
#if RC_ANALYTIC_JAC
__device__ __forceinline__ void rcRhsJacobian(const numb* X, const numb* a, numb* J)
{
{{RC_JAC_BODY}}
}
#endif

__device__ __forceinline__ void rcStep(numb* X, numb* P, const numb mNext, const int obs,
                                       const numb* values, const numb hs, const numb Q,
                                       const numb fdRel, numb* zeros, const bool moveX)
{
    const numb ah = fabs(hs);
    numb Xp[AMOUNTOFX], F[AMOUNTOFX * AMOUNTOFX];
    for (int j = 0; j < AMOUNTOFX; ++j) Xp[j] = X[j];
    gnModelStep(Xp, values, hs, zeros);
#if RC_ANALYTIC_JAC
    (void)fdRel;
    {
        numb Xm[AMOUNTOFX], A[AMOUNTOFX * AMOUNTOFX];
        for (int j = 0; j < AMOUNTOFX; ++j) Xm[j] = (numb)0.5 * (X[j] + Xp[j]);
        rcRhsJacobian(Xm, values, A);
        const numb h2 = (numb)0.5 * hs * hs;
        for (int i = 0; i < AMOUNTOFX; ++i)
            for (int j = 0; j < AMOUNTOFX; ++j) {
                numb a2 = 0;
                for (int k = 0; k < AMOUNTOFX; ++k) a2 += A[i * AMOUNTOFX + k] * A[k * AMOUNTOFX + j];
                F[i * AMOUNTOFX + j] = ((i == j) ? (numb)1 : (numb)0) + hs * A[i * AMOUNTOFX + j] + h2 * a2;
            }
    }
#else
    for (int k = 0; k < AMOUNTOFX; ++k) {
        numb Xc[AMOUNTOFX];
        for (int j = 0; j < AMOUNTOFX; ++j) Xc[j] = X[j];
        const numb d = fdRel * fmax((numb)1, fabs(X[k]));
        Xc[k] += d;
        gnModelStep(Xc, values, hs, zeros);
        // Деление в FP64 дорогое: одно на столбец, дальше умножение.
        const numb rd = (numb)1 / d;
        for (int j = 0; j < AMOUNTOFX; ++j) F[j * AMOUNTOFX + k] = (Xc[j] - Xp[j]) * rd;
    }
#endif
    // Pp = F P Fᵀ + Q|h| I. P симметрична, поэтому Pp и новая P считаются только в
    // верхнем треугольнике (j >= i) и отражаются: симметрия точная, без усреднения.
    numb FP[AMOUNTOFX * AMOUNTOFX], Pp[AMOUNTOFX * AMOUNTOFX];
    for (int i = 0; i < AMOUNTOFX; ++i)
        for (int j = 0; j < AMOUNTOFX; ++j) {
            numb s = 0;
            for (int k = 0; k < AMOUNTOFX; ++k) s += F[i * AMOUNTOFX + k] * P[k * AMOUNTOFX + j];
            FP[i * AMOUNTOFX + j] = s;
        }
    for (int i = 0; i < AMOUNTOFX; ++i)
        for (int j = i; j < AMOUNTOFX; ++j) {
            numb s = 0;
            for (int k = 0; k < AMOUNTOFX; ++k) s += FP[i * AMOUNTOFX + k] * F[j * AMOUNTOFX + k];
            s += (i == j) ? Q * ah : (numb)0;
            Pp[i * AMOUNTOFX + j] = s; Pp[j * AMOUNTOFX + i] = s;
        }
    const numb rS = (numb)1 / (Pp[obs * AMOUNTOFX + obs] + RC_R / ah);
    numb K[AMOUNTOFX];
    for (int i = 0; i < AMOUNTOFX; ++i) K[i] = Pp[i * AMOUNTOFX + obs] * rS;
    if (moveX) {
        const numb e = mNext - Xp[obs];
        for (int i = 0; i < AMOUNTOFX; ++i) X[i] = Xp[i] + K[i] * e;
    }
    for (int i = 0; i < AMOUNTOFX; ++i)
        for (int j = i; j < AMOUNTOFX; ++j) {
            const numb s = Pp[i * AMOUNTOFX + j] - K[i] * Pp[obs * AMOUNTOFX + j];
            P[i * AMOUNTOFX + j] = s; P[j * AMOUNTOFX + i] = s;
        }
    // Коэффициент этого шага — для клонов Беннеттина (оценщик 7).
    for (int i = 0; i < AMOUNTOFX; ++i) zeros[AMOUNTOFX + i] = K[i];
}

// V = eᵀ P⁻¹ e, e = M − Xs по всем переменным: ошибка в единицах неуверенности
// фильтра (функция Ляпунова Калмана–Бьюси). Холецкий в копии P; NaN, если P
// не положительно определена.
__device__ numb rcMahalanobis(const numb* M, const numb* Xs, const numb* P)
{
    numb L[AMOUNTOFX * AMOUNTOFX], y[AMOUNTOFX];
    for (int i = 0; i < AMOUNTOFX; ++i)
        for (int j = 0; j <= i; ++j) {
            numb s = P[i * AMOUNTOFX + j];
            for (int k = 0; k < j; ++k) s -= L[i * AMOUNTOFX + k] * L[j * AMOUNTOFX + k];
            if (i == j) {
                if (!(s > 0)) return (numb)nan("");
                L[i * AMOUNTOFX + i] = sqrt(s);
            } else {
                L[i * AMOUNTOFX + j] = s / L[j * AMOUNTOFX + j];
            }
        }
    numb v = 0;
    for (int i = 0; i < AMOUNTOFX; ++i) {
        numb s = M[i] - Xs[i];
        for (int k = 0; k < i; ++k) s -= L[i * AMOUNTOFX + k] * y[k];
        y[i] = s / L[i * AMOUNTOFX + i];
        v += y[i] * y[i];
    }
    return v;
}

// Оценщик 7: log10 спектрального радиуса оператора цикла (среднее по циклам
// после прогрева), как fsBenettinCycleExponent у PID_TRS.
__device__ numb rcBenettin(const numb* M, const int LW, const int obs, const numb* values, const numb h,
                           const numb Q, const numb P0, const numb pTurn, const numb fdRel, const numb maxValue,
                           const int cycles, const numb eps, const int gsWarmup)
{
    if (!(eps > 0) || cycles <= 0) return fsDivergedError();
    const int warmup = (gsWarmup <= 0) ? 0 : ((gsWarmup >= cycles) ? cycles - 1 : gsWarmup);
    numb y[AMOUNTOFX * AMOUNTOFX], z[AMOUNTOFX * AMOUNTOFX], den[AMOUNTOFX];
    numb P[AMOUNTOFX * AMOUNTOFX], Xr[AMOUNTOFX], zk[2 * AMOUNTOFX];
    for (int j = 0; j < 2 * AMOUNTOFX; ++j) zk[j] = 0;
    for (int i = 0; i < AMOUNTOFX * AMOUNTOFX; ++i) P[i] = 0;
    for (int i = 0; i < AMOUNTOFX; ++i) P[i * AMOUNTOFX + i] = P0;
    for (int k = 0; k < AMOUNTOFX; ++k)
        for (int j = 0; j < AMOUNTOFX; ++j)
            y[k * AMOUNTOFX + j] = M[j] + ((k == j) ? eps : (numb)0);
    numb sumLog10 = 0; int counted = 0;
    for (int m = 0; m < cycles; ++m) {
        for (int dir = 0; dir < 2; ++dir) {
            if (pTurn > 0 && (m > 0 || dir > 0))
                for (int i = 0; i < AMOUNTOFX; ++i) P[i * AMOUNTOFX + i] += pTurn;
            const numb hs = dir == 0 ? h : -h;
            for (int s = 0; s < LW - 1; ++s) {
                const int i  = dir == 0 ? s : LW - 1 - s;      // точка мастера до шага
                const int in = dir == 0 ? i + 1 : i - 1;       // после шага
                for (int j = 0; j < AMOUNTOFX; ++j) Xr[j] = M[(size_t)i * AMOUNTOFX + j];
                rcStep(Xr, P, M[(size_t)in * AMOUNTOFX + obs], obs, values, hs, Q, fdRel, zk, false);
                for (int k = 0; k < AMOUNTOFX; ++k) {
                    numb* yk = y + k * AMOUNTOFX;
                    gnModelStep(yk, values, hs, zk);
                    const numb e = M[(size_t)in * AMOUNTOFX + obs] - yk[obs];
                    for (int j = 0; j < AMOUNTOFX; ++j) yk[j] += zk[AMOUNTOFX + j] * e;
                }
            }
        }
        for (int k = 0; k < AMOUNTOFX; ++k)
            if (fsStateDiverged(y + k * AMOUNTOFX, AMOUNTOFX, maxValue)) return fsDivergedError();
        for (int k = 0; k < AMOUNTOFX; ++k)
            for (int j = 0; j < AMOUNTOFX; ++j) y[k * AMOUNTOFX + j] -= M[j];
        gramSchmidtProcess(y, z, AMOUNTOFX, den);
        if (!(den[0] > 0)) return fsDivergedError();
        if (m >= warmup) { sumLog10 += log10(den[0] / eps); ++counted; }
        for (int k = 0; k < AMOUNTOFX; ++k)
            for (int j = 0; j < AMOUNTOFX; ++j)
                y[k * AMOUNTOFX + j] = M[j] + z[k * AMOUNTOFX + j] * eps;
    }
    return sumLog10 / (numb)counted;
}

extern "C" __global__ void rcTrsAttrCUDA(
    const int nPts,
    const int LW,                 // точек в окне (amountOfNTPoints)
    const numb h,
    const numb* values,
    const numb* timeDomain,       // окна мастера, шаг между стартами — preScaller
    const int preScaller,
    const numb* initSlave,
    const int icRandomOffset,
    const numb icEps,
    const unsigned long long icSeed,
    const int gsWarmup,
    const int cycles,             // iterOfSynchr
    const int obs,
    const numb Q,
    const numb P0,
    const numb pTurn,             // подкачка P на развороте, 0 — выкл.
    const numb fdRel,
    const numb maxValue,
    numb* output,
    const volatile int* cancelFlag,
    int*  progressCounter,
    // История ошибки одной точки (nPts = 1): cellBase — индекс точки для отступа
    // Random IC, trace — 2 * cycles * LW, trace[(2m + dir) * LW + i] = ||M[i] − Xs||
    // в точке i окна, dir 0 — вперёд, 1 — назад. Ранних выходов и Беннеттина нет.
    // Вторая половина буфера (ещё 2 * cycles * LW) — V = eᵀP⁻¹e в тех же точках.
    // Обычный расчёт: 0 и nullptr.
    const int cellBase,
    numb* trace)
{
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= nPts) return;
    if (cancelFlag != nullptr && *cancelFlag != 0) { output[idx] = fsDivergedError(); return; }
    const numb* M = timeDomain + (size_t)idx * (size_t)preScaller * AMOUNTOFX;

    if (error_estim == 7 && trace == nullptr) {
        output[idx] = rcBenettin(M, LW, obs, values, h, Q, P0, pTurn, fdRel, maxValue, cycles, icEps, gsWarmup);
        if (progressCounter != nullptr) atomicAdd(progressCounter, 1);
        return;
    }

    numb Xs[AMOUNTOFX], P[AMOUNTOFX * AMOUNTOFX], zk[2 * AMOUNTOFX];
    for (int j = 0; j < 2 * AMOUNTOFX; ++j) zk[j] = 0;
    for (int i = 0; i < AMOUNTOFX * AMOUNTOFX; ++i) P[i] = 0;
    for (int i = 0; i < AMOUNTOFX; ++i) P[i * AMOUNTOFX + i] = P0;
    for (int j = 0; j < AMOUNTOFX; ++j)
        Xs[j] = icRandomOffset ? M[j] + icEps * fsRandSymmetric(icSeed, (unsigned long long)(idx + cellBase), j) : initSlave[j];

    int lo, hi;
    fsErrRange(AMOUNTOFX, lo, hi);
    numb err_start = 0;
    for (int j = lo; j < hi; ++j) { const numb e = M[j] - Xs[j]; err_start += e * e; }
    err_start = sqrt(err_start);

    numb* traceV = (trace != nullptr) ? trace + (size_t)2 * (size_t)cycles * (size_t)LW : nullptr;
    numb rms = 0;
    numb res = 0; bool done = false;
    for (int m = 0; m < cycles && !done; ++m) {
        if (pTurn > 0 && m > 0)
            for (int i = 0; i < AMOUNTOFX; ++i) P[i * AMOUNTOFX + i] += pTurn;
        for (int i = 0; i < LW - 1; ++i) {
            numb e2 = 0;
            for (int j = lo; j < hi; ++j) { const numb e = M[(size_t)i * AMOUNTOFX + j] - Xs[j]; e2 += e * e; }
            if (trace != nullptr) {
                trace[(size_t)(2 * m) * LW + i]  = sqrt(e2);
                traceV[(size_t)(2 * m) * LW + i] = rcMahalanobis(M + (size_t)i * AMOUNTOFX, Xs, P);
            }
            if (error_estim == 0 && m == cycles - 1) rms += e2;
            if ((error_estim == 1 && i == LW - 2) || (error_estim == 2 && m == cycles - 1 && i == LW - 2)) rms = e2;
            if (error_estim == 3 && trace == nullptr && sqrt(e2) <= (numb)FS_error_trs) { res = (numb)(i + 1) * h; done = true; break; }
            rcStep(Xs, P, M[(size_t)(i + 1) * AMOUNTOFX + obs], obs, values, h, Q, fdRel, zk, true);
        }
        if (done) break;
        if (trace != nullptr) {
            trace[(size_t)(2 * m) * LW + LW - 1]  = fsErrNorm(M + (size_t)(LW - 1) * AMOUNTOFX, Xs, lo, hi);
            traceV[(size_t)(2 * m) * LW + LW - 1] = rcMahalanobis(M + (size_t)(LW - 1) * AMOUNTOFX, Xs, P);
        }
        if (error_estim == 1) {
            if (trace == nullptr && sqrt(rms) <= (numb)FS_error_trs) { res = (numb)(m + 1); done = true; break; }
            rms = 0;
        }
        if (pTurn > 0)
            for (int i = 0; i < AMOUNTOFX; ++i) P[i * AMOUNTOFX + i] += pTurn;
        for (int i = LW - 1; i > 0; --i) {
            if (trace != nullptr) {
                trace[(size_t)(2 * m + 1) * LW + i]  = fsErrNorm(M + (size_t)i * AMOUNTOFX, Xs, lo, hi);
                traceV[(size_t)(2 * m + 1) * LW + i] = rcMahalanobis(M + (size_t)i * AMOUNTOFX, Xs, P);
            }
            rcStep(Xs, P, M[(size_t)(i - 1) * AMOUNTOFX + obs], obs, values, -h, Q, fdRel, zk, true);
        }
        if (trace != nullptr) {
            trace[(size_t)(2 * m + 1) * LW]  = fsErrNorm(M, Xs, lo, hi);
            traceV[(size_t)(2 * m + 1) * LW] = rcMahalanobis(M, Xs, P);
        }
    }

    if (!done) {
        if (error_estim == 4 || error_estim == 5 || error_estim == 6) {
            numb err_stop = 0;
            for (int j = lo; j < hi; ++j) { const numb e = M[j] - Xs[j]; err_stop += e * e; }
            const numb ratio = sqrt(err_stop) / err_start;
            res = (error_estim == 4) ? ratio
                : ((error_estim == 5) ? log10(ratio) : log10(ratio) / (numb)cycles);
        } else if (error_estim == 1) {
            res = (numb)cycles;                     // как у PID_TRS: порог не достигнут
        } else if (error_estim == 3) {
            res = (numb)LW * h;                     // как у PID_TRS
        } else {
            numb err = (error_estim == 0) ? sqrt(rms / (numb)(LW - 1)) : sqrt(rms);
            if (err <= (numb)FS_error_trs) res = log10((numb)FS_error_trs);
            else                           res = log10(err);
            if (isinf(res) || isnan(res) || res >= 3) res = 3;
        }
    }
    output[idx] = res;
    if (progressCounter != nullptr) atomicAdd(progressCounter, 1);
}
