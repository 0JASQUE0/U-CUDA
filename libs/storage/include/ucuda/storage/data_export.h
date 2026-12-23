#pragma once
// data_export — shared CSV writer for plot results.
// Both `parametric_engine` (during compute, when csv_save_enabled is on) and `gui` (on right-click
// "Export data...") call into this module so the on-disk format stays identical byte-for-byte: the
// engine streams chunked rows, the GUI dumps the full in-memory result, and both share the same
// per-row formatter and `_config.csv` writer.
// Snapshot structs are tiny PODs captured by the engine at run start and carried inside the
// corresponding *Result, so the GUI can reproduce the `_config.csv` header after compute (when the
// original Request is gone).

#include "ucuda/domain/export_snapshot.h"
#include "ucuda/domain/configCUDA.h"   // ucuda_node_value — узел сетки, общий с ядром
#include <cstddef>
#include <fstream>
#include <string>
#include <vector>
#include "ucuda/domain/rqa.h"   // rqa::Result / rqa::Config для export_rqa

// Forward declarations of result types defined in parametric_engine.h. The
// .cpp pulls in the full header; consumers of this header that only need the
// snapshot structs do not need parametric_engine.h.
struct Bifurcation1DResult;
struct Bifurcation2DResult;
struct Dft1DResult;
struct LLE1DResult;
struct LLE2DResult;
struct LS1DResult;
struct LS2DResult;
struct BasinsResult;
struct FastSyncResult;
struct FastSyncTrace;
struct OrderResult;
struct PerfResult;
struct StabilityResult;
struct ErrTimeResult;
// AnalysisResult is defined in analysis_session.h.
struct AnalysisResult;
struct PrecisionOutput;

namespace data_export {

// Preserve the worker's decimal fields verbatim. Missing originals are an export error.
bool export_precision(const std::string& source, const std::string& path);
// The ImGui field is UTF-8. A failed copy is reported independently of the calculation.
void autosave_precision(PrecisionOutput& output, const std::string& utf8_path);

// Engine-side writers. Engine calls these in chunked-streaming loops; the GUI
// calls them as part of export_*. Keeping them in this module means the row
// format only exists in one place.

// Writes the _config.csv header for a 1D classical bifurcation run. The
// caller passes an already-opened ofstream; this function sets precision
// itself, matching engine behaviour.
void write_bif1d_config(std::ofstream& out, const Bif1DSnapshot& s);

// Writes one parameter-bin's worth of rows for a 1D bifurcation. Mirrors the engine's inner loop:
//   npeaks ==  0 → "<param>, 0, 0\n"
//   npeaks == -1 → "<param>, 0, -1\n"
//   npeaks >   0 → npeaks rows of "<param>, <peak[j]>, <time[j]>\n"
// `peaks` and `times` must point to npeaks valid doubles when npeaks > 0.
void write_bif1d_rows(std::ofstream& out,
                      double param, int npeaks,
                      const double* peaks, const double* times);

// Value of linear grid node idx — the kernel's own node (ucuda_node_value, configCUDA.h), so the
// exported x is bit for bit the parameter the point was computed at. It used to be its own
// lo + (hi-lo)*idx/(n-1), which differed from the kernel in the last bits (and returned lo, not
// hi, for a one-point grid).
inline double param_value_at(std::size_t idx, int n_pts, double lo, double hi) {
    return (double)ucuda_node_value((int)idx, n_pts, (numb)lo, (numb)hi);
}

// 1D DFT. Engine writes 3 files sharing one path prefix: <path>_config.csv (human-readable
// metadata, write_dft1d_config), <path>_AkCOS.csv and <path>_BkSIN.csv (write_dft1d_header once +
// write_dft1d_matrix per chunk / in full). Header rows use COMMA separators (unlike
// write_basins_ranges' space separator) to stay byte-compatible with the pre-existing MATLAB script
// that reads these files, and with hostLibrary.cu's own bifurcation_DFT_1D.
void write_dft1d_config(std::ofstream& out, const Dft1DSnapshot& s);

// Writes the 2 header rows: "range_lo, range_hi\n" then "freq_lo, freq_hi\n".
// Call once per file (AkCOS/BkSIN) before any data rows.
void write_dft1d_header(std::ofstream& out, const Dft1DSnapshot& s);

// Appends `n_rows` rows of `n_freq` comma-separated values, starting at
// matrix[row_offset*n_freq]. Called once per chunk by the engine (streaming
// append) and once with the full matrix (row_offset=0) by export_dft1d.
void write_dft1d_matrix(std::ofstream& out, const double* matrix,
                        std::size_t row_offset, int n_rows, int n_freq);

// LLE1D / LS1D — same row shape as engine (chunked append).
void write_lle1d_config(std::ofstream& out, const LLE1DSnapshot& s);
void write_lle1d_row(std::ofstream& out, double param, double lyapunov);

void write_ls1d_config(std::ofstream& out, const LS1DSnapshot& s);
void write_ls1d_row(std::ofstream& out, double param,
                    const double* exponents, int n_exponents);

// 2D writers operate on the whole grid (engine calls AFTER chunked compute
// loop finishes, on res.values which is already in user ordering). This drops
// the chunked / kernel-order layout the engine used to emit, in favour of a
// clean row-per-Y grid that GUI export can reproduce trivially.
void write_bif2d_config(std::ofstream& out, const Bif2DSnapshot& s);
void write_bif2d_grid(std::ofstream& out, int n_pts, const double* values);

void write_lle2d_config(std::ofstream& out, const LLE2DSnapshot& s);
void write_lle2d_grid(std::ofstream& out, int n_pts, const double* values);

// LS2D: one row per cell (in user row-major order), n_exponents values per
// cell. Cell layout in res.values is per-plane (k*n*n + iy*n + ix), so the
// writer transposes from "plane-major" to "cell-major" on the fly.
void write_ls2d_config(std::ofstream& out, const LS2DSnapshot& s);
void write_ls2d_cells(std::ofstream& out, int n_pts, int n_exponents,
                      const double* values);

// Basins. Engine writes a 4-file set sharing one path prefix: <path> (basin
// indices, int), <path>_1.csv (avg_peaks, double), <path>_2.csv (avg_intervals,
// double), <path>_3.csv (helpful_array, int). Each data file is preceded by
// a 2-line ranges header (axis_x_lo axis_x_hi / axis_y_lo axis_y_hi).
void write_basins_config(std::ofstream& out, const BasinsSnapshot& s);
void write_basins_ranges(std::ofstream& out, const BasinsSnapshot& s);
void write_basins_grid_int(std::ofstream& out, int n_pts, const int* values);
void write_basins_grid_double(std::ofstream& out, int n_pts, const double* values);

// FastSync — engine + GUI share these writers so the on-disk format is byte-identical (the
// engine-side path was added by PR #49).
//   mode 0: <path> header "<var0>,...,<varN-1>,sync_error\n" + row per traj point. The engine
//           optionally calls write_fastsync_config separately; the GUI export always writes both.
//   mode 1: <path> two-line ranges header + n×n grid (row per Y) of sync errors, comma-separated.
void write_fastsync_config(std::ofstream& out, const FastSyncSnapshot& s);
void write_fastsync_attractor(std::ofstream& out, const FastSyncResult& res,
                              const std::vector<std::string>& var_names);
void write_fastsync_grid(std::ofstream& out, const FastSyncResult& res,
                         double axis_x_lo, double axis_x_hi,
                         double axis_y_lo, double axis_y_hi);

// GUI entry points. Writes both <path> (data) and <path>_config.csv (header).
// Returns false if any file could not be opened; partial writes are possible
// only if disk fills mid-write. The caller is responsible for choosing `path`
// via a save-file dialog (or any other source).

bool export_bif1d(const Bifurcation1DResult& res, const std::string& path);
bool export_dft1d (const Dft1DResult&         res, const std::string& path);
bool export_lle1d(const LLE1DResult&         res, const std::string& path);
// LS exports with classification use the headless header and plane order.
bool export_ls1d (const LS1DResult&          res, const std::string& path);
bool export_bif2d(const Bifurcation2DResult& res, const std::string& path);
bool export_lle2d(const LLE2DResult&         res, const std::string& path);
bool export_ls2d (const LS2DResult&          res, const std::string& path);
bool export_basins(const BasinsResult&       res, const std::string& path);
bool export_fastsync(const FastSyncResult&   res, const std::string& path);
// История ошибки одной точки (окно «Error per iteration»): <path> — столбцы t, fwd_1, bwd_1, ...
// (строка i — точка окна, t = i*h; ячейка без данных пустая), <path>_config.csv — настройки
// расчёта (res.snapshot) и сама точка.
bool export_fastsync_trace(const FastSyncResult& res, const FastSyncTrace& tr, const std::string& path);

// Order / Performance — снимок настроек для <path>_config.csv. Результат
// движка не носит ни схемы, ни параметров системы (в отличие от остальных
// вкладок, где снимок кладётся внутрь Result самим движком), поэтому его
// приносит GUI: у Order оба расчёта строятся из одного конфига вкладки.
struct OrderSnapshot {
    std::string scheme;
    std::string axis_x_name = "x";
    std::string axis_y_name = "y";
    std::vector<std::string> var_names;
    std::vector<std::string> param_names;
    std::vector<double> initial_conditions;
    std::vector<double> values;          // a[], values[0] = symmetry s
    double h = 0.0, t_max = 0.0, max_value = 0.0;
    bool   snap_steps = true;
    bool   endpoint_only = false;
    // Устройство расчёта. Для замеров времени это ГЛАВНАЯ строка файла: GPU
    // меряет ядро с replicas нитями, CPU — одну траекторию последовательно, и
    // числа между устройствами не сопоставимы ни в каком масштабе. Два поля
    // ниже — настройки NVRTC, и на CPU они не значат ничего; writer их там и
    // не печатает, чтобы файл не выглядел снятым на GPU.
    bool   use_gpu = true;
    bool   gpu_fmad = true;
    // Раздельная компиляция NVRTC (Settings -> Split compilation). Для замеров
    // времени это не деталь: со split-компиляцией шаг не встраивается в ядро, и
    // одна и та же задача считается в разы дольше. Файлы, снятые при разном
    // значении, между собой не сравнимы.
    bool   gpu_rdc = false;
    // Только Performance.
    int repeats = 0, warmup = 0, replicas = 0;
    std::string ref_scheme;          // пусто — эталон не считался
    int         ref_substeps = 0;
    // Адаптивный шаг вкладки (узлы — tol): строка настроек для _config.csv, пусто — Fixed.
    std::string adaptive_desc;

    // Только Stability. Начальные условия и время счёта для неё смысла не
    // имеют (шаг делается один, от базисных векторов), зато имеют смысл
    // настройки теста и то, в какие a[] легли элементы матрицы.
    double      stab_k = 0.0, stab_r = 0.0, stab_h = 0.0;
    std::string stab_slots;          // "a = a[1], b = a[2], c = a[3], d = a[4]"
    // Допуск области предпочтительности — с вкладки на момент экспорта: в
    // результат он не входит (применяется при отрисовке).
    double      stab_pref_tol = 1.0;
};

// Order: <path> — по строке на узел (1D) или на ячейку (2D):
//   1D: "x,h_eff,p,E1,E2,status"
//   2D: "x,y,h_eff,p,E1,E2,status" в row-major порядке сетки
// status — код OrderStatus (0 ok, 1 diverged, 2 floor, 3 p<=0).
bool export_order(const OrderResult& res, const OrderSnapshot& snap, const std::string& path);

// Performance: <path> — по строке на узел,
//   "x,h_eff,n_steps,E1,E2,E_ref,t_min_us,t_avg_us,t_max_us,status".
// E_ref = max|y_h - y_ref| против эталонного метода (пусто, если не считался).
// Время — микросекунды НА ОДИН запуск ядра, без копирований и компиляции
// (см. PerfRequest). Узел, на котором замера не было, оставляет ячейки времени
// пустыми, а не нулями.
bool export_perf(const PerfResult& res, const OrderSnapshot& snap, const std::string& path);

// Error(t): <path> — по строке на точку графика, "t,E[,E_richardson],d_<var>...".
// Точка — максимум по своей корзине узлов (ErrTimeResult::stride); итоговые max
// и RMS по всем узлам, референс и норма — в _config.csv. ref_scheme снимка —
// схема референса, когда он не h/2.
bool export_errt(const ErrTimeResult& res, const OrderSnapshot& snap, const std::string& path);

// Stability: <path> — по строке на ячейку в row-major порядке сетки,
//   "sigma,omega,rho,stable,status".
// stable — 1 при rho <= 1, иначе 0; у непосчитанной ячейки поле пустое, как и
// rho. status — код StabilityStatus (0 ok, 1 матрица не построилась или шаг
// дал nan/inf). Настройки теста (k, r, h) и элементы матрицы в нём не
// печатаются построчно: они одинаковы для всей карты и уходят в _config.csv.
bool export_stability(const StabilityResult& res, const OrderSnapshot& snap,
                      const std::string& path);

// Границы областей из окна «Stability bounds»: одна ломаная — одна группа
// строк "tab,scheme,boundary,tolerance,line,sigma,omega". line — номер ломаной
// внутри границы (с нуля); между ломаными разрывов-NaN в файле нет.
// xy — точки ломаных подряд, разделитель — пара NaN (как в stability_contour).
struct StabBoundExport {
    std::string tab, scheme, boundary;   // boundary: "stability" / "preference"
    double tolerance = 0.0;              // у "stability" не печатается
    const std::vector<double>* xy = nullptr;
};
bool export_stability_bounds(const std::vector<StabBoundExport>& items, const std::string& path);

// Phase / TimeSeries — there is no engine-side CSV; the format is defined
// fresh here. <path>_config.csv carries scheme + params + ICs + integration
// settings; <path> carries one row per step, ALL initial conditions side by
// side in that single file:
//   1 IC  — "t, x0, x1, ..., xN-1" (unchanged; external scripts read it);
//   K ICs — "t" then one block of N columns per IC, headed
//           "<var> [<IC label>]" (label commas/newlines folded to ';',
//           an empty label falls back to "IC <k+1>").
// Trajectories shorter than the longest one leave their trailing cells empty
// rather than zero-filled. Раньше на K НУ писалось K отдельных файлов
// <path>_ic0.csv/_ic1.csv/..., что заставляло склеивать их вручную.
// RQA. Пишет ТРИ файла:
//   <path>              — матрица РАССТОЯНИЙ n x n (не бинарная: она восстанавливается порогом
//                         eps, который лежит в _config.csv, а обратно из бинарной ничего не
//                         восстановить — экспорт должен быть без потерь);
//   <path>_config.csv   — параметры фазового расчёта + все настройки RQA и фактические n/dt/eps;
//   <path>_rqa.csv      — таблица метрик "имя, значение" (NaN пишется как nan).
bool export_rqa(const rqa::Result& r, const rqa::Config& cfg, int ic,
                const PhaseSnapshot& snapshot, const std::string& path);

bool export_phase(const AnalysisResult& res, const PhaseSnapshot& snapshot,
                  const std::string& path);

} // namespace data_export
