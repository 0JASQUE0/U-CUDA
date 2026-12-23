#include "ucuda/storage/data_export.h"
#include "ucuda/domain/analysis_types.h"
#include "ucuda/domain/analysis_session.h"   // AnalysisResult for Phase export
#include "ucuda/domain/configCUDA.h"         // set_precision

#include <iomanip>
#include <filesystem>
#include <cstddef>
#include <cmath>

namespace data_export {

namespace {
namespace fs = std::filesystem;

fs::path with_suffix(fs::path base, const std::string& suffix)
{
    base += suffix;
    return base;
}

void copy_precision_file(const fs::path& src, const fs::path& dest)
{
    std::error_code ec;
    if (fs::equivalent(src, dest, ec)) return;
    fs::copy_file(src, dest, fs::copy_options::overwrite_existing);
}

void copy_precision_inputs(const fs::path& dir, const fs::path& base)
{
    const auto job = dir / "job.txt";
    copy_precision_file(job, with_suffix(base, "_job.txt"));
    copy_precision_file(dir / "meta.json", with_suffix(base, "_meta.json"));
    // The job contains the actual parameters before conversion to display doubles.
    std::ifstream input(job);
    std::ofstream config(with_suffix(base, "_config.csv"));
    config << "key,value\n";
    std::string line;
    while (std::getline(input, line)) {
        const auto sep = line.find('=');
        if (sep == std::string::npos) throw std::runtime_error("Invalid job.txt");
        config << line.substr(0, sep) << ',' << std::quoted(line.substr(sep + 1), '"', '"') << '\n';
    }
    config.close();
    if (!input.eof() || !config) throw std::runtime_error("Cannot export " + base.u8string() + "_config.csv");
}

void copy_precision(const fs::path& src, fs::path dest, const std::vector<std::string>& additional_ics = {})
{
    if (fs::is_directory(dest)) dest /= with_suffix(src.parent_path().filename(), ".csv");
    if (dest.extension().empty()) dest += ".csv";
    if (!fs::is_regular_file(src)) throw std::runtime_error("Missing original CSV");
    const bool replacing = fs::exists(dest);
    if (replacing && fs::equivalent(src, dest)) return;
    auto check_inputs = [&](const fs::path& dir) {
        if (replacing && fs::equivalent(dir, fs::absolute(dest).parent_path()))
            throw std::runtime_error("Cannot overwrite files in the original job directory");
        if (!fs::is_regular_file(dir / "job.txt") || !fs::is_regular_file(dir / "meta.json"))
            throw std::runtime_error("Missing worker inputs or metadata");
    };
    check_inputs(src.parent_path());
    for (const auto& dir : additional_ics) check_inputs(fs::u8path(dir));
    copy_precision_file(src, dest);
    dest.replace_extension();
    // Keep diagnostics and classification tables alongside the full-precision values.
    const char* peaks = src.filename() == "trajectories.csv" ? "trajectory_peaks.csv" : "peaks.csv";
    const char* adaptive = src.filename() == "trajectories.csv" ? "trajectory_adaptive.csv" : "adaptive.csv";
    for (const char* name : {"steps.csv", "errors.csv", "error_summary.csv", "network.csv",
                             "adaptive_performance.csv", "classification.csv", "populations.csv", "synchrony.csv",
                             "body.cpp", "ref_body.cpp", "adaptive_source.cpp", "ref_adaptive_source.cpp", peaks, adaptive}) {
        const auto side = src.parent_path() / name;
        if (fs::exists(side)) copy_precision_file(side, with_suffix(dest, std::string("_") + name));
    }
    copy_precision_inputs(src.parent_path(), dest);
    for (size_t i = 0; i < additional_ics.size(); ++i)
        copy_precision_inputs(fs::u8path(additional_ics[i]), with_suffix(dest, "_ic" + std::to_string(i + 1)));
}

bool export_precision_files(const std::string& source, const std::string& path,
                            const std::vector<std::string>& additional_ics)
{
    try {
        // The Windows save dialog returns CP_ACP, while the worker's source is UTF-8.
        copy_precision(fs::u8path(source), fs::path(path), additional_ics);
        return true;
    } catch (const std::exception&) {
        return false;
    }
}
} // namespace

bool export_precision(const std::string& source, const std::string& path)
{
    return export_precision_files(source, path, {});
}

void autosave_precision(PrecisionOutput& output, const std::string& utf8_path)
{
    output.save_error.clear();
    try {
        copy_precision(fs::u8path(output.csv), fs::u8path(utf8_path));
    } catch (const fs::filesystem_error& e) {
        const auto& file = e.path2().empty() ? e.path1() : e.path2();
        output.save_error = file.u8string() + " (error " + std::to_string(e.code().value()) + ")";
    } catch (const std::exception& e) {
        output.save_error = utf8_path + ": " + e.what();
    }
}

// Провенанс арифметики (см. Bif1DSnapshot::gpu_fmad). Одна строка в каждом
// _config.csv: без неё нельзя отличить файл, посчитанный с FMA-контракцией, от
// файла без неё, а на фрактальных границах бассейнов это разные картинки.
// Объявлена до первого использования — writer'ы идут ниже по файлу.
static void write_fmad_line(std::ofstream& out, bool gpu_fmad)
{
    out << "NVRTC --fmad = " << (gpu_fmad ? "on" : "off") << "\n";
}

// Хвост конфига свипа 1D: устройство и раскладка точек по оси. Строки появляются, только когда
// что-то отличается от классического линейного свипа на GPU, — его конфиг не меняется.
template <class Snap>
static void write_sweep_tail(std::ofstream& out, const Snap& s)
{
    if (s.log_scale) out << "log scale = 1\n";
    if (s.continuation) out << "continuation = " << (s.continuation_reverse ? "backward" : "forward") << "\n";
    if (!s.step_control.empty()) out << "step control = " << s.step_control << "\n";
}

template <class Snap>
static void write_device_line(std::ofstream& out, const Snap& s)
{
    if (s.on_cpu) out << "device = CPU\n";
    else          write_fmad_line(out, s.gpu_fmad);
}

// Хвост конфига кривой LLE/LS 1D: устройство, транзиент касательных векторов, раскладка свипа.
template <class Snap>
static void write_curve1d_tail(std::ofstream& out, const Snap& s)
{
    write_device_line(out, s);
    if (s.vectorTransient > 0) out << "vector transient = " << s.vectorTransient << "\n";
    write_sweep_tail(out, s);
}

// x точки i — той же функцией, что у графика (sweep_value_at в gui.cpp): цепочка
// continuation идёт в своём порядке (backward — от hi), лог-шкала — по степеням.
// Линейный классический свип — param_value_at, тот же узел, что у ядра (ucuda_node_value).
template <class Snap>
static double curve1d_x(const Snap& s, int i, int n)
{
    const bool log_ok = s.log_scale && s.range_lo > 0.0 && s.range_hi > 0.0;
    if (s.continuation || s.continuation_reverse)
        return (double)ucuda_node_value_cont(i, n, (numb)s.range_lo, (numb)s.range_hi, log_ok,
                                             s.continuation_reverse);
    if (log_ok) return (double)ucuda_node_value_log(i, n, (numb)s.range_lo, (numb)s.range_hi);
    return param_value_at(static_cast<std::size_t>(i), n, s.range_lo, s.range_hi);
}

// Bif1D

void write_bif1d_config(std::ofstream& out, const Bif1DSnapshot& s)
{
    if (!out.is_open()) return;
    out << std::setprecision(set_precision);

    out << "1D classical bifurcation\n";
    out << "Parameter estimation\n";

    const int nv = static_cast<int>(s.values.size());
    out << "a[" << nv << "] = { ";
    for (int kk = 0; kk < nv; ++kk) {
        out << s.values[kk];
        if (kk != nv - 1) out << ", "; else out << " }\n";
    }
    const int nic = static_cast<int>(s.initial_conditions.size());
    out << "X0[" << nic << "] = { ";
    for (int kk = 0; kk < nic; ++kk) {
        out << s.initial_conditions[kk];
        if (kk != nic - 1) out << ", "; else out << " }\n";
    }

    out << "CT = "       << s.tMax << "\n";
    out << "TT = "       << s.transientTime << "\n";
    out << "h = "        << s.h << "\n";
    out << "decimator = " << s.preScaller << "\n";
    out << "indexVar for peakfinder = " << s.writableVar << "\n";
    out << "indexPar for estimation = " << s.indexOfMutVar << "\n";
    out << "start value = " << s.range_lo << ", stop value = " << s.range_hi << "\n";
    write_device_line(out, s);
    write_sweep_tail(out, s);
}

void write_bif1d_rows(std::ofstream& out,
                      double param, int npeaks,
                      const double* peaks, const double* times)
{
    if (!out.is_open()) return;
    if (npeaks == 0) {
        out << param << ", " << 0 << ", " << 0 << '\n';
    } else if (npeaks == -1) {
        out << param << ", " << 0 << ", " << -1 << '\n';
    } else {
        for (int j = 0; j < npeaks; ++j) {
            out << param << ", " << peaks[j] << ", " << times[j] << '\n';
        }
    }
}

bool export_bif1d(const Bifurcation1DResult& res, const std::string& path)
{
    if (!res.precision_output.csv.empty()) return export_precision(res.precision_output.csv, path);
    std::ofstream cfg(path + "_config.csv");
    if (!cfg.is_open()) return false;
    write_bif1d_config(cfg, res.snapshot);
    cfg.close();

    std::ofstream out(path);
    if (!out.is_open()) return false;
    out << std::setprecision(set_precision);

    const int n_pts = res.n_pts;
    for (int i = 0; i < n_pts; ++i) {
        const double param = curve1d_x(res.snapshot, i, n_pts);
        const int npeaks = (i < (int)res.flags.size()) ? res.flags[i] : 0;
        if (npeaks > 0) {
            const auto& pk = res.bifurcation_points[i];
            const auto& tm = res.peak_times[i];
            const int n = (int)pk.size();
            write_bif1d_rows(out, param, n, pk.data(), tm.data());
        } else {
            write_bif1d_rows(out, param, npeaks, nullptr, nullptr);
        }
    }
    return true;
}

// 1D DFT

void write_dft1d_config(std::ofstream& out, const Dft1DSnapshot& s)
{
    if (!out.is_open()) return;
    out << std::setprecision(set_precision);

    out << "1D bifurcation DFT\n";
    out << "Parameter estimation\n";

    const int nv = static_cast<int>(s.values.size());
    out << "a[" << nv << "] = { ";
    for (int kk = 0; kk < nv; ++kk) {
        out << s.values[kk];
        if (kk != nv - 1) out << ", "; else out << " }\n";
    }
    const int nic = static_cast<int>(s.initial_conditions.size());
    out << "X0[" << nic << "] = { ";
    for (int kk = 0; kk < nic; ++kk) {
        out << s.initial_conditions[kk];
        if (kk != nic - 1) out << ", "; else out << " }\n";
    }

    out << "CT = "       << s.tMax << "\n";
    out << "TT = "       << s.transientTime << "\n";
    out << "h = "        << s.h << "\n";
    out << "decimator = " << s.preScaller << "\n";
    out << "indexVar for DFT = " << s.writableVar << "\n";
    out << "indexPar for estimation = " << s.indexOfMutVar << "\n";
    out << "start value = " << s.range_lo << ", stop value = " << s.range_hi << "\n";
    out << "n_freq = " << s.n_freq << "\n";
    out << "freq_lo = " << s.freq_lo << ", freq_hi = " << s.freq_hi << "\n";
    static const char* kWinNames[] = { "None", "Hanning", "Hamming", "Blackman", "Blackman-Harris" };
    const char* win_name = (s.window_type >= 0 && s.window_type < (int)(sizeof(kWinNames) / sizeof(kWinNames[0])))
                         ? kWinNames[s.window_type] : "Hanning";
    out << "window = " << win_name << "\n";
    write_fmad_line(out, s.gpu_fmad);
}

void write_dft1d_header(std::ofstream& out, const Dft1DSnapshot& s)
{
    if (!out.is_open()) return;
    out << std::setprecision(set_precision);
    // Comma separator — matches hostLibrary.cu's bifurcation_DFT_1D exactly
    // (and the pre-existing MATLAB script that reads these files), unlike
    // write_basins_ranges' space-separated header.
    out << s.range_lo << ", " << s.range_hi << "\n";
    out << s.freq_lo  << ", " << s.freq_hi  << "\n";
}

void write_dft1d_matrix(std::ofstream& out, const double* matrix,
                        std::size_t row_offset, int n_rows, int n_freq)
{
    if (!out.is_open()) return;
    for (int i = 0; i < n_rows; ++i) {
        const double* row = matrix + (row_offset + (std::size_t)i) * (std::size_t)n_freq;
        for (int j = 0; j < n_freq; ++j) {
            out << row[j];
            if (j != n_freq - 1) out << ", "; else out << "\n";
        }
    }
}

bool export_dft1d(const Dft1DResult& res, const std::string& path)
{
    if (!res.precision_output.csv.empty()) return export_precision(res.precision_output.csv, path);
    std::ofstream cfg(path + "_config.csv");
    if (!cfg.is_open()) return false;
    write_dft1d_config(cfg, res.snapshot);
    cfg.close();

    std::ofstream akFile(path + "_AkCOS.csv");
    std::ofstream bkFile(path + "_BkSIN.csv");
    if (!akFile.is_open() || !bkFile.is_open()) return false;
    akFile << std::setprecision(set_precision);
    bkFile << std::setprecision(set_precision);

    write_dft1d_header(akFile, res.snapshot);
    write_dft1d_header(bkFile, res.snapshot);
    write_dft1d_matrix(akFile, res.ak_cos.data(), 0, res.n_pts, res.n_freq);
    write_dft1d_matrix(bkFile, res.bk_sin.data(), 0, res.n_pts, res.n_freq);
    return true;
}

// LLE1D

static void write_curve1d_config_common(std::ofstream& out,
                                        const char* title_line,
                                        const std::vector<double>& values,
                                        const std::vector<double>& initial_conditions,
                                        double tMax, double NT, double transientTime,
                                        double h, double eps,
                                        int indexOfMutVar,
                                        double range_lo, double range_hi)
{
    out << std::setprecision(set_precision);
    out << title_line << "\nParameter estimation\n";

    const int nv = static_cast<int>(values.size());
    out << "a[" << nv << "] = { ";
    for (int kk = 0; kk < nv; ++kk) {
        out << values[kk];
        if (kk != nv - 1) out << ", "; else out << " }\n";
    }
    const int nic = static_cast<int>(initial_conditions.size());
    out << "X0[" << nic << "] = { ";
    for (int kk = 0; kk < nic; ++kk) {
        out << initial_conditions[kk];
        if (kk != nic - 1) out << ", "; else out << " }\n";
    }
    out << "CT = " << tMax << "\nNT = " << NT << "\nTT = " << transientTime << "\n";
    out << "h = "  << h    << "\neps = " << eps << "\n";
    out << "indexPar = " << indexOfMutVar << "\n";
    out << "start value = " << range_lo << ", stop value = " << range_hi << "\n";
}

void write_lle1d_config(std::ofstream& out, const LLE1DSnapshot& s)
{
    if (!out.is_open()) return;
    write_curve1d_config_common(out, "1D LLE",
                                s.values, s.initial_conditions,
                                s.tMax, s.NT, s.transientTime, s.h, s.eps,
                                s.indexOfMutVar, s.range_lo, s.range_hi);
    write_curve1d_tail(out, s);
}

void write_lle1d_row(std::ofstream& out, double param, double lyapunov)
{
    if (!out.is_open()) return;
    out << param << ", " << lyapunov << '\n';
}

bool export_lle1d(const LLE1DResult& res, const std::string& path)
{
    if (!res.precision_output.csv.empty()) return export_precision(res.precision_output.csv, path);
    std::ofstream cfg(path + "_config.csv");
    if (!cfg.is_open()) return false;
    write_lle1d_config(cfg, res.snapshot);
    cfg.close();

    std::ofstream out(path);
    if (!out.is_open()) return false;
    out << std::setprecision(set_precision);

    const int n_pts = res.n_pts;
    for (int i = 0; i < n_pts; ++i) {
        const double param = curve1d_x(res.snapshot, i, n_pts);
        const double v = (i < (int)res.lyapunov.size()) ? res.lyapunov[i] : 0.0;
        write_lle1d_row(out, param, v);
    }
    return true;
}

// LS1D

static void write_class_options(std::ofstream& out, const LyapClassOptions& lc)
{
    out << "classify = true\n"
        << "lc_angle = " << lc.angle << "\nlc_angle_hyp = " << lc.angle_hyp
        << "\nlc_gap = " << lc.gap << "\nlc_zero = " << lc.zero
        << "\nlc_speed = " << lc.speed << "\nlc_window = " << lc.window
        << "\nlc_backtrans = " << lc.backtrans << "\nlc_p = " << lc.p << '\n';
}

void write_ls1d_config(std::ofstream& out, const LS1DSnapshot& s)
{
    if (!out.is_open()) return;
    write_curve1d_config_common(out, "1D LS",
                                s.values, s.initial_conditions,
                                s.tMax, s.NT, s.transientTime, s.h, s.eps,
                                s.indexOfMutVar, s.range_lo, s.range_hi);
    write_curve1d_tail(out, s);
}

void write_ls1d_row(std::ofstream& out, double param,
                    const double* exponents, int n_exponents)
{
    if (!out.is_open()) return;
    out << param;
    for (int j = 0; j < n_exponents; ++j) out << ", " << exponents[j];
    out << '\n';
}

// Classification CSV follows the headless column order, including both flow splits.
template<class Spectrum>
static bool write_classified(std::ofstream& out, int n, int ne, const std::vector<double>& planes,
                             const std::vector<int>& flags, const std::string& x, const std::string& y, bool grid,
                             double lo, double hi, bool log_x, double lo2, double hi2, bool log_y,
                             Spectrum spectrum)
{
    const size_t count = grid ? (size_t)n*n : (size_t)n;
    if (n<=0 || ne<=0 || planes.size()!=count*(size_t)LSPlane::Count) return false;
    out << x;
    if (grid) out << ',' << y;
    for (int j=1; j<=ne; ++j) out << ",lambda_" << j;
    out << ",p,class,min_angle_pseudo,frac_angle_below,min_angle_hyp_q,min_angle_hyp_q1"
           ",frac_vol_nonexp_1,frac_vol_nonexp_4,frac_vol_nonexp_16,min_vol_rate,min_speed_ratio\n";
    auto node = [n](int i,double a,double b,bool log) {
        return log ? ucuda_node_value_log(i,n,a,b) : ucuda_node_value(i,n,a,b);
    };
    for (size_t i=0; i<count; ++i) {
        out << node((int)(i%n),lo,hi,log_x);
        if (grid) out << ',' << node((int)(i/n),lo2,hi2,log_y);
        const bool valid = flags.empty() || (i < flags.size() && flags[i] == REGIME_OSCILLATION);
        for (int j=0; j<ne; ++j) {
            const double lambda = spectrum(i,j);
            out << ',' << (valid && std::isfinite(lambda) ? lambda : NAN);
        }
        for (auto k : {LSPlane::P,LSPlane::Class,LSPlane::Pseudo,LSPlane::Below,LSPlane::HypQ,
                       LSPlane::HypQ1,LSPlane::Nonexp1,LSPlane::Nonexp4,LSPlane::Nonexp16,
                       LSPlane::MinRate,LSPlane::Speed})
            out << ',' << planes[(size_t)k*count+i];
        out << '\n';
    }
    out.close();
    return out.good();
}

bool export_ls1d(const LS1DResult& res, const std::string& path)
{
    if (!res.precision_output.csv.empty()) return export_precision(res.precision_output.csv, path);
    std::ofstream cfg(path + "_config.csv");
    if (!cfg.is_open()) return false;
    write_ls1d_config(cfg, res.snapshot);
    if (!res.classification.empty()) write_class_options(cfg,res.snapshot.lc);
    cfg.close();

    std::ofstream out(path);
    if (!out.is_open()) return false;
    out << std::setprecision(set_precision);

    if (!res.classification.empty()) {
        const auto& sn = res.snapshot;
        if ((int)res.spectrum.size()!=res.n_pts) return false;
        for (const auto& row : res.spectrum) if ((int)row.size()!=res.n_exponents) return false;
        return write_classified(out,res.n_pts,res.n_exponents,res.classification,res.flags,sn.lc_axis,"",false,
            res.param_lo,res.param_hi,sn.log_scale,0,0,false,
            [&](size_t i,int j) { return res.spectrum[i][j]; });
    }
    const int n_pts = res.n_pts;
    const int n_exp = res.n_exponents;
    for (int i = 0; i < n_pts; ++i) {
        const double param = curve1d_x(res.snapshot, i, n_pts);
        if (i < (int)res.spectrum.size() && !res.spectrum[i].empty())
            write_ls1d_row(out, param, res.spectrum[i].data(), n_exp);
        else {
            std::vector<double> zeros(n_exp, 0.0);
            write_ls1d_row(out, param, zeros.data(), n_exp);
        }
    }
    return true;
}

// 2D shared config helper

static void write_par_or_var_line(std::ofstream& out, int par_or_var, bool parameter_x)
{
    if (par_or_var == 1) out << "Parameter estimation\n";
    else if (par_or_var == 0) out << "Initial conditions estimation\n";
    else if (par_or_var == 2) out << (parameter_x ? "Mixed: x=parameter, y=IC\n" : "Mixed: x=IC, y=parameter\n");
}

static void write_values_and_ic(std::ofstream& out,
                                const std::vector<double>& values,
                                const std::vector<double>& ic)
{
    const int nv = static_cast<int>(values.size());
    out << "a[" << nv << "] = { ";
    for (int kk = 0; kk < nv; ++kk) {
        out << values[kk];
        if (kk != nv - 1) out << ", "; else out << " }\n";
    }
    const int nic = static_cast<int>(ic.size());
    out << "X0[" << nic << "] = { ";
    for (int kk = 0; kk < nic; ++kk) {
        out << ic[kk];
        if (kk != nic - 1) out << ", "; else out << " }\n";
    }
}

// Writes one row per Y (iy from 0 to n_pts-1), n_pts comma-separated values
// per row. Used by Bif2D and LLE2D. Reads values in user row-major order
// (values[iy*n_pts + ix]).
static void write_grid(std::ofstream& out, int n_pts, const double* values)
{
    if (!out.is_open()) return;
    for (int iy = 0; iy < n_pts; ++iy) {
        for (int ix = 0; ix < n_pts; ++ix) {
            out << values[(std::size_t)iy * n_pts + ix];
            if (ix + 1 < n_pts) out << ", ";
        }
        out << '\n';
    }
}

// Bif2D

void write_bif2d_config(std::ofstream& out, const Bif2DSnapshot& s)
{
    if (!out.is_open()) return;
    out << std::setprecision(set_precision);
    out << "2D bifurcation (DBSCAN)\n";
    write_par_or_var_line(out, s.par_or_var, s.mixed_parameter_x);
    write_values_and_ic(out, s.values, s.initial_conditions);
    out << "CT = " << s.tMax << "\nTT = " << s.transientTime
        << "\nh = " << s.h << "\ndecimator = " << s.preScaller << "\n";
    out << "eps_DBSCAN = " << s.eps_dbscan << "\n";
    out << "mult_peak_DBSCAN  = " << s.mult_peak << "\n";
    out << "mult_interval_DBSCAN = " << s.mult_interval << "\n";
    out << "indexVar for peakfinder = " << s.writableVar << "\n";
    out << "indices = " << s.indexOfMutVar << ", " << s.indexOfMutVar2 << "\n";
    out << "axis1: " << s.range1_lo << " .. " << s.range1_hi << "\n";
    out << "axis2: " << s.range2_lo << " .. " << s.range2_hi << "\n";
    out << "n_pts = " << s.n_pts << "x" << s.n_pts << "\n";
    write_fmad_line(out, s.gpu_fmad);
}

void write_bif2d_grid(std::ofstream& out, int n_pts, const double* values)
{
    write_grid(out, n_pts, values);
}

bool export_bif2d(const Bifurcation2DResult& res, const std::string& path)
{
    if (!res.precision_output.csv.empty()) return export_precision(res.precision_output.csv, path);
    std::ofstream cfg(path + "_config.csv");
    if (!cfg.is_open()) return false;
    write_bif2d_config(cfg, res.snapshot);
    cfg.close();

    std::ofstream out(path);
    if (!out.is_open()) return false;
    out << std::setprecision(set_precision);
    write_bif2d_grid(out, res.n_pts, res.values.data());
    return true;
}

// LLE2D

void write_lle2d_config(std::ofstream& out, const LLE2DSnapshot& s)
{
    if (!out.is_open()) return;
    out << std::setprecision(set_precision);
    out << "2D LLE\n";
    write_par_or_var_line(out, s.par_or_var, s.mixed_parameter_x);
    write_values_and_ic(out, s.values, s.initial_conditions);
    out << "CT = " << s.tMax << "\nNT = " << s.NT << "\nTT = " << s.transientTime << "\n";
    out << "h = " << s.h << "\neps = " << s.eps << "\n";
    if (s.vectorTransient > 0) out << "vector transient = " << s.vectorTransient << "\n";
    out << "indices = " << s.indexOfMutVar << ", " << s.indexOfMutVar2 << "\n";
    out << "axis1: " << s.range1_lo << " .. " << s.range1_hi << "\n";
    out << "axis2: " << s.range2_lo << " .. " << s.range2_hi << "\n";
    out << "n_pts = " << s.n_pts << "x" << s.n_pts << "\n";
    write_fmad_line(out, s.gpu_fmad);
}

void write_lle2d_grid(std::ofstream& out, int n_pts, const double* values)
{
    write_grid(out, n_pts, values);
}

bool export_lle2d(const LLE2DResult& res, const std::string& path)
{
    if (!res.precision_output.csv.empty()) return export_precision(res.precision_output.csv, path);
    std::ofstream cfg(path + "_config.csv");
    if (!cfg.is_open()) return false;
    write_lle2d_config(cfg, res.snapshot);
    cfg.close();

    std::ofstream out(path);
    if (!out.is_open()) return false;
    out << std::setprecision(set_precision);
    write_lle2d_grid(out, res.n_pts, res.values.data());
    return true;
}

// LS2D

void write_ls2d_config(std::ofstream& out, const LS2DSnapshot& s)
{
    if (!out.is_open()) return;
    out << std::setprecision(set_precision);
    out << "2D LS\n";
    write_par_or_var_line(out, s.par_or_var, s.mixed_parameter_x);
    write_values_and_ic(out, s.values, s.initial_conditions);
    out << "CT = " << s.tMax << "\nNT = " << s.NT << "\nTT = " << s.transientTime << "\n";
    out << "h = " << s.h << "\neps = " << s.eps << "\n";
    if (s.vectorTransient > 0) out << "vector transient = " << s.vectorTransient << "\n";
    out << "indices = " << s.indexOfMutVar << ", " << s.indexOfMutVar2 << "\n";
    out << "axis1: " << s.range1_lo << " .. " << s.range1_hi << "\n";
    out << "axis2: " << s.range2_lo << " .. " << s.range2_hi << "\n";
    out << "n_pts = " << s.n_pts << "x" << s.n_pts << "\n";
    out << "exponents = " << s.n_exponents << "\n";
    write_fmad_line(out, s.gpu_fmad);
}

void write_ls2d_cells(std::ofstream& out, int n_pts, int n_exponents,
                      const double* values)
{
    if (!out.is_open()) return;
    // values is plane-major: values[k * n_pts^2 + iy * n_pts + ix].
    // Output row order: cell-major in user ordering (iy*n + ix), each row =
    // n_exponents comma-separated values for that cell.
    const std::size_t total = (std::size_t)n_pts * n_pts;
    for (std::size_t cell = 0; cell < total; ++cell) {
        for (int k = 0; k < n_exponents; ++k) {
            out << values[(std::size_t)k * total + cell];
            if (k + 1 < n_exponents) out << ", ";
        }
        out << '\n';
    }
}

bool export_ls2d(const LS2DResult& res, const std::string& path)
{
    if (!res.precision_output.csv.empty()) return export_precision(res.precision_output.csv, path);
    std::ofstream cfg(path + "_config.csv");
    if (!cfg.is_open()) return false;
    write_ls2d_config(cfg, res.snapshot);
    if (!res.classification.empty()) write_class_options(cfg,res.snapshot.lc);
    cfg.close();

    std::ofstream out(path);
    if (!out.is_open()) return false;
    out << std::setprecision(set_precision);
    if (!res.classification.empty()) {
        const auto& sn = res.snapshot;
        const size_t count = (size_t)res.n_pts*res.n_pts;
        if (res.values.size()!=count*res.n_exponents) return false;
        return write_classified(out,res.n_pts,res.n_exponents,res.classification,res.flags,sn.lc_axis,sn.lc_axis_y,true,
            res.param_lo,res.param_hi,sn.log_scale,res.param_lo_2,res.param_hi_2,sn.log_scale_2,
            [&](size_t i,int j) { return res.values[j*count+i]; });
    }
    write_ls2d_cells(out, res.n_pts, res.n_exponents, res.values.data());
    return true;
}

// Basins

void write_basins_config(std::ofstream& out, const BasinsSnapshot& s)
{
    if (!out.is_open()) return;
    out << std::setprecision(set_precision);
    out << "Basins of attraction\n";
    write_values_and_ic(out, s.values, s.initial_conditions);
    out << "CT = " << s.tMax << "\nTT = " << s.transientTime
        << "\nh = " << s.h << "\n";
    out << "decimator = " << s.preScaller << "\neps_DBSCAN = " << s.eps_dbscan << "\n";
    // Признаки, по которым кластеризовались ячейки: без них eps_DBSCAN выше не интерпретируется —
    // радиус меряется в пространстве (feature_1 * mult_1, feature_2 * mult_2), и одно и то же
    // значение eps означает разное на «Avg peaks» и на «log10 StDev intervals». Код пишем рядом с
    // названием: имя читает человек, код (BF_* в configCUDA.h) — внешние скрипты, и он переживает
    // переименование подписи.
    out << "feature_1 = " << basin_feature_name(s.feature1) << " (code " << s.feature1
        << "), mult_1 = " << s.mult1 << "\n";
    out << "feature_2 = " << basin_feature_name(s.feature2) << " (code " << s.feature2
        << "), mult_2 = " << s.mult2 << "\n";
    out << "indexVar for peakfinder = " << s.writableVar << "\n";
    out << "indexVar for estimation = " << s.axis_x_var << ", " << s.axis_y_var << "\n";
    out << "start value_1 = " << s.axis_x_lo << ", stop value_1 = " << s.axis_x_hi << "\n";
    out << "start value_2 = " << s.axis_y_lo << ", stop value_2 = " << s.axis_y_hi << "\n";
    // ±log-ось: start/stop выше — границы |x|, узлы -hi..-lo, +lo..+hi (сетка легаси
    // basinsOfAttraction_logAxes). Строка только для такой оси — линейные конфиги прежние.
    if (s.axis_x_symlog) out << "scale_1 = symlog (|x| log-spaced on both sides of 0: -hi..-lo, +lo..+hi)\n";
    if (s.axis_y_symlog) out << "scale_2 = symlog (|x| log-spaced on both sides of 0: -hi..-lo, +lo..+hi)\n";
    write_fmad_line(out, s.gpu_fmad);
}

void write_basins_ranges(std::ofstream& out, const BasinsSnapshot& s)
{
    if (!out.is_open()) return;
    out << std::setprecision(set_precision);
    out << s.axis_x_lo << " " << s.axis_x_hi << "\n";
    out << s.axis_y_lo << " " << s.axis_y_hi << "\n";
}

void write_basins_grid_int(std::ofstream& out, int n_pts, const int* values)
{
    if (!out.is_open()) return;
    for (int iy = 0; iy < n_pts; ++iy) {
        for (int ix = 0; ix < n_pts; ++ix) {
            out << values[(std::size_t)iy * n_pts + ix];
            if (ix + 1 < n_pts) out << ", ";
        }
        out << '\n';
    }
}

void write_basins_grid_double(std::ofstream& out, int n_pts, const double* values)
{
    if (!out.is_open()) return;
    // Engine had previously substituted NaN/inf with 999.0 when serialising;
    // preserve that to keep downstream parsers happy.
    for (int iy = 0; iy < n_pts; ++iy) {
        for (int ix = 0; ix < n_pts; ++ix) {
            double v = values[(std::size_t)iy * n_pts + ix];
            if (!std::isfinite(v)) v = 999.0;
            out << v;
            if (ix + 1 < n_pts) out << ", ";
        }
        out << '\n';
    }
}

bool export_basins(const BasinsResult& res, const std::string& path)
{
    if (!res.precision_output.csv.empty()) return export_precision(res.precision_output.csv, path);
    std::ofstream cfg(path + "_config.csv");
    if (!cfg.is_open()) return false;
    write_basins_config(cfg, res.snapshot);
    cfg.close();

    auto write_one = [&](const std::string& p, auto write_grid_fn,
                         const auto* data) -> bool {
        std::ofstream o(p);
        if (!o.is_open()) return false;
        write_basins_ranges(o, res.snapshot);
        write_grid_fn(o, res.n_pts, data);
        return true;
    };

    if (!write_one(path,             write_basins_grid_int,    res.basin_idx.data()))     return false;
    if (!write_one(path + "_1.csv",  write_basins_grid_double, res.avg_peaks.data()))     return false;
    if (!write_one(path + "_2.csv",  write_basins_grid_double, res.avg_intervals.data())) return false;
    if (!write_one(path + "_3.csv",  write_basins_grid_int,    res.helpful_array.data())) return false;
    return true;
}

// FastSync

// Names must match the combo box entries in gui.cpp (FastSync "Synchro
// runtime" section) so the config file reads the same as the UI.
static const char* type_of_synch_name(int v) {
    return v == 1 ? "Bidirectional" : "Unidirectional";
}

static const char* error_estim_name(int v) {
    switch (v) {
        case 1:  return "# iters to reach FS_error_trs";
        case 2:  return "||e|| at last point (sqrt of sum of squares)";
        case 3:  return "time to reach FS_error_trs";
        case 4:  return "err_stop / err_start at window start";
        case 5:  return "log10(err_stop / err_start) at window start";
        case 6:  return "log10(err_stop / err_start) / iterOfSynchr";
        case 7:  return "log10(rho) per forward-backward cycle (Benettin/Gram-Schmidt)";
        default: return "RMS of ||e|| over last window";
    }
}

static void write_fastsync_common(std::ofstream& out, const FastSyncSnapshot& s)
{
    const int nv  = static_cast<int>(s.values.size());
    out << "a[" << nv << "] = { ";
    for (int kk = 0; kk < nv; ++kk) {
        out << s.values[kk];
        if (kk != nv - 1) out << ", "; else out << " }\n";
    }
    auto dump_vec = [&](const char* label, const std::vector<double>& v) {
        out << label << "[" << v.size() << "] = { ";
        for (std::size_t kk = 0; kk < v.size(); ++kk) {
            out << v[kk];
            if (kk + 1 != v.size()) out << ", "; else out << " }\n";
        }
    };
    dump_vec("IC_master", s.ic_master);
    // В random-режиме IC_slave не участвует в расчёте — пишем его как есть, но
    // рядом отмечаем, что реальные НУ были сгенерированы от первой системы.
    dump_vec("IC_slave",  s.ic_slave);
    out << "ic_random_offset = " << (s.ic_random_offset ? 1 : 0);
    if (s.ic_random_offset)
        out << ", ic_eps = " << s.ic_eps << ", ic_seed = " << s.ic_seed;
    out << "\n";
    // Оценщик 7 не пользуется НУ слейва вовсе: у него eps — возмущение клонов,
    // а warmup — сколько первых циклов отброшено из среднего.
    if (s.error_estim == 7)
        out << "benettin: eps = " << s.ic_eps << ", warmup cycles = " << s.gs_warmup << "\n";
    dump_vec("k_forward", s.k_forward);
    dump_vec("k_backward", s.k_backward);
    if (s.pid) {
        dump_vec("ki_forward", s.ki_forward);
        dump_vec("ki_backward", s.ki_backward);
        dump_vec("kd_forward", s.kd_forward);
        dump_vec("kd_backward", s.kd_backward);
    }
    out << "h = " << s.h << "\n";
    out << "iter_of_synchr = " << s.iter_of_synchr << "\n";
    out << "decimator = " << s.preScaller << "\n";
    out << "window = " << s.window << "\n";
    out << "type_of_synch = " << type_of_synch_name(s.type_of_synch)
        << ", error_estim = " << error_estim_name(s.error_estim)
        << ", fs_error_trs = " << s.fs_error_trs << "\n";
    if (s.anderson_m > 0)
        out << "anderson: m = " << s.anderson_m << ", beta = " << s.anderson_beta
            << ", tau = " << s.anderson_tau << "\n";
    if (s.err_var >= 0) {
        out << "error over: ";
        if (s.err_var < (int)s.var_names.size()) out << s.var_names[(size_t)s.err_var];
        else                                      out << "var " << s.err_var;
        out << " only\n";
    }
    if (s.method == 1) {
        auto name = [&](int j) {
            return (j >= 0 && j < (int)s.var_names.size()) ? s.var_names[(size_t)j] : std::to_string(j);
        };
        out << "method = GN_observer (Gauss-Newton, start from a model bank)\n";
        out << "gn: observed = " << name(s.gn_obs) << ", candidates k = " << s.gn_k
            << ", search points p = " << s.gn_p << ", iterations = " << s.gn_iters
            << ", bank time = " << s.gn_bank_time << ", fd step = " << s.gn_fd << "\n";
        out << "gn_bank_ic =";
        for (size_t j = 0; j < s.gn_bank_ic.size(); ++j) out << ' ' << name((int)j) << '=' << s.gn_bank_ic[j];
        out << "\n";
    }
    if (s.method == 2 || s.method == 3) {
        const std::string obs = (s.gn_obs >= 0 && s.gn_obs < (int)s.var_names.size())
                              ? s.var_names[(size_t)s.gn_obs] : std::to_string(s.gn_obs);
        if (s.method == 2)
            out << "method = BFN_vecK (error of " << obs << " into every equation, gains k_forward / k_backward)\n";
        else {
            out << "method = TRS_Riccati (observed " << obs << ", Riccati gain): Q = " << s.rc_q
                << ", P0 = " << s.rc_p0 << ", P turn pump = " << s.rc_p_turn
                << ", r = 1, Jacobian = ";
            if (s.rc_analytic_jac) out << "analytic (I + sA + s^2 A^2 / 2)\n";
            else                   out << "finite differences, fd step = " << s.gn_fd << "\n";
        }
    }
}

void write_fastsync_config(std::ofstream& out, const FastSyncSnapshot& s)
{
    if (!out.is_open()) return;
    out << std::setprecision(set_precision);
    if (s.mode == 0) out << "Fast Synchro (On Attractor)\n";
    else             out << "Fast Synchro (On Grid)\n";

    write_fastsync_common(out, s);

    if (s.mode == 0) {
        out << "CT = " << s.tMax << "\nTT = " << s.transientTime << "\n";
    } else {
        out << "TT master = " << s.transientTime << "\n";
        out << "TT slave = "  << s.transientTimeSlave << "\n";
        out << "axis_x_var = " << s.axis_x_var << ", axis_y_var = " << s.axis_y_var << "\n";
        out << "axis_x: " << s.axis_x_lo << " .. " << s.axis_x_hi << "\n";
        out << "axis_y: " << s.axis_y_lo << " .. " << s.axis_y_hi << "\n";
        out << "n_pts = " << s.n_pts << "x" << s.n_pts << "\n";
        out << "grid_swap_master_slave = "
            << (s.grid_swap_master_slave ? 1 : 0) << "\n";
    }
    write_fmad_line(out, s.gpu_fmad);
}

// Mode 0 data: header "<var0>,<var1>,...,<varN-1>,sync_error\n" then one
// row per trajectory point "v0,v1,...,v{N-1},err\n". No leading time column
// (sample index is implicit). Matches the FastSync write added by PR #49 —
// engine and GUI share this writer to keep formats byte-identical.
void write_fastsync_attractor(std::ofstream& out, const FastSyncResult& res,
                              const std::vector<std::string>& var_names)
{
    if (!out.is_open()) return;
    const int nX = res.amountOfX_traj;
    for (int j = 0; j < nX; ++j) {
        if (j < (int)var_names.size()) out << var_names[j];
        else                            out << "x" << j;
        out << ",";
    }
    out << "sync_error\n";
    const int n = res.n_pts_traj;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < nX; ++j)
            out << res.traj_full[(std::size_t)i * nX + j] << ",";
        out << res.sync_error[i] << "\n";
    }
}

// Mode 1 data: 2-line ranges header + n×n grid row-major (iy*n + ix) with
// comma separator. Same shape as the PR #49 engine grid write.
void write_fastsync_grid(std::ofstream& out, const FastSyncResult& res,
                         double axis_x_lo, double axis_x_hi,
                         double axis_y_lo, double axis_y_hi)
{
    if (!out.is_open()) return;
    out << axis_x_lo << " " << axis_x_hi << "\n";
    out << axis_y_lo << " " << axis_y_hi << "\n";
    const int n = res.n_pts_grid;
    for (int iy = 0; iy < n; ++iy) {
        for (int ix = 0; ix < n; ++ix) {
            out << res.heatmap[(std::size_t)iy * n + ix];
            if (ix + 1 < n) out << ",";
        }
        out << "\n";
    }
}

// Phase / TimeSeries

static void write_phase_config(std::ofstream& out, const PhaseSnapshot& s)
{
    if (!out.is_open()) return;
    out << std::setprecision(set_precision);
    out << "Phase portrait / Time domain\n";
    out << "scheme = " << s.scheme << "\n";

    const int nv = static_cast<int>(s.a.size());
    out << "a[" << nv << "] = { ";
    for (int kk = 0; kk < nv; ++kk) {
        out << s.a[kk];
        if (kk != nv - 1) out << ", "; else out << " }\n";
    }
    if (!s.params.empty()) {
        out << "params =";
        for (std::size_t kk = 0; kk < s.params.size(); ++kk)
            out << " " << s.params[kk];
        out << "\n";
    }
    if (!s.vars.empty()) {
        out << "vars =";
        for (std::size_t kk = 0; kk < s.vars.size(); ++kk)
            out << " " << s.vars[kk];
        out << "\n";
    }
    for (std::size_t k = 0; k < s.ic_flat.size(); ++k) {
        out << "X0[" << k << "] (\"" << s.ic_labels[k] << "\") = { ";
        for (std::size_t i = 0; i < s.ic_flat[k].size(); ++i) {
            out << s.ic_flat[k][i];
            if (i + 1 != s.ic_flat[k].size()) out << ", "; else out << " }\n";
        }
    }
    out << "CT = "       << s.t_max     << "\n";
    out << "TT = "       << s.t_skip    << "\n";
    out << "h = "        << s.h         << "\n";
    out << "decimator = " << s.decimator << "\n";
    if (!s.adaptive.empty()) out << "step control = " << s.adaptive << "\n";
    write_fmad_line(out, s.gpu_fmad);
}

// times — моменты точек на узлах адаптивного шага; nullptr — равномерная сетка i*dt.
static void write_phase_trajectory(std::ofstream& out,
                                   const std::vector<std::string>& vars,
                                   const std::vector<std::vector<double>>& traj,
                                   double dt, bool is_map,
                                   const std::vector<double>* times = nullptr)
{
    if (!out.is_open()) return;
    out << std::setprecision(set_precision);
    // Header row. Discrete map: the index column is the iteration number.
    out << (is_map ? "n" : "t");
    for (const auto& v : vars) out << ", " << v;
    out << '\n';
    for (std::size_t i = 0; i < traj.size(); ++i) {
        const double t = (times && i < times->size()) ? (*times)[i] : static_cast<double>(i) * dt;
        out << t;
        for (double x : traj[i]) out << ", " << x;
        out << '\n';
    }
}

// Метка НУ переименовывается пользователем и попадает в шапку CSV, поэтому из
// неё надо убрать всё, что разорвало бы строку или столбец: запятую и перевод
// строки. Пустая метка заменяется на порядковый номер — безымянных столбцов в
// шапке быть не должно.
static std::string phase_ic_tag(const PhaseSnapshot& s, std::size_t k)
{
    std::string tag = (k < s.ic_labels.size()) ? s.ic_labels[k] : std::string{};
    for (char& c : tag)
        if (c == ',' || c == '\n' || c == '\r') c = ';';
    // Обрезка краевых пробелов: метка вроде " IC 2" иначе дала бы "x [ IC 2]".
    const std::size_t b = tag.find_first_not_of(" \t");
    const std::size_t e = tag.find_last_not_of(" \t");
    tag = (b == std::string::npos) ? std::string{} : tag.substr(b, e - b + 1);
    if (tag.empty()) tag = "IC " + std::to_string(k + 1);
    return tag;
}

// Все НУ в ОДНОМ файле: колонка t, затем блок столбцов на каждое НУ. Раньше
// каждое НУ уезжало в свой <path>_icN.csv, и дальнейшая обработка упиралась в
// склейку десятка файлов. Заголовок столбца — "<var> [<метка НУ>]", то есть
// блоки различаются по суффиксу, а не по позиции в строке.
//
// Шаг по времени у всех траекторий общий (один h, один decimator), но длины
// сравниваются честно: если какая-то траектория короче, её ячейки в хвостовых
// строках остаются ПУСТЫМИ, а не нулевыми — ноль здесь был бы неотличим от
// настоящей координаты.
// times — узлы адаптивного шага: у каждого НУ свои моменты, поэтому колонка t
// идёт в начале КАЖДОГО блока ("t [метка]"), а общей нет. nullptr — прежний вид.
static void write_phase_trajectories_wide(std::ofstream& out,
                                          const PhaseSnapshot& snapshot,
                                          const std::vector<std::vector<std::vector<double>>>& trajs,
                                          double dt,
                                          const std::vector<std::vector<double>>* times = nullptr)
{
    if (!out.is_open()) return;
    out << std::setprecision(set_precision);

    const std::size_t n_ic  = trajs.size();
    const std::size_t n_var = snapshot.vars.size();

    if (!times) out << (snapshot.is_map ? "n" : "t");
    for (std::size_t k = 0; k < n_ic; ++k) {
        const std::string tag = phase_ic_tag(snapshot, k);
        if (times) out << (k ? ", " : "") << "t [" << tag << "]";
        for (std::size_t v = 0; v < n_var; ++v)
            out << ", " << snapshot.vars[v] << " [" << tag << "]";
    }
    out << '\n';

    std::size_t n_rows = 0;
    for (const auto& t : trajs)
        if (t.size() > n_rows) n_rows = t.size();

    for (std::size_t i = 0; i < n_rows; ++i) {
        if (!times) out << static_cast<double>(i) * dt;
        for (std::size_t k = 0; k < n_ic; ++k) {
            const auto& traj = trajs[k];
            if (times) {
                if (k) out << ", ";
                if (k < times->size() && i < (*times)[k].size()) out << (*times)[k][i];
            }
            for (std::size_t v = 0; v < n_var; ++v) {
                out << ", ";
                if (i < traj.size() && v < traj[i].size()) out << traj[i][v];
            }
        }
        out << '\n';
    }
}

// RQA

static const char* rqa_source_name(rqa::Source s)
{
    switch (s) {
    case rqa::Source::StateVector: return "full state vector";
    case rqa::Source::Embedding:   return "delay embedding";
    default:                       return "none";
    }
}

static const char* rqa_norm_name(rqa::Norm n)
{
    switch (n) {
    case rqa::Norm::Maximum:   return "maximum (Linf)";
    case rqa::Norm::Manhattan: return "manhattan (L1)";
    default:                   return "euclidean (L2)";
    }
}

static const char* rqa_eps_mode_name(rqa::EpsMode m)
{
    switch (m) {
    case rqa::EpsMode::FracMaxDist: return "fraction of max distance";
    case rqa::EpsMode::FracStd:     return "fraction of sigma";
    case rqa::EpsMode::TargetRR:    return "target recurrence rate";
    default:                        return "absolute";
    }
}

bool export_rqa(const rqa::Result& r, const rqa::Config& cfg, int ic,
                const PhaseSnapshot& snapshot, const std::string& path)
{
    if (!r.ok) return false;

    {
        std::ofstream cfgf(path + "_config.csv");
        if (!cfgf.is_open()) return false;
        write_phase_config(cfgf, snapshot);
        cfgf << std::setprecision(set_precision);
        cfgf << "RQA\n";
        cfgf << "initial condition index = " << ic << "\n";
        cfgf << "source = " << rqa_source_name(cfg.source) << "\n";
        if (cfg.source == rqa::Source::Embedding) {
            const std::string vn = (cfg.var >= 0 && cfg.var < (int)snapshot.vars.size())
                                 ? snapshot.vars[(std::size_t)cfg.var] : std::string("?");
            cfgf << "embedding variable = " << vn << "\n";
            cfgf << "m = " << cfg.m << "\ntau = " << cfg.tau << " samples\n";
        }
        cfgf << "norm = " << rqa_norm_name(cfg.norm) << "\n";
        cfgf << "eps mode = " << rqa_eps_mode_name(cfg.eps_mode) << "\n";
        cfgf << "eps used = " << r.eps_used << "\n";
        cfgf << "max distance = " << r.dist_max << "\n";
        cfgf << "theiler window = " << cfg.theiler << "\n";
        cfgf << "l_min = " << cfg.l_min << "\nv_min = " << cfg.v_min << "\n";
        // n — сколько точек реально пошло в матрицу (после прореживания до Config::points),
        // dt — шаг между ними. Длины линий в _rqa.csv измеряются В ЭТИХ отсчётах.
        cfgf << "n = " << r.n << " (requested up to " << cfg.points << ")\n";
        cfgf << "dt = " << r.dt << "\n";
        cfgf << "time span = " << r.t0 << " .. " << r.t1 << "\n";
        cfgf << "network measures = " << (cfg.network_measures ? "yes" : "no") << "\n";
    }

    {
        std::ofstream m(path + "_rqa.csv");
        if (!m.is_open()) return false;
        m << std::setprecision(set_precision);
        m << "metric, value\n";
        const rqa::Metrics& M = r.metrics;
        m << "RR, "     << M.RR     << "\n";
        m << "DET, "    << M.DET    << "\n";
        m << "L, "      << M.L      << "\n";
        m << "L_max, "  << M.L_max  << "\n";
        m << "DIV, "    << M.DIV    << "\n";
        m << "ENTR, "   << M.ENTR   << "\n";
        m << "RATIO, "  << M.RATIO  << "\n";
        m << "LAM, "    << M.LAM    << "\n";
        m << "TT, "     << M.TT     << "\n";
        m << "V_max, "  << M.V_max  << "\n";
        m << "V_ENTR, " << M.V_ENTR << "\n";
        m << "TREND, "  << M.TREND  << "\n";
        m << "T1, "     << M.T1     << "\n";
        m << "T2, "     << M.T2     << "\n";
        m << "W, "      << M.W      << "\n";
        m << "W_max, "  << M.W_max  << "\n";
        m << "RTE, "    << M.RTE    << "\n";
        if (M.network_valid) {
            m << "clustering, "   << M.clustering   << "\n";
            m << "transitivity, " << M.transitivity << "\n";
        }
    }

    std::ofstream out(path);
    if (!out.is_open()) return false;
    out << std::setprecision(set_precision);
    write_grid(out, r.n, r.dist.data());
    return true;
}

bool export_phase(const AnalysisResult& res, const PhaseSnapshot& snapshot,
                  const std::string& path)
{
    if (!res.precision_output.csv.empty())
        return export_precision_files(res.precision_output.csv, path, res.additional_ic_dirs);
    std::ofstream cfg(path + "_config.csv");
    if (!cfg.is_open()) return false;
    write_phase_config(cfg, snapshot);
    cfg.close();

    // dt between recorded points = h * decimator (decimator >= 1).
    const double dt = snapshot.h * static_cast<double>(
        snapshot.decimator > 0 ? snapshot.decimator : 1);

    const std::size_t n_ic = res.trajectories.size();
    if (n_ic == 0) {
        // Empty result: keep <path> as a stub header so users see what would
        // have been written; matches the convention used elsewhere.
        std::ofstream out(path);
        if (!out.is_open()) return false;
        out << std::setprecision(set_precision);
        out << (snapshot.is_map ? "n" : "t");
        for (const auto& v : snapshot.vars) out << ", " << v;
        out << '\n';
        return true;
    }

    std::ofstream out(path);
    if (!out.is_open()) return false;

    if (n_ic == 1) {
        // Одно НУ — шапка без суффикса ("t, x, y, z"), ровно как раньше:
        // разделять на блоки нечего, а этот формат читают внешние скрипты.
        write_phase_trajectory(out, snapshot.vars, res.trajectories[0], dt, snapshot.is_map,
                               res.raw_nodes && !res.times.empty() ? &res.times[0] : nullptr);
        return true;
    }

    // Несколько НУ — в этот же файл, блоком столбцов на каждое.
    write_phase_trajectories_wide(out, snapshot, res.trajectories, dt,
                                  res.raw_nodes ? &res.times : nullptr);
    return true;
}

bool export_fastsync(const FastSyncResult& res, const std::string& path)
{
    if (!res.precision_output.csv.empty()) return export_precision(res.precision_output.csv, path);
    std::ofstream cfg(path + "_config.csv");
    if (!cfg.is_open()) return false;
    write_fastsync_config(cfg, res.snapshot);
    cfg.close();

    std::ofstream out(path);
    if (!out.is_open()) return false;
    out << std::setprecision(set_precision);

    if (res.mode == 0) {
        write_fastsync_attractor(out, res, res.snapshot.var_names);
    } else {
        write_fastsync_grid(out, res,
                            res.snapshot.axis_x_lo, res.snapshot.axis_x_hi,
                            res.snapshot.axis_y_lo, res.snapshot.axis_y_hi);
    }
    return true;
}

bool export_fastsync_trace(const FastSyncResult& res, const FastSyncTrace& tr, const std::string& path)
{
    if (tr.lw <= 0 || tr.cycles <= 0 || tr.err.size() < (size_t)2 * tr.cycles * tr.lw) return false;
    std::ofstream cfg(path + "_config.csv");
    if (!cfg.is_open()) return false;
    write_fastsync_config(cfg, res.snapshot);
    cfg << std::setprecision(set_precision);
    cfg << "error history point = " << tr.point << "\n";
    cfg << "error history x0 =";
    for (size_t j = 0; j < tr.x0.size(); ++j) cfg << (j ? ", " : " ") << tr.x0[j];
    cfg << "\n";
    cfg << "error history = ||Xm - Xs|| over "
        << (tr.err_var < 0 ? std::string("all variables") : "variable #" + std::to_string(tr.err_var))
        << "; fwd_k / bwd_k - forward / backward pass of iteration k; t = i*h inside the window\n";
    const bool with_v = tr.v.size() == tr.err.size();
    if (with_v)
        cfg << "V_fwd_k / V_bwd_k = e^T P^-1 e over all variables (TRS_Riccati)\n";
    cfg.close();

    std::ofstream out(path);
    if (!out.is_open()) return false;
    out << std::setprecision(set_precision);
    out << "t";
    for (int m = 1; m <= tr.cycles; ++m) out << ",fwd_" << m << ",bwd_" << m;
    if (with_v)
        for (int m = 1; m <= tr.cycles; ++m) out << ",V_fwd_" << m << ",V_bwd_" << m;
    out << "\n";
    for (int i = 0; i < tr.lw; ++i) {
        out << (double)i * tr.h;
        for (int c = 0; c < 2 * tr.cycles; ++c) {
            const double v = tr.err[(size_t)c * tr.lw + i];
            out << ',';
            if (std::isfinite(v)) out << v;
        }
        if (with_v)
            for (int c = 0; c < 2 * tr.cycles; ++c) {
                const double v = tr.v[(size_t)c * tr.lw + i];
                out << ',';
                if (std::isfinite(v)) out << v;
            }
        out << "\n";
    }
    return true;
}

// Order / Performance

static void write_order_config(std::ofstream& out, const OrderSnapshot& s, bool perf)
{
    if (!out.is_open()) return;
    out << std::setprecision(set_precision);
    out << (perf ? "Order / Performance\n" : "Order (accuracy order)\n");
    out << "scheme = " << s.scheme << "\n";
    out << "h = " << s.h << "\n";
    out << "CT = " << s.t_max << "\n";
    out << "max value = " << s.max_value << "\n";
    out << "snap h -> t_max/N = " << (s.snap_steps ? 1 : 0) << "\n";
    out << "endpoint only = "     << (s.endpoint_only ? 1 : 0) << "\n";
    out << "axis_x = " << s.axis_x_name << "\n";
    if (!s.axis_y_name.empty()) out << "axis_y = " << s.axis_y_name << "\n";

    out << "IC: ";
    for (size_t i = 0; i < s.initial_conditions.size(); ++i) {
        if (i) out << ", ";
        if (i < s.var_names.size()) out << s.var_names[i] << " = ";
        out << s.initial_conditions[i];
    }
    out << "\n";

    // values[0] — коэффициент симметрии s, values[1..M] — параметры системы,
    // values[M+1] — число итераций CD FP, values[M+2..M+4] — Ньютон (та же раскладка a[], что во
    // всех вкладках, см. NewtonSettings в codegen.hpp).
    out << "params: ";
    for (size_t i = 0; i < s.values.size(); ++i) {
        if (i) out << ", ";
        if (i == 0) out << "s = ";
        else if (i - 1 < s.param_names.size()) out << s.param_names[i - 1] << " = ";
        else if (i - 1 == s.param_names.size()) out << "n_fp = ";
        else if (i - 2 == s.param_names.size()) out << "newton_tol = ";
        else if (i - 3 == s.param_names.size()) out << "newton_max_iters = ";
        else if (i - 4 == s.param_names.size()) out << "newton_full = ";
        out << s.values[i];
    }
    out << "\n";

    out << "device = " << (s.use_gpu ? "GPU (NVRTC)" : "CPU (cl.exe, sequential)") << "\n";

    if (perf) {
        out << "measurements per node = " << s.repeats << "\n";
        out << "warmup runs = "           << s.warmup  << "\n";
        if (s.use_gpu) {
            out << "replicas per launch = " << s.replicas << "\n";
            out << "timing = cudaEvent around the kernel launch only "
                   "(no H2D/D2H, no compilation)\n";
        } else {
            // На CPU реплик нет по построению, и писать "1" значило бы намекать
            // на настройку, которой не существует.
            out << "replicas per launch = n/a (sequential run of one trajectory)\n";
            out << "timing = steady_clock around the step loop only "
                   "(no setup, no compilation)\n";
        }
        if (!s.ref_scheme.empty() && s.ref_substeps > 0)
            out << "reference = " << s.ref_scheme
                << ", " << s.ref_substeps << " substep(s) per tested step\n";
        else
            out << "reference = none\n";
    }
    // Настройки NVRTC на CPU-прогон не влияют никак — печатать их там значило бы
    // приписать файлу провенанс, которого у него нет.
    if (s.use_gpu) {
        write_fmad_line(out, s.gpu_fmad);
        out << "NVRTC split compilation = " << (s.gpu_rdc ? "on" : "off") << "\n";
    }
}

bool export_order(const OrderResult& res, const OrderSnapshot& snap, const std::string& path)
{
    if (!res.precision_output.csv.empty()) return export_precision(res.precision_output.csv, path);
    std::ofstream cfg(path + "_config.csv");
    if (!cfg.is_open()) return false;
    write_order_config(cfg, snap, /*perf*/ false);
    cfg.close();

    std::ofstream out(path);
    if (!out.is_open()) return false;
    out << std::setprecision(set_precision);

    const bool two_d = res.n_pts_y > 1;
    if (two_d) out << "x,y,h_eff,p,E1,E2,status\n";
    else       out << "x,h_eff,p,E1,E2,status\n";

    const size_t total = res.p.size();
    for (size_t i = 0; i < total; ++i) {
        const size_t ix = (res.n_pts_x > 0) ? (i % (size_t)res.n_pts_x) : 0;
        const size_t iy = (res.n_pts_x > 0) ? (i / (size_t)res.n_pts_x) : 0;
        if (ix < res.axis_x_vals.size()) out << res.axis_x_vals[ix];
        out << ",";
        if (two_d) {
            if (iy < res.axis_y_vals.size()) out << res.axis_y_vals[iy];
            out << ",";
        }
        out << (i < res.h_eff.size() ? res.h_eff[i] : 0.0) << ","
            << res.p[i] << ","
            << (i < res.e1.size() ? res.e1[i] : 0.0) << ","
            << (i < res.e2.size() ? res.e2[i] : 0.0) << ","
            << (i < res.status.size() ? res.status[i] : 0) << "\n";
    }
    return true;
}

// Конфиг карты устойчивости. Отдельный от write_order_config не ради стиля:
// у этого расчёта нет ни начальных условий (шаг делается от базисных
// векторов), ни времени счёта, ни порога расхождения — печатать их значило бы
// приписывать файлу настройки, которых в нём не было.
static void write_stability_config(std::ofstream& out, const StabilityResult& r,
                                   const OrderSnapshot& s)
{
    if (!out.is_open()) return;
    out << std::setprecision(set_precision);
    out << "Order / stability region (two-dimensional Dahlquist test)\n";
    out << "scheme = " << s.scheme << "\n";
    out << "h = " << r.h << "\n";
    out << "asymmetry k = " << r.k << "\n";
    out << "ratio r = "     << r.r << "\n";
    out << "matrix: d = 2*sigma/(1+k), c = -sqrt(-(1/r)*(sigma^2*(k-1)^2/(k+1)^2 + omega^2)), "
           "b = r*c, a = k*d\n";
    out << "slots: " << s.stab_slots << "\n";
    out << "sigma = [" << r.sigma_lo << ", " << r.sigma_hi << "], "
        << r.n_pts_x << " points\n";
    out << "omega = [" << r.omega_lo << ", " << r.omega_hi << "], "
        << r.n_pts_y << " points\n";

    // Параметры системы печатаются целиком, хотя четыре слота матрицы во время
    // расчёта перезаписываются: остальные a[] (например коэффициенты обёртки)
    // в счёт входят, и без них файл не воспроизводим.
    out << "params: ";
    for (size_t i = 0; i < s.values.size(); ++i) {
        if (i) out << ", ";
        if (i == 0) out << "s = ";
        else if (i - 1 < s.param_names.size()) out << s.param_names[i - 1] << " = ";
        else if (i - 1 == s.param_names.size()) out << "n_fp = ";
        else if (i - 2 == s.param_names.size()) out << "newton_tol = ";
        else if (i - 3 == s.param_names.size()) out << "newton_max_iters = ";
        else if (i - 4 == s.param_names.size()) out << "newton_full = ";
        out << s.values[i];
    }
    out << "\n";
    out << "device = " << (s.use_gpu ? "GPU (NVRTC)" : "CPU (cl.exe, sequential)") << "\n";
    if (s.use_gpu) out << "fmad = " << (s.gpu_fmad ? 1 : 0) << "\n";
    out << "stable cells = " << r.n_stable << " of " << (r.n_ok + r.n_bad) << "\n";
    out << "step error: err = ||e^{hA} - R||_2 / ||e^{hA}||_2 (spectral norm)\n";
    out << "preference tolerance = " << s.stab_pref_tol << "\n";
    out << "preferred cells (rho <= 1 and err <= tolerance) = "
        << stability_count_preferred(r, s.stab_pref_tol) << " of " << (r.n_ok + r.n_bad) << "\n";
}

bool export_stability(const StabilityResult& res, const OrderSnapshot& snap,
                      const std::string& path)
{
    if (!res.precision_output.csv.empty()) return export_precision(res.precision_output.csv, path);
    std::ofstream cfg(path + "_config.csv");
    if (!cfg.is_open()) return false;
    write_stability_config(cfg, res, snap);
    cfg.close();

    std::ofstream out(path);
    if (!out.is_open()) return false;
    out << std::setprecision(set_precision);
    // err и preferred — в конце строки: столбцы до status остаются на прежних местах.
    out << "sigma,omega,rho,stable,status,err,preferred\n";

    for (int iy = 0; iy < res.n_pts_y; ++iy) {
        for (int ix = 0; ix < res.n_pts_x; ++ix) {
            const size_t k = (size_t)iy * (size_t)res.n_pts_x + (size_t)ix;
            out << ((size_t)ix < res.sigma_vals.size() ? res.sigma_vals[(size_t)ix] : 0.0)
                << "," << ((size_t)iy < res.omega_vals.size() ? res.omega_vals[(size_t)iy] : 0.0);
            // Непосчитанная ячейка оставляет rho и stable ПУСТЫМИ: ноль в rho
            // читался бы как «усиления нет», то есть как самый устойчивый
            // возможный ответ.
            const bool good = (k < res.rho.size()) && std::isfinite(res.rho[k]);
            out << ",";
            if (good) out << res.rho[k];
            out << ",";
            if (good) out << (res.rho[k] <= 1.0 ? 1 : 0);
            out << "," << (k < res.status.size() ? res.status[k] : 1);
            // Непосчитанная ошибка — пустая ячейка, по той же причине, что rho.
            // +inf (точная экспонента выродилась) пишется как есть.
            const bool has_err = good && k < res.err.size() && !std::isnan(res.err[k]);
            out << ",";
            if (has_err) out << res.err[k];
            out << ",";
            if (has_err) out << (stability_cell_preferred(res, k, snap.stab_pref_tol) ? 1 : 0);
            out << "\n";
        }
    }
    return true;
}

bool export_stability_bounds(const std::vector<StabBoundExport>& items, const std::string& path)
{
    std::ofstream out(path);
    if (!out.is_open()) return false;
    out << std::setprecision(set_precision);
    out << "tab,scheme,boundary,tolerance,line,sigma,omega\n";
    // Запятые в подписи вкладки сломали бы столбцы — подменяются на ';'.
    auto clean = [](std::string s) {
        for (char& ch : s) if (ch == ',' || ch == '\n' || ch == '\r') ch = ';';
        return s;
    };
    for (const StabBoundExport& it : items) {
        if (!it.xy) continue;
        const std::string head = clean(it.tab) + "," + clean(it.scheme) + "," + it.boundary + ",";
        int line = 0;
        bool in_line = false;
        for (size_t i = 0; i + 1 < it.xy->size(); i += 2) {
            const double x = (*it.xy)[i], y = (*it.xy)[i + 1];
            if (std::isnan(x) || std::isnan(y)) {
                if (in_line) ++line;
                in_line = false;
                continue;
            }
            in_line = true;
            out << head;
            if (it.boundary != "stability") out << it.tolerance;
            out << "," << line << "," << x << "," << y << "\n";
        }
    }
    return true;
}

bool export_errt(const ErrTimeResult& res, const OrderSnapshot& snap, const std::string& path)
{
    if (!res.precision_output.csv.empty()) return export_precision(res.precision_output.csv, path);
    std::ofstream cfg(path + "_config.csv");
    if (!cfg.is_open()) return false;
    OrderSnapshot s = snap;
    s.use_gpu = false;                 // Error(t) считается только на CPU
    s.axis_x_name = "t";
    s.axis_y_name.clear();
    write_order_config(cfg, s, /*perf*/ false);
    cfg << "calculation = error in time, ||x_h(t) - x_ref(t)|| at t_k = k*h\n";
    if (res.ref_is_half)
        cfg << "reference = the same scheme, h/2\n";
    else
        cfg << "reference = " << snap.ref_scheme << ", " << res.ref_substeps << " substep(s) per tested step\n";
    cfg << "norm = " << (res.norm == kErrTimeNormL2 ? "L2 (Euclidean)" : "L-inf (max over variables)") << "\n";
    cfg << "h_eff = " << res.h_eff << "\n";
    cfg << "nodes = " << res.n_steps << ", nodes per row = " << res.stride
        << " (rows hold the maximum over their nodes)\n";
    cfg << "max error = " << res.max_norm << " at t = " << res.t_at_max << "\n";
    cfg << "RMS error = " << res.rms_norm << "\n";
    if (!res.e_rich.empty())
        cfg << "Richardson, p = " << res.order_p << ": max = " << res.max_rich
            << ", RMS = " << res.rms_rich << " (|x_h - x_h/2| * 2^p / (2^p - 1))\n";
    for (size_t i = 0; i < res.max_var.size(); ++i)
        cfg << "variable " << (i < snap.var_names.size() ? snap.var_names[i] : std::to_string(i))
            << ": max = " << res.max_var[i]
            << ", RMS = " << (i < res.rms_var.size() ? res.rms_var[i] : 0.0) << "\n";
    if (res.diverged) cfg << "diverged: the data end at t = " << res.t_end << "\n";
    cfg.close();

    std::ofstream out(path);
    if (!out.is_open()) return false;
    out << std::setprecision(set_precision);
    out << "t,E";
    if (!res.e_rich.empty()) out << ",E_richardson";
    for (size_t i = 0; i < res.e_var.size(); ++i)
        out << ",d_" << (i < snap.var_names.size() ? snap.var_names[i] : std::to_string(i));
    out << "\n";
    for (size_t k = 0; k < res.t.size(); ++k) {
        out << res.t[k] << "," << (k < res.e_norm.size() ? res.e_norm[k] : 0.0);
        if (!res.e_rich.empty()) out << "," << (k < res.e_rich.size() ? res.e_rich[k] : 0.0);
        for (const auto& v : res.e_var) out << "," << (k < v.size() ? v[k] : 0.0);
        out << "\n";
    }
    return true;
}

bool export_perf(const PerfResult& res, const OrderSnapshot& snap, const std::string& path)
{
    if (!res.precision_output.csv.empty()) return export_precision(res.precision_output.csv, path);
    std::ofstream cfg(path + "_config.csv");
    if (!cfg.is_open()) return false;
    write_order_config(cfg, snap, /*perf*/ true);
    if (res.adaptive)
        cfg << "step control = adaptive, x = tol (rtol = tol, atol = tol * atol/rtol); "
            << snap.adaptive_desc << "\n"
            << "h_eff = mean accepted step; n_steps = accepted steps\n";
    if (!res.e_end.empty())
        cfg << "E_T = max|y(T) - y*(T)|, y*(T): DOP853 fixed step in " << (res.ref_prec == 2 ? "qd" : "dd")
            << " on the CPU, " << res.ref_steps << " steps, own error ~" << res.ref_err << "\n";
    cfg.close();

    std::ofstream out(path);
    if (!out.is_open()) return false;
    out << std::setprecision(set_precision);
    out << "x,h_eff,n_steps,E1,E2,E_ref,t_min_us,t_avg_us,t_max_us,status,E_T,f_evals,rejected\n";

    // Ячейку без замера оставляем ПУСТОЙ: ноль здесь читался бы как
    // «посчитано мгновенно», а это ровно противоположный смысл.
    auto cell = [&out](const std::vector<double>& v, size_t i) {
        out << ",";
        if (i < v.size() && std::isfinite(v[i])) out << v[i];
    };

    for (int i = 0; i < res.n_pts; ++i) {
        const size_t k = (size_t)i;
        if (k < res.axis_vals.size()) out << res.axis_vals[k];
        out << "," << (k < res.h_eff.size() ? res.h_eff[k] : 0.0)
            << "," << (k < res.n_steps.size() ? res.n_steps[k] : 0LL);
        cell(res.e1, k);
        cell(res.e2, k);
        cell(res.e_ref, k);
        cell(res.t_min, k);
        cell(res.t_avg, k);
        cell(res.t_max, k);
        out << "," << (k < res.status.size() ? res.status[k] : 0);
        cell(res.e_end, k);
        cell(res.n_rhs, k);
        cell(res.n_rej, k);
        out << "\n";
    }
    return true;
}

} // namespace data_export
