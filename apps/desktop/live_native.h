#pragma once
#ifdef _WIN32
#include "live_pipe.h"
#include "ucuda/application/session_persistence.h"
#include "ucuda/domain/num_parse.h"
#include "ucuda/equations/codegen.hpp"
#include "ucuda/storage/data_export.h"
#include "ucuda/ui/gui.h"
#include <atomic>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <type_traits>

// GUI-thread adapter: application commands are still the only way to launch a
// native analysis. The engine is owned and polled by AppModel.
namespace ucuda_live {
namespace fs = std::filesystem;
using Mode = AppModel::AppMode;

inline std::string native_precision() {
    const char* p = std::getenv("UCUDA_TRAJECTORY_PRECISION");
    const std::string name = p && *p ? p : "double";
    return name == "double" || name == "quad" || name == "octuple" ? name : "invalid";
}

inline std::string list_json(const std::vector<std::string>& values) {
    std::string out = "[";
    for (const auto& v : values) {
        if (out.size() > 1) out += ',';
        out += quote(v);
    }
    return out + "]";
}

inline const std::vector<std::string>& tabs() {
    static const std::vector<std::string> names = {
        "Library","Analysis","Parametric","Dft1D","Basins","FastSync","Custom",
        "Settings","Order","Network","Neural","Tree"
    };
    return names;
}

inline Mode method_tab(const std::string& method) {
    if (method == "basins") return Mode::Basins;
    if (method == "dft") return Mode::Dft1D;
    if (method == "fastsync") return Mode::FastSync;
    if (method == "network") return Mode::Network;
    if (method == "neural") return Mode::Neural;
    if (method == "bifurcation" || method == "lle" || method == "ls" || method == "metrics")
        return Mode::Parametric;
    throw std::invalid_argument("Unknown native analysis");
}

template<class C> constexpr bool grid_method =
    std::is_same_v<C, BasinsConfig> || std::is_same_v<C, FastSyncConfig>;
template<class C> constexpr bool network_method =
    std::is_same_v<C, NetworkConfig> || std::is_same_v<C, NeuralConfig>;
template<class C> constexpr bool can_be_2d = !grid_method<C> && !network_method<C> && !std::is_same_v<C, Dft1DConfig>;

template<class C> bool is_2d(const C& c) {
    if constexpr (can_be_2d<C>) return c.mode_2d;
    return false;
}

// Changing a weight or an integration setting must leave hand-edited edges intact.
// As in the UI, choosing a preset explicitly requests a rebuild.
inline void generate_network(NetworkConfig& c, const Fields& args, const std::vector<std::string>& vars) {
    static const std::map<std::string,NetTopology> presets = {
        {"chain",NetTopology::Chain}, {"ring",NetTopology::Ring}, {"star",NetTopology::Star},
        {"grid",NetTopology::Grid}, {"king",NetTopology::King}, {"all_to_all",NetTopology::AllToAll},
        {"small_world",NetTopology::SmallWorld}
    };
    const auto preset = presets.find(field(args, "topology"));
    if (preset == presets.end()) throw std::invalid_argument("Choose a Network topology preset");
    const auto t = preset->second;
    const bool grid = t == NetTopology::Grid || t == NetTopology::King;
    const bool ring = t == NetTopology::Ring || t == NetTopology::SmallWorld;
    if ((grid && args.count("n")) || (!grid && (args.count("width") || args.count("height") || args.count("periodic")))
        || (!ring && args.count("k")) || (t != NetTopology::SmallWorld && (args.count("rewire") || args.count("seed"))))
        throw std::invalid_argument("Generator settings do not match topology");
    const double n = parse_num(c.gen_n_text, 0), k = parse_num(c.gen_k_text, 0);
    const double w = parse_num(c.gen_w_text, 0), h = parse_num(c.gen_h_text, 0);
    if ((grid && (w < 1 || h < 1 || w * h > kMaxNetworkNodes)) ||
        (!grid && (n < 1 || n > kMaxNetworkNodes)) || (ring && (k < 1 || k >= n)))
        throw std::invalid_argument("Invalid Network size or neighbour count");
    c.topology = t;
    const auto problem = net_generate_topology(c, vars);
    if (!problem.empty()) throw std::invalid_argument(problem);
}

template<class C>
void configure(C& c, const Fields& args, const std::vector<std::string>& vars,
               const std::vector<std::string>& params, const std::vector<CustomScheme>& custom,
               const std::vector<std::string>& wrappers) {
    for (const auto& kv : args) {
        const auto& key = kv.first;
        const auto& val = kv.second;
        if (key == "method" || key == "revision" || key == "confirmed") continue;
        if constexpr (std::is_same_v<C, NetworkConfig>) {
            if (key == "topology") continue;
        }
        if (key == "precision" || key == "numeric_precision") {
            if (val == "float" || val == "double") c.numeric_precision = val;
            else if (val == "Quad" || val == "quad" || val == "quad_full") c.numeric_precision = "quad_full";
            else if (val == "Octuple" || val == "octuple" || val == "octuple_full") c.numeric_precision = "octuple_full";
            else throw std::invalid_argument("Choose float, double, Quad or Octuple");
            continue;
        }
        if (key == "scheme") {
            if constexpr (std::is_same_v<C, NeuralConfig>) {
                if ((c.schedule == NeuralSchedule::Stage || c.schedule == NeuralSchedule::Spike) && val != "RK4")
                    throw std::invalid_argument("Neural Stage and Spikes require RK4");
            }
            int order = 0;
            bool symmetric = false;
            if (!builtin_scheme_traits(val, &order, &symmetric) && !dae_scheme_from_name(val, nullptr) &&
                !scheme_is_multistep(val) && std::find(wrappers.begin(), wrappers.end(), val) == wrappers.end() &&
                std::none_of(custom.begin(), custom.end(), [&](const auto& entry) { return entry.name == val; }))
                throw std::invalid_argument("Unknown or unregistered integration scheme");
            c.scheme = val;
            continue;
        }
        double x = 0;
        if (val.size() > 96 || !parse_num_checked(val, x) || !std::isfinite(x))
            throw std::invalid_argument("Invalid number for " + key);
        const auto index = [&](int limit) -> int {
            if (x != std::floor(x) || x < 0 || x >= limit)
                throw std::invalid_argument("Invalid integer for " + key);
            return (int)x;
        };
        if constexpr (can_be_2d<C> || std::is_same_v<C, BasinsConfig>) {
            if (key == "adaptive") { c.adaptive.enabled = index(2) != 0; continue; }
            if (key == "raw_nodes") { c.adaptive.raw_nodes = index(2) != 0; continue; }
            if (key == "rtol" && x >= 0) { c.adaptive.rtol = val; continue; }
            if (key == "atol" && x >= 0) { c.adaptive.atol = val; continue; }
            if (key == "h0" && x > 0) { c.adaptive.h0 = val; continue; }
            if (key == "hmin" && x > 0) { c.adaptive.hmin = val; continue; }
            if (key == "hmax" && x > 0) { c.adaptive.hmax = val; continue; }
        }
        if constexpr (network_method<C>) {
            if (key == "coupling") { c.coupling_text = val; continue; }
            if (key == "pre_scaller" && x >= 1) { c.pre_scaller_text = std::to_string(index(100000001)); continue; }
        } else {
            if (key == "n") {
                if (x < 2) throw std::invalid_argument("n must be >= 2");
                c.n_pts_text = std::to_string(index(1000001));
                continue;
            }
        }
        if (key == "h" && x > 0) { c.h_text = val; continue; }
        if (key == "t_max" && x > 0) { c.t_max_text = val; continue; }
        if (key == "transient" && x >= 0) { c.transient_text = val; continue; }
        if (key == "max_value" && x > 0) { c.max_value_text = val; continue; }
        const auto name = key.substr((std::min)(key.size(), (size_t)2));
        const bool param = key.rfind("p.", 0) == 0 && std::find(params.begin(), params.end(), name) != params.end();
        const bool initial = key.rfind("x.", 0) == 0 && std::find(vars.begin(), vars.end(), name) != vars.end();
        if constexpr (std::is_same_v<C, NeuralConfig>) {
            if (key == "seed") { c.seed_text = std::to_string(index(2147483647)); continue; }
            if (key == "observed" && x >= 1) { c.observed_per_pop_text = std::to_string(index(1000001)); continue; }
            if (c.populations.size() == 1) {
                auto& p = c.populations.front();
                if (param) { p.param_values[name] = val; continue; }
                if (initial) { p.initial_conditions[name] = val; continue; }
                if (key == "n" && x >= 1) { p.size_text = std::to_string(index(1000001)); continue; }
                if (key == "degree" && c.projections.size() == 1 && c.projections.front().rule == NeuralRule::FixedDegree) {
                    c.projections.front().degree_text = std::to_string(index(1000001));
                    continue;
                }
            }
        } else {
            if (param) { c.param_values[name] = val; continue; }
            if (initial) {
                if constexpr (std::is_same_v<C, FastSyncConfig>) c.ic_master[name] = val;
                else c.initial_conditions[name] = val;
                continue;
            }
        }
        if constexpr (std::is_same_v<C, NetworkConfig>) {
            if (key == "spread" && x >= 0) { c.ic_spread_text = val; continue; }
            if (key == "ic_seed") { c.ic_seed_text = std::to_string(index(2147483647)); continue; }
            if (key == "normalize") { c.normalize_coupling = index(2) != 0; continue; }
            if (!args.count("topology")) throw std::invalid_argument("Specify topology to rebuild the Network graph");
            if (key == "n" && x >= 1) { c.gen_n_text = std::to_string(index(kMaxNetworkNodes + 1)); continue; }
            if (key == "k" && x >= 1) { c.gen_k_text = std::to_string(index(kMaxNetworkNodes)); continue; }
            if (key == "width" && x >= 1) { c.gen_w_text = std::to_string(index(kMaxNetworkNodes + 1)); continue; }
            if (key == "height" && x >= 1) { c.gen_h_text = std::to_string(index(kMaxNetworkNodes + 1)); continue; }
            if (key == "directed") { c.gen_directed = index(2) != 0; continue; }
            if (key == "periodic") { c.gen_periodic = index(2) != 0; continue; }
            if (key == "rewire" && x >= 0 && x <= 1) { c.gen_p_text = val; continue; }
            if (key == "seed") { c.gen_seed_text = std::to_string(index(2147483647)); continue; }
        }
        if constexpr (std::is_same_v<C, FastSyncConfig>) {
            if (key == "window" && x > 0) { c.window_text = val; continue; }
            if (key == "iterations" && x >= 1) {
                c.iter_of_synchr_text = std::to_string(index(1000001));
                continue;
            }
        }
        if constexpr (grid_method<C>) {
            if (key == "lo") { c.axis_x_lo_text = val; continue; }
            if (key == "hi") { c.axis_x_hi_text = val; continue; }
            if (key == "lo2") { c.axis_y_lo_text = val; continue; }
            if (key == "hi2") { c.axis_y_hi_text = val; continue; }
            if (key == "axis_x") { c.axis_x_var = index((int)vars.size()); continue; }
            if (key == "axis_y") { c.axis_y_var = index((int)vars.size()); continue; }
        } else if constexpr (!network_method<C>) {
            if (key == "lo") { c.param_lo_text = val; continue; }
            if (key == "hi") { c.param_hi_text = val; continue; }
            if (key == "param") {
                c.param_index = index((int)params.size());
                c.sweep_over_var = c.sweep_over_h = false;
                continue;
            }
        }
        if constexpr (can_be_2d<C>) {
            if (key == "dimension" && (x == 1 || x == 2)) { c.mode_2d = x == 2; continue; }
            if (key == "lo2") { c.param_lo_2_text = val; continue; }
            if (key == "hi2") { c.param_hi_2_text = val; continue; }
            if (key == "param2") {
                c.param_index_2 = index((int)params.size());
                c.sweep_over_var_2 = c.sweep_over_h_2 = false;
                continue;
            }
        }
        if constexpr (std::is_same_v<C, LLECurveConfig> || std::is_same_v<C, LSCurveConfig>) {
            if (key == "eps" && x > 0) { c.eps_text = val; continue; }
            if (key == "nt" && x > 0) { c.nt_text = val; continue; }
        } else if constexpr (!std::is_same_v<C, FastSyncConfig> && !network_method<C>) {
            if (key == "variable") { c.writable_var = index((int)vars.size()); continue; }
        }
        if constexpr (std::is_same_v<C, Dft1DConfig>) {
            if (key == "n_freq" && x >= 2) { c.n_freq_text = std::to_string(index(16385)); continue; }
            if (key == "freq_lo") { c.freq_lo_text = val; continue; }
            if (key == "freq_hi") { c.freq_hi_text = val; continue; }
        }
        if constexpr (std::is_same_v<C, BasinsConfig>) {
            if (key == "resumable") { c.resumable = index(2) != 0; continue; }
            if (key == "eps_dbscan" && x > 0) { c.eps_dbscan_text = val; continue; }
        }
        throw std::invalid_argument("Unsupported field or value: " + key);
    }
    const double h = parse_num(c.h_text, 0);
    const double end = parse_num(c.t_max_text, 0), skip = parse_num(c.transient_text, -1);
    if (h <= 0 || end <= 0 || skip < 0 || (end + skip) / h > 100000000)
        throw std::invalid_argument("Invalid/oversized grid or integration interval");
    if constexpr (std::is_same_v<C, NetworkConfig>) {
        if (args.count("topology")) generate_network(c, args, vars);
    } else if constexpr (std::is_same_v<C, NeuralConfig>) {
        if ((args.count("n") || args.count("degree")) && c.projections.size() == 1 &&
            c.projections.front().rule == NeuralRule::FixedDegree &&
            parse_num(c.projections.front().degree_text, 0) >= parse_num(c.populations.front().size_text, 0))
            throw std::invalid_argument("Neural degree must be less than the population size");
    } else {
        const double n = parse_num(c.n_pts_text, 0);
        if (n < 2 || n != std::floor(n) || n > (grid_method<C> || is_2d(c) ? 4096 : 1000000))
            throw std::invalid_argument("Invalid/oversized grid or integration interval");
        if constexpr (std::is_same_v<C, Dft1DConfig>)
            if (n * parse_num(c.n_freq_text, 0) > 16000000)
                throw std::invalid_argument("DFT grid too large");
    }
}

inline bool write_metrics(const SignalMetricsResult& result, const std::string& file) {
    if (!result.precision_output.csv.empty()) return data_export::export_precision(result.precision_output.csv, file);
    std::ofstream out(file);
    out << std::setprecision(17) << "metric,point,value\n";
    for (int metric = 0; metric < SIGM_COUNT; ++metric)
        for (size_t i = 0; i < result.values[metric].size(); ++i)
            out << metric << ',' << i << ',' << result.values[metric][i] << '\n';
    out.close();
    return out.good();
}

// Both engines record [time][node][variable]. Neural records a subset and
// keeps its original node and variable indices separately.
inline bool write_node_series(const std::string& file, const std::vector<double>& values,
                              double t0, double dt, int points, size_t nodes, size_t vars,
                              const int* node_ids = nullptr, const int* var_ids = nullptr) {
    if (points <= 0 || !nodes || !vars || values.size() != (size_t)points * nodes * vars) return false;
    std::ofstream out(file);
    out << std::setprecision(17) << "time,node,variable,value\n";
    size_t i = 0;
    for (int p = 0; p < points; ++p)
        for (size_t n = 0; n < nodes; ++n)
            for (size_t v = 0; v < vars; ++v)
                out << t0 + p * dt << ',' << (node_ids ? node_ids[n] : (int)n) << ','
                    << (var_ids ? var_ids[v] : (int)v) << ',' << values[i++] << '\n';
    out.close();
    return out.good();
}

template<class C> bool export_config(const C& c, bool grid, const std::string& file) {
    using namespace data_export;
    if constexpr (std::is_same_v<C, NetworkConfig>) {
        const auto& r = c.result;
        if (!r.precision_output.csv.empty()) return export_precision(r.precision_output.csv, file);
        return write_node_series(file, r.data, r.t0, r.dt, r.n_points, r.n_nodes, r.n_vars);
    }
    if constexpr (std::is_same_v<C, NeuralConfig>) {
        const auto& r = c.result;
        if (!r.precision_csv.empty()) return export_precision(r.precision_csv, file);
        if (!c.sweep_values.empty() || !r.spike_count.empty()) {
            std::ofstream out(file);
            out << (c.sweep_values.empty() ? neural_spike_csv(c) : neural_sweep_csv(c));
            out.close();
            return out.good();
        }
        return write_node_series(file, r.traces, r.t0, r.dt, r.n_points, r.observed.size(), r.observed_vars.size(),
                                 r.observed.data(), r.observed_vars.data());
    }
    if constexpr (std::is_same_v<C, BasinsConfig>) return export_basins(c.result, file);
    if constexpr (std::is_same_v<C, Dft1DConfig>) return export_dft1d(c.result, file);
    if constexpr (std::is_same_v<C, FastSyncConfig>) return export_fastsync(c.result, file);
    if constexpr (std::is_same_v<C, BifurcationDiagramConfig>)
        return grid ? export_bif2d(c.result_2d, file) : export_bif1d(c.result, file);
    if constexpr (std::is_same_v<C, LLECurveConfig>)
        return grid ? export_lle2d(c.result_2d, file) : export_lle1d(c.result, file);
    if constexpr (std::is_same_v<C, LSCurveConfig>)
        return grid ? export_ls2d(c.result_2d, file) : export_ls1d(c.result, file);
    if constexpr (std::is_same_v<C, SignalMetricsConfig>)
        return write_metrics(grid ? c.result_2d : c.result, file);
    return false;
}

template<class C> void show_plot(AppModel& m, C& c, int index, GuiCallbacks& cb) {
    using K = ParametricPlotWindow::Kind;
    // Both tabs display the active configuration in their own result windows.
    if constexpr (std::is_same_v<C, NetworkConfig>) {
        m.network_view.selected_node = m.network_view.selected_edge = m.network_view.drag_from = -1;
        m.network_view.first_series_node = m.network_view.time_index = 0;
    }
    if constexpr (std::is_same_v<C, NeuralConfig>) m.neural_view.instance = 0;
    if constexpr (can_be_2d<C>) {
        constexpr K kind = std::is_same_v<C, BifurcationDiagramConfig> ? K::Bifurcation :
                           std::is_same_v<C, LLECurveConfig> ? K::LLE :
                           std::is_same_v<C, LSCurveConfig> ? K::LS : K::Metrics;
        bool colored = false;
        if constexpr (std::is_same_v<C, BifurcationDiagramConfig>) {
            m.bifurcation_session.request_select_diagram = index;
            colored = c.colored_1d && !c.mode_2d;
        }
        cb.requested_parametric_group = (int)kind;
        m.add_parametric_plot_window(kind, c.mode_2d, {index}, colored);
    }
    if constexpr (std::is_same_v<C, Dft1DConfig>) m.add_dft1d_plot_window({index});
    if constexpr (std::is_same_v<C, FastSyncConfig>) m.add_fastsync_plot_window(c.run_method, {index});
    if constexpr (std::is_same_v<C, BasinsConfig>) {
        m.basins_session.ensure_phase_slots();
        // A fresh copy has no cells for the default floating projection yet.
        auto& slot = m.basins_session.phase_slot(index);
        if (slot.cells.empty()) slot.phase.projections.clear();
    }
}

class Native {
    struct Run {
        std::string id, method, label, system;
        std::string source_label, source_settings;
        int source_index = -1;
        int index = -1, epoch = 0, generation = 1;
        bool grid = false;
        std::shared_ptr<std::atomic<bool>> cancel;
        std::shared_ptr<std::atomic<float>> progress;
        fs::path directory;
        std::string state = "running", message;
    };
    std::map<std::string,Run> runs_;
    Run* current_ = nullptr;
    HANDLE mutex_ = nullptr;
    uint64_t serial_ = 0;
    std::string inspected_;
    std::string revision_;

    void unlock() {
        if (mutex_) {
            ReleaseMutex(mutex_);
            CloseHandle(mutex_);
            mutex_ = nullptr;
        }
    }

    template<class F>
    static std::string visit(AppModel& m, const std::string& name, F f) {
        if (name == "bifurcation")
            return f(m.bifurcation_session, &BifurcationAnalysisState::diagrams,
                     m.bifurcation_session.active_diagram_index, &AppModel::run_bifurcation,
                     session_to_json_parametric, session_from_json_parametric);
        if (name == "lle")
            return f(m.lle_session, &LLEAnalysisState::curves, m.lle_session.active_curve_index,
                     &AppModel::run_lle, session_to_json_lle, session_from_json_lle);
        if (name == "ls")
            return f(m.ls_session, &LyapunovSpectrumAnalysisState::curves, m.ls_session.active_curve_index,
                     &AppModel::run_ls, session_to_json_ls, session_from_json_ls);
        if (name == "basins")
            return f(m.basins_session, &BasinsAnalysisState::configs, m.basins_session.active_config_index,
                     &AppModel::run_basins, session_to_json_basins, session_from_json_basins);
        if (name == "metrics")
            return f(m.metrics_session, &SignalMetricsAnalysisState::configs, m.metrics_session.active_config_index,
                     &AppModel::run_metrics, session_to_json_metrics, session_from_json_metrics);
        if (name == "dft")
            return f(m.dft1d_session, &Dft1DAnalysisState::configs, m.dft1d_session.active_config_index,
                     &AppModel::run_dft1d, session_to_json_dft1d, session_from_json_dft1d);
        if (name == "fastsync")
            return f(m.fastsync_session, &FastSyncAnalysisState::configs, m.fastsync_session.active_config_index,
                     &AppModel::run_fastsync, session_to_json_fastsync, session_from_json_fastsync);
        if (name == "network")
            return f(m.network_session, &NetworkState::configs, m.network_session.active_config_index,
                     &AppModel::run_network, session_to_json_network, session_from_json_network);
        if (name == "neural")
            return f(m.neural_session, &NeuralState::configs, m.neural_session.active_config_index,
                     &AppModel::run_neural, session_to_json_neural, session_from_json_neural);
        throw std::invalid_argument("Unsupported native method");
    }

    template<class C> static bool locate(const AppModel& m, const Run& run, const std::vector<C>& items) {
        if (m.name != run.system || m.session_epoch[(int)method_tab(run.method)] != run.epoch
            || run.index < 0 || run.index >= (int)items.size()) return false;
        auto& c = items[run.index];
        if (c.label != run.label) return false;
        if constexpr (can_be_2d<C>) if (run.grid) return c.last_run_2d_ok && c.data_generation_2d == 1;
        return c.last_run_ok && c.data_generation == run.generation;
    }

    template<class C>
    std::string export_result(AppModel& m, const C& c, int index, const std::string& method,
                              bool grid, const fs::path& directory) {
        if constexpr (std::is_same_v<C, NeuralConfig>) {
            if (!c.sweep_values.empty() && c.result_context.settings_key != m.neural_result_settings_key(index))
                return error("Neural sweep settings changed after the run");
        }
        if constexpr (std::is_same_v<C, FastSyncConfig>) grid = c.result.mode != 0;
        if constexpr (std::is_same_v<C, BasinsConfig> || std::is_same_v<C, Dft1DConfig>) grid = true;
        const auto path = directory / ("export-" + std::to_string(++serial_));
        if (!fs::create_directory(path)) return error("Export directory exists");
        const auto result = path / (method == "dft" ? "result" : "result.csv");
        if (!export_config(c, grid, result.string())) return error("CSV export failed");
        std::vector<std::string> files;
        for (const auto& entry : fs::directory_iterator(path)) {
            if (entry.is_regular_file() && entry.path().extension() == ".csv" && entry.file_size())
                files.push_back(entry.path().u8string());
        }
        if (files.empty()) return error("CSV export was empty");
        std::sort(files.begin(), files.end());
        return "{\"directory\":" + quote(path.u8string()) + ",\"files\":" + list_json(files)
            + ",\"method\":" + quote(method) + ",\"grid\":" + (grid ? "true" : "false") + "}";
    }

public:
    ~Native() { unlock(); }
    void tick(AppModel& m) {
        if (!current_) return;
        auto& r = *current_;
        visit(m, r.method, [&](auto& s, auto list, auto&, auto, auto, auto) -> std::string {
            if (s.in_flight && s.cancel_token == r.cancel) return {};
            if (r.cancel && r.cancel->load()) r.state = "cancelled";
            else if (locate(m, r, s.*list)) r.state = "done";
            else {
                r.state = "failed";
                if (r.index < (int)(s.*list).size()) r.message = (s.*list)[r.index].last_error;
                if (r.message.empty()) r.message = "Configuration closed, replaced or changed";
            }
            unlock();
            current_ = nullptr;
            return {};
        });
    }

    std::string job(AppModel& m, const std::string& action, const Fields& f) {
        auto it = runs_.find(field(f, "id"));
        if (it == runs_.end()) return error("No such native job in this window");
        auto& r = it->second;
        if (action == "native_changes") {
            const auto tab = method_tab(r.method);
            const auto head = "{\"id\":" + quote(r.id) + ",\"method\":" + quote(r.method)
                + ",\"source_index\":" + std::to_string(r.source_index);
            const auto unknown = [&](const char* reason) {
                return head + ",\"status\":\"unknown\",\"reason\":" + quote(reason) + "}";
            };
            if (m.app_mode != tab || m.name != r.system || m.session_epoch[(int)tab] != r.epoch)
                return unknown("Analysis tab, system or session changed");
            return visit(m, r.method, [&](auto& s, auto list, auto&, auto, auto save, auto read) -> std::string {
                const auto& items = s.*list;
                // Native configurations do not carry a persistent unique ID. Check both
                // the source and the appended copy before associating an index with a job.
                if (s.loaded_system_name != r.system || r.source_index < 0 || r.source_index >= r.index
                    || r.index >= (int)items.size() || items[r.index].label != r.label
                    || items[r.source_index].label != r.source_label
                    || std::count_if(items.begin(), items.end(), [&](const auto& c) {
                        return c.label == r.source_label;
                    }) != 1)
                    return unknown("Source or copy closed, moved, renamed or ambiguous");
                using Session = std::decay_t<decltype(s)>;
                Session tmp, only;
                if (!read(save(s), tmp) || r.source_index >= (int)(tmp.*list).size())
                    return unknown("Unable to read source settings");
                (only.*list).push_back(std::move((tmp.*list)[r.source_index]));
                const auto after = save(only);
                if (r.source_settings.size() + after.size() > 238000) {
                    if (r.source_settings == after)
                        return head + ",\"status\":\"unchanged\",\"changes\":[]}";
                    return unknown("Settings too large for comparison");
                }
                return head + ",\"status\":\"available\",\"before\":" + r.source_settings
                     + ",\"after\":" + after + "}";
            });
        }
        if (action == "native_cancel") {
            if (current_ != &r || !r.cancel) return error("Job is not running");
            r.cancel->store(true);
            r.state = "cancelling";
        }
        if (action == "native_export") {
            if (r.state != "done") return error("Job is not complete");
            return visit(m, r.method, [&](auto& s, auto list, auto&, auto, auto, auto) -> std::string {
                if (!locate(m, r, s.*list)) return error("Result was replaced, closed or changed");
                return export_result(m, (s.*list)[r.index], r.index, r.method, r.grid, r.directory);
            });
        }
        const float progress = r.state == "done" ? 1.f : r.progress ? r.progress->load() : 0.f;
        return "{\"id\":" + quote(r.id) + ",\"state\":" + quote(r.state)
            + ",\"message\":" + quote(r.message) + ",\"directory\":" + quote(r.directory.u8string())
            + ",\"index\":" + std::to_string(r.index) + ",\"progress\":"
            + std::to_string(std::isfinite(progress) ? progress : 0.f) + "}";
    }

    std::string request(AppModel& m, GuiCallbacks& cb, const std::string& action, const Fields& f,
                        const fs::path& output) {
        if (action == "native_status" || action == "native_cancel" || action == "native_export" ||
            action == "native_changes")
            return job(m, action, f);
        if (action == "native_edit" && (field(f, "confirmed") != "1" || f.size() <= 3))
            return error("Confirm in-place editing and specify settings");
        const auto name = field(f, "method");
        const auto tab = method_tab(name);
        if (action == "native_open") {
            if (m.tab_hidden(tabs()[(int)tab])) return error("Tab hidden in Settings");
            cb.requested_mode = (int)tab;
            if (tab == Mode::Parametric)
                cb.requested_parametric_group = name == "bifurcation" ? 0 : name == "lle" ? 1 : name == "ls" ? 2 : 3;
            return "{\"requested\":" + quote(name) + "}";
        }
        if (m.app_mode != tab) return error("Call native_open with the method first");
        return visit(m, name, [&](auto& s, auto list, int& active, auto run, auto save, auto read) -> std::string {
            auto& items = s.*list;
            if (s.loaded_system_name != m.name || s.vars.empty() || active < 0 || active >= (int)items.size())
                return error("Open a system and select a configuration first");
            using C = std::decay_t<decltype(items[active])>;
            if (action == "native_export_active") {
                if (s.in_flight) return error("Wait for the calculation to finish");
                const auto& c = items[active];
                const bool grid = is_2d(c);
                bool ready = c.last_run_ok;
                if constexpr (can_be_2d<C>) if (grid) ready = c.last_run_2d_ok;
                if (!ready) return error("No completed result for the active configuration");
                return export_result(m, c, active, name, grid, output);
            }
            const auto before = save(s);
            auto signature = name + '\n' + m.name + '\n' + std::to_string(m.session_epoch[(int)tab]) + '\n' + before;
            if constexpr (std::is_same_v<C, NeuralConfig>)
                signature += '\n' + std::to_string(items[active].task.dataset_revision);
            if (action == "native_inspect") {
                inspected_ = signature;
                revision_ = output.parent_path().filename().string() + "-" + std::to_string(++serial_);
                const auto head = "{\"revision\":" + quote(revision_) + ",\"system\":" + quote(m.name)
                     + ",\"active\":" + std::to_string(active) + ",\"vars\":" + list_json(s.vars)
                     + ",\"params\":" + list_json(s.params) + ",\"settings\":";
                if constexpr (network_method<C>) {
                    // A dense graph alone can exceed the reply limit. The revision
                    // still checks every edge and run.json saves the complete copy.
                    if (head.size() + before.size() + 1 > 240000) {
                        const auto& c = items[active];
                        auto out = head + "{\"truncated\":true,\"label\":" + quote(c.label)
                            + ",\"h_text\":" + quote(c.h_text) + ",\"t_max_text\":" + quote(c.t_max_text)
                            + ",\"coupling_text\":" + quote(c.coupling_text);
                        if constexpr (std::is_same_v<C, NetworkConfig>)
                            out += ",\"node_count\":" + std::to_string(c.nodes.size())
                                 + ",\"edge_count\":" + std::to_string(c.edges.size());
                        else
                            out += ",\"population_count\":" + std::to_string(c.populations.size())
                                 + ",\"projection_count\":" + std::to_string(c.projections.size());
                        return out + "}}";
                    }
                }
                return head + before + "}";
            }
            if (action != "native_run" && action != "native_edit") return error("Unknown native action");
            if (m.any_gpu_job_in_flight() || current_) return error("A calculation is already running");
            if (field(f, "revision") != revision_ || inspected_ != signature)
                return error("Stale settings; inspect again before changing or running this task");

            // Round-trip only serialisable settings. Never duplicate large result buffers,
            // UI resources, outstanding futures or addresses held by another task.
            using Session = std::decay_t<decltype(s)>;
            Session tmp;
            if (!read(before, tmp) || active >= (int)(tmp.*list).size()) return error("Cannot snapshot active task");
            // Snapshot only the original configuration before applying any copy overrides.
            Session only;
            (only.*list).push_back(std::move((tmp.*list)[active]));
            const auto source_settings = save(only);
            auto copy = std::move((only.*list).front());
            if constexpr (std::is_same_v<C, NeuralConfig>) {
                // The immutable, already loaded CSV snapshot is intentionally absent from session JSON.
                copy.task.dataset = items[active].task.dataset;
                copy.task.dataset_revision = items[active].task.dataset_revision;
            }
            configure(copy, f, s.vars, s.params, s.custom_schemes, s.wrapper_schemes);
            if (action == "native_edit") {
                configure(items[active], f, s.vars, s.params, s.custom_schemes, s.wrapper_schemes);
                if constexpr (std::is_same_v<C, NetworkConfig>) {
                    if (f.count("topology")) show_plot(m, items[active], active, cb);
                }
                inspected_.clear();
                return "{\"edited\":" + std::to_string(active) + "}";
            }
            if (items.size() >= 512) return error("Close unused configurations before adding more");
            Run r;
            r.id = "native-" + output.parent_path().filename().string() + "-" + std::to_string(++serial_);
            r.method = name;
            r.system = m.name;
            r.source_index = active;
            r.source_label = items[active].label;
            r.source_settings = source_settings;
            r.index = (int)items.size();
            r.epoch = m.session_epoch[(int)tab];
            r.label = "MCP " + std::to_string(serial_) + " (" + std::to_string(GetCurrentProcessId()) + ")";
            r.grid = is_2d(copy);
            r.directory = output / r.id;
            copy.label = r.label;
            if constexpr (!std::is_same_v<C, NetworkConfig>) {
                copy.csv_save_enabled = false;
                copy.csv_output_path.clear();
            }
            if constexpr (!grid_method<C> && !network_method<C>) copy.label_is_manual = true;
            if constexpr (std::is_same_v<C, NeuralConfig>) r.generation = s.result_serial + 1;
            if (!fs::create_directory(r.directory)) return error("Job directory exists");
            (tmp.*list).clear();
            const auto precision = copy.numeric_precision;
            bool adaptive = false;
            if constexpr (can_be_2d<C> || std::is_same_v<C, BasinsConfig>) adaptive = copy.adaptive.enabled;
            bool worker = ucuda::full_precision::needs_worker(s.sys,precision,copy.scheme,s.custom_schemes,adaptive);
            if constexpr (std::is_same_v<C, NeuralConfig>) worker = precision != "double";
            if constexpr (std::is_same_v<C, BasinsConfig>) worker |= copy.resumable;
            if constexpr (std::is_same_v<C, Dft1DConfig>) worker |= !s.sys.is_map && scheme_is_multistep(copy.scheme);
            (tmp.*list).push_back(std::move(copy));
            if constexpr (std::is_same_v<C, BifurcationDiagramConfig>) tmp.active_diagram_index = 0;
            else if constexpr (std::is_same_v<C, LLECurveConfig> || std::is_same_v<C, LSCurveConfig>) tmp.active_curve_index = 0;
            else tmp.active_config_index = 0;
            std::ofstream snapshot(r.directory / "run.json");
            snapshot << "{\"system\":" << quote(r.system) << ",\"method\":" << quote(name)
                     << ",\"native_precision\":" << quote(precision == "double" ? native_precision() : precision)
                     << ",\"settings\":" << save(tmp) << "}\n";
            snapshot.close();
            if (!snapshot) return error("Cannot save job settings");
            // The precision worker takes this same mutex on its own thread.
            if (!worker) {
                mutex_ = CreateMutexW(nullptr, FALSE, L"Local\\UCudaResearchGPU");
                if (!mutex_) return error("Cannot acquire research mutex");
                const auto wait = WaitForSingleObject(mutex_, 0);
                if (wait != WAIT_OBJECT_0 && wait != WAIT_ABANDONED) {
                    CloseHandle(mutex_); mutex_ = nullptr;
                    return error("Another research job is running");
                }
            }
            try {
                items.push_back(std::move((tmp.*list).front()));
                bool started;
                if constexpr (std::is_same_v<C, NeuralConfig>) started = (m.*run)(r.index, false);
                else started = (m.*run)(r.index);
                if (!started) {
                    const auto message = items.back().last_error;
                    items.pop_back();
                    unlock();
                    return error(message.empty() ? "Analysis rejected" : message);
                }
                r.cancel = s.cancel_token;
                r.progress = s.progress_token;
                const auto id = r.id;
                current_ = &runs_.emplace(id, std::move(r)).first->second;
                inspected_.clear();
                active = current_->index;
                show_plot(m, items.back(), active, cb);
                return "{\"id\":" + quote(id) + ",\"index\":" + std::to_string(active) + "}";
            } catch (...) {
                if (!current_) unlock();
                throw;
            }
        });
    }
};
}
#endif
