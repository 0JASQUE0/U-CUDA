#pragma once
#include <functional>
#include <array>
#include "ucuda/analysis/analysis_session.h"
#include "ucuda/analysis/order_session.h"

int order_perf_ref_substeps(const OrderConfig& c);

namespace ucuda::full_precision {
// Keep native double unless the session needs the dimension-independent
// solver or a custom scheme with a step-doubling error estimate.
template<class C, class S>
bool needs_worker(const C& c, const S& s) {
    return needs_worker(s.sys,c.numeric_precision,c.scheme,s.custom_schemes,c.adaptive.enabled);
}
bool vector_scheme(const System& sys, const std::string& name, const std::vector<CustomScheme>& custom);
std::string scheme_id(const std::string& name);
using VectorRow = std::vector<std::string>;
void read_vector_table(const std::string& path, size_t width, const std::shared_ptr<std::atomic<bool>>& cancel,
                       const std::function<void(const VectorRow&, size_t)>& consume);
double display(const std::string& value);
void read_network_table(const std::string& path, const std::shared_ptr<std::atomic<bool>>& cancel,
                        const std::function<void(const std::array<std::string,8>&, size_t)>& consume);
std::string run_network_worker(const std::map<std::string,std::string>& p,
        const std::shared_ptr<std::atomic<bool>>& cancel,
        const std::shared_ptr<std::atomic<float>>& progress,PrecisionOutput& output);
bool start(BifurcationAnalysisSession& session, int index);
bool start(LLEAnalysisSession& session, int index);
bool start(LyapunovSpectrumAnalysisSession& session, int index);
bool start(SignalMetricsAnalysisSession& session, int index);
bool start(BasinsAnalysisSession& session, int index);
bool start(Dft1DAnalysisSession& session, int index);
bool start(FastSyncAnalysisSession& session, int index);
bool start_trace(FastSyncAnalysisSession& session, int index);
bool start(OrderAnalysisSession& session, int index);
}
