#include "engine_impl.h"
#include "device/lyapclass.h"
#include <climits>
using namespace ucuda::cuda_detail;

namespace {
// Parallel kernels use +/-999 for divergence. Sequential kernels use NaN.
// DAE padding beyond the differential variables is deliberately nonfinite.
template<class T>
int spectrum_status(const T* row, int physical, bool sentinels) {
    if (physical <= 0) return REGIME_UNBOUND;
    if (row[0] == UCUDA_CANCELLED_VALUE) return REGIME_CANCELLED;
    if (sentinels && std::abs(row[0]) == 999) return REGIME_UNBOUND;
    for (int k = 0; k < physical; ++k)
        if (!std::isfinite(row[k])) return REGIME_UNBOUND;
    return REGIME_OSCILLATION;
}
}

bool EngineModuleCache::wait_with_signals(cudaStream_t stream, RunSignals& sig,
                           const std::shared_ptr<std::atomic<bool>>& cancel,
                           const std::shared_ptr<std::atomic<float>>& progress,
                           double ticksBefore, double ticksTotal, std::string& err)
    {
        bool cancelSent = false;
        // Публикуем долю и ДО первого опроса, и ПЕРЕД выходом. Раньше обновление стояло
        // только в середине цикла, между «не готово» и сном, из-за чего:
        //   - значение, выставленное вызывающим перед запуском, висело до первого сна,
        //   - а если stream успевал закончиться до первого опроса, цикл выходил по
        //     `break` вообще ни разу не обновив прогресс, и на баре до конца чанка
        //     оставалось предыдущее значение.
        // Пока чанк считался секундами, оба окна были незаметны; после ускорения dbscan
        // (в 20-100 раз) чанки стали короткими, и стыки полезли наружу.
        auto publish = [&](bool final) {
            if (!progress || ticksTotal <= 0.0) return;
            sig.pollTicks(final);
            double f = (ticksBefore + (double)sig.ticks()) / ticksTotal;
            if (f > 1.0) f = 1.0;
            progress->store((float)f, std::memory_order_relaxed);
        };
        for (;;) {
            publish(false);
            cudaError_t q = cudaStreamQuery(stream);
            if (q == cudaSuccess) { publish(true); break; }
            if (q != cudaErrorNotReady) {
                err = std::string("CUDA stream query: ") + cudaGetErrorString(q);
                return false;
            }
            if (!cancelSent && cancel && cancel->load(std::memory_order_relaxed)) {
                sig.raiseCancel();
                cancelSent = true;
            }
            // 2 мс, а не 16: GPU простаивает, пока хост не заметит конец работы и не выдаст
            // следующую, а у БД 2D таких ожиданий два на чанк (интегрирование, DBSCAN).
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        if (cancelSent) reset_cancel_mirrors();
        return true;
    }

void EngineModuleCache::reset_cancel_mirrors() {
        std::lock_guard<std::recursive_mutex> lk(cache_mu);
        reset_cancel_mirror_pool(pool_bif1d);
        reset_cancel_mirror_pool(pool_lle);
        reset_cancel_mirror_pool(pool_lle_2d);
        reset_cancel_mirror_pool(pool_ls);
        reset_cancel_mirror_pool(pool_ls_2d);
        reset_cancel_mirror_pool(pool_cont);
        reset_cancel_mirror_pool(pool_lle_cont);
        reset_cancel_mirror_pool(pool_ls_cont);
        reset_cancel_mirror_pool(pool_dft_cont);
        reset_cancel_mirror_pool(pool_dft_hsweep);
        reset_cancel_mirror_pool(pool_bif2d);
        reset_cancel_mirror_pool(pool_basins);
        reset_cancel_mirror_pool(pool_ad);
        reset_cancel_mirror_pool(pool_ad_cont);
        reset_cancel_mirror_pool(pool_lyap_ad);
        reset_cancel_mirror_pool(pool_lyap_ad_cont);
        reset_cancel_mirror_pool(pool_metrics_ad);
        reset_cancel_mirror_pool(pool_fs_attr);
        reset_cancel_mirror_pool(pool_fs_grid);
        reset_cancel_mirror_pool(pool_order);
        reset_cancel_mirror_pool(pool_network);
        reset_cancel_mirror_pool(pool_neural);
        reset_cancel_mirror_pool(pool_metrics);
    }

LS1DResult ParametricEngine::Impl::run_ls1d_ad_seq(const LS1DRequest& req) {
        LS1DResult res;
        std::vector<double> out, st;
        bool cancelled = false;
        if (!run_lyap_ad_seq(true, req, out, st, res.error, cancelled)) { res.cancelled = cancelled; return res; }
        const int N = req.amountOfX;
        res.n_pts = req.n_pts;
        res.n_exponents = N;
        res.param_lo = req.param_lo;
        res.param_hi = req.param_hi;
        res.continuation_reverse = req.continuation && req.continuation_reverse;
        res.spectrum.assign((size_t)req.n_pts, std::vector<double>((size_t)N, 0.0));
        res.flags.assign((size_t)req.n_pts, 0);
        const int physical = lyap_dim(req.krs_body, N);
        for (int j = 0; j < req.n_pts; ++j) {
            if (N > 0 && out[(size_t)j * N] == (double)UCUDA_CANCELLED_VALUE) {   // Stop
                fill_nan_tail(res.spectrum[(size_t)j], 0);
                res.flags[(size_t)j] = REGIME_CANCELLED;
                continue;
            }
            const auto* row = out.data() + (size_t)j * N;
            res.flags[j] = spectrum_status(row, physical, false);
            std::copy_n(row, N, res.spectrum[j].begin());
        }
        res.ad_stats = st;
        if (req.progress) req.progress->store(1.0f, std::memory_order_relaxed);
        fill_curve1d_snapshot(res.snapshot, req, req.continuation, req.use_cpu);
        write_curve1d_csv(res, req.csv_output_path, lyap_dim(req.krs_body, req.amountOfX));
        res.ok = true;
        res.cancelled = cancelled;
        return res;
    }

namespace {
template<class Request>
std::string validate_class(const Request& r, const LyapClassOptions& o) {
    if (r.adaptive.enabled || lyap_dim(r.krs_body,r.amountOfX)!=r.amountOfX)
        return "lyapclass requires a fixed-step map or ODE";
    if (r.amountOfX<2 || r.amountOfX>kMaxAmountOfX || o.p<0 || o.p>=r.amountOfX)
        return "lyapclass requires 2 <= n <= 32 and 0 <= lc_p < n";
    if (o.window<=0 || o.backtrans<0 || o.window>INT_MAX-o.backtrans ||
        !(r.t_max/r.NT >= 2.0*o.backtrans+1.0 && r.t_max/r.NT+r.vector_transient/r.NT<INT_MAX) ||
        !(r.vector_transient>=0 && std::isfinite(r.h) && std::isfinite(r.eps)
          && std::isfinite(r.transient_time) && std::isfinite(r.NT)))
        return "invalid lyapclass window or time range (need floor(tmax/NT) > 2*lc_backtrans)";
    if (!(o.angle>=0 && o.angle<=1.570796326794897 && o.gap>=0 && std::isfinite(o.gap)
          && o.angle_hyp>=0 && o.angle_hyp<=1.5707963267948966
          && o.speed>=0 && std::isfinite(o.speed)
          && (o.zero==-1 || (o.zero>=0 && std::isfinite(o.zero)))))
        return "invalid lyapclass threshold";
    return {};
}

// Layout after the regular LS spectrum: split statistics, QR ring, optional point rows.
// The ring keeps Q only in point mode (lyapclass::Window): a map needs the R triangles alone.
size_t extra_words(int n, int blocks, const LyapClassOptions& o) {
    const int frame = o.point ? lyapclass::frame_size(n) : n*(n+1)/2;
    return lyapclass::stats_size(n) + (size_t)(o.window+o.backtrans)*frame
           + (o.point ? (size_t)(blocks-o.backtrans)*lyapclass::row_size(n) : 0);
}

// Preserve all CSV diagnostics, with the seven display planes first.
template<class Result>
void retain_class(Result& ls, const LyapClassResult& out) {
    const size_t count = out.cells.size();
    const int n = ls.n_exponents;
    ls.snapshot.lc = out.options;
    auto& planes = ls.classification;
    planes.assign(count*(size_t)LSPlane::Count,NAN);
    for (size_t i=0; i<count; ++i) {
        auto put = [&](LSPlane plane,double value) { planes[(size_t)plane*count+i] = value; };
        const auto& row = out.cells[i];
        if (row.size()!=(size_t)n+11) { put(LSPlane::Class,-1); continue; }
        const auto* v = row.data()+n;
        put(LSPlane::Class,v[1]);
        put(LSPlane::P,v[0]);
        put(LSPlane::Pseudo,v[2]);
        put(LSPlane::HypQ,v[4]);
        put(LSPlane::HypQ1,v[5]);
        put(LSPlane::Expansion,1-v[6]);
        put(LSPlane::Speed,v[10]);
        put(LSPlane::Below,v[3]);
        put(LSPlane::Nonexp1,v[6]);
        put(LSPlane::Nonexp4,v[7]);
        put(LSPlane::Nonexp16,v[8]);
        put(LSPlane::MinRate,v[9]);
    }
}

void collect_class(LyapClassResult& result, size_t index, int n, int blocks,
                   const numb* le, const numb* stats, const numb* rows) {
    const auto& o = result.options;
    auto& cell = result.cells[index];
    cell.assign(n+11,NAN);
    cell[n+1] = -1;
    if (std::abs(le[0])==999 || le[0]==UCUDA_CANCELLED_VALUE) return;
    for (int i=0; i<n; ++i) if (!std::isfinite(le[i])) return;
    const double zero = o.zero<0 ? std::max(.0001,.001*std::abs(le[0])) : o.zero;
    // For a flow the exponent closest to zero is the flow direction: it is neither
    // expanding nor a sign of chaos (a limit cycle has lambda_1 ~ +0 from finite time).
    // A non-autonomous system (explicit t) has no such exponent and is classified like a map.
    const bool flow_dir = !o.map && !result.nonautonomous;
    int flow = -1;
    if (flow_dir) {
        flow = 0;
        for (int i=1; i<n; ++i) if (std::abs(le[i])<std::abs(le[flow])) flow = i;
    }
    // The flow exponent is zero in exact arithmetic: its finite-time sign (+-1e-3 on a cycle)
    // must not move p. p is the largest index with a volume growth above the zero tolerance.
    int p = o.p, q = 0;
    bool neutral = false;   // an extra exponent within the zero tolerance (not the flow one)
    double sum = 0;
    for (int i=0; i<n; ++i) {
        cell[i] = le[i];
        sum += i==flow ? 0 : le[i];
        if (!o.p && sum>zero && i+1<n) p = i+1;
        if (i!=flow && le[i]>zero) ++q;
        if (i!=flow && std::abs(le[i])<=zero) neutral = true;
    }
    double sum_p = 0;   // volume growth rate in E^cu for the chosen (also manual) p
    for (int i=0; i<p; ++i) sum_p += i==flow ? 0 : le[i];
    const int count = blocks-o.backtrans;
    if (!o.map) {
        double mean = stats[lyapclass::speed_sum]/count;
        if (mean>0 && std::isfinite(mean)) cell[n+10] = stats[lyapclass::speed_min]/mean;
    }
    cell[n] = p;
    cell[n+1] = 0;
    if (q && q<n) cell[n+4] = stats[6*q];
    // The q+1 split exists only for a chaotic flow; for q = 0 it carries no meaning.
    if (flow_dir && q && q+1<n) cell[n+5] = stats[6*(q+1)];
    // QR exponents are non-increasing in the limit. An inversion beyond the zero tolerance
    // (e.g. 0.56, 0.65, -7 for a 3D flow) means the spectrum has not converged: the
    // directions are not separated and the CLV angles there are meaningless.
    bool unsorted = false;
    for (int i=0; i+1<n; ++i) if (le[i+1]>le[i]+zero) unsorted = true;
    // An autonomous flow has an exact zero exponent. If the one closest to zero is still far
    // from it (Chen with NT = 1: 0.43, 0.73, -6.3 instead of 0.32, 0, -30), the strongest
    // contraction has fallen below the clone resolution and the spectrum is not reliable.
    if (flow_dir && q) {
        double top = 0;
        for (int i=0; i<n; ++i) top = std::max(top,le[i]);
        if (std::abs(le[flow])>std::max(10*zero,.1*top)) unsorted = true;
    }
    // A regular orbit (q = 0) is classified by the sign of its exponents alone: their order
    // does not matter (a contracting complex pair gives two nearly equal exponents that swap
    // on a finite time). For q > 0 an inversion or a missing expanding p is class 4.
    if (q && (unsorted || !p)) cell[n+1] = 4;
    if (p) {
        auto a = stats+6*p;
        cell[n+2] = a[0];
        cell[n+3] = a[1]/(count-o.backtrans);   // angles skip the first B forward blocks too
        cell[n+6] = a[2]/blocks;
        if (blocks>=4) cell[n+7] = a[3]/(blocks-3);
        if (blocks>=16) cell[n+8] = a[4]/(blocks-15);
        cell[n+9] = a[5];
        if (q) {
            // Uniform hyperbolicity admits no neutral exponent besides the flow direction.
            // lc_angle_hyp guards against orbits passing a saddle equilibrium of an autonomous
            // flow. Maps and systems with explicit t have no such equilibrium: plain lc_angle.
            const double threshold = flow_dir ? std::max(o.angle,o.angle_hyp) : o.angle;
            const bool hyper = !neutral && cell[n+4]>=threshold && (!flow_dir ||
                (cell[n+5]>=threshold && (o.speed==0 || cell[n+10]>=o.speed)));
            // A manual lc_p whose E^cu does not expand volume cannot be pseudohyperbolic.
            cell[n+1] = unsorted || le[p-1]-le[p]<o.gap || !(sum_p>zero) ? 4
                      : a[0]<o.angle ? 1 : hyper ? 3 : 2;
        }
    }
    // The CLV window broke down on this orbit: keep the spectrum, drop the class and angles.
    // Point rows of the failed orbit were not all written: export them as NaN.
    // Only a sorted regular spectrum can still establish class 0.
    if (stats[lyapclass::failed] != 0) {
        cell[n+1] = q ? -1 : 0;
        for (int j=n+2; j<n+10; ++j) cell[j] = NAN;
        if (o.point) {
            const size_t width = 2*(size_t)n + 3 + (size_t)n*(n-p) + 1;
            for (int k=0; k<count; ++k) result.blocks.emplace_back(width,NAN);
        }
        return;
    }
    if (o.point) for (int k=0; k<count; ++k) {
        auto row = rows+(size_t)k*lyapclass::row_size(n);
        auto theta = row+2*n;
        result.blocks.emplace_back(row,theta);
        auto& b = result.blocks.back();
        // Same rules as the aggregate cell above: no split exists for p = 0 or q = 0.
        b.push_back(p ? theta[p] : NAN);
        b.push_back(q && q<n ? theta[q] : NAN);
        b.push_back(flow_dir && q && q+1<n ? theta[q+1] : NAN);
        b.insert(b.end(),theta+n+p*n,theta+n+n*n);
        b.push_back(row[lyapclass::row_size(n)-1]);
    }
}
}

LyapClassResult ParametricEngine::run_lyapclass_1d(const LS1DRequest& req, LyapClassOptions options) {
    UCUDA_RUN_TURN(LyapClassResult, req)
    LyapClassResult out;
    out.options = options;
    out.nonautonomous = step_body_uses_time(req.krs_body);
    out.error = validate_class(req,options);
    if (req.use_cpu || req.continuation || (options.point && req.n_pts!=1))
        out.error = "lyapclass requires independent GPU points and n=1 in point mode";
    if (!out.error.empty()) return out;
    auto run = req;
    run.csv_output_path.clear();
    auto res = impl_->run_ls_1d(run,&out);
    out.ok = res.ok;
    out.error = res.error;
    out.cancelled = res.cancelled;
    if (req.classify && res.ok) {
        retain_class(res,out);
        res.snapshot.lc_axis = req.lc_axis;
        if (!res.cancelled && !req.csv_output_path.empty() &&
            !data_export::export_ls1d(res,req.csv_output_path)) {
            out.ok = false;
            out.error = "Cannot export classified LS result";
        }
        out.ls1d = std::move(res);
    }
    return out;
}

LyapClassResult ParametricEngine::run_lyapclass_2d(const LS2DRequest& req, LyapClassOptions options) {
    UCUDA_RUN_TURN(LyapClassResult, req)
    LyapClassResult out;
    out.options = options;
    out.nonautonomous = step_body_uses_time(req.krs_body);
    out.error = validate_class(req,options);
    if (options.point || req.n_pts>46340) out.error = "invalid lyapclass grid";
    if (!out.error.empty()) return out;
    auto run = req;
    run.csv_output_path.clear();
    auto res = impl_->run_ls_2d(run,&out);
    out.ok = res.ok;
    out.error = res.error;
    out.cancelled = res.cancelled;
    if (req.classify && res.ok) {
        retain_class(res,out);
        res.snapshot.lc_axis = req.lc_axis;
        res.snapshot.lc_axis_y = req.lc_axis_y;
        res.snapshot.log_scale = req.log_scale;
        res.snapshot.log_scale_2 = req.log_scale_2;
        if (!res.cancelled && !req.csv_output_path.empty() &&
            !data_export::export_ls2d(res,req.csv_output_path)) {
            out.ok = false;
            out.error = "Cannot export classified LS result";
        }
        out.ls2d = std::move(res);
    }
    return out;
}


LS1DResult ParametricEngine::Impl::run_ls_1d(const LS1DRequest& req, LyapClassResult* lc) {
        LS1DResult res;
        auto fail = [&](const std::string& msg) -> LS1DResult& { res.error = msg; return res; };

        if (req.krs_body.empty())                                   return fail("krs_body is empty");
        if (req.amountOfX <= 0 || req.amountOfX > kMaxAmountOfX)     return fail("amountOfX out of [1," + std::to_string(kMaxAmountOfX) + "]");
        if ((int)req.initial_conditions.size() != req.amountOfX)    return fail("initial_conditions.size() != amountOfX");
        if ((int)req.base_values.size() > kMaxAmountOfValues)       return fail("too many base_values");
        if (req.sweep_over_h) {
            if (req.param_lo <= 0.0 || req.param_hi <= 0.0)
                return fail("h lo/hi must be > 0 with sweep_over_h");
        } else if (req.sweep_over_var) {
            if (req.var_sweep_index < 0 || req.var_sweep_index >= req.amountOfX)
                return fail("var_sweep_index out of range");
            if (dae_z_axis(req.krs_body, req.var_sweep_index)) return fail(kDaeZAxisMsg);
        } else if (!(req.adaptive.enabled && req.adaptive.axis_kind[0] != kAdAxisSystem)) {
            // Ось настройки шага (rtol, atol, ...) параметр системы не трогает — как в run_bif1d.
            if (req.param_index < 0 || req.param_index >= (int)req.base_values.size())
                return fail("param_index out of range");
        }
        if (req.n_pts <= 0)         return fail("n_pts must be > 0");
        if (req.h <= 0.0)           return fail("h must be > 0");
        if (req.t_max <= 0.0)       return fail("t_max must be > 0");
        if (req.transient_time < 0) return fail("transient_time must be >= 0");
        if (req.NT <= 0.0)          return fail("NT must be > 0");
        if (req.eps <= 0.0)         return fail("eps must be > 0");
        if (req.log_scale && !(req.param_lo > 0.0 && req.param_hi > 0.0))
            return fail("log scale requires param lo/hi > 0");

        // Адаптивный шаг: классический свип — ядро на точку; continuation и CPU — цепочкой.
        const bool ad = req.adaptive.enabled;
        if (ad) {
            if (!req.adaptive.setup_error.empty()) return fail(req.adaptive.setup_error);
            if (req.sweep_over_h)
                return fail("the step h is not swept with the adaptive step: sweep rtol / atol instead");
            const std::string e1 = ad_axis_range_error(req.adaptive.axis_kind[0], req.param_lo, req.param_hi);
            if (!e1.empty()) return fail(e1);
            // Continuation (GPU, одна нить) и CPU — цепочкой точек ucuda_lyap_chain.
            if (req.continuation || req.use_cpu) return run_ls1d_ad_seq(req);
        }

        // CPU-ветки — до ensure_init, CUDA им не нужна. Ограничения те же, что
        // и у LLE (см. run_lle_1d).
        if (req.continuation) {
            if (req.sweep_over_var) return fail("continuation requires a param sweep, not an IC sweep");
            return req.use_cpu ? run_ls1d_cpu(req, /*continuation*/ true)
                               : run_ls1d_continuation_gpu(req);
        }
        if (req.use_cpu) {
            if (req.sweep_over_var) return fail("the CPU branch supports a param sweep only");
            return run_ls1d_cpu(req, /*continuation*/ false);
        }

        // dt-sweep: см. run_lle_1d -- t_max/transient_time/NT фиксированы, число
        // шагов пересчитывается на GPU из h per-thread.
        const int hSweepAxis = req.sweep_over_h ? 0 : -1;
        const int logAxisMask = req.log_scale ? 1 : 0;

        std::string err;
        if (!ensure_init(err)) return fail(err);
        cuCtxSetCurrent(context);
        if (ad ? !compile_lyap_ad_if_needed(req.adaptive, req.krs_body, req.amountOfX, req.sweep_over_var ? 0 : 1, err)
               : !compile_ls_if_needed(req.krs_body, req.amountOfX, req.sweep_over_var ? 0 : 1, err, true, lc != nullptr)) return fail(err);

        const double tMax                       = req.t_max;
        const double NT                         = req.NT;
        const int    nPts                       = req.n_pts;
        const double h                          = req.h;
        const double eps                        = req.eps;
        const int    amountOfInitialConditions  = req.amountOfX;
        const std::vector<numb> ic_staged_       = to_numb(req.initial_conditions);
        const numb*   initialConditions         = ic_staged_.data();
        numb   ranges[2]                        = { (numb)req.param_lo, (numb)req.param_hi };
        // Sweep target: param-sweep → 1-based в localValues; IC-sweep → 0-based в localX.
        int    indicesOfMutVars[1]              = { req.sweep_over_var
                                                    ? req.var_sweep_index
                                                    : req.param_index };
        const double maxValue                   = req.max_value;
        const double transientTime              = req.transient_time;
        const std::vector<numb> values_staged_   = to_numb(req.base_values);
        const numb*   values                    = values_staged_.data();
        const int    amountOfValues             = (int)req.base_values.size();
        const std::string& OUT_FILE_PATH        = req.csv_output_path;

        constexpr int blockSize_setup = 32;
        constexpr int set_precision   = 15;

        int amountOfPointsInBlock = (int)(tMax / NT);
        size_t amountOfPointsForSkip = steps_from_time_size_t(transientTime, h);
        if (amountOfPointsInBlock <= 0)
            return fail("computed amountOfPointsInBlock <= 0 (t_max / NT too small)");

        // Memory budget — мирор NonLinAnal LS1D:2719-2727 (агрессивно делит /16,
        // т.к. per-system memory ~ N).
        size_t freeMemory = 0;
        if (!gpu_free_budget(0.9, freeMemory)) return fail("cudaMemGetInfo failed");

        // На точку реально выделяется ТОЛЬКО d_lsResult (N numb): траектория
        // не хранится. Прежняя формула умножала это на длину блока и брала
        // 1/16 свободной памяти — вместе это резало чанк без причины.
        size_t perSystemBytes = sizeof(numb) * ((size_t)amountOfInitialConditions + (ad ? 4 : 0));
        if (perSystemBytes == 0) perSystemBytes = sizeof(numb);
        LyapClassOptions options;
        int lcPoint = 0, lcMap = 0;
        size_t extra = 0;
        if (lc) {
            options = lc->options;
            lcPoint = options.point;
            lcMap = options.map;
            extra = extra_words(amountOfInitialConditions,amountOfPointsInBlock,options);
            perSystemBytes += extra*sizeof(numb);
            if (perSystemBytes>freeMemory) return fail("lyapclass QR window exceeds GPU memory budget");
            lc->cells.resize(nPts);
        }
        size_t nPtsLimiter = freeMemory / perSystemBytes;
        if (nPtsLimiter == 0)            nPtsLimiter = (size_t)blockSize_setup;
        if (nPtsLimiter > (size_t)nPts)  nPtsLimiter = (size_t)nPts;
        nPtsLimiter = lyap_batch_limit(nPtsLimiter);
        size_t originalNPtsLimiter = nPtsLimiter;

        // h_lsResult хранит nPtsLimiter × N row-major.
        std::vector<numb> lcStats(lc ? nPtsLimiter*6*amountOfInitialConditions : 0);
        std::vector<numb> lcRows(lcPoint ? (size_t)(amountOfPointsInBlock-options.backtrans)
                                  *lyapclass::row_size(amountOfInitialConditions) : 0);
        std::vector<numb> h_lsResult(nPtsLimiter * (size_t)amountOfInitialConditions);
        std::vector<numb> h_adStats(ad ? nPtsLimiter * 4 : 0);

        numb* d_ranges            = nullptr;
        int*    d_indicesOfMutVars  = nullptr;
        numb* d_initialConditions = nullptr;
        numb* d_values            = nullptr;
        numb* d_lsResult          = nullptr;

        RunSignals sig;   // прогресс и отмена в mapped-памяти
        AdDeviceArgs adArgs;   // адаптивный шаг: параметры, оси, статистика
        auto cleanup = [&]() {
            adArgs.release();
            if (d_ranges)            cudaFree(d_ranges);
            if (d_indicesOfMutVars)  cudaFree(d_indicesOfMutVars);
            if (d_initialConditions) cudaFree(d_initialConditions);
            if (d_values)            cudaFree(d_values);
            if (d_lsResult)          cudaFree(d_lsResult);
            sig.release();
        };

        #define LS_CHECK(call, where) do { \
            cudaError_t _e = (call); \
            if (_e != cudaSuccess) { \
                res.error = std::string("CUDA ") + (where) + ": " + cudaGetErrorString(_e); \
                cleanup(); return res; \
            } \
        } while(0)
        #define LS_CHECK_CU(call, where) do { \
            CUresult _r = (call); \
            if (_r != CUDA_SUCCESS) { \
                res.error = std::string(where) + ": " + cu_err(_r); \
                cleanup(); return res; \
            } \
        } while(0)
        #define LS_CANCEL_CHECK() do { \
            if (req.cancel && req.cancel->load(std::memory_order_relaxed)) { \
                res.cancelled = true; \
                res.error = "Cancelled by user"; \
                cleanup(); return res; \
            } \
        } while(0)

        LS_CHECK(cudaMalloc((void**)&d_ranges,            2 * sizeof(numb)),                                                          "cudaMalloc d_ranges");
        LS_CHECK(cudaMalloc((void**)&d_indicesOfMutVars,  1 * sizeof(int)),                                                             "cudaMalloc d_indicesOfMutVars");
        LS_CHECK(cudaMalloc((void**)&d_initialConditions, (size_t)amountOfInitialConditions * sizeof(numb)),                          "cudaMalloc d_initialConditions");
        LS_CHECK(cudaMalloc((void**)&d_values,            (size_t)amountOfValues * sizeof(numb)),                                     "cudaMalloc d_values");
        LS_CHECK(cudaMalloc((void**)&d_lsResult,          nPtsLimiter * (size_t)amountOfInitialConditions * sizeof(numb) + nPtsLimiter*extra*sizeof(numb)),            lc ? "cudaMalloc lyapclass QR window" : "cudaMalloc d_lsResult");
        if (!sig.alloc(res.error)) { cleanup(); return res; }
        // Шагов на точку: транзиент плюс NT-блоки по NT/h шагов.
        // Тики ставит только ведущая траектория (см. ядро), поэтому копии не считаем.
        const size_t stepsPerPoint  = ad ? kAdProgressUnits
                                         : amountOfPointsForSkip + (size_t)(amountOfPointsInBlock + lyap_warm_blocks(req.vector_transient, NT)) * (size_t)ucuda_steps_per_block((numb)NT, (numb)h);
        if (ad) {
            const int kinds[2] = { req.adaptive.axis_kind[0], req.adaptive.axis_kind[1] };
            if (!adArgs.alloc(req.adaptive, kinds, nPtsLimiter, res.error)) { cleanup(); return res; }
        }
        const int    progressStride = progress_stride_for(stepsPerPoint);
        const double ticksPerPoint  = (double)(stepsPerPoint / (size_t)progressStride);
        const double ticksTotal     = (double)nPts * ticksPerPoint;

        LS_CHECK(cudaMemcpy(d_ranges,            ranges,            2 * sizeof(numb),                                 cudaMemcpyHostToDevice), "memcpy d_ranges");
        LS_CHECK(cudaMemcpy(d_indicesOfMutVars,  indicesOfMutVars,  1 * sizeof(int),                                    cudaMemcpyHostToDevice), "memcpy d_indices");
        LS_CHECK(cudaMemcpy(d_initialConditions, initialConditions, (size_t)amountOfInitialConditions * sizeof(numb), cudaMemcpyHostToDevice), "memcpy d_ic");
        LS_CHECK(cudaMemcpy(d_values,            values,            (size_t)amountOfValues * sizeof(numb),            cudaMemcpyHostToDevice), "memcpy d_values");
        LS_CHECK(cudaDeviceSynchronize(), "sync after H2D");

        size_t amountOfIteration = (size_t)std::ceil((double)nPts / (double)nPtsLimiter);

        // Snapshot CSV-relevant request fields for GUI right-click export.
        res.snapshot.values.assign(values, values + amountOfValues);
        res.snapshot.initial_conditions.assign(initialConditions,
            initialConditions + amountOfInitialConditions);
        res.snapshot.tMax          = tMax;
        res.snapshot.NT            = NT;
        res.snapshot.vectorTransient = req.vector_transient;
        res.snapshot.transientTime = transientTime;
        res.snapshot.h             = h;
        res.snapshot.gpu_fmad      = get_nvrtc_fmad();
        res.snapshot.eps           = eps;
        res.snapshot.indexOfMutVar = indicesOfMutVars[0];
        res.snapshot.range_lo      = ranges[0];
        res.snapshot.range_hi      = ranges[1];
        res.snapshot.log_scale     = req.log_scale;
        res.snapshot.step_control  = req.adaptive.enabled ? req.adaptive.desc : std::string();

        if (!OUT_FILE_PATH.empty()) {
            std::ofstream cfg(OUT_FILE_PATH + "_config.csv");
            data_export::write_ls1d_config(cfg, res.snapshot);
            std::ofstream trunc(OUT_FILE_PATH); trunc.close();
        }

        res.n_pts       = nPts;
        res.n_exponents = amountOfInitialConditions;
        res.param_lo    = ranges[0];
        res.param_hi    = ranges[1];
        // Точки чанков, до которых не дошёл Stop, остаются пустыми.
        res.spectrum.assign(nPts, std::vector<double>(amountOfInitialConditions, std::numeric_limits<double>::quiet_NaN()));
        res.flags.assign(nPts, REGIME_CANCELLED);
        const int physical = lyap_dim(req.krs_body, amountOfInitialConditions);
        if (ad) res.ad_stats.assign((size_t)nPts * 4, 0.0);

        BatchControl control(req,"Lyapunov spectrum");
        for (size_t iter = 0; iter < amountOfIteration; ++iter) {
            control.boundary(double(iter)/amountOfIteration,iter+1<amountOfIteration);
            if (iter > 0 && cancel_requested(req.cancel)) break;   // Stop: отдаём посчитанное
            LS_CANCEL_CHECK();
            // Тик-шкала, а не доля чанков: иначе на стыке бар дёргается назад (см. wait_with_signals).
            if (req.progress && ticksTotal > 0) req.progress->store((float)((double)(originalNPtsLimiter * iter) * ticksPerPoint / ticksTotal), std::memory_order_relaxed);
            if (iter == amountOfIteration - 1)
                nPtsLimiter = nPts - (originalNPtsLimiter * iter);

            // blockSize: 32K shared / per-thread (порт LS1D:2821-2824). Cap — настройка
            // (Settings -> GPU launch); формула остаётся вторым потолком, см. run_lle_1d.
            const size_t sharedPerThread = (size_t)(3 * amountOfInitialConditions
                                + 2 * amountOfInitialConditions * amountOfInitialConditions
                                + amountOfValues) * sizeof(numb);
            int blockSizeMax = (int)(32000 / (double)sharedPerThread);
            int blockSize = blockSizeMax;
            const int blockSizeCap = launch_block_size(sharedPerThread);
            if (blockSize > blockSizeCap) blockSize = blockSizeCap;
            if (blockSize < 1)               blockSize = 1;
            int gridSize = (int)((nPtsLimiter + blockSize - 1) / blockSize);

            int    nPts_arg                  = nPts;
            int    nPtsLimiter_arg           = (int)nPtsLimiter;
            numb NT_arg                    = NT;
            numb tMax_arg                  = tMax;
            int    sizeOfBlock_arg           = amountOfPointsInBlock;
            int    amountOfCalculatedPoints  = (int)(iter * originalNPtsLimiter);
            size_t amountOfPointsForSkip_arg = amountOfPointsForSkip;
            int    dimension_arg             = 1;
            numb h_arg                     = h;
            numb eps_arg                   = eps;
            int    amountOfIC_arg            = amountOfInitialConditions;
            int    amountOfValues_arg        = amountOfValues;
            int    amountOfIterations_arg    = (int)(tMax / NT);
            int    preScaller_arg            = 1;
            int    writableVar_arg           = 0;
            numb maxValue_arg              = maxValue;
            int    hSweepAxis_arg            = hSweepAxis;
            numb transientTime_arg         = transientTime;
            int    logAxisMask_arg           = logAxisMask;

            int*   d_cancel_arg       = sig.cancelArg();
            int*   d_progress_arg     = sig.progressArg();
            int    progressStride_arg = progressStride;
            sig.resetTicks();

            numb vectorTransient_arg = (numb)req.vector_transient;
            void* args[] = {
                &nPts_arg, &nPtsLimiter_arg, &NT_arg, &tMax_arg, &sizeOfBlock_arg,
                &amountOfCalculatedPoints, &amountOfPointsForSkip_arg, &dimension_arg,
                &d_ranges, &h_arg, &eps_arg, &d_indicesOfMutVars, &d_initialConditions,
                &amountOfIC_arg, &d_values, &amountOfValues_arg,
                &amountOfIterations_arg, &preScaller_arg, &writableVar_arg, &maxValue_arg,
                &d_lsResult, &hSweepAxis_arg, &transientTime_arg, &logAxisMask_arg,
                &d_cancel_arg, &d_progress_arg, &progressStride_arg, &vectorTransient_arg,
                // CUDA reads exactly the parameters in the compiled signature.
                // Only LyapClassCUDA declares this suffix.
                &options.window, &options.backtrans, &options.angle, &lcPoint, &lcMap
            };

            // Shared = (3N + 2N² + nValues) * sizeof(numb) * blockSize
            unsigned int shared = (unsigned int)((3 * amountOfInitialConditions
                                                 + 2 * amountOfInitialConditions * amountOfInitialConditions
                                                 + amountOfValues)
                                                * sizeof(numb) * blockSize);

            if (ad)
                LS_CHECK_CU(launch_lyap_ad(true, adArgs, req.adaptive, nPts_arg, nPtsLimiter_arg,
                                           (size_t)amountOfCalculatedPoints, 1, d_ranges, d_indicesOfMutVars,
                                           d_initialConditions, amountOfInitialConditions, d_values, amountOfValues,
                                           maxValue, d_lsResult, logAxisMask, transientTime, tMax, NT, eps, req.vector_transient,
                                           sig, progressStride), "cuLaunchKernel(ls adaptive)");
            else
            LS_CHECK_CU(cuLaunchKernel(cached_ls.kernel_ls,
                                       gridSize, 1, 1, blockSize, 1, 1,
                                       shared, nullptr, args, nullptr),
                        "cuLaunchKernel(ls)");
            if (!wait_with_signals(0, sig, req.cancel, req.progress,
                                   (double)(originalNPtsLimiter * iter) * ticksPerPoint,
                                   ticksTotal, res.error)) { cleanup(); return res; }
            LS_CHECK(cudaDeviceSynchronize(), "sync after ls");

            LS_CHECK(cudaMemcpy(h_lsResult.data(), d_lsResult,
                                nPtsLimiter * (size_t)amountOfInitialConditions * sizeof(numb),
                                cudaMemcpyDeviceToHost),
                     "memcpy h_lsResult");
            LS_CHECK(cudaDeviceSynchronize(), "sync after D2H");
            if (lc) {
                size_t words = (size_t)nPtsLimiter*amountOfInitialConditions;
                LS_CHECK(cudaMemcpy(lcStats.data(), d_lsResult+words, 6*words*sizeof(numb),
                                     cudaMemcpyDeviceToHost), "lyapclass statistics");
                if (lcPoint) {
                    LS_CHECK(cudaMemcpy(lcRows.data(), d_lsResult+words+extra-lcRows.size(),
                                         lcRows.size()*sizeof(numb), cudaMemcpyDeviceToHost), "lyapclass rows");
                }
            }
            if (ad) {
                LS_CHECK(cudaMemcpy(h_adStats.data(), adArgs.stats, (size_t)nPtsLimiter * 4 * sizeof(numb),
                              cudaMemcpyDeviceToHost), "memcpy adStats");
                for (size_t k = 0; k < (size_t)nPtsLimiter; ++k)
                    for (int q = 0; q < 4; ++q)
                        res.ad_stats[(originalNPtsLimiter * iter + k) * 4 + q] = h_adStats[k * 4 + q];
            }

            std::ofstream out;
            if (!OUT_FILE_PATH.empty()) {
                out.open(OUT_FILE_PATH, std::ios::app);
                if (out.is_open()) out << std::setprecision(set_precision);
            }
            for (size_t k = 0; k < nPtsLimiter; ++k) {
                size_t global_idx = originalNPtsLimiter * iter + k;
                if (lc) collect_class(*lc, global_idx, amountOfInitialConditions, amountOfPointsInBlock,
                                      h_lsResult.data()+k*amountOfInitialConditions,
                                      lcStats.data()+6*k*amountOfInitialConditions, lcRows.data());
                double param_val  = req.log_scale ? getValueByIdx_log_local(global_idx, nPts, ranges[0], ranges[1])
                                                   : getValueByIdx_local(global_idx, nPts, ranges[0], ranges[1]);
                res.flags[global_idx] = spectrum_status(h_lsResult.data() + k * amountOfInitialConditions, physical, true);
                if (res.flags[global_idx] == REGIME_CANCELLED) continue;

                auto& row = res.spectrum[global_idx];
                for (int j = 0; j < amountOfInitialConditions; ++j) {
                    row[j] = h_lsResult[k * (size_t)amountOfInitialConditions + j];
                }

                if (out.is_open())   // ДАУ: только nx показателей, как в результате (trim_ls_spectrum)
                    data_export::write_ls1d_row(out, param_val, row.data(),
                                                lyap_dim(req.krs_body, amountOfInitialConditions));
            }
            if (out.is_open()) out.close();
        }

        cleanup();
        #undef LS_CHECK
        #undef LS_CHECK_CU
        res.ok = true;
        res.cancelled = cancel_requested(req.cancel);
        return res;
    }

LS2DResult ParametricEngine::Impl::run_ls_2d(const LS2DRequest& req, LyapClassResult* lc) {
        LS2DResult res;
        auto fail = [&](const std::string& msg) -> LS2DResult& { res.error = msg; return res; };

        if (req.krs_body.empty())                                    return fail("krs_body is empty");
        if (req.amountOfX <= 0 || req.amountOfX > kMaxAmountOfX)     return fail("amountOfX out of the allowed range");
        if ((int)req.initial_conditions.size() != req.amountOfX)     return fail("initial_conditions.size() != amountOfX");
        if ((int)req.base_values.size() > kMaxAmountOfValues)        return fail("too many base_values");
        if (req.n_pts <= 0)         return fail("n_pts must be > 0");
        if (req.h <= 0.0)           return fail("h must be > 0");
        if (req.t_max <= 0.0)       return fail("t_max must be > 0");
        if (req.transient_time < 0) return fail("transient_time must be >= 0");
        if (req.NT <= 0.0)          return fail("NT must be > 0");
        if (req.eps <= 0.0)         return fail("eps must be > 0");

        // par_or_var + swap_xy: точная копия логики из run_lle_2d.
        auto check_param = [&](int p1based) -> bool {
            return p1based >= 0 && p1based < (int)req.base_values.size();
        };
        auto check_var = [&](int v0based) -> bool {
            return v0based >= 0 && v0based < req.amountOfX;
        };
        if ((req.sweep_over_var && dae_z_axis(req.krs_body, req.var_sweep_index)) ||
            (req.sweep_over_var_2 && dae_z_axis(req.krs_body, req.var_sweep_index_2))) return fail(kDaeZAxisMsg);

        int par_or_var;
        int  idx_axis_x, idx_axis_y;
        double ranges_lo_x, ranges_hi_x, ranges_lo_y, ranges_hi_y;
        bool swap_xy = false;
        int  hSweepAxis = -1;
        bool log_axis_x = req.log_scale, log_axis_y = req.log_scale_2;  // см. run_lle_2d

        if (req.log_scale && !(req.param_lo > 0.0 && req.param_hi > 0.0))
            return fail("log scale requires param lo/hi > 0 (X axis)");
        if (req.log_scale_2 && !(req.param_lo_2 > 0.0 && req.param_hi_2 > 0.0))
            return fail("log scale requires param lo/hi > 0 (Y axis)");

        if (req.sweep_over_h && req.sweep_over_h_2)
            return fail("sweep_over_h and sweep_over_h_2 cannot both be true");

        // Адаптивный шаг: ось настройки шага разбирается как ось h (см. run_bif2d); если
        // настройки шага на обеих осях, система не свипается.
        const bool ad   = req.adaptive.enabled;
        const bool ad_x = ad && req.adaptive.axis_kind[0] != kAdAxisSystem;
        const bool ad_y = ad && req.adaptive.axis_kind[1] != kAdAxisSystem;
        if (ad) {
            if (!req.adaptive.setup_error.empty()) return fail(req.adaptive.setup_error);
            if (req.sweep_over_h || req.sweep_over_h_2)
                return fail("the step h is not swept with the adaptive step: sweep rtol / atol instead");
            const std::string e1 = ad_axis_range_error(req.adaptive.axis_kind[0], req.param_lo, req.param_hi);
            if (!e1.empty()) return fail(e1 + " (X axis)");
            const std::string e2 = ad_axis_range_error(req.adaptive.axis_kind[1], req.param_lo_2, req.param_hi_2);
            if (!e2.empty()) return fail(e2 + " (Y axis)");
            const std::string e3 = ad_axes_overlap_error(req.adaptive.axis_kind[0], req.adaptive.axis_kind[1]);
            if (!e3.empty()) return fail(e3);
        }
        const bool over_h  = req.sweep_over_h   || ad_x;
        const bool over_h2 = req.sweep_over_h_2 || ad_y;

        if (over_h && over_h2) {
            par_or_var = 1;
            idx_axis_x = 0; idx_axis_y = 0;
            ranges_lo_x = req.param_lo;   ranges_hi_x = req.param_hi;
            ranges_lo_y = req.param_lo_2; ranges_hi_y = req.param_hi_2;
        } else if (over_h || over_h2) {
            // См. run_lle_2d -- симметрично по слотам, swap_xy не нужен.
            hSweepAxis = over_h ? 0 : 1;
            par_or_var = par_or_var_2d(over_h, over_h2,
                                       req.sweep_over_var, req.sweep_over_var_2);

            if (over_h) {
                if (par_or_var == 1) {
                    if (!check_param(req.param_index_2))   return fail("param_index_2 (Y axis) out of range");
                    idx_axis_y = req.param_index_2;
                } else {
                    if (!check_var(req.var_sweep_index_2)) return fail("var_sweep_index_2 (Y axis) out of range");
                    idx_axis_y = req.var_sweep_index_2;
                }
                idx_axis_x = 0;
            } else {
                if (par_or_var == 1) {
                    if (!check_param(req.param_index))     return fail("param_index (X axis) out of range");
                    idx_axis_x = req.param_index;
                } else {
                    if (!check_var(req.var_sweep_index))   return fail("var_sweep_index (X axis) out of range");
                    idx_axis_x = req.var_sweep_index;
                }
                idx_axis_y = 0;
            }
            ranges_lo_x = req.param_lo;   ranges_hi_x = req.param_hi;
            ranges_lo_y = req.param_lo_2; ranges_hi_y = req.param_hi_2;
        } else if (req.sweep_over_var == req.sweep_over_var_2) {
            par_or_var = par_or_var_2d(req.sweep_over_h, req.sweep_over_h_2,
                                       req.sweep_over_var, req.sweep_over_var_2);
            if (par_or_var == 1) {
                if (!check_param(req.param_index))    return fail("param_index (X axis) out of range");
                if (!check_param(req.param_index_2))  return fail("param_index_2 (Y axis) out of range");
                idx_axis_x = req.param_index;
                idx_axis_y = req.param_index_2;
            } else {
                if (!check_var(req.var_sweep_index))    return fail("var_sweep_index (X axis) out of range");
                if (!check_var(req.var_sweep_index_2))  return fail("var_sweep_index_2 (Y axis) out of range");
                idx_axis_x = req.var_sweep_index;
                idx_axis_y = req.var_sweep_index_2;
            }
            ranges_lo_x = req.param_lo;   ranges_hi_x = req.param_hi;
            ranges_lo_y = req.param_lo_2; ranges_hi_y = req.param_hi_2;
        } else if (req.sweep_over_var && !req.sweep_over_var_2) {
            par_or_var = par_or_var_2d(req.sweep_over_h, req.sweep_over_h_2,
                                       req.sweep_over_var, req.sweep_over_var_2);
            if (!check_var(req.var_sweep_index))   return fail("var_sweep_index (X axis) out of range");
            if (!check_param(req.param_index_2))   return fail("param_index_2 (Y axis) out of range");
            idx_axis_x = req.var_sweep_index;
            idx_axis_y = req.param_index_2;
            ranges_lo_x = req.param_lo;   ranges_hi_x = req.param_hi;
            ranges_lo_y = req.param_lo_2; ranges_hi_y = req.param_hi_2;
        } else {
            par_or_var = par_or_var_2d(req.sweep_over_h, req.sweep_over_h_2,
                                       req.sweep_over_var, req.sweep_over_var_2);
            if (!check_var(req.var_sweep_index_2)) return fail("var_sweep_index_2 (Y axis) out of range");
            if (!check_param(req.param_index))     return fail("param_index (X axis) out of range");
            idx_axis_x = req.var_sweep_index_2;
            idx_axis_y = req.param_index;
            ranges_lo_x = req.param_lo_2; ranges_hi_x = req.param_hi_2;
            ranges_lo_y = req.param_lo;   ranges_hi_y = req.param_hi;
            swap_xy = true;
            log_axis_x = req.log_scale_2; log_axis_y = req.log_scale;
        }

        int logAxisMask = (log_axis_x ? 1 : 0) | (log_axis_y ? 2 : 0);
        if (ad) hSweepAxis = -1;   // адаптивная ось правит настройку шага, а не h

        std::string err;
        if (!ensure_init(err)) return fail(err);
        cuCtxSetCurrent(context);
        if (ad ? !compile_lyap_ad_if_needed(req.adaptive, req.krs_body, req.amountOfX, par_or_var, err)
               : !compile_ls_2d_if_needed(req.krs_body, req.amountOfX, par_or_var, err, true, lc != nullptr)) return fail(err);

        const double tMax                       = req.t_max;
        const double NT                         = req.NT;
        const int    nPts                       = req.n_pts;
        const double h                          = req.h;
        const double eps                        = req.eps;
        const int    amountOfInitialConditions  = req.amountOfX;
        const std::vector<numb> ic_staged_       = to_numb(req.initial_conditions);
        const numb*   initialConditions         = ic_staged_.data();
        numb   ranges[4]                        = { (numb)ranges_lo_x, (numb)ranges_hi_x,
                                                    (numb)ranges_lo_y, (numb)ranges_hi_y };
        int    indicesOfMutVars[2]              = { idx_axis_x, idx_axis_y };
        const double maxValue                   = req.max_value;
        const double transientTime              = req.transient_time;
        const std::vector<numb> values_staged_   = to_numb(req.base_values);
        const numb*   values                    = values_staged_.data();
        const int    amountOfValues             = (int)req.base_values.size();
        const std::string& OUT_FILE_PATH        = req.csv_output_path;

        constexpr int blockSize_setup = 32;
        constexpr int set_precision   = 15;

        int amountOfPointsInBlock = (int)(tMax / NT);
        size_t amountOfPointsForSkip = steps_from_time_size_t(transientTime, h);

        if (amountOfPointsInBlock <= 0)
            return fail("computed amountOfPointsInBlock <= 0 (t_max / NT too small)");

        size_t total_cells = (size_t)nPts * (size_t)nPts;
        const int N = amountOfInitialConditions;

        // Memory budget — мирор run_ls_1d (агрессивно делит /16, т.к. per-system
        // память ~N). total_cells заменяет nPts.
        size_t freeMemory = 0;
        if (!gpu_free_budget(0.9, freeMemory)) return fail("cudaMemGetInfo failed");

        // На точку реально выделяется ТОЛЬКО d_lsResult (N numb): траектория
        // не хранится. Прежняя формула умножала это на длину блока и брала
        // 1/16 свободной памяти — вместе это резало чанк без причины.
        size_t perSystemBytes = sizeof(numb) * ((size_t)N + (ad ? 4 : 0));
        if (perSystemBytes == 0) perSystemBytes = sizeof(numb);
        LyapClassOptions options;
        int lcPoint = 0, lcMap = 0;
        size_t extra = 0;
        if (lc) {
            options = lc->options;
            lcPoint = options.point;
            lcMap = options.map;
            extra = extra_words(amountOfInitialConditions,amountOfPointsInBlock,options);
            perSystemBytes += extra*sizeof(numb);
            if (perSystemBytes>freeMemory) return fail("lyapclass QR window exceeds GPU memory budget");
            lc->cells.resize(total_cells);
        }
        size_t nPtsLimiter = freeMemory / perSystemBytes;
        if (nPtsLimiter == 0)             nPtsLimiter = (size_t)blockSize_setup;
        if (nPtsLimiter > total_cells)    nPtsLimiter = total_cells;
        nPtsLimiter = lyap_batch_limit(nPtsLimiter);
        size_t originalNPtsLimiter = nPtsLimiter;

        // h_lsResult — nPtsLimiter × N row-major (как в run_ls_1d).
        std::vector<numb> lcStats(lc ? nPtsLimiter*6*amountOfInitialConditions : 0);
        std::vector<numb> lcRows(lcPoint ? (size_t)(amountOfPointsInBlock-options.backtrans)
                                  *lyapclass::row_size(amountOfInitialConditions) : 0);
        std::vector<numb> h_lsResult(nPtsLimiter * (size_t)N);
        std::vector<numb> h_adStats(ad ? nPtsLimiter * 4 : 0);

        numb* d_ranges            = nullptr;
        int*    d_indicesOfMutVars  = nullptr;
        numb* d_initialConditions = nullptr;
        numb* d_values            = nullptr;
        numb* d_lsResult          = nullptr;

        RunSignals sig;   // прогресс и отмена в mapped-памяти
        AdDeviceArgs adArgs;   // адаптивный шаг: параметры, оси, статистика
        auto cleanup = [&]() {
            adArgs.release();
            if (d_ranges)            cudaFree(d_ranges);
            if (d_indicesOfMutVars)  cudaFree(d_indicesOfMutVars);
            if (d_initialConditions) cudaFree(d_initialConditions);
            if (d_values)            cudaFree(d_values);
            if (d_lsResult)          cudaFree(d_lsResult);
            sig.release();
        };

        #define LS2_CHECK(call, where) do { \
            cudaError_t _e = (call); \
            if (_e != cudaSuccess) { \
                res.error = std::string("CUDA ") + (where) + ": " + cudaGetErrorString(_e); \
                cleanup(); return res; \
            } \
        } while(0)
        #define LS2_CHECK_CU(call, where) do { \
            CUresult _r = (call); \
            if (_r != CUDA_SUCCESS) { \
                res.error = std::string(where) + ": " + cu_err(_r); \
                cleanup(); return res; \
            } \
        } while(0)
        #define LS2_CANCEL_CHECK() do { \
            if (req.cancel && req.cancel->load(std::memory_order_relaxed)) { \
                res.cancelled = true; \
                res.error = "Cancelled by user"; \
                cleanup(); return res; \
            } \
        } while(0)

        LS2_CHECK(cudaMalloc((void**)&d_ranges,            4 * sizeof(numb)),                                "cudaMalloc d_ranges");
        LS2_CHECK(cudaMalloc((void**)&d_indicesOfMutVars,  2 * sizeof(int)),                                   "cudaMalloc d_indicesOfMutVars");
        LS2_CHECK(cudaMalloc((void**)&d_initialConditions, (size_t)N * sizeof(numb)),                        "cudaMalloc d_initialConditions");
        LS2_CHECK(cudaMalloc((void**)&d_values,            (size_t)amountOfValues * sizeof(numb)),           "cudaMalloc d_values");
        LS2_CHECK(cudaMalloc((void**)&d_lsResult,          nPtsLimiter * (size_t)N * sizeof(numb) + nPtsLimiter*extra*sizeof(numb)),          lc ? "cudaMalloc lyapclass QR window" : "cudaMalloc d_lsResult");
        if (!sig.alloc(res.error)) { cleanup(); return res; }
        // Шагов на точку: транзиент плюс NT-блоки по NT/h шагов.
        // Тики ставит только ведущая траектория (см. ядро), поэтому копии не считаем.
        const size_t stepsPerPoint  = ad ? kAdProgressUnits
                                         : amountOfPointsForSkip + (size_t)(amountOfPointsInBlock + lyap_warm_blocks(req.vector_transient, NT)) * (size_t)ucuda_steps_per_block((numb)NT, (numb)h);
        if (ad) {
            const int kinds[2] = { req.adaptive.axis_kind[0], req.adaptive.axis_kind[1] };
            if (!adArgs.alloc(req.adaptive, kinds, nPtsLimiter, res.error)) { cleanup(); return res; }
        }
        const int    progressStride = progress_stride_for(stepsPerPoint);
        const double ticksPerPoint  = (double)(stepsPerPoint / (size_t)progressStride);
        const double ticksTotal     = (double)total_cells * ticksPerPoint;

        LS2_CHECK(cudaMemcpy(d_ranges,            ranges,            4 * sizeof(numb),                       cudaMemcpyHostToDevice), "memcpy d_ranges");
        LS2_CHECK(cudaMemcpy(d_indicesOfMutVars,  indicesOfMutVars,  2 * sizeof(int),                          cudaMemcpyHostToDevice), "memcpy d_indices");
        LS2_CHECK(cudaMemcpy(d_initialConditions, initialConditions, (size_t)N * sizeof(numb),               cudaMemcpyHostToDevice), "memcpy d_ic");
        LS2_CHECK(cudaMemcpy(d_values,            values,            (size_t)amountOfValues * sizeof(numb),  cudaMemcpyHostToDevice), "memcpy d_values");
        LS2_CHECK(cudaDeviceSynchronize(), "sync after H2D");

        size_t amountOfIteration = (size_t)std::ceil((double)total_cells / (double)nPtsLimiter);

        res.n_pts       = nPts;
        res.n_exponents = N;
        res.param_lo    = req.param_lo;
        res.param_hi    = req.param_hi;
        res.param_lo_2  = req.param_lo_2;
        res.param_hi_2  = req.param_hi_2;
        // Ячейки чанков, до которых не дошёл Stop, остаются пустыми.
        res.values.assign((size_t)N * total_cells, std::numeric_limits<double>::quiet_NaN());
        res.flags.assign(total_cells, REGIME_CANCELLED);
        const int physical = lyap_dim(req.krs_body, N);
        if (ad) res.ad_stats.assign(total_cells * 4, 0.0);

        res.snapshot.values.assign(values, values + amountOfValues);
        res.snapshot.initial_conditions.assign(initialConditions,
            initialConditions + N);
        res.snapshot.par_or_var    = par_or_var;
        res.snapshot.mixed_parameter_x = swap_xy;
        res.snapshot.tMax          = tMax;
        res.snapshot.NT            = NT;
        res.snapshot.vectorTransient = req.vector_transient;
        res.snapshot.transientTime = transientTime;
        res.snapshot.h             = h;
        res.snapshot.gpu_fmad      = get_nvrtc_fmad();
        res.snapshot.eps           = eps;
        res.snapshot.indexOfMutVar  = req.sweep_over_var   ? req.var_sweep_index
                                                           : req.param_index;
        res.snapshot.indexOfMutVar2 = req.sweep_over_var_2 ? req.var_sweep_index_2
                                                           : req.param_index_2;
        res.snapshot.range1_lo = req.param_lo;   res.snapshot.range1_hi = req.param_hi;
        res.snapshot.range2_lo = req.param_lo_2; res.snapshot.range2_hi = req.param_hi_2;
        res.snapshot.n_pts       = nPts;
        res.snapshot.n_exponents = N;

        if (!OUT_FILE_PATH.empty()) {
            std::ofstream cfg(OUT_FILE_PATH + "_config.csv");
            data_export::write_ls2d_config(cfg, res.snapshot);
            std::ofstream trunc(OUT_FILE_PATH); trunc.close();
        }

        BatchControl control(req,"Lyapunov spectrum");
        for (size_t iter = 0; iter < amountOfIteration; ++iter) {
            control.boundary(double(iter)/amountOfIteration,iter+1<amountOfIteration);
            if (iter > 0 && cancel_requested(req.cancel)) break;   // Stop: отдаём посчитанное
            LS2_CANCEL_CHECK();
            // Тик-шкала, а не доля чанков: иначе на стыке бар дёргается назад (см. wait_with_signals).
            if (req.progress && ticksTotal > 0) req.progress->store((float)((double)(originalNPtsLimiter * iter) * ticksPerPoint / ticksTotal), std::memory_order_relaxed);
            size_t cur_limiter = originalNPtsLimiter;
            if (iter == amountOfIteration - 1)
                cur_limiter = total_cells - (originalNPtsLimiter * iter);

            // blockSize: тот же расчёт что в run_ls_1d (32K shared / per-thread), cap — настройка.
            const size_t sharedPerThread = (size_t)(3 * N + 2 * N * N + amountOfValues) * sizeof(numb);
            int blockSizeMax = (int)(32000 / (double)sharedPerThread);
            int blockSize = blockSizeMax;
            const int blockSizeCap = launch_block_size(sharedPerThread);
            if (blockSize > blockSizeCap) blockSize = blockSizeCap;
            if (blockSize < 1)               blockSize = 1;
            int gridSize = (int)((cur_limiter + blockSize - 1) / blockSize);

            int    nPts_arg                  = nPts;
            int    nPtsLimiter_arg           = (int)cur_limiter;
            numb NT_arg                    = NT;
            numb tMax_arg                  = tMax;
            int    sizeOfBlock_arg           = amountOfPointsInBlock;
            int    amountOfCalculatedPoints  = (int)(iter * originalNPtsLimiter);
            size_t amountOfPointsForSkip_arg = amountOfPointsForSkip;
            int    dimension_arg             = 2;
            numb h_arg                     = h;
            numb eps_arg                   = eps;
            int    amountOfIC_arg            = N;
            int    amountOfValues_arg        = amountOfValues;
            int    amountOfIterations_arg    = (int)(tMax / NT);
            int    preScaller_arg            = 1;
            int    writableVar_arg           = 0;
            numb maxValue_arg              = maxValue;
            int    hSweepAxis_arg            = hSweepAxis;
            numb transientTime_arg         = transientTime;
            int    logAxisMask_arg           = logAxisMask;

            int*   d_cancel_arg       = sig.cancelArg();
            int*   d_progress_arg     = sig.progressArg();
            int    progressStride_arg = progressStride;
            sig.resetTicks();

            numb vectorTransient_arg = (numb)req.vector_transient;
            void* args[] = {
                &nPts_arg, &nPtsLimiter_arg, &NT_arg, &tMax_arg, &sizeOfBlock_arg,
                &amountOfCalculatedPoints, &amountOfPointsForSkip_arg, &dimension_arg,
                &d_ranges, &h_arg, &eps_arg, &d_indicesOfMutVars, &d_initialConditions,
                &amountOfIC_arg, &d_values, &amountOfValues_arg,
                &amountOfIterations_arg, &preScaller_arg, &writableVar_arg, &maxValue_arg,
                &d_lsResult, &hSweepAxis_arg, &transientTime_arg, &logAxisMask_arg,
                &d_cancel_arg, &d_progress_arg, &progressStride_arg, &vectorTransient_arg,
                // CUDA reads exactly the parameters in the compiled signature.
                // Only LyapClassCUDA declares this suffix.
                &options.window, &options.backtrans, &options.angle, &lcPoint, &lcMap
            };

            unsigned int shared = (unsigned int)((3 * N + 2 * N * N + amountOfValues)
                                                 * sizeof(numb) * blockSize);

            if (ad)
                LS2_CHECK_CU(launch_lyap_ad(true, adArgs, req.adaptive, nPts_arg, nPtsLimiter_arg,
                                            (size_t)amountOfCalculatedPoints, 2, d_ranges, d_indicesOfMutVars,
                                            d_initialConditions, N, d_values, amountOfValues,
                                            maxValue, d_lsResult, logAxisMask, transientTime, tMax, NT, eps, req.vector_transient,
                                            sig, progressStride), "cuLaunchKernel(ls2d adaptive)");
            else
            LS2_CHECK_CU(cuLaunchKernel(cached_ls_2d.kernel_ls,
                                        gridSize, 1, 1, blockSize, 1, 1,
                                        shared, nullptr, args, nullptr),
                         "cuLaunchKernel(ls2d)");
            if (!wait_with_signals(0, sig, req.cancel, req.progress,
                                   (double)(originalNPtsLimiter * iter) * ticksPerPoint,
                                   ticksTotal, res.error)) { cleanup(); return res; }
            LS2_CHECK(cudaDeviceSynchronize(), "sync after ls2d");

            LS2_CHECK(cudaMemcpy(h_lsResult.data(), d_lsResult,
                                 cur_limiter * (size_t)N * sizeof(numb),
                                 cudaMemcpyDeviceToHost),
                      "memcpy h_lsResult");
            LS2_CHECK(cudaDeviceSynchronize(), "sync after D2H");
            if (lc) {
                size_t words = (size_t)cur_limiter*amountOfInitialConditions;
                LS2_CHECK(cudaMemcpy(lcStats.data(), d_lsResult+words, 6*words*sizeof(numb),
                                     cudaMemcpyDeviceToHost), "lyapclass statistics");
                if (lcPoint) {
                    LS2_CHECK(cudaMemcpy(lcRows.data(), d_lsResult+words+extra-lcRows.size(),
                                         lcRows.size()*sizeof(numb), cudaMemcpyDeviceToHost), "lyapclass rows");
                }
            }
            if (ad) {
                LS2_CHECK(cudaMemcpy(h_adStats.data(), adArgs.stats, cur_limiter * 4 * sizeof(numb),
                              cudaMemcpyDeviceToHost), "memcpy adStats");
                for (size_t k = 0; k < cur_limiter; ++k) {
                    const size_t ki = originalNPtsLimiter * iter + k;
                    const size_t oi = swap_xy ? (ki % (size_t)nPts) * (size_t)nPts + ki / (size_t)nPts : ki;
                    for (int q = 0; q < 4; ++q) res.ad_stats[oi * 4 + q] = h_adStats[k * 4 + q];
                }
            }

            // Распаковка: для каждой ячейки чанка — N экспонент. Layout
            // values[k * total_cells + out_idx] — k-я плоскость contiguous.
            for (size_t k = 0; k < cur_limiter; ++k) {
                size_t kernel_idx = originalNPtsLimiter * iter + k;
                size_t out_idx;
                if (swap_xy) {
                    size_t kix = kernel_idx % (size_t)nPts;
                    size_t kiy = kernel_idx / (size_t)nPts;
                    out_idx = kix * (size_t)nPts + kiy;
                } else {
                    out_idx = kernel_idx;
                }
                // Первая экспонента — ground-truth для флага (как в run_ls_1d).
                if (lc) collect_class(*lc, out_idx, amountOfInitialConditions, amountOfPointsInBlock,
                                      h_lsResult.data()+k*amountOfInitialConditions,
                                      lcStats.data()+6*k*amountOfInitialConditions, lcRows.data());
                res.flags[out_idx] = spectrum_status(h_lsResult.data() + k * N, physical, true);
                if (res.flags[out_idx] == REGIME_CANCELLED) continue;
                for (int j = 0; j < N; ++j) {
                    double v = h_lsResult[k * (size_t)N + j];
                    res.values[(size_t)j * total_cells + out_idx] = v;
                }
            }
        }

        // Write the data file once, AFTER the chunked loop — see data_export
        // header for why the grid layout is centralized there.
        if (!OUT_FILE_PATH.empty()) {
            std::ofstream out(OUT_FILE_PATH);
            if (out.is_open()) {
                out << std::setprecision(set_precision);
                // ДАУ: первые nx плоскостей (trim_ls_spectrum) — хвост ядра NaN.
                data_export::write_ls2d_cells(out, nPts, lyap_dim(req.krs_body, N), res.values.data());
            }
        }

        // Per-plane min/max — autoscale colormap'а в GUI выбирает их по
        // активной экспоненте. Diverged-ячейки (flag<0) и 999/-999/NaN
        // исключаются.
        res.min_val.assign((size_t)N, 0.0);
        res.max_val.assign((size_t)N, 0.0);
        for (int j = 0; j < N; ++j) {
            double vmin =  std::numeric_limits<double>::infinity();
            double vmax = -std::numeric_limits<double>::infinity();
            for (size_t c = 0; c < total_cells; ++c) {
                if (!regime_is_oscillation(res.flags[c])) continue;
                double v = res.values[(size_t)j * total_cells + c];
                if (!std::isfinite(v))         continue;
                if (v == 999.0 || v == -999.0) continue;
                if (v < vmin) vmin = v;
                if (v > vmax) vmax = v;
            }
            if (std::isfinite(vmin) && std::isfinite(vmax)) {
                res.min_val[j] = vmin;
                res.max_val[j] = vmax;
            }
        }

        cleanup();
        #undef LS2_CHECK
        #undef LS2_CHECK_CU
        res.ok = true;
        res.cancelled = cancel_requested(req.cancel);
        return res;
    }

LS1DResult ParametricEngine::Impl::run_ls1d_continuation_gpu(const LS1DRequest& req) {
        LS1DResult res;
        auto fail = [&](const std::string& msg) -> LS1DResult& { res.error = msg; return res; };

        std::string err;
        if (!ensure_init(err)) return fail(err);
        cuCtxSetCurrent(context);
        if (!compile_simple_cont_if_needed(pool_ls_cont, cached_ls_cont, src_template_ls_cont,
                                           "ls1dContinuationKernel", "ls1d_cont.cu", ":lscont",
                                           req.krs_body, req.amountOfX, err))
            return fail(err);

        const int nPts = req.n_pts;
        const int N    = req.amountOfX;
        numb* d_baseValues = nullptr;
        numb* d_baseX      = nullptr;
        numb* d_result     = nullptr;
        RunSignals sig;   // однопоточное ядро: тик на точку
        auto cleanup = [&]() {
            if (d_baseValues) cudaFree(d_baseValues);
            if (d_baseX)      cudaFree(d_baseX);
            if (d_result)     cudaFree(d_result);
            sig.release();
        };
        #define SC_CHECK(call, where) do { cudaError_t _e = (call); \
            if (_e != cudaSuccess) { res.error = std::string("CUDA ") + (where) + ": " + cudaGetErrorString(_e); cleanup(); return res; } } while(0)
        #define SC_CHECK_CU(call, where) do { CUresult _r = (call); \
            if (_r != CUDA_SUCCESS) { res.error = std::string(where) + ": " + cu_err(_r); cleanup(); return res; } } while(0)

        SC_CHECK(cudaMalloc((void**)&d_baseValues, req.base_values.size() * sizeof(numb)), "cudaMalloc baseValues");
        SC_CHECK(cudaMalloc((void**)&d_baseX,      (size_t)N * sizeof(numb)),              "cudaMalloc baseX");
        SC_CHECK(cudaMalloc((void**)&d_result,     (size_t)nPts * N * sizeof(numb)),       "cudaMalloc result");
        // Вход приходит из Request в double — сужаем до numb на границе.
        const std::vector<numb> baseValues_staged_ = to_numb(req.base_values);
        const std::vector<numb> baseX_staged_      = to_numb(req.initial_conditions);
        SC_CHECK(cudaMemcpy(d_baseValues, baseValues_staged_.data(),
                            req.base_values.size() * sizeof(numb), cudaMemcpyHostToDevice), "memcpy baseValues");
        SC_CHECK(cudaMemcpy(d_baseX, baseX_staged_.data(),
                            (size_t)N * sizeof(numb), cudaMemcpyHostToDevice), "memcpy baseX");

        int    nPts_arg = nPts, reverse_arg = req.continuation_reverse ? 1 : 0;
        int    logScale_arg = req.log_scale ? 1 : 0, sweepIsH_arg = req.sweep_over_h ? 1 : 0;
        int    mutParamIdx_arg = req.param_index;
        int    amountOfValues_arg = (int)req.base_values.size(), amountOfX_arg = N;
        numb lo_arg = req.param_lo, hi_arg = req.param_hi;
        numb h_arg = req.h, NT_arg = req.NT, tMax_arg = req.t_max;
        numb transientTime_arg = req.transient_time, eps_arg = req.eps, maxValue_arg = req.max_value;
        numb vectorTransient_arg = (numb)req.vector_transient;

        if (!sig.alloc(res.error)) { cleanup(); return res; }
        int* d_cancel_arg   = sig.cancelArg();
        int* d_progress_arg = sig.progressArg();
        void* args[] = {
            &nPts_arg, &lo_arg, &hi_arg, &reverse_arg, &logScale_arg, &sweepIsH_arg,
            &mutParamIdx_arg, &d_baseValues, &amountOfValues_arg,
            &d_baseX, &amountOfX_arg,
            &h_arg, &NT_arg, &tMax_arg, &transientTime_arg,
            &eps_arg, &maxValue_arg, &d_result
            ,&d_cancel_arg, &d_progress_arg, &vectorTransient_arg
        };
        if (req.cancel && req.cancel->load(std::memory_order_relaxed)) {
            res.cancelled = true; res.error = "Cancelled by user"; cleanup(); return res;
        }
        SC_CHECK_CU(cuLaunchKernel(cached_ls_cont.kernel, 1, 1, 1, 1, 1, 1, 0, nullptr, args, nullptr),
                    "cuLaunchKernel(ls cont)");
        if (!wait_with_signals(0, sig, req.cancel, req.progress, 0.0, (double)nPts, res.error))
            { cleanup(); return res; }
        SC_CHECK(cudaDeviceSynchronize(), "sync after ls cont");
        // Stop посреди цепочки: ядро пометило хвост UCUDA_CANCELLED_VALUE, начало цело.

        std::vector<numb> host((size_t)nPts * N);
        SC_CHECK(cudaMemcpy(host.data(), d_result, host.size() * sizeof(numb), cudaMemcpyDeviceToHost), "memcpy result");
        cleanup();
        #undef SC_CHECK
        #undef SC_CHECK_CU

        res.n_pts       = nPts;
        res.n_exponents = N;
        res.param_lo    = req.param_lo;
        res.param_hi    = req.param_hi;
        res.continuation_reverse = req.continuation_reverse;
        res.spectrum.assign(nPts, std::vector<double>((size_t)N, 0.0));
        res.flags.assign(nPts, 0);
        const int physical = lyap_dim(req.krs_body, N);
        for (int j = 0; j < nPts; ++j) {
            // Хвост, до которого не дошёл Stop (UCUDA_CANCELLED_VALUE), — пустой.
            if (N > 0 && host[(size_t)j * N] == (numb)UCUDA_CANCELLED_VALUE) {
                for (int k = 0; k < N; ++k) res.spectrum[j][k] = std::numeric_limits<double>::quiet_NaN();
                res.flags[j] = REGIME_CANCELLED;
                continue;
            }
            const auto* row = host.data() + (size_t)j * N;
            res.flags[j] = spectrum_status(row, physical, false);
            std::copy_n(row, N, res.spectrum[j].begin());
        }
        if (req.progress) req.progress->store(1.0f, std::memory_order_relaxed);
        fill_curve1d_snapshot(res.snapshot, req, /*continuation*/ true, /*on_cpu*/ false);
        write_curve1d_csv(res, req.csv_output_path, lyap_dim(req.krs_body, req.amountOfX));
        res.ok = true;
        res.cancelled = cancel_requested(req.cancel);
        return res;
    }

void ParametricEngine::Impl::prewarm_ls1d(const LS1DRequest& req) {
        if (req.adaptive.enabled && req.use_cpu) { prewarm_ad_cpu(req.adaptive, req.amountOfX); return; }
        std::string err;
        if (!ensure_init(err)) return;
        cuCtxSetCurrent(context);
        // Continuation с адаптивным шагом считает модуль цепочки, а не классический (run_lyap_ad_seq).
        if (req.adaptive.enabled && req.continuation) { compile_lyap_ad_cont_if_needed(req.adaptive, req.krs_body, req.amountOfX, err, false); return; }
        if (req.adaptive.enabled) compile_lyap_ad_if_needed(req.adaptive, req.krs_body, req.amountOfX, req.sweep_over_var ? 0 : 1, err, false);
        else compile_ls_if_needed(req.krs_body, req.amountOfX, req.sweep_over_var ? 0 : 1, err, false, req.classify);
    }

void ParametricEngine::Impl::prewarm_ls2d(const LS2DRequest& req) {
        std::string err;
        if (!ensure_init(err)) return;
        cuCtxSetCurrent(context);
        if (req.adaptive.enabled) {
            const bool ax = req.adaptive.axis_kind[0] != kAdAxisSystem, ay = req.adaptive.axis_kind[1] != kAdAxisSystem;
            compile_lyap_ad_if_needed(req.adaptive, req.krs_body, req.amountOfX,
                                      (ax && ay) ? 1 : par_or_var_2d(ax, ay, req.sweep_over_var, req.sweep_over_var_2),
                                      err, false);
            return;
        }
        compile_ls_2d_if_needed(req.krs_body, req.amountOfX,
                                par_or_var_2d(req.sweep_over_h, req.sweep_over_h_2,
                                              req.sweep_over_var, req.sweep_over_var_2), err, false, req.classify);
    }
