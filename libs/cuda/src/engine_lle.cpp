#include "engine_impl.h"
using namespace ucuda::cuda_detail;

LLE1DResult ParametricEngine::Impl::run_lle1d_ad_seq(const LLE1DRequest& req) {
        LLE1DResult res;
        std::vector<double> out, st;
        bool cancelled = false;
        if (!run_lyap_ad_seq(false, req, out, st, res.error, cancelled)) { res.cancelled = cancelled; return res; }
        res.n_pts = req.n_pts;
        res.param_lo = req.param_lo;
        res.param_hi = req.param_hi;
        res.continuation_reverse = req.continuation && req.continuation_reverse;
        res.lyapunov = out;
        res.flags.assign((size_t)req.n_pts, 0);
        for (int j = 0; j < req.n_pts; ++j) {
            double& v = res.lyapunov[(size_t)j];
            if (v == (double)UCUDA_CANCELLED_VALUE) {   // Stop
                v = std::numeric_limits<double>::quiet_NaN();
                res.flags[(size_t)j] = REGIME_CANCELLED;
            } else {
                res.flags[(size_t)j] = std::isfinite(v) ? REGIME_OSCILLATION : REGIME_UNBOUND;
            }
        }
        res.ad_stats = st;
        if (req.progress) req.progress->store(1.0f, std::memory_order_relaxed);
        fill_curve1d_snapshot(res.snapshot, req, req.continuation, req.use_cpu);
        write_curve1d_csv(res, req.csv_output_path);
        res.ok = true;
        res.cancelled = cancelled;
        return res;
    }

LLE1DResult ParametricEngine::Impl::run_lle_1d(const LLE1DRequest& req) {
        LLE1DResult res;
        auto fail = [&](const std::string& msg) -> LLE1DResult& { res.error = msg; return res; };

        // валидация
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
            if (req.continuation || req.use_cpu) return run_lle1d_ad_seq(req);
        }

        // Continuation: точки выстроены в цепочку, поэтому IC-свип несовместим
        // (как в run_bif1d). h-свип и log-сетка поддержаны на обоих устройствах.
        if (req.continuation) {
            if (req.sweep_over_var) return fail("continuation requires a param sweep, not an IC sweep");
            return req.use_cpu ? run_lle1d_cpu(req, /*continuation*/ true)
                               : run_lle1d_continuation_gpu(req);
        }
        // Классический свип на CPU — для счёта без GPU и для сверки ядра с GPU.
        if (req.use_cpu) {
            if (req.sweep_over_var) return fail("the CPU branch supports a param sweep only");
            return run_lle1d_cpu(req, /*continuation*/ false);
        }

        // dt-sweep: t_max/transient_time/NT остаются фиксированными (см.
        // sweep_over_h в analysis_session.h), число шагов пересчитывается на GPU
        // из h per-thread -- kernel получает hSweepAxis вместо compile-time флага.
        const int hSweepAxis = req.sweep_over_h ? 0 : -1;
        const int logAxisMask = req.log_scale ? 1 : 0;

        std::string err;
        if (!ensure_init(err)) return fail(err);
        cuCtxSetCurrent(context);
        if (ad ? !compile_lyap_ad_if_needed(req.adaptive, req.krs_body, req.amountOfX, req.sweep_over_var ? 0 : 1, err)
               : !compile_lle_if_needed(req.krs_body, req.amountOfX, req.sweep_over_var ? 0 : 1, err)) return fail(err);

        // ПОРТ NonLinAnal::LLE1D (hostLibrary.cu:2261-2511)
        const double tMax                       = req.t_max;
        const double NT                         = req.NT;
        const int    nPts                       = req.n_pts;
        const double h                          = req.h;
        const double eps                        = req.eps;
        const int    amountOfInitialConditions  = req.amountOfX;
        const std::vector<numb> ic_staged_       = to_numb(req.initial_conditions);
        const numb*   initialConditions         = ic_staged_.data();
        numb   ranges[2]                        = { (numb)req.param_lo, (numb)req.param_hi };
        // Sweep target: см. bif1d. При IC-свипе индекс — 0-based в localX.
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

        // amountOfPointsInBlock = tMax / NT — число NT-блоков интегрирования.
        int amountOfPointsInBlock = (int)(tMax / NT);
        size_t amountOfPointsForSkip = steps_from_time_size_t(transientTime, h);

        if (amountOfPointsInBlock <= 0)
            return fail("computed amountOfPointsInBlock <= 0 (t_max / NT too small)");

        // Memory budget — мирор NonLinAnal LLE1D:2291-2299 (консервативно).
        size_t freeMemory = 0;
        if (!gpu_free_budget(0.9, freeMemory)) return fail("cudaMemGetInfo failed");

        // На точку реально выделяется ТОЛЬКО d_lleResult (одно numb): траектория
        // не хранится, ядро зовёт цикл интегрирования с data = nullptr. Прежняя
        // формула делила память на длину блока, которой здесь нет.
        size_t nPtsLimiter = freeMemory / (sizeof(numb) * (ad ? 5 : 1));   // + статистика шага
        if (nPtsLimiter == 0)            nPtsLimiter = (size_t)blockSize_setup;
        if (nPtsLimiter > (size_t)nPts)  nPtsLimiter = (size_t)nPts;
        nPtsLimiter = lyap_batch_limit(nPtsLimiter);
        size_t originalNPtsLimiter = nPtsLimiter;

        std::vector<numb> h_lleResult(nPtsLimiter);
        std::vector<numb> h_adStats(ad ? nPtsLimiter * 4 : 0);

        numb* d_ranges            = nullptr;
        int*    d_indicesOfMutVars  = nullptr;
        numb* d_initialConditions = nullptr;
        numb* d_values            = nullptr;
        numb* d_lleResult         = nullptr;

        RunSignals sig;   // прогресс и отмена в mapped-памяти
        AdDeviceArgs adArgs;   // адаптивный шаг: параметры, оси, статистика
        auto cleanup = [&]() {
            adArgs.release();
            if (d_ranges)            cudaFree(d_ranges);
            if (d_indicesOfMutVars)  cudaFree(d_indicesOfMutVars);
            if (d_initialConditions) cudaFree(d_initialConditions);
            if (d_values)            cudaFree(d_values);
            if (d_lleResult)         cudaFree(d_lleResult);
            sig.release();
        };

        #define LLE_CHECK(call, where) do { \
            cudaError_t _e = (call); \
            if (_e != cudaSuccess) { \
                res.error = std::string("CUDA ") + (where) + ": " + cudaGetErrorString(_e); \
                cleanup(); return res; \
            } \
        } while(0)
        #define LLE_CHECK_CU(call, where) do { \
            CUresult _r = (call); \
            if (_r != CUDA_SUCCESS) { \
                res.error = std::string(where) + ": " + cu_err(_r); \
                cleanup(); return res; \
            } \
        } while(0)
        #define LLE_CANCEL_CHECK() do { \
            if (req.cancel && req.cancel->load(std::memory_order_relaxed)) { \
                res.cancelled = true; \
                res.error = "Cancelled by user"; \
                cleanup(); return res; \
            } \
        } while(0)

        LLE_CHECK(cudaMalloc((void**)&d_ranges,            2 * sizeof(numb)),                                "cudaMalloc d_ranges");
        LLE_CHECK(cudaMalloc((void**)&d_indicesOfMutVars,  1 * sizeof(int)),                                   "cudaMalloc d_indicesOfMutVars");
        LLE_CHECK(cudaMalloc((void**)&d_initialConditions, (size_t)amountOfInitialConditions * sizeof(numb)),"cudaMalloc d_initialConditions");
        LLE_CHECK(cudaMalloc((void**)&d_values,            (size_t)amountOfValues * sizeof(numb)),           "cudaMalloc d_values");
        LLE_CHECK(cudaMalloc((void**)&d_lleResult,         nPtsLimiter * sizeof(numb)),                      "cudaMalloc d_lleResult");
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

        LLE_CHECK(cudaMemcpy(d_ranges,            ranges,            2 * sizeof(numb),                                 cudaMemcpyHostToDevice), "memcpy d_ranges");
        LLE_CHECK(cudaMemcpy(d_indicesOfMutVars,  indicesOfMutVars,  1 * sizeof(int),                                    cudaMemcpyHostToDevice), "memcpy d_indices");
        LLE_CHECK(cudaMemcpy(d_initialConditions, initialConditions, (size_t)amountOfInitialConditions * sizeof(numb), cudaMemcpyHostToDevice), "memcpy d_ic");
        LLE_CHECK(cudaMemcpy(d_values,            values,            (size_t)amountOfValues * sizeof(numb),            cudaMemcpyHostToDevice), "memcpy d_values");
        LLE_CHECK(cudaDeviceSynchronize(), "sync after H2D");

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
            data_export::write_lle1d_config(cfg, res.snapshot);
            std::ofstream trunc(OUT_FILE_PATH); trunc.close();
        }

        // Результат-аккумулятор
        res.n_pts    = nPts;
        res.param_lo = ranges[0];
        res.param_hi = ranges[1];
        // Чанки, до которых не дошёл Stop, остаются пустыми.
        res.lyapunov.assign(nPts, std::numeric_limits<double>::quiet_NaN());
        res.flags.assign(nPts, REGIME_CANCELLED);
        if (ad) res.ad_stats.assign((size_t)nPts * 4, 0.0);

        // Главный цикл (порт NonLinAnal LLE1D:2403-2496)
        BatchControl control(req,"Lyapunov exponent");
        for (size_t iter = 0; iter < amountOfIteration; ++iter) {
            control.boundary(double(iter)/amountOfIteration,iter+1<amountOfIteration);
            if (iter > 0 && cancel_requested(req.cancel)) break;   // Stop: отдаём посчитанное
            LLE_CANCEL_CHECK();
            // Тик-шкала, а не доля чанков: иначе на стыке бар дёргается назад (см. wait_with_signals).
            if (req.progress && ticksTotal > 0) req.progress->store((float)((double)(originalNPtsLimiter * iter) * ticksPerPoint / ticksTotal), std::memory_order_relaxed);
            if (iter == amountOfIteration - 1)
                nPtsLimiter = nPts - (originalNPtsLimiter * iter);

            // blockSize по формуле NonLinAnal (hostLibrary.cu:2419). Верхний cap теперь не 32,
            // а настройка (Settings -> GPU launch); формула остаётся вторым потолком — при
            // широкой системе она даёт МЕНЬШЕ варпа, и терять эту защиту нельзя.
            const size_t sharedPerThread = (size_t)(3 * amountOfInitialConditions + amountOfValues) * sizeof(numb);
            int blockSize = (int)std::ceil((1024.0 * 32.0) / (double)sharedPerThread);
            if (blockSize < 1) blockSize = 1;
            const int blockSizeCap = launch_block_size(sharedPerThread);
            if (blockSize > blockSizeCap) blockSize = blockSizeCap;
            int gridSize = (int)((nPtsLimiter + blockSize - 1) / blockSize);

            // Аргументы LLEKernelCUDA (cudaLibrary.cu:2379)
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
                &nPts_arg,
                &nPtsLimiter_arg,
                &NT_arg,
                &tMax_arg,
                &sizeOfBlock_arg,
                &amountOfCalculatedPoints,
                &amountOfPointsForSkip_arg,
                &dimension_arg,
                &d_ranges,
                &h_arg,
                &eps_arg,
                &d_indicesOfMutVars,
                &d_initialConditions,
                &amountOfIC_arg,
                &d_values,
                &amountOfValues_arg,
                &amountOfIterations_arg,
                &preScaller_arg,
                &writableVar_arg,
                &maxValue_arg,
                &d_lleResult,
                &hSweepAxis_arg,
                &transientTime_arg,
                &logAxisMask_arg,
                &d_cancel_arg, &d_progress_arg, &progressStride_arg, &vectorTransient_arg
            };

            // Shared = (3 * amountOfIC + amountOfValues) * sizeof(numb) * blockSize
            unsigned int shared = (unsigned int)((3 * amountOfInitialConditions + amountOfValues)
                                                 * sizeof(numb) * blockSize);

            if (ad)
                LLE_CHECK_CU(launch_lyap_ad(false, adArgs, req.adaptive, nPts_arg, nPtsLimiter_arg,
                                            (size_t)amountOfCalculatedPoints, 1, d_ranges, d_indicesOfMutVars,
                                            d_initialConditions, amountOfInitialConditions, d_values, amountOfValues,
                                            maxValue, d_lleResult, logAxisMask, transientTime, tMax, NT, eps, req.vector_transient,
                                            sig, progressStride), "cuLaunchKernel(lle adaptive)");
            else
            LLE_CHECK_CU(cuLaunchKernel(cached_lle.kernel_lle,
                                        gridSize, 1, 1, blockSize, 1, 1,
                                        shared, nullptr, args, nullptr),
                         "cuLaunchKernel(lle)");
            if (!wait_with_signals(0, sig, req.cancel, req.progress,
                                   (double)(originalNPtsLimiter * iter) * ticksPerPoint,
                                   ticksTotal, res.error)) { cleanup(); return res; }
            LLE_CHECK(cudaDeviceSynchronize(), "sync after lle");

            LLE_CHECK(cudaMemcpy(h_lleResult.data(), d_lleResult, nPtsLimiter * sizeof(numb), cudaMemcpyDeviceToHost),
                      "memcpy h_lleResult");
            LLE_CHECK(cudaDeviceSynchronize(), "sync after D2H");
            if (ad) {
                LLE_CHECK(cudaMemcpy(h_adStats.data(), adArgs.stats, (size_t)nPtsLimiter * 4 * sizeof(numb),
                              cudaMemcpyDeviceToHost), "memcpy adStats");
                for (size_t k = 0; k < (size_t)nPtsLimiter; ++k)
                    for (int q = 0; q < 4; ++q)
                        res.ad_stats[(originalNPtsLimiter * iter + k) * 4 + q] = h_adStats[k * 4 + q];
            }

            // Аккумулируем + опциональный CSV (порт NonLinAnal LLE1D:2478-2492)
            std::ofstream out;
            if (!OUT_FILE_PATH.empty()) {
                out.open(OUT_FILE_PATH, std::ios::app);
                if (out.is_open()) out << std::setprecision(set_precision);
            }
            for (size_t k = 0; k < nPtsLimiter; ++k) {
                size_t global_idx = originalNPtsLimiter * iter + k;
                double param_val  = req.log_scale ? getValueByIdx_log_local(global_idx, nPts, ranges[0], ranges[1])
                                                   : getValueByIdx_local(global_idx, nPts, ranges[0], ranges[1]);
                // 999 / -999 — спец-флаги из kernel'а (нет аттрактора / разошлось), 998 — точку
                // прервал Stop. Наружу отдаём NaN, а не сырой sentinel: 999 — легитимное по типу
                // значение λ, поэтому любой потребитель, забывший сверить flags[], молча рисовал
                // выброс на 999. NaN отсекается через !isfinite (и в GUI, и в min/max), т.е.
                // безопасен по умолчанию; flags[] остаётся источником истины о ПРИЧИНЕ отсутствия
                // точки. LLE не детектирует fixed point (ветка в LLEKernelCUDA выключена).
                int flag = REGIME_OSCILLATION;
                const double v = lyap_value_from_kernel((double)h_lleResult[k], flag);

                res.lyapunov[global_idx] = v;
                res.flags[global_idx] = flag;

                if (out.is_open() && flag != REGIME_CANCELLED) data_export::write_lle1d_row(out, param_val, v);
            }
            if (out.is_open()) out.close();
        }

        cleanup();
        #undef LLE_CHECK
        #undef LLE_CHECK_CU
        res.ok = true;
        res.cancelled = cancel_requested(req.cancel);
        return res;
    }

LLE2DResult ParametricEngine::Impl::run_lle_2d(const LLE2DRequest& req) {
        LLE2DResult res;
        auto fail = [&](const std::string& msg) -> LLE2DResult& { res.error = msg; return res; };

        if (req.krs_body.empty())                                   return fail("krs_body is empty");
        if (req.amountOfX <= 0 || req.amountOfX > kMaxAmountOfX)     return fail("amountOfX out of the allowed range");
        if ((int)req.initial_conditions.size() != req.amountOfX)    return fail("initial_conditions.size() != amountOfX");
        if ((int)req.base_values.size() > kMaxAmountOfValues)       return fail("too many base_values");
        if (req.n_pts <= 0)         return fail("n_pts must be > 0");
        if (req.h <= 0.0)           return fail("h must be > 0");
        if (req.t_max <= 0.0)       return fail("t_max must be > 0");
        if (req.transient_time < 0) return fail("transient_time must be >= 0");
        if (req.NT <= 0.0)          return fail("NT must be > 0");
        if (req.eps <= 0.0)         return fail("eps must be > 0");

        // par_or_var — compile-time. Логика маппинга см. parametric_engine.h.
        // Дополнительно нужен swap_xy: если X=param, Y=IC, передаём в kernel с
        // X↔Y и потом транспонируем результат на хосте.
        auto check_param = [&](int p1based) -> bool {
            return p1based >= 0 && p1based < (int)req.base_values.size();
        };
        auto check_var = [&](int v0based) -> bool {
            return v0based >= 0 && v0based < req.amountOfX;
        };
        if ((req.sweep_over_var && dae_z_axis(req.krs_body, req.var_sweep_index)) ||
            (req.sweep_over_var_2 && dae_z_axis(req.krs_body, req.var_sweep_index_2))) return fail(kDaeZAxisMsg);

        int par_or_var;
        int  idx_axis_x, idx_axis_y;   // что передаём в indicesOfMutVars[0/1]
        double ranges_lo_x, ranges_hi_x, ranges_lo_y, ranges_hi_y;
        bool swap_xy = false;
        int  hSweepAxis = -1;          // -1=off, 0=X свипует h, 1=Y свипует h
        // log_axis_x/y следуют тому же swap, что и ranges_lo_x/y ниже -- в
        // кернел они идут как биты того же физического слота (0=X,1=Y), а не
        // пользовательской оси. Валидация (lo/hi>0) проверяется по
        // ПОЛЬЗОВАТЕЛЬСКИМ req.log_scale/_2 отдельно, ниже, до свопа.
        bool log_axis_x = req.log_scale, log_axis_y = req.log_scale_2;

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
            // Ровно одна ось — h, другая param либо IC. Кернел-слоты X/Y совпадают с
            // пользовательскими напрямую, swap_xy тут не нужен: в смешанном param/IC случае ниже
            // swap существует только потому, что ветка par_or_var==2 захардкожена под одну
            // конкретную пару слотов, а здесь par_or_var симметричен по слотам.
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
                idx_axis_x = 0; // dummy -- слот X пропускается в кернеле (i == hSweepAxis)
            } else {
                if (par_or_var == 1) {
                    if (!check_param(req.param_index))     return fail("param_index (X axis) out of range");
                    idx_axis_x = req.param_index;
                } else {
                    if (!check_var(req.var_sweep_index))   return fail("var_sweep_index (X axis) out of range");
                    idx_axis_x = req.var_sweep_index;
                }
                idx_axis_y = 0; // dummy
            }
            // ranges для h-оси переиспользуют тот же param_lo/hi(_2), что и для
            // param/IC -- семантика диапазона просто меняется на "значения h".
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
            // X=IC, Y=param — нативно соответствует ветке par_or_var=2 kernel'а.
            par_or_var = par_or_var_2d(req.sweep_over_h, req.sweep_over_h_2,
                                       req.sweep_over_var, req.sweep_over_var_2);
            if (!check_var(req.var_sweep_index))   return fail("var_sweep_index (X axis) out of range");
            if (!check_param(req.param_index_2))   return fail("param_index_2 (Y axis) out of range");
            idx_axis_x = req.var_sweep_index;
            idx_axis_y = req.param_index_2;
            ranges_lo_x = req.param_lo;   ranges_hi_x = req.param_hi;
            ranges_lo_y = req.param_lo_2; ranges_hi_y = req.param_hi_2;
        } else {
            // X=param, Y=IC — kernel напрямую не поддерживает, свопаем оси
            // под капотом и транспонируем результат при выгрузке.
            par_or_var = par_or_var_2d(req.sweep_over_h, req.sweep_over_h_2,
                                       req.sweep_over_var, req.sweep_over_var_2);
            if (!check_var(req.var_sweep_index_2)) return fail("var_sweep_index_2 (Y axis) out of range");
            if (!check_param(req.param_index))     return fail("param_index (X axis) out of range");
            // В kernel: ось 1 (IC) = пользовательский Y, ось 2 (param) = X.
            idx_axis_x = req.var_sweep_index_2;
            idx_axis_y = req.param_index;
            ranges_lo_x = req.param_lo_2; ranges_hi_x = req.param_hi_2;
            ranges_lo_y = req.param_lo;   ranges_hi_y = req.param_hi;
            swap_xy = true;
            log_axis_x = req.log_scale_2; log_axis_y = req.log_scale;  // тот же своп, что и ranges выше
        }

        int logAxisMask = (log_axis_x ? 1 : 0) | (log_axis_y ? 2 : 0);
        if (ad) hSweepAxis = -1;   // адаптивная ось правит настройку шага, а не h

        std::string err;
        if (!ensure_init(err)) return fail(err);
        cuCtxSetCurrent(context);
        if (ad ? !compile_lyap_ad_if_needed(req.adaptive, req.krs_body, req.amountOfX, par_or_var, err)
               : !compile_lle_2d_if_needed(req.krs_body, req.amountOfX, par_or_var, err)) return fail(err);

        const double tMax                       = req.t_max;
        const double NT                         = req.NT;
        const int    nPts                       = req.n_pts;       // сторона сетки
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

        // Memory budget — мирор NonLinAnal LLE2D (hostLibrary.cu:2535-2547).
        size_t freeMemory = 0;
        if (!gpu_free_budget(0.9, freeMemory)) return fail("cudaMemGetInfo failed");

        // На точку реально выделяется ТОЛЬКО d_lleResult (одно numb): траектория
        // не хранится, ядро зовёт цикл интегрирования с data = nullptr. Прежняя
        // формула делила память на длину блока, которой здесь нет.
        size_t nPtsLimiter = freeMemory / (sizeof(numb) * (ad ? 5 : 1));   // + статистика шага
        if (nPtsLimiter == 0)                  nPtsLimiter = (size_t)blockSize_setup;
        if (nPtsLimiter > total_cells)         nPtsLimiter = total_cells;
        nPtsLimiter = lyap_batch_limit(nPtsLimiter);
        size_t originalNPtsLimiter = nPtsLimiter;

        std::vector<numb> h_lleResult(nPtsLimiter);
        std::vector<numb> h_adStats(ad ? nPtsLimiter * 4 : 0);

        numb* d_ranges            = nullptr;
        int*    d_indicesOfMutVars  = nullptr;
        numb* d_initialConditions = nullptr;
        numb* d_values            = nullptr;
        numb* d_lleResult         = nullptr;

        RunSignals sig;   // прогресс и отмена в mapped-памяти
        AdDeviceArgs adArgs;   // адаптивный шаг: параметры, оси, статистика
        auto cleanup = [&]() {
            adArgs.release();
            if (d_ranges)            cudaFree(d_ranges);
            if (d_indicesOfMutVars)  cudaFree(d_indicesOfMutVars);
            if (d_initialConditions) cudaFree(d_initialConditions);
            if (d_values)            cudaFree(d_values);
            if (d_lleResult)         cudaFree(d_lleResult);
            sig.release();
        };

        #define LLE2_CHECK(call, where) do { \
            cudaError_t _e = (call); \
            if (_e != cudaSuccess) { \
                res.error = std::string("CUDA ") + (where) + ": " + cudaGetErrorString(_e); \
                cleanup(); return res; \
            } \
        } while(0)
        #define LLE2_CHECK_CU(call, where) do { \
            CUresult _r = (call); \
            if (_r != CUDA_SUCCESS) { \
                res.error = std::string(where) + ": " + cu_err(_r); \
                cleanup(); return res; \
            } \
        } while(0)
        #define LLE2_CANCEL_CHECK() do { \
            if (req.cancel && req.cancel->load(std::memory_order_relaxed)) { \
                res.cancelled = true; \
                res.error = "Cancelled by user"; \
                cleanup(); return res; \
            } \
        } while(0)

        LLE2_CHECK(cudaMalloc((void**)&d_ranges,            4 * sizeof(numb)),                                "cudaMalloc d_ranges");
        LLE2_CHECK(cudaMalloc((void**)&d_indicesOfMutVars,  2 * sizeof(int)),                                   "cudaMalloc d_indicesOfMutVars");
        LLE2_CHECK(cudaMalloc((void**)&d_initialConditions, (size_t)amountOfInitialConditions * sizeof(numb)),"cudaMalloc d_initialConditions");
        LLE2_CHECK(cudaMalloc((void**)&d_values,            (size_t)amountOfValues * sizeof(numb)),           "cudaMalloc d_values");
        LLE2_CHECK(cudaMalloc((void**)&d_lleResult,         nPtsLimiter * sizeof(numb)),                      "cudaMalloc d_lleResult");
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

        LLE2_CHECK(cudaMemcpy(d_ranges,            ranges,            4 * sizeof(numb),                                 cudaMemcpyHostToDevice), "memcpy d_ranges");
        LLE2_CHECK(cudaMemcpy(d_indicesOfMutVars,  indicesOfMutVars,  2 * sizeof(int),                                    cudaMemcpyHostToDevice), "memcpy d_indices");
        LLE2_CHECK(cudaMemcpy(d_initialConditions, initialConditions, (size_t)amountOfInitialConditions * sizeof(numb), cudaMemcpyHostToDevice), "memcpy d_ic");
        LLE2_CHECK(cudaMemcpy(d_values,            values,            (size_t)amountOfValues * sizeof(numb),            cudaMemcpyHostToDevice), "memcpy d_values");
        LLE2_CHECK(cudaDeviceSynchronize(), "sync after H2D");

        size_t amountOfIteration = (size_t)std::ceil((double)total_cells / (double)nPtsLimiter);

        // В result диапазоны храним всегда «пользовательские» (X = первая ось
        // запроса), не свопнутые ranges[] — чтобы GUI рисовал оси правильно
        // независимо от того, делал ли engine внутренний свап.
        res.n_pts      = nPts;
        res.param_lo   = req.param_lo;
        res.param_hi   = req.param_hi;
        res.param_lo_2 = req.param_lo_2;
        res.param_hi_2 = req.param_hi_2;
        // Ячейки чанков, до которых не дошёл Stop, остаются пустыми.
        res.values.assign(total_cells, std::numeric_limits<double>::quiet_NaN());
        res.flags.assign(total_cells, REGIME_CANCELLED);
        if (ad) res.ad_stats.assign(total_cells * 4, 0.0);

        // Snapshot of CSV-relevant fields in USER ordering — engine + GUI
        // share the writer, so both files agree on axis ordering even when
        // the engine has internally swapped X/Y for kernel dispatch.
        res.snapshot.values.assign(values, values + amountOfValues);
        res.snapshot.initial_conditions.assign(initialConditions,
            initialConditions + amountOfInitialConditions);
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
        res.snapshot.n_pts     = nPts;

        if (!OUT_FILE_PATH.empty()) {
            std::ofstream cfg(OUT_FILE_PATH + "_config.csv");
            data_export::write_lle2d_config(cfg, res.snapshot);
            std::ofstream trunc(OUT_FILE_PATH); trunc.close();
        }

        BatchControl control(req,"Lyapunov exponent");
        for (size_t iter = 0; iter < amountOfIteration; ++iter) {
            control.boundary(double(iter)/amountOfIteration,iter+1<amountOfIteration);
            if (iter > 0 && cancel_requested(req.cancel)) break;   // Stop: отдаём посчитанное
            LLE2_CANCEL_CHECK();
            // Тик-шкала, а не доля чанков: иначе на стыке бар дёргается назад (см. wait_with_signals).
            if (req.progress && ticksTotal > 0) req.progress->store((float)((double)(originalNPtsLimiter * iter) * ticksPerPoint / ticksTotal), std::memory_order_relaxed);
            size_t cur_limiter = originalNPtsLimiter;
            if (iter == amountOfIteration - 1)
                cur_limiter = total_cells - (originalNPtsLimiter * iter);

            // Cap — настройка, формула остаётся вторым потолком (см. run_lle_1d).
            const size_t sharedPerThread = (size_t)(3 * amountOfInitialConditions + amountOfValues) * sizeof(numb);
            int blockSize = (int)std::ceil((1024.0 * 32.0) / (double)sharedPerThread);
            if (blockSize < 1) blockSize = 1;
            const int blockSizeCap = launch_block_size(sharedPerThread);
            if (blockSize > blockSizeCap) blockSize = blockSizeCap;
            int gridSize = (int)((cur_limiter + blockSize - 1) / blockSize);

            // Аргументы LLEKernelCUDA — те же 21 параметр, что и в LLE1D,
            // но dimension=2 и амбулатура индекса nPts остаётся "сторона сетки".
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
                &nPts_arg,
                &nPtsLimiter_arg,
                &NT_arg,
                &tMax_arg,
                &sizeOfBlock_arg,
                &amountOfCalculatedPoints,
                &amountOfPointsForSkip_arg,
                &dimension_arg,
                &d_ranges,
                &h_arg,
                &eps_arg,
                &d_indicesOfMutVars,
                &d_initialConditions,
                &amountOfIC_arg,
                &d_values,
                &amountOfValues_arg,
                &amountOfIterations_arg,
                &preScaller_arg,
                &writableVar_arg,
                &maxValue_arg,
                &d_lleResult,
                &hSweepAxis_arg,
                &transientTime_arg,
                &logAxisMask_arg,
                &d_cancel_arg, &d_progress_arg, &progressStride_arg, &vectorTransient_arg
            };

            unsigned int shared = (unsigned int)((3 * amountOfInitialConditions + amountOfValues)
                                                 * sizeof(numb) * blockSize);

            if (ad)
                LLE2_CHECK_CU(launch_lyap_ad(false, adArgs, req.adaptive, nPts_arg, nPtsLimiter_arg,
                                             (size_t)amountOfCalculatedPoints, 2, d_ranges, d_indicesOfMutVars,
                                             d_initialConditions, amountOfInitialConditions, d_values, amountOfValues,
                                             maxValue, d_lleResult, logAxisMask, transientTime, tMax, NT, eps, req.vector_transient,
                                             sig, progressStride), "cuLaunchKernel(lle2d adaptive)");
            else
            LLE2_CHECK_CU(cuLaunchKernel(cached_lle_2d.kernel_lle,
                                         gridSize, 1, 1, blockSize, 1, 1,
                                         shared, nullptr, args, nullptr),
                          "cuLaunchKernel(lle2d)");
            if (!wait_with_signals(0, sig, req.cancel, req.progress,
                                   (double)(originalNPtsLimiter * iter) * ticksPerPoint,
                                   ticksTotal, res.error)) { cleanup(); return res; }
            LLE2_CHECK(cudaDeviceSynchronize(), "sync after lle2d");

            LLE2_CHECK(cudaMemcpy(h_lleResult.data(), d_lleResult, cur_limiter * sizeof(numb), cudaMemcpyDeviceToHost),
                       "memcpy h_lleResult");
            LLE2_CHECK(cudaDeviceSynchronize(), "sync after D2H");
            if (ad) {
                LLE2_CHECK(cudaMemcpy(h_adStats.data(), adArgs.stats, cur_limiter * 4 * sizeof(numb),
                              cudaMemcpyDeviceToHost), "memcpy adStats");
                for (size_t k = 0; k < cur_limiter; ++k) {
                    const size_t ki = originalNPtsLimiter * iter + k;
                    const size_t oi = swap_xy ? (ki % (size_t)nPts) * (size_t)nPts + ki / (size_t)nPts : ki;
                    for (int q = 0; q < 4; ++q) res.ad_stats[oi * 4 + q] = h_adStats[k * 4 + q];
                }
            }

            for (size_t k = 0; k < cur_limiter; ++k) {
                size_t kernel_idx = originalNPtsLimiter * iter + k;
                double v          = h_lleResult[k];
                // Транспонирование при свопе: kernel_idx = kix + n*kiy, в
                // системе пользователя ix=kiy, iy=kix → user_idx = kix*n + kiy.
                size_t out_idx;
                if (swap_xy) {
                    size_t kix = kernel_idx % (size_t)nPts;
                    size_t kiy = kernel_idx / (size_t)nPts;
                    out_idx = kix * (size_t)nPts + kiy;
                } else {
                    out_idx = kernel_idx;
                }
                // 999/-999 — kernel-sentinel расходимости; FP LLE не различает. Прерванную
                // Stop ячейку (UCUDA_CANCELLED_VALUE) оставляем пустой.
                if (v == (double)UCUDA_CANCELLED_VALUE) continue;
                // Keep the kernel value (999/-999 stay in values and CSV, as documented in
                // LLE2DResult); only the flag comes from the shared decoding.
                lyap_value_from_kernel(v, res.flags[out_idx]);
                res.values[out_idx] = v;
            }
        }

        // Write the data file once, AFTER the chunked loop — see data_export
        // header for why the grid layout is centralized there.
        if (!OUT_FILE_PATH.empty()) {
            std::ofstream out(OUT_FILE_PATH);
            if (out.is_open()) {
                out << std::setprecision(set_precision);
                data_export::write_lle2d_grid(out, nPts, res.values.data());
            }
        }

        // Авто-нормализация для colormap'а: min/max по валидным значениям.
        double vmin =  std::numeric_limits<double>::infinity();
        double vmax = -std::numeric_limits<double>::infinity();
        for (size_t k = 0; k < total_cells; ++k) {
            int f = res.flags[k];
            double v = res.values[k];
            if (!regime_is_oscillation(f)) continue;   // FP и unbound вне шкалы
            if (!std::isfinite(v)) continue;
            if (v < vmin) vmin = v;
            if (v > vmax) vmax = v;
        }
        if (std::isfinite(vmin) && std::isfinite(vmax)) {
            res.min_val = vmin;
            res.max_val = vmax;
        } else {
            res.min_val = 0.0;
            res.max_val = 0.0;
        }

        cleanup();
        #undef LLE2_CHECK
        #undef LLE2_CHECK_CU
        res.ok = true;
        res.cancelled = cancel_requested(req.cancel);
        return res;
    }

LLE1DResult ParametricEngine::Impl::run_lle1d_continuation_gpu(const LLE1DRequest& req) {
        LLE1DResult res;
        auto fail = [&](const std::string& msg) -> LLE1DResult& { res.error = msg; return res; };

        std::string err;
        if (!ensure_init(err)) return fail(err);
        cuCtxSetCurrent(context);
        if (!compile_simple_cont_if_needed(pool_lle_cont, cached_lle_cont, src_template_lle_cont,
                                           "lle1dContinuationKernel", "lle1d_cont.cu", ":llecont",
                                           req.krs_body, req.amountOfX, err))
            return fail(err);

        const int nPts = req.n_pts;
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
        #define LC_CHECK(call, where) do { cudaError_t _e = (call); \
            if (_e != cudaSuccess) { res.error = std::string("CUDA ") + (where) + ": " + cudaGetErrorString(_e); cleanup(); return res; } } while(0)
        #define LC_CHECK_CU(call, where) do { CUresult _r = (call); \
            if (_r != CUDA_SUCCESS) { res.error = std::string(where) + ": " + cu_err(_r); cleanup(); return res; } } while(0)

        LC_CHECK(cudaMalloc((void**)&d_baseValues, req.base_values.size() * sizeof(numb)), "cudaMalloc baseValues");
        LC_CHECK(cudaMalloc((void**)&d_baseX,      (size_t)req.amountOfX * sizeof(numb)),  "cudaMalloc baseX");
        LC_CHECK(cudaMalloc((void**)&d_result,     (size_t)nPts * sizeof(numb)),           "cudaMalloc result");
        // Вход приходит из Request в double — сужаем до numb на границе.
        const std::vector<numb> baseValues_staged_ = to_numb(req.base_values);
        const std::vector<numb> baseX_staged_      = to_numb(req.initial_conditions);
        LC_CHECK(cudaMemcpy(d_baseValues, baseValues_staged_.data(),
                            req.base_values.size() * sizeof(numb), cudaMemcpyHostToDevice), "memcpy baseValues");
        LC_CHECK(cudaMemcpy(d_baseX, baseX_staged_.data(),
                            (size_t)req.amountOfX * sizeof(numb), cudaMemcpyHostToDevice), "memcpy baseX");

        int    nPts_arg = nPts, reverse_arg = req.continuation_reverse ? 1 : 0;
        int    logScale_arg = req.log_scale ? 1 : 0, sweepIsH_arg = req.sweep_over_h ? 1 : 0;
        int    mutParamIdx_arg = req.param_index;
        int    amountOfValues_arg = (int)req.base_values.size(), amountOfX_arg = req.amountOfX;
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
        LC_CHECK_CU(cuLaunchKernel(cached_lle_cont.kernel, 1, 1, 1, 1, 1, 1, 0, nullptr, args, nullptr),
                    "cuLaunchKernel(lle cont)");
        if (!wait_with_signals(0, sig, req.cancel, req.progress, 0.0, (double)nPts, res.error))
            { cleanup(); return res; }
        LC_CHECK(cudaDeviceSynchronize(), "sync after lle cont");
        // Stop посреди цепочки: ядро пометило хвост UCUDA_CANCELLED_VALUE, начало цело.

        std::vector<numb> host((size_t)nPts);
        LC_CHECK(cudaMemcpy(host.data(), d_result, (size_t)nPts * sizeof(numb), cudaMemcpyDeviceToHost), "memcpy result");
        cleanup();
        #undef LC_CHECK
        #undef LC_CHECK_CU

        res.n_pts    = nPts;
        res.param_lo = req.param_lo;
        res.param_hi = req.param_hi;
        res.continuation_reverse = req.continuation_reverse;
        res.lyapunov.assign(host.begin(), host.end());   // numb -> double
        res.flags.assign(nPts, 0);
        // NaN у continuation-ядра означает расходимость (FP оно не различает),
        // UCUDA_CANCELLED_VALUE — хвост, до которого не дошёл Stop.
        for (int j = 0; j < nPts; ++j) {
            if (res.lyapunov[j] == (double)UCUDA_CANCELLED_VALUE) {
                res.lyapunov[j] = std::numeric_limits<double>::quiet_NaN();
                res.flags[j] = REGIME_CANCELLED;
                continue;
            }
            res.flags[j] = std::isfinite(res.lyapunov[j]) ? REGIME_OSCILLATION : REGIME_UNBOUND;
        }
        if (req.progress) req.progress->store(1.0f, std::memory_order_relaxed);
        fill_curve1d_snapshot(res.snapshot, req, /*continuation*/ true, /*on_cpu*/ false);
        write_curve1d_csv(res, req.csv_output_path);
        res.ok = true;
        res.cancelled = cancel_requested(req.cancel);
        return res;
    }

void ParametricEngine::Impl::prewarm_lle1d(const LLE1DRequest& req) {
        if (req.adaptive.enabled && req.use_cpu) { prewarm_ad_cpu(req.adaptive, req.amountOfX); return; }
        std::string err;
        if (!ensure_init(err)) return;
        cuCtxSetCurrent(context);
        // Continuation с адаптивным шагом считает модуль цепочки, а не классический (run_lyap_ad_seq).
        if (req.adaptive.enabled && req.continuation) { compile_lyap_ad_cont_if_needed(req.adaptive, req.krs_body, req.amountOfX, err, false); return; }
        if (req.adaptive.enabled) compile_lyap_ad_if_needed(req.adaptive, req.krs_body, req.amountOfX, req.sweep_over_var ? 0 : 1, err, false);
        else compile_lle_if_needed(req.krs_body, req.amountOfX, req.sweep_over_var ? 0 : 1, err, false);
    }

void ParametricEngine::Impl::prewarm_lle2d(const LLE2DRequest& req) {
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
        compile_lle_2d_if_needed(req.krs_body, req.amountOfX,
                                 par_or_var_2d(req.sweep_over_h, req.sweep_over_h_2,
                                               req.sweep_over_var, req.sweep_over_var_2), err, false);
    }
