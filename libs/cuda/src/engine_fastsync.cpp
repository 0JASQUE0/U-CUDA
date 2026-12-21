#include "engine_impl.h"
using namespace ucuda::cuda_detail;

namespace {
// m, β, τ ускорения Андерсона — __device__-переменные g_fsAa* модуля (fastsync.cuh),
// а не #define: их смена не пересобирает модуль. Пишутся перед каждым запуском.
bool put_fs_global(CUmodule mod, const char* name, const void* v, size_t n, std::string& err) {
    CUdeviceptr p = 0; size_t sz = 0;
    CUresult r = cuModuleGetGlobal(&p, &sz, mod, name);
    if (r != CUDA_SUCCESS || sz != n) { err = std::string("FastSync: no device variable ") + name; return false; }
    r = cuMemcpyHtoD(p, v, n);
    if (r != CUDA_SUCCESS) { err = std::string("FastSync: write ") + name + " failed"; return false; }
    return true;
}

bool set_fs_anderson_params(CUmodule mod, int m, double beta, double tau, std::string& err) {
    const numb b = (numb)beta, t = (numb)tau;
    return put_fs_global(mod, "g_fsAaM", &m, sizeof(int), err)
        && put_fs_global(mod, "g_fsAaBeta", &b, sizeof(numb), err)
        && put_fs_global(mod, "g_fsAaTau", &t, sizeof(numb), err);
}

// Переменная ошибки синхронизации (g_fsErrVar, fastsync.cuh). Модуль кэшируется,
// поэтому пишем перед КАЖДЫМ запуском, и -1 тоже: иначе остался бы выбор
// прошлого расчёта.
// Ядра без g_fsErrVar (kernels\ старше этого поля) всегда считают по всем
// переменным: для -1 это не ошибка.
bool set_fs_err_var(CUmodule mod, int v, std::string& err) {
    if (v < 0) {
        CUdeviceptr p = 0; size_t sz = 0;
        if (cuModuleGetGlobal(&p, &sz, mod, "g_fsErrVar") != CUDA_SUCCESS) return true;
    }
    return put_fs_global(mod, "g_fsErrVar", &v, sizeof(int), err);
}

// Наблюдаемая переменная связи BFN_vecK (g_fsCplObs, fastsync.cuh); −1 — прежняя
// диагональная связь. Тоже пишется перед КАЖДЫМ запуском: модуль общий с PID_TRS.
bool set_fs_cpl_obs(CUmodule mod, int v, std::string& err) {
    if (v < 0) {
        CUdeviceptr p = 0; size_t sz = 0;
        if (cuModuleGetGlobal(&p, &sz, mod, "g_fsCplObs") != CUDA_SUCCESS) return true;
    }
    return put_fs_global(mod, "g_fsCplObs", &v, sizeof(int), err);
}
}

FastSyncResult ParametricEngine::Impl::run_fastsync(const FastSyncRequest& req) {
        FastSyncResult res;
        res.mode = req.mode;
        auto fail = [&](const std::string& msg) -> FastSyncResult& { res.error = msg; return res; };

        if (req.krs_body.empty())                                  return fail("krs_body is empty");
        if (req.amountOfX <= 0 || req.amountOfX > kMaxAmountOfX)   return fail("amountOfX out of range");
        if ((int)req.ic_master.size()  != req.amountOfX)           return fail("ic_master.size() != amountOfX");
        if ((int)req.ic_slave.size()   != req.amountOfX)           return fail("ic_slave.size() != amountOfX");
        if ((int)req.k_forward.size()  != req.amountOfX)           return fail("k_forward.size() != amountOfX");
        if ((int)req.k_backward.size() != req.amountOfX)           return fail("k_backward.size() != amountOfX");
        if ((int)req.values.size() > kMaxAmountOfValues)           return fail("too many values");
        if (req.h <= 0.0)             return fail("h must be > 0");
        if (req.iter_of_synchr <= 0)  return fail("iter_of_synchr must be > 0");
        if (req.pre_scaller <= 0)     return fail("pre_scaller must be > 0");

        // Snapshot CSV-relevant request fields for GUI right-click export.
        // FastSync has no engine-side CSV writer, so this is consumed only by
        // data_export::export_fastsync; engine writes nothing to disk.
        res.snapshot.mode           = req.mode;
        res.snapshot.values         = req.values;
        res.snapshot.ic_master      = req.ic_master;
        res.snapshot.ic_slave       = req.ic_slave;
        res.snapshot.k_forward      = req.k_forward;
        res.snapshot.k_backward     = req.k_backward;
        res.snapshot.h              = req.h;
        res.snapshot.gpu_fmad       = get_nvrtc_fmad();
        res.snapshot.iter_of_synchr = req.iter_of_synchr;
        res.snapshot.preScaller     = req.pre_scaller;
        res.snapshot.window         = (double)req.window;
        res.snapshot.type_of_synch  = req.type_of_synch;
        res.snapshot.error_estim    = req.error_estim;
        res.snapshot.fs_error_trs   = req.fs_error_trs;
        res.snapshot.tMax           = req.t_max;
        res.snapshot.transientTime  = req.transient_time;
        res.snapshot.transientTimeSlave = req.transient_time_slave;
        res.snapshot.axis_x_var     = req.axis_x_var;
        res.snapshot.axis_y_var     = req.axis_y_var;
        res.snapshot.axis_x_lo      = req.axis_x_lo;
        res.snapshot.axis_x_hi      = req.axis_x_hi;
        res.snapshot.axis_y_lo      = req.axis_y_lo;
        res.snapshot.axis_y_hi      = req.axis_y_hi;
        res.snapshot.n_pts          = req.n_pts;
        res.snapshot.grid_swap_master_slave = req.grid_swap_master_slave;
        res.snapshot.ic_random_offset = req.ic_random_offset;
        res.snapshot.ic_eps           = req.ic_eps;
        res.snapshot.ic_seed          = req.ic_seed;
        res.snapshot.gs_warmup        = req.gs_warmup;
        res.snapshot.var_names      = req.var_names;

        // Ускорение Андерсона работает только в unidirectional и не трогает
        // оценщик 7 (тот считает ρ, а не сходимость). В остальных случаях — выкл.
        const int anderson_m = (req.anderson_m > 0 && req.type_of_synch == 0 && req.error_estim != 7
                                && req.method != 1 && req.method != 3)
                             ? std::min(req.anderson_m, 5) : 0;
        res.snapshot.anderson_m    = anderson_m;
        res.snapshot.anderson_beta = req.anderson_beta;
        res.snapshot.anderson_tau  = req.anderson_tau;
        const int err_var = (req.err_var >= 0 && req.err_var < req.amountOfX) ? req.err_var : -1;
        res.snapshot.err_var       = err_var;
        const bool gn   = (req.method == 1);
        const bool veck = (req.method == 2);
        const bool rc   = (req.method == 3);
        res.method = (req.method >= 0 && req.method <= 3) ? req.method : 0;
        res.snapshot.method = res.method;
        if (veck || rc) {
            const char* nm = veck ? "BFN_vecK" : "TRS_Riccati";
            if (req.gn_obs < 0 || req.gn_obs >= req.amountOfX)
                return fail(std::string(nm) + ": observed variable out of range");
            if (req.type_of_synch != 0) return fail(std::string(nm) + ": only Unidirectional synchro");
            if (req.pid)                return fail(std::string(nm) + ": PID coupling is not supported");
            res.snapshot.gn_obs = req.gn_obs;
        }
        if (rc) {
            if (req.mode != 0)          return fail("TRS_Riccati: only On Attractor mode");
            if (!(req.gn_fd > 0.0))     return fail("TRS_Riccati: finite-difference step must be > 0");
            if (!(req.rc_q >= 0.0) || !(req.rc_p0 > 0.0) || !(req.rc_p_turn >= 0.0))
                return fail("TRS_Riccati: need Q >= 0, P0 > 0 and P turn pump >= 0");
            if (req.rc_analytic_jac && req.rc_jac_body.empty())
                return fail("TRS_Riccati: analytic Jacobian is not available"
                            + (req.rc_jac_error.empty() ? std::string() : " (" + req.rc_jac_error + ")"));
            res.snapshot.rc_analytic_jac = req.rc_analytic_jac;
            res.snapshot.gn_fd = req.gn_fd; res.snapshot.rc_q = req.rc_q; res.snapshot.rc_p0 = req.rc_p0;
            res.snapshot.rc_p_turn = req.rc_p_turn;
        }
        const int cpl_obs = veck ? req.gn_obs : -1;
        if (gn) {
            if (req.mode != 0)          return fail("GN_observer: only On Attractor mode");
            if (req.amountOfX < 2)      return fail("GN_observer needs at least 2 variables");
            if (req.gn_obs < 0 || req.gn_obs >= req.amountOfX) return fail("GN_observer: observed variable out of range");
            if ((int)req.gn_bank_ic.size() != req.amountOfX)   return fail("GN_observer: gn_bank_ic.size() != amountOfX");
            if (!(req.gn_fd > 0.0))     return fail("GN_observer: finite-difference step must be > 0");
            if (req.error_estim == 3 || req.error_estim == 7 || req.error_estim < 0 || req.error_estim > 7)
                return fail("GN_observer: error estimator must be 0, 1, 2, 4, 5 or 6");
            res.snapshot.gn_obs = req.gn_obs;   res.snapshot.gn_k = req.gn_k;
            res.snapshot.gn_p = req.gn_p;       res.snapshot.gn_iters = req.gn_iters;
            res.snapshot.gn_bank_time = req.gn_bank_time; res.snapshot.gn_fd = req.gn_fd;
            res.snapshot.gn_bank_ic = req.gn_bank_ic;
        }

        // ПИД-связь: буферы K ядра — [Kp | Ki | Kd]; без ПИД — только Kp, как раньше.
        auto gain_or_zero = [&](const std::vector<double>& v, const char* name, std::string& e) {
            if (v.empty()) return std::vector<double>((size_t)req.amountOfX, 0.0);
            if ((int)v.size() != req.amountOfX) e = std::string(name) + ".size() != amountOfX";
            return v;
        };
        std::string pid_err;
        const std::vector<double> kiF = gain_or_zero(req.ki_forward,  "ki_forward",  pid_err);
        const std::vector<double> kiB = gain_or_zero(req.ki_backward, "ki_backward", pid_err);
        const std::vector<double> kdF = gain_or_zero(req.kd_forward,  "kd_forward",  pid_err);
        const std::vector<double> kdB = gain_or_zero(req.kd_backward, "kd_backward", pid_err);
        if (req.pid && !pid_err.empty()) return fail(pid_err);
        std::vector<double> kF_all = req.k_forward, kB_all = req.k_backward;
        if (req.pid) {
            kF_all.insert(kF_all.end(), kiF.begin(), kiF.end()); kF_all.insert(kF_all.end(), kdF.begin(), kdF.end());
            kB_all.insert(kB_all.end(), kiB.begin(), kiB.end()); kB_all.insert(kB_all.end(), kdB.begin(), kdB.end());
        }
        const size_t k_bytes = kF_all.size() * sizeof(numb);
        res.snapshot.pid         = req.pid;
        res.snapshot.ki_forward  = kiF; res.snapshot.ki_backward = kiB;
        res.snapshot.kd_forward  = kdF; res.snapshot.kd_backward = kdB;

        std::string err;
        if (!ensure_init(err)) return fail(err);
        cuCtxSetCurrent(context);

        // Сбрасываем sticky-ошибку от прошлого неудачного запуска (например OOB в shared memory):
        // без этого cudaMalloc на старте мгновенно падает с "illegal memory access", что является
        // эхом прошлой ошибки, а не текущей. Реально повреждённый контекст восстановится только
        // рестартом приложения — здесь лишь сброс флага для случаев, когда GPU ещё работоспособен.
        cudaGetLastError();

        if (req.mode == 0) {
            // On Attractor
            if (req.t_max <= 0.0)         return fail("t_max must be > 0");
            if (req.transient_time < 0)   return fail("transient_time must be >= 0");
            if (req.window <= (numb)0.0)  return fail("window must be > 0");

            // Two FS-specific kernels — НЕ calculateDiscreteModelCUDA:
            //   fillFSMasterTrajectory (template, single-thread) — фильтрует
            //   timeDomain полным X[] на каждом шаге через FS device function.
            //   calculateDiscreteModelforFastSynchroCUDA — параллельный синхро-проход.
            std::vector<const char*> exprs = {
                "fillFSMasterTrajectory",
                "calculateDiscreteModelforFastSynchroCUDA"
            };
            // GN_TRS — тот же модуль с ещё одним ядром; свой ключ кэша, чтобы
            // модуль без gnTrsAttrCUDA в списке имён не подхватился.
            if (gn) exprs.push_back("gnTrsAttrCUDA");
            if (rc) exprs.push_back("rcTrsAttrCUDA");
            // История ошибки точки — ядро того же модуля, что и общий расчёт: щелчок по
            // точке модуль не пересобирает. ":tr" — модули до этого ядра в кэше не годятся.
            if (!gn) exprs.push_back("fsTraceAttrCUDA");
            if (!compile_fs_module(src_template_fs_attr, gn ? ":fs_attr_gn" : (rc ? ":fs_attr_rc:tr" : ":fs_attr:tr"),
                                   req.amountOfX, req.krs_body,
                                   req.type_of_synch, req.error_estim, req.fs_error_trs,
                                   anderson_m > 0, req.pid,
                                   exprs, pool_fs_attr, cached_fs_attr, err, true,
                                   (rc && req.rc_analytic_jac) ? req.rc_jac_body : std::string())) return fail(err);
            if (anderson_m > 0 && !set_fs_anderson_params(cached_fs_attr.module, anderson_m,
                                                          req.anderson_beta, req.anderson_tau, err)) return fail(err);
            if (!set_fs_err_var(cached_fs_attr.module, err_var, err)) return fail(err);
            if (!set_fs_cpl_obs(cached_fs_attr.module, cpl_obs, err)) return fail(err);
            if (rc && cached_fs_attr.kernel_rc == nullptr) return fail("TRS_Riccati: kernel rcTrsAttrCUDA not found");

            // История ошибки одной точки (trace_point): окно мастера из состояния точки,
            // затем тот же цикл вперёд-назад в один поток с записью ||Xm − Xs|| на каждом шаге.
            if (req.trace_point >= 0) {
                FastSyncTrace& tr = res.trace;
                tr.point   = req.trace_point;
                tr.method  = res.method;
                tr.cycles  = req.iter_of_synchr;
                tr.h       = req.h;
                tr.err_var = err_var;
                tr.x0      = req.trace_x0;
                auto tfail = [&](const std::string& m) -> FastSyncResult& { tr.error = m; return fail(m); };
                if (gn) return tfail("GN_observer: no per-iteration error history");
                if (!rc && cached_fs_attr.kernel_fs_trace == nullptr) return tfail("kernel fsTraceAttrCUDA not found");
                if ((int)req.trace_x0.size() != req.amountOfX) return tfail("trace_x0.size() != amountOfX");
                if (req.window <= (numb)0.0) return tfail("window must be > 0");
                const int LW = (int)(req.window / req.h);          // как amountOfNTPoints ниже
                if (LW < 2) return tfail("window must hold at least 2 points");
                const size_t n_tr = (size_t)2 * (size_t)req.iter_of_synchr * (size_t)LW;
                if (n_tr > ((size_t)1 << 28)) return tfail("error history too long (2 x iterations x window / h > 2^28)");
                tr.lw = LW;

                struct DevBufs { std::vector<void*> p; ~DevBufs() { for (void* q : p) cudaFree(q); } } bufs;
                auto dalloc = [&](size_t bytes) -> numb* {
                    void* q = nullptr;
                    if (cudaMalloc(&q, bytes > 0 ? bytes : sizeof(numb)) != cudaSuccess) return nullptr;
                    bufs.p.push_back(q);
                    return (numb*)q;
                };
                const size_t nx = (size_t)req.amountOfX;
                numb* d_win = dalloc((size_t)LW * nx * sizeof(numb));
                // TRS_Riccati пишет во вторую половину буфера V = eᵀP⁻¹e.
                const size_t n_buf = rc ? 2 * n_tr : n_tr;
                numb* d_tr  = dalloc(n_buf * sizeof(numb));
                numb* d_x0  = dalloc(nx * sizeof(numb));
                numb* d_xs  = dalloc(nx * sizeof(numb));
                numb* d_val = dalloc(req.values.size() * sizeof(numb));
                numb* d_kf  = dalloc(k_bytes);
                numb* d_kb  = dalloc(k_bytes);
                numb* d_out = dalloc(sizeof(numb));
                if (!d_win || !d_tr || !d_x0 || !d_xs || !d_val || !d_kf || !d_kb || !d_out)
                    return tfail("cudaMalloc (error history) failed");
                {
                    const std::vector<numb> nanv(n_buf, std::numeric_limits<numb>::quiet_NaN());
                    bool okc = cudaMemcpy(d_tr, nanv.data(), n_buf * sizeof(numb), cudaMemcpyHostToDevice) == cudaSuccess
                            && cudaMemcpy(d_x0, to_numb(req.trace_x0).data(), nx * sizeof(numb), cudaMemcpyHostToDevice) == cudaSuccess
                            && cudaMemcpy(d_xs, to_numb(req.ic_slave).data(), nx * sizeof(numb), cudaMemcpyHostToDevice) == cudaSuccess
                            && cudaMemcpy(d_kf, to_numb(kF_all).data(), k_bytes, cudaMemcpyHostToDevice) == cudaSuccess
                            && cudaMemcpy(d_kb, to_numb(kB_all).data(), k_bytes, cudaMemcpyHostToDevice) == cudaSuccess;
                    if (okc && !req.values.empty())
                        okc = cudaMemcpy(d_val, to_numb(req.values).data(), req.values.size() * sizeof(numb),
                                         cudaMemcpyHostToDevice) == cudaSuccess;
                    if (!okc) return tfail("cudaMemcpy (error history) failed");
                }
                RunSignals sig;
                if (!sig.alloc(err)) return tfail(err);
                struct SigGuard { RunSignals& s; ~SigGuard() { s.release(); } } sig_guard{ sig };
                int* d_cancel_arg   = sig.cancelArg();
                int* d_progress_arg = sig.progressArg();
                auto cancelled_or = [&](const std::string& m) -> FastSyncResult& {
                    if (req.cancel && req.cancel->load()) { res.cancelled = true; tr.error = "Cancelled by user"; res.error = tr.error; return res; }
                    return tfail(m);
                };

                // 1. Окно мастера: LW точек из состояния точки, без транзиента.
                {
                    numb   h_arg = req.h;
                    size_t skip_arg = 0;
                    int    pts_arg = LW;
                    sig.resetTicks();
                    void* a_fill[] = { &d_val, &h_arg, &d_x0, &skip_arg, &pts_arg, &d_win,
                                       &d_cancel_arg, &d_progress_arg };
                    CUresult r = cuLaunchKernel(cached_fs_attr.kernel_fs_fill, 1, 1, 1, 1, 1, 1,
                                                0, nullptr, a_fill, nullptr);
                    if (r != CUDA_SUCCESS) return tfail("cuLaunchKernel(fs trace fill): " + cu_err(r));
                    // Окно — малая доля работы: 5 % бара.
                    if (!wait_with_signals(0, sig, req.cancel, req.progress, 0.0, (double)LW * 20.0, err))
                        return tfail(err);
                    cudaDeviceSynchronize();
                    if (req.cancel && req.cancel->load()) return cancelled_or("");
                }
                // 2. Проходы вперёд-назад с записью ошибки.
                {
                    numb   h_arg = req.h;
                    int    LW_i = LW, cycles_i = req.iter_of_synchr;
                    numb   maxValue_arg = (numb)req.max_value;
                    int    icRandom_i = req.ic_random_offset ? 1 : 0;
                    numb   icEps_arg  = (numb)req.ic_eps;
                    unsigned long long icSeed_arg = req.ic_seed;
                    int    gsWarmup_i = req.gs_warmup;
                    double ticks_total = 1.0;
                    CUresult r;
                    sig.resetTicks();
                    if (rc) {
                        int  one = 1, pre_i = 1, obs_i = req.gn_obs, cell_i = req.trace_point;
                        numb q_arg = (numb)req.rc_q, p0_arg = (numb)req.rc_p0, fd_arg = (numb)req.gn_fd;
                        numb pt_arg = (numb)req.rc_p_turn;
                        void* a_rc[] = {
                            &one, &LW_i, &h_arg, &d_val, &d_win, &pre_i,
                            &d_xs, &icRandom_i, &icEps_arg, &icSeed_arg, &gsWarmup_i, &cycles_i, &obs_i,
                            &q_arg, &p0_arg, &pt_arg, &fd_arg, &maxValue_arg,
                            &d_out, &d_cancel_arg, &d_progress_arg, &cell_i, &d_tr
                        };
                        r = cuLaunchKernel(cached_fs_attr.kernel_rc, 1, 1, 1, 1, 1, 1, 0, nullptr, a_rc, nullptr);
                    } else {
                        unsigned long long cell_arg = (unsigned long long)req.trace_point;
                        void* a_tr[] = {
                            &LW_i, &h_arg, &d_val, &d_kf, &d_kb, &cycles_i, &maxValue_arg, &d_win,
                            &d_xs, &icRandom_i, &icEps_arg, &icSeed_arg, &cell_arg, &gsWarmup_i,
                            &d_tr, &d_cancel_arg, &d_progress_arg
                        };
                        r = cuLaunchKernel(cached_fs_attr.kernel_fs_trace, 1, 1, 1, 1, 1, 1, 0, nullptr, a_tr, nullptr);
                        ticks_total = (double)req.iter_of_synchr;   // тик — цикл синхронизации
                    }
                    if (r != CUDA_SUCCESS) return tfail("cuLaunchKernel(fs trace): " + cu_err(r));
                    if (!wait_with_signals(0, sig, req.cancel, req.progress,
                                           ticks_total * 0.05 / 0.95, ticks_total / 0.95, err))
                        return tfail(err);
                    cudaError_t e = cudaDeviceSynchronize();
                    if (e != cudaSuccess) return tfail(std::string("fs trace: ") + cudaGetErrorString(e));
                    if (req.cancel && req.cancel->load()) return cancelled_or("");
                }
                std::vector<numb> h_tr(n_buf);
                if (cudaMemcpy(h_tr.data(), d_tr, n_buf * sizeof(numb), cudaMemcpyDeviceToHost) != cudaSuccess)
                    return tfail("memcpy error history D2H failed");
                tr.err.assign(h_tr.begin(), h_tr.begin() + (std::ptrdiff_t)n_tr);
                tr.v.clear();
                if (rc) tr.v.assign(h_tr.begin() + (std::ptrdiff_t)n_tr, h_tr.end());
                tr.ok  = true;
                res.ok = true;
                if (req.progress) req.progress->store(1.0f);
                return res;
            }

            const int amountOfNTPoints      = (int)(req.window / req.h);
            const int amountOfCTPoints      = (int)(req.t_max / req.h);
            // size_t + потолок — как в On Grid: (int)(TT/h) при мелком h это UB.
            size_t amountOfPointsForSkip = 0;
            {
                const double skip_d = req.transient_time / req.h;   // h > 0 проверен выше
                if (!std::isfinite(skip_d) || skip_d > 1.0e15)
                    return fail("transient_time / h too large");
                amountOfPointsForSkip = (size_t)skip_d;
            }
            const int nPts                  = amountOfCTPoints / (req.pre_scaller > 0 ? req.pre_scaller : 1);
            if (nPts <= 0) return fail("computed nPts <= 0 (t_max/h/preScaller)");
            // FS-kernel читает timeDomain[idx*preScaller*amountOfX + i*amountOfX + j]
            // где idx ∈ [0..nPts), i ∈ [0..amountOfNTPoints). Поэтому буфер должен
            // вмещать amountOfCTPoints + amountOfNTPoints точек (с padding'ом).
            const int traj_len_pts          = amountOfCTPoints + amountOfNTPoints;

            int amountOfIC_int     = req.amountOfX;
            int amountOfValues_int = (int)req.values.size();

            numb* d_timeDomain = nullptr; numb* d_output = nullptr;
            numb* d_Xs = nullptr;   numb* d_X0 = nullptr;
            numb* d_values = nullptr;
            numb* d_kF = nullptr;   numb* d_kB = nullptr;
            // GN_TRS: банк (свободная траектория модели), его старт, шаги на окно.
            numb* d_bank = nullptr; numb* d_X0b = nullptr; numb* d_work = nullptr;
            int bankLen = 0;
            if (gn) {
                const double bl = req.gn_bank_time / req.h;
                if (!std::isfinite(bl) || bl > 2.0e9) return fail("GN_observer: bank time / h too large");
                bankLen = (int)bl;
                if (amountOfNTPoints < 3)      return fail("GN_observer: window must hold at least 3 points");
                if (bankLen < std::max(req.gn_p, amountOfNTPoints))
                    return fail("GN_observer: bank is shorter than the window");
            }
            RunSignals sig;   // прогресс и отмена в mapped-памяти
            #define FS_CHECK(x, m) do { cudaError_t _e = (x); if (_e != cudaSuccess) { err = std::string(m) + ": " + cudaGetErrorString(_e); goto FS0_FAIL; } } while(0)

            size_t traj_bytes = (size_t)traj_len_pts * (size_t)amountOfIC_int * sizeof(numb);
            size_t out_bytes  = (size_t)nPts * sizeof(numb);
            FS_CHECK(cudaMalloc((void**)&d_timeDomain, traj_bytes), "cudaMalloc d_timeDomain");
            FS_CHECK(cudaMalloc((void**)&d_output,     out_bytes),  "cudaMalloc d_output");
            FS_CHECK(cudaMalloc((void**)&d_Xs,         amountOfIC_int * sizeof(numb)), "cudaMalloc d_Xs");
            FS_CHECK(cudaMalloc((void**)&d_X0,         amountOfIC_int * sizeof(numb)), "cudaMalloc d_X0");
            FS_CHECK(cudaMalloc((void**)&d_values,     amountOfValues_int * sizeof(numb)), "cudaMalloc d_values");
            FS_CHECK(cudaMalloc((void**)&d_kF,         k_bytes), "cudaMalloc d_kF");
            FS_CHECK(cudaMalloc((void**)&d_kB,         k_bytes), "cudaMalloc d_kB");
            if (gn) {
                FS_CHECK(cudaMalloc((void**)&d_bank, (size_t)bankLen * (size_t)amountOfIC_int * sizeof(numb)), "cudaMalloc d_bank");
                FS_CHECK(cudaMalloc((void**)&d_X0b,  amountOfIC_int * sizeof(numb)), "cudaMalloc d_X0b");
                FS_CHECK(cudaMalloc((void**)&d_work, out_bytes), "cudaMalloc d_work");
                FS_CHECK(cudaMemcpy(d_X0b, to_numb(req.gn_bank_ic).data(), amountOfIC_int * sizeof(numb),
                                    cudaMemcpyHostToDevice), "memcpy X0 bank");
            }
            if (!sig.alloc(err)) goto FS0_FAIL;
            // Бар делится между двумя фазами по их доле работы. Заполнение
            // окна идёт в один поток и стоит skip + pts шагов; проходы вперёд-назад
            // идут параллельно по точкам, так что по времени это 2 * iterOfSynchr * pts.
            // Первая версия отдавала весь бар первой фазе — он доходил до 90%
            // и там вставал.
            // Declared without initializers: the FS0_FAIL goto below jumps past them,
            // which MSVC accepts but standard C++ (GCC/Clang) rejects for initialized locals.
            double fsW1; fsW1 = (double)amountOfPointsForSkip + (double)traj_len_pts;
            double fsW2; fsW2 = 2.0 * (double)req.iter_of_synchr * (double)traj_len_pts;
            double fsW; fsW = (fsW1 + fsW2) > 0 ? (fsW1 + fsW2) : 1.0;
            double fsT1; fsT1 = (double)traj_len_pts;                                 // тиков в фазе 1
            double fsT2; fsT2 = (double)nPts * (double)req.iter_of_synchr;       // тиков в фазе 2

            // См. пояснение в grid-ветке: Request хранит их как vector<double>,
            // а буферы — numb, поэтому конверсия обязательна для всех, не
            // только для values.
            FS_CHECK(cudaMemcpy(d_X0,     to_numb(req.ic_master).data(),  amountOfIC_int * sizeof(numb),     cudaMemcpyHostToDevice), "memcpy X0");
            FS_CHECK(cudaMemcpy(d_Xs,     to_numb(req.ic_slave).data(),   amountOfIC_int * sizeof(numb),     cudaMemcpyHostToDevice), "memcpy Xs");
            FS_CHECK(cudaMemcpy(d_values, to_numb(req.values).data(),     amountOfValues_int * sizeof(numb), cudaMemcpyHostToDevice), "memcpy values");
            FS_CHECK(cudaMemcpy(d_kF,     to_numb(kF_all).data(),         k_bytes,                           cudaMemcpyHostToDevice), "memcpy kF");
            FS_CHECK(cudaMemcpy(d_kB,     to_numb(kB_all).data(),         k_bytes,                           cudaMemcpyHostToDevice), "memcpy kB");

            // Шаг 1: fillFSMasterTrajectory — single-thread, заливает d_timeDomain
            // полным X[] на каждом шаге (через FS device function с K=0).
            if (req.progress) req.progress->store(0.05f);
            {
                numb  h_arg     = req.h;
                size_t  skip_arg  = amountOfPointsForSkip;
                int     pts_arg   = traj_len_pts;
                int* d_cancel_arg   = sig.cancelArg();
                int* d_progress_arg = sig.progressArg();
                sig.resetTicks();
                void* args_fill[] = {
                    &d_values, &h_arg, &d_X0, &skip_arg, &pts_arg, &d_timeDomain,
                    &d_cancel_arg, &d_progress_arg
                };
                CUresult r = cuLaunchKernel(cached_fs_attr.kernel_fs_fill,
                                            1, 1, 1, 1, 1, 1,
                                            0, nullptr, args_fill, nullptr);
                if (r != CUDA_SUCCESS) { err = "cuLaunchKernel(fs_attr fill): " + cu_err(r); goto FS0_FAIL; }
                // Заполнение окна мастера идёт в один поток и занимает
                // основную часть прогона, поэтому отдаём ему весь бар.
                if (!wait_with_signals(0, sig, req.cancel, req.progress,
                                       0.0, fsT1 * fsW / (fsW1 > 0 ? fsW1 : 1.0), err)) goto FS0_FAIL;
                cudaDeviceSynchronize();
            }

            // Шаг 2: calculateDiscreteModelforFastSynchroCUDA — nPts threads, читает
            // timeDomain, пишет d_output[idx] = ошибка синхронизации на точке idx.
            // GN_TRS вместо него: банк (тот же fill-ядро из старта банка), затем
            // gnTrsAttrCUDA на nPts потоков.
            if (gn) {
                const float pNow = req.progress ? req.progress->load() : 0.0f;
                {
                    numb   h_arg    = req.h;
                    size_t skip_arg = amountOfPointsForSkip;
                    int    pts_arg  = bankLen;
                    int* d_cancel_arg   = sig.cancelArg();
                    int* d_progress_arg = sig.progressArg();
                    sig.resetTicks();
                    void* args_bank[] = {
                        &d_values, &h_arg, &d_X0b, &skip_arg, &pts_arg, &d_bank,
                        &d_cancel_arg, &d_progress_arg
                    };
                    CUresult r = cuLaunchKernel(cached_fs_attr.kernel_fs_fill, 1, 1, 1, 1, 1, 1,
                                                0, nullptr, args_bank, nullptr);
                    if (r != CUDA_SUCCESS) { err = "cuLaunchKernel(GN bank fill): " + cu_err(r); goto FS0_FAIL; }
                    // Бар: [pNow, pNow + 0.3 (1 − pNow)] — банк, остаток — GN.
                    const double span  = 0.3 * (1.0 - pNow);
                    const double total = (double)bankLen / (span > 0 ? span : 1.0);
                    if (!wait_with_signals(0, sig, req.cancel, req.progress, pNow * total, total, err)) goto FS0_FAIL;
                    cudaDeviceSynchronize();
                }
                {
                    const float p1 = req.progress ? req.progress->load() : 0.0f;
                    int    nPts_int = nPts, LW_i = amountOfNTPoints, pre_i = req.pre_scaller;
                    numb   h_arg = req.h;
                    int    bankLen_i = bankLen, obs_i = req.gn_obs, p_i = req.gn_p;
                    int    k_i = req.gn_k, it_i = req.gn_iters;
                    numb   fd_arg = (numb)req.gn_fd, maxValue_arg = req.max_value;
                    int* d_cancel_arg   = sig.cancelArg();
                    int* d_progress_arg = sig.progressArg();
                    sig.resetTicks();
                    void* args_gn[] = {
                        &nPts_int, &LW_i, &h_arg, &d_values, &d_timeDomain, &pre_i,
                        &d_bank, &bankLen_i, &obs_i, &p_i, &k_i, &it_i, &fd_arg, &maxValue_arg,
                        &d_output, &d_work, &d_cancel_arg, &d_progress_arg
                    };
                    int blockSize = launch_block_size(0);
                    int gridSize  = (nPts + blockSize - 1) / blockSize;
                    CUresult r = cuLaunchKernel(cached_fs_attr.kernel_gn, gridSize, 1, 1, blockSize, 1, 1,
                                                0, nullptr, args_gn, nullptr);
                    if (r != CUDA_SUCCESS) { err = "cuLaunchKernel(GN_observer): " + cu_err(r); goto FS0_FAIL; }
                    const double span  = 1.0 - p1;
                    const double total = (double)nPts / (span > 0 ? span : 1.0);
                    if (!wait_with_signals(0, sig, req.cancel, req.progress, p1 * total, total, err)) goto FS0_FAIL;
                    cudaDeviceSynchronize();
                }
            }
            else if (rc) {
                // TRS_Riccati: rcTrsAttrCUDA на nPts потоков (окна — тот же timeDomain).
                const float p1 = req.progress ? req.progress->load() : 0.0f;
                int    nPts_int = nPts, LW_i = amountOfNTPoints, pre_i = req.pre_scaller;
                numb   h_arg = req.h;
                int    icRandom_i = req.ic_random_offset ? 1 : 0;
                numb   icEps_arg  = (numb)req.ic_eps;
                unsigned long long icSeed_arg = req.ic_seed;
                int    gsWarmup_i = req.gs_warmup, cycles_i = req.iter_of_synchr, obs_i = req.gn_obs;
                numb   q_arg = (numb)req.rc_q, p0_arg = (numb)req.rc_p0, fd_arg = (numb)req.gn_fd;
                numb   pt_arg = (numb)req.rc_p_turn;
                numb   maxValue_arg = req.max_value;
                int* d_cancel_arg   = sig.cancelArg();
                int* d_progress_arg = sig.progressArg();
                int   cellBase_i = 0;
                numb* d_trace_arg = nullptr;
                sig.resetTicks();
                void* args_rc[] = {
                    &nPts_int, &LW_i, &h_arg, &d_values, &d_timeDomain, &pre_i,
                    &d_Xs, &icRandom_i, &icEps_arg, &icSeed_arg, &gsWarmup_i, &cycles_i, &obs_i,
                    &q_arg, &p0_arg, &pt_arg, &fd_arg, &maxValue_arg,
                    &d_output, &d_cancel_arg, &d_progress_arg, &cellBase_i, &d_trace_arg
                };
                int blockSize = launch_block_size(0);
                int gridSize  = (nPts + blockSize - 1) / blockSize;
                CUresult r = cuLaunchKernel(cached_fs_attr.kernel_rc, gridSize, 1, 1, blockSize, 1, 1,
                                            0, nullptr, args_rc, nullptr);
                if (r != CUDA_SUCCESS) { err = "cuLaunchKernel(TRS_Riccati): " + cu_err(r); goto FS0_FAIL; }
                const double span  = 1.0 - p1;
                const double total = (double)nPts / (span > 0 ? span : 1.0);
                if (!wait_with_signals(0, sig, req.cancel, req.progress, p1 * total, total, err)) goto FS0_FAIL;
                cudaDeviceSynchronize();
            }
            else {
                int    nPts_int           = nPts;
                int    nPtsLimiter_int    = nPts;
                int    amountOfNTPoints_i = amountOfNTPoints;
                numb h_arg              = req.h;
                int    iterOfSynchr_i     = req.iter_of_synchr;
                int    preScaller_i       = req.pre_scaller;
                numb maxValue_arg       = req.max_value;
                int    amountOfValues_i   = amountOfValues_int;
                // d_Xs остаётся заполненным и в random-режиме: ядро просто не
                // читает его, когда ic_random_offset взведён.
                int    icRandom_i         = req.ic_random_offset ? 1 : 0;
                numb   icEps_arg          = (numb)req.ic_eps;
                unsigned long long icSeed_arg = req.ic_seed;
                int    gsWarmup_i         = req.gs_warmup;

                int* d_cancel_arg   = sig.cancelArg();
                int* d_progress_arg = sig.progressArg();
                void* args_fs[] = {
                    &nPts_int, &nPtsLimiter_int, &amountOfNTPoints_i, &h_arg,
                    &d_Xs, &amountOfIC_int,
                    &d_values, &d_kF, &d_kB,
                    &iterOfSynchr_i, &amountOfValues_i, &amountOfNTPoints_i,
                    &maxValue_arg,
                    &d_timeDomain, &d_output, &preScaller_i,
                    &icRandom_i, &icEps_arg, &icSeed_arg, &gsWarmup_i,
                    &d_cancel_arg, &d_progress_arg
                };
                int blockSize = launch_block_size(0);   // fs_attr без динамической shared
                int gridSize  = (nPts + blockSize - 1) / blockSize;
                CUresult r = cuLaunchKernel(cached_fs_attr.kernel_fs_traj,
                                            gridSize, 1, 1, blockSize, 1, 1,
                                            0, nullptr, args_fs, nullptr);
                if (r != CUDA_SUCCESS) { err = "cuLaunchKernel(fs_attr): " + cu_err(r); goto FS0_FAIL; }
                sig.resetTicks();
                if (!wait_with_signals(0, sig, req.cancel, req.progress,
                                       fsT2 * fsW1 / (fsW2 > 0 ? fsW2 : 1.0),
                                       fsT2 * fsW  / (fsW2 > 0 ? fsW2 : 1.0), err)) goto FS0_FAIL;
                cudaDeviceSynchronize();
            }   // !gn
            if (req.progress) req.progress->store(1.0f);

            // Шаг 3: D2H — trajectory + errors. timeDomain хранит RAW точки
            // (без decimator'а); для визуализации выбираем точки с шагом preScaller.
            {
                std::vector<numb> h_traj((size_t)traj_len_pts * (size_t)amountOfIC_int);
                FS_CHECK(cudaMemcpy(h_traj.data(), d_timeDomain, traj_bytes, cudaMemcpyDeviceToHost), "memcpy traj D2H");

                std::vector<numb> h_out(nPts);
                FS_CHECK(cudaMemcpy(h_out.data(), d_output, out_bytes, cudaMemcpyDeviceToHost), "memcpy out D2H");

                // Сохраняем полную (decimated) траекторию — все каналы. GUI
                // выберет axis_x_var / axis_y_var при отрисовке (re-render
                // при смене combo'ов без повторного Run).
                res.traj_full.resize((size_t)nPts * (size_t)amountOfIC_int);
                for (int i = 0; i < nPts; ++i) {
                    size_t row = (size_t)i * (size_t)req.pre_scaller;
                    if (row >= (size_t)traj_len_pts) row = (size_t)traj_len_pts - 1;
                    for (int j = 0; j < amountOfIC_int; ++j)
                        res.traj_full[(size_t)i * amountOfIC_int + j]
                            = h_traj[row * (size_t)amountOfIC_int + j];
                }
                res.sync_error.assign(h_out.begin(), h_out.end());   // numb -> double
                if (gn) {
                    std::vector<numb> h_work(nPts);
                    FS_CHECK(cudaMemcpy(h_work.data(), d_work, out_bytes, cudaMemcpyDeviceToHost), "memcpy GN work D2H");
                    res.gn_work.assign(h_work.begin(), h_work.end());
                }
                res.n_pts_traj    = nPts;
                res.amountOfX_traj = amountOfIC_int;
            }

            // min/max sync_error для autoscale.
            {
                double vmin = std::numeric_limits<double>::infinity();
                double vmax = -std::numeric_limits<double>::infinity();
                for (double v : res.sync_error) {
                    if (!std::isfinite(v)) continue;
                    if (v < vmin) vmin = v;
                    if (v > vmax) vmax = v;
                }
                res.min_val = std::isfinite(vmin) ? vmin : 0.0;
                res.max_val = std::isfinite(vmax) ? vmax : 0.0;
            }

            cudaFree(d_timeDomain); cudaFree(d_output);
            cudaFree(d_Xs); cudaFree(d_X0);
            cudaFree(d_values); cudaFree(d_kF); cudaFree(d_kB);
            if (d_bank) cudaFree(d_bank);
            if (d_X0b)  cudaFree(d_X0b);
            if (d_work) cudaFree(d_work);
            #undef FS_CHECK

            // CSV (On Attractor): delegate to data_export so engine and the
            // GUI right-click export produce byte-identical files.
            if (!req.csv_output_path.empty()) {
                std::ofstream cfg(req.csv_output_path + "_config.csv");
                if (cfg.is_open()) {
                    cfg << std::setprecision(set_precision);
                    data_export::write_fastsync_config(cfg, res.snapshot);
                }
                std::ofstream csv(req.csv_output_path);
                if (csv.is_open()) {
                    csv << std::setprecision(set_precision);
                    data_export::write_fastsync_attractor(csv, res, req.var_names);
                }
            }

            res.ok = true;
            return res;
            FS0_FAIL:
            sig.release();
                if (d_timeDomain) cudaFree(d_timeDomain);
                if (d_output)     cudaFree(d_output);
                if (d_Xs)         cudaFree(d_Xs);
                if (d_X0)         cudaFree(d_X0);
                if (d_values)     cudaFree(d_values);
                if (d_kF)         cudaFree(d_kF);
                if (d_kB)         cudaFree(d_kB);
                if (d_bank)       cudaFree(d_bank);
                if (d_X0b)        cudaFree(d_X0b);
                if (d_work)       cudaFree(d_work);
            return fail(err);
        }
        else {
            // On Grid
            if (req.n_pts <= 0)         return fail("n_pts must be > 0");
            if (req.axis_x_var < 0 || req.axis_x_var >= req.amountOfX) return fail("axis_x_var out of range");
            if (req.axis_y_var < 0 || req.axis_y_var >= req.amountOfX) return fail("axis_y_var out of range");
            if (req.axis_x_var == req.axis_y_var) return fail("axis_x_var == axis_y_var");
            if (req.transient_time < 0)        return fail("transient_time must be >= 0");
            if (req.transient_time_slave < 0)  return fail("transient_time_slave must be >= 0");

            std::vector<const char*> exprs = { "calculateDiscreteModelICCforFastSynchro" };
            if (!compile_fs_module(src_template_fs_grid, ":fs_grid", req.amountOfX, req.krs_body,
                                   req.type_of_synch, req.error_estim, req.fs_error_trs,
                                   anderson_m > 0, req.pid,
                                   exprs, pool_fs_grid, cached_fs_grid, err)) return fail(err);
            if (anderson_m > 0 && !set_fs_anderson_params(cached_fs_grid.module, anderson_m,
                                                          req.anderson_beta, req.anderson_tau, err)) return fail(err);
            if (!set_fs_err_var(cached_fs_grid.module, err_var, err)) return fail(err);
            if (!set_fs_cpl_obs(cached_fs_grid.module, cpl_obs, err)) return fail(err);

            // Non-const: их адреса попадают в void*[] для cuLaunchKernel.
            int amountOfPointsInBlock = (int)(req.window / req.h / req.pre_scaller);
            if (amountOfPointsInBlock <= 0) return fail("computed amountOfPointsInBlock <= 0");

            // Transient (TT) — число шагов интегрирования на досадку, отдельно для master и для
            // slave. Уходят в grid-ядро, которое досаживает каждую систему per-cell после
            // grid-override (свипуемая сторона — из затравки своей ячейки, фиксированная — из одной
            // точки). size_t, а не int: TT/h легко перерастает 2^31 (TT=1e5 при h=1e-5 даёт 1e10) —
            // на int это UB, на практике мусор или отрицательное, и транзиент молча пропадал.
            // h > 0 уже проверен выше.
            auto skip_steps = [&](double tt, const char* what, size_t& out) -> bool {
                out = 0;
                if (tt <= 0.0) return true;
                const double skip_d = tt / req.h;
                if (!std::isfinite(skip_d) || skip_d > 1.0e15) {
                    err = std::string(what) + " / h too large";
                    return false;
                }
                out = (size_t)skip_d;
                return true;
            };
            size_t amountOfPointsForSkipMaster = 0;
            size_t amountOfPointsForSkipSlave  = 0;
            if (!skip_steps(req.transient_time,       "transient_time (master)", amountOfPointsForSkipMaster)) return fail(err);
            if (!skip_steps(req.transient_time_slave, "transient_time (slave)",  amountOfPointsForSkipSlave))  return fail(err);
            const size_t total_cells = (size_t)req.n_pts * (size_t)req.n_pts;
            int amountOfIC_int     = req.amountOfX;
            int amountOfValues_int = (int)req.values.size();

            // Memory budget — per-cell trajectory buffer = sizeOfBlock * amountOfX * sizeof(numb).
            size_t freeMemory = 0;
            if (!gpu_free_budget(0.5, freeMemory)) return fail("cudaMemGetInfo failed");
            size_t perCellBytes = (size_t)amountOfPointsInBlock * (size_t)amountOfIC_int * sizeof(numb);
            if (perCellBytes == 0) perCellBytes = sizeof(numb);
            size_t nPtsLimiter = freeMemory / perCellBytes;
            if (nPtsLimiter == 0) nPtsLimiter = 32;
            if (nPtsLimiter > total_cells) nPtsLimiter = total_cells;
            RunSignals sig;   // прогресс и отмена в mapped-памяти
            const size_t originalNPtsLimiter = nPtsLimiter;

            numb* d_data    = nullptr; numb* d_ranges = nullptr;
            int*    d_idx_mv  = nullptr; numb* d_ic_m   = nullptr; numb* d_ic_s = nullptr;
            numb* d_values  = nullptr; numb* d_kF     = nullptr; numb* d_kB   = nullptr;
            int*    d_helpful = nullptr; numb* d_fs_err = nullptr;

            #define FS_GCHECK(x, m) do { cudaError_t _e = (x); if (_e != cudaSuccess) { err = std::string(m) + ": " + cudaGetErrorString(_e); goto FS1_FAIL; } } while(0)

            FS_GCHECK(cudaMalloc((void**)&d_data,    (size_t)nPtsLimiter * perCellBytes), "cudaMalloc d_data");
            FS_GCHECK(cudaMalloc((void**)&d_ranges,  4 * sizeof(numb)),                  "cudaMalloc d_ranges");
            FS_GCHECK(cudaMalloc((void**)&d_idx_mv,  2 * sizeof(int)),                     "cudaMalloc d_idx_mv");
            FS_GCHECK(cudaMalloc((void**)&d_ic_m,    amountOfIC_int * sizeof(numb)),     "cudaMalloc d_ic_m");
            FS_GCHECK(cudaMalloc((void**)&d_ic_s,    amountOfIC_int * sizeof(numb)),     "cudaMalloc d_ic_s");
            FS_GCHECK(cudaMalloc((void**)&d_values,  amountOfValues_int * sizeof(numb)), "cudaMalloc d_values");
            FS_GCHECK(cudaMalloc((void**)&d_kF,      k_bytes),                           "cudaMalloc d_kF");
            FS_GCHECK(cudaMalloc((void**)&d_kB,      k_bytes),                           "cudaMalloc d_kB");
            FS_GCHECK(cudaMalloc((void**)&d_helpful, nPtsLimiter * sizeof(int)),           "cudaMalloc d_helpful");
            FS_GCHECK(cudaMalloc((void**)&d_fs_err,  total_cells * sizeof(numb)),         "cudaMalloc d_fs_err");
            // Тики ставит цикл заполнения окна мастера — это amountOfPointsInBlock
            // шагов на ячейку; проходы вперёд-назад после него не тикают, поэтому
            // бар доходит до ста на хвосте чанка и ждёт там.
            if (!sig.alloc(err)) goto FS1_FAIL;
            int progressStride; progressStride = progress_stride_for((size_t)amountOfPointsInBlock);
            double ticksPerCell; ticksPerCell = (double)((size_t)amountOfPointsInBlock / (size_t)progressStride);
            double ticksTotal; ticksTotal = (double)total_cells * ticksPerCell;

            {
                numb   ranges_arr[4] = { (numb)req.axis_x_lo, (numb)req.axis_x_hi, (numb)req.axis_y_lo, (numb)req.axis_y_hi };
                int    idx_mv_arr[2] = { req.axis_x_var, req.axis_y_var };
                FS_GCHECK(cudaMemcpy(d_ranges, ranges_arr, 4 * sizeof(numb),  cudaMemcpyHostToDevice), "memcpy ranges");
                FS_GCHECK(cudaMemcpy(d_idx_mv, idx_mv_arr, 2 * sizeof(int),     cudaMemcpyHostToDevice), "memcpy idx_mv");
                // Все четыре — vector<double> в Request, а буферы типа numb:
                // без to_numb при numb=float копировались бы половинки double.
                // values рядом уже конвертировался, остальные — нет.
                FS_GCHECK(cudaMemcpy(d_ic_m,   to_numb(req.ic_master).data(),  amountOfIC_int * sizeof(numb),     cudaMemcpyHostToDevice), "memcpy ic_m");
                FS_GCHECK(cudaMemcpy(d_ic_s,   to_numb(req.ic_slave).data(),   amountOfIC_int * sizeof(numb),     cudaMemcpyHostToDevice), "memcpy ic_s");
                FS_GCHECK(cudaMemcpy(d_values, to_numb(req.values).data(),     amountOfValues_int * sizeof(numb), cudaMemcpyHostToDevice), "memcpy values");
                FS_GCHECK(cudaMemcpy(d_kF,     to_numb(kF_all).data(),         k_bytes,                           cudaMemcpyHostToDevice), "memcpy kF");
                FS_GCHECK(cudaMemcpy(d_kB,     to_numb(kB_all).data(),         k_bytes,                           cudaMemcpyHostToDevice), "memcpy kB");
            }

            // Transient выполняется внутри grid-ядра, per-cell и своим временем для каждой системы
            // (см. amountOfPointsForSkip* выше и комментарий в
            // calculateDiscreteModelICCforFastSynchro). Раньше здесь стоял однопоточный пре-пасс
            // fillFSTransientIC с ОДНИМ TT на обоих и только для нефиксируемой IC: свипуемая сторона
            // стартовала сырой, а прогон в один поток на длинных TT ловил TDR.

            size_t amountOfIteration; amountOfIteration = (total_cells + nPtsLimiter - 1) / nPtsLimiter;
            for (size_t i = 0; i < amountOfIteration; ++i) {
                size_t cur_limiter = nPtsLimiter;
                if (i == amountOfIteration - 1) cur_limiter = total_cells - originalNPtsLimiter * i;

                int    nPts_arg                  = req.n_pts;
                int    nPtsLimiter_int           = (int)cur_limiter;
                // sizeOfBlock — РАЗМЕР per-thread слота в `data` (в numb-элементах).
                // loopCalculateDiscreteModelForFastSynchro_2 индексирует
                // data[idx*sizeOfBlock + i*amountOfX + j] → нужно вместить
                // amountOfIterations кадров по amountOfX компонент каждый.
                int    sizeOfBlock_int           = amountOfPointsInBlock * amountOfIC_int;
                int    amountOfCalculatedPoints  = (int)(i * originalNPtsLimiter);
                int    dimension_arg             = 2;
                numb h_arg                     = req.h;
                int    amountOfIterations_int    = amountOfPointsInBlock;
                int    preScaller_int            = req.pre_scaller;
                numb maxValue_arg              = req.max_value;
                int    iterOfSynchr_int          = req.iter_of_synchr;
                numb* d_fs_err_chunk           = d_fs_err + i * originalNPtsLimiter;
                int    swap_role_int             = req.grid_swap_master_slave ? 1 : 0;
                size_t skip_master_arg           = amountOfPointsForSkipMaster;
                size_t skip_slave_arg            = amountOfPointsForSkipSlave;
                int    icRandom_int              = req.ic_random_offset ? 1 : 0;
                numb   icEps_arg                 = (numb)req.ic_eps;
                unsigned long long icSeed_arg    = req.ic_seed;
                int    gsWarmup_int              = req.gs_warmup;

                int*   d_cancel_arg       = sig.cancelArg();
                int*   d_progress_arg     = sig.progressArg();
                int    progressStride_arg = progressStride;
                sig.resetTicks();
                void* args_grid[] = {
                    &nPts_arg, &nPtsLimiter_int, &sizeOfBlock_int, &amountOfCalculatedPoints,
                    &dimension_arg, &d_ranges, &h_arg, &d_idx_mv,
                    &d_ic_m, &d_ic_s, &amountOfIC_int,
                    &d_values, &amountOfValues_int,
                    &amountOfIterations_int, &preScaller_int, &maxValue_arg, &iterOfSynchr_int,
                    &d_kF, &d_kB,
                    &d_data, &d_helpful, &d_fs_err_chunk,
                    &swap_role_int, &skip_master_arg, &skip_slave_arg,
                    &icRandom_int, &icEps_arg, &icSeed_arg, &gsWarmup_int
                    ,&d_cancel_arg, &d_progress_arg, &progressStride_arg
                };
                int blockSize = launch_block_size((size_t)(amountOfIC_int + amountOfValues_int) * sizeof(numb));
                int gridSize  = (int)((cur_limiter + blockSize - 1) / blockSize);
                // Shared memory: kernel объявляет `extern __shared__ numb s[]` и кладёт туда
                // localX[amountOfIC] + localValues[amountOfValues] на поток, т.е. blockSize × (IC +
                // values) × 8 байт. Без правильного размера — OOB в shared, illegal memory access и
                // повреждённый (sticky) CUDA-контекст.
                unsigned int shared_grid = (unsigned int)((amountOfIC_int + amountOfValues_int)
                                                          * sizeof(numb) * blockSize);
                CUresult r = cuLaunchKernel(cached_fs_grid.kernel_fs_grid,
                                            gridSize, 1, 1, blockSize, 1, 1,
                                            shared_grid, nullptr, args_grid, nullptr);
                if (r != CUDA_SUCCESS) { err = "cuLaunchKernel(fs_grid): " + cu_err(r); goto FS1_FAIL; }
                if (!wait_with_signals(0, sig, req.cancel, req.progress,
                                       (double)(originalNPtsLimiter * i) * ticksPerCell,
                                       ticksTotal, err)) goto FS1_FAIL;
                cudaDeviceSynchronize();

                // Диверг-флаги чанка: ядро пишет -1 в разлетевшиеся ячейки и 0
                // в остальные, так что буфер определён целиком и читать его
                // безопасно без предварительного обнуления.
                {
                    std::vector<int> h_flags(cur_limiter);
                    if (cudaMemcpy(h_flags.data(), d_helpful, cur_limiter * sizeof(int),
                                   cudaMemcpyDeviceToHost) == cudaSuccess) {
                        for (int f : h_flags) if (f == -1) ++res.diverged_cells;
                    }
                }

                if (req.cancel && req.cancel->load()) { res.cancelled = true; goto FS1_CLEANUP; }
            }

            {
                std::vector<numb> h_out(total_cells);
                FS_GCHECK(cudaMemcpy(h_out.data(), d_fs_err, total_cells * sizeof(numb), cudaMemcpyDeviceToHost), "memcpy fs_err D2H");
                res.heatmap.assign(h_out.begin(), h_out.end());      // numb -> double
                res.n_pts_grid = req.n_pts;
                res.total_cells = (int)total_cells;
                res.axis_x_lo = req.axis_x_lo; res.axis_x_hi = req.axis_x_hi;
                res.axis_y_lo = req.axis_y_lo; res.axis_y_hi = req.axis_y_hi;
                res.axis_x_var = req.axis_x_var; res.axis_y_var = req.axis_y_var;

                double vmin = std::numeric_limits<double>::infinity();
                double vmax = -std::numeric_limits<double>::infinity();
                for (double v : res.heatmap) {
                    if (!std::isfinite(v)) continue;
                    if (v < vmin) vmin = v;
                    if (v > vmax) vmax = v;
                }
                res.min_val = std::isfinite(vmin) ? vmin : 0.0;
                res.max_val = std::isfinite(vmax) ? vmax : 0.0;

                // CSV (On Grid): delegate to data_export so engine and the
                // GUI right-click export share the same writer (and stay
                // byte-identical). Layout: 2-line ranges header + n×n grid.
                if (!req.csv_output_path.empty()) {
                    std::ofstream cfg(req.csv_output_path + "_config.csv");
                    if (cfg.is_open()) {
                        cfg << std::setprecision(set_precision);
                        data_export::write_fastsync_config(cfg, res.snapshot);
                    }
                    std::ofstream csv(req.csv_output_path);
                    if (csv.is_open()) {
                        csv << std::setprecision(set_precision);
                        data_export::write_fastsync_grid(csv, res,
                            req.axis_x_lo, req.axis_x_hi,
                            req.axis_y_lo, req.axis_y_hi);
                    }
                }
            }

            FS1_CLEANUP:
            sig.release();
            cudaFree(d_data); cudaFree(d_ranges); cudaFree(d_idx_mv);
            cudaFree(d_ic_m); cudaFree(d_ic_s); cudaFree(d_values);
            cudaFree(d_kF); cudaFree(d_kB); cudaFree(d_helpful); cudaFree(d_fs_err);
            #undef FS_GCHECK
            if (!res.cancelled) res.ok = true;
            return res;

            FS1_FAIL:
            sig.release();
            if (d_data)    cudaFree(d_data);
            if (d_ranges)  cudaFree(d_ranges);
            if (d_idx_mv)  cudaFree(d_idx_mv);
            if (d_ic_m)    cudaFree(d_ic_m);
            if (d_ic_s)    cudaFree(d_ic_s);
            if (d_values)  cudaFree(d_values);
            if (d_kF)      cudaFree(d_kF);
            if (d_kB)      cudaFree(d_kB);
            if (d_helpful) cudaFree(d_helpful);
            if (d_fs_err)  cudaFree(d_fs_err);
            return fail(err);
        }
    }
