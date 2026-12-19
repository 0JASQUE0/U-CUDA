# cuda agent rules

Use [README.md](README.md) for module entry points; consult [ARCHITECTURE.md](../../ARCHITECTURE.md) only for boundary or ownership changes.

- Keep NVCC and NVRTC algorithm sources synchronized through `PackRuntime.cmake`.
- Preserve kernel argument order, precision, operation order, and FMA settings.
- Include every code-affecting option in module cache keys.
- Check every CUDA/driver/NVRTC result and keep cancellation/progress cooperative.
- Do not include UI, plotting, or application headers.
- Every public `ParametricEngine::run_*` starts with `UCUDA_RUN_TURN`; prewarm must not take the turn. CUDA handles (`RunSignals`, modules, device buffers, NVRTC programs) are owned by RAII objects.
- Lyapunov initial directions are seeded by the global point index, so results do not depend on the GPU batch size (`UCUDA_LYAP_BATCH_LIMIT` caps the batch in tests). Validate every exponent that is decoded (finite, not the 999/-999 sentinels) and only the physical ones for DAE.

Validation: build Release; run `adaptive_gpu` and `gpu_smoke` on a real GPU with a clean runtime kernel package.
