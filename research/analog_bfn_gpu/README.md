# Синхронизация Лоренца по одной наблюдаемой: ПИД, BFN_vecK, TRS_Riccati

Отчёт «Риккати против ПИД»: `report/report.docx` (исходник `report/report.md`, сборка `report/build_docx.py`).

- `obs_map.cu` — CUDA-прототип (nvcc): карты сходимости EKF / постоянный K / TRS на окне 0.15; данные `m*.csv`, `t*.csv`, картинки `plot_map.py`, `plot_cmp.py`.
- `fs_report_probe.cpp` — пробник на движке U-CUDA (`ParametricEngine::run_fastsync`):
  - `opt M O evals seed` — подбор параметров по доле окон с малым ρ (оценщик 7);
  - `map M O out.csv params...` — карта на 50 000 окнах: оценщик 2 и оценщик 7.
  - M: 0 — ПИД, 2 — vecK, 3 — Риккати; O: наблюдаемая 0..2. Переменные окружения:
    `FS_WINDOW` (окно, 0.15), `FS_CYCLES` (циклы, 100), `PROBE_START` (старт поиска).
- `report/opt_*.log`, `report/w1/opt_*.log` — журналы подбора; `map_*.csv` — карты (x, y, z, e2, rho7);
  `report/w1/` — окно 1, 20 циклов. `mapmul_*` — отброшенный вариант vecK с K ∝ x.

Сборка пробника: временно добавить в `tests/CMakeLists.txt`

```cmake
add_executable(fs_report_probe ${PROJECT_SOURCE_DIR}/research/analog_bfn_gpu/fs_report_probe.cpp)
target_link_libraries(fs_report_probe PRIVATE ucuda::cuda ucuda::platform CUDA::cuda_driver)
ucuda_runtime(fs_report_probe)
```

и собрать цель `fs_report_probe` в каталоге CMake-тестов.

Картинки: `python report/plot_report.py report 100`, `python report/plot_report.py report/w1 20`, `python report/plot_q.py`.
