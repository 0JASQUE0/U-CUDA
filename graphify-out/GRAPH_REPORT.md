# Graph Report - U-CUDA  (2026-12-08)

## Corpus Check
- Large corpus: 438 files · ~831,834 words. Semantic extraction will be expensive (many Claude tokens). Consider running on a subfolder.

## Summary
- 11709 nodes · 25619 edges · 404 communities (382 shown, 22 thin omitted)
- Extraction: 83% EXTRACTED · 17% INFERRED · 0% AMBIGUOUS · INFERRED: 4305 edges (avg confidence: 0.85)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- application: AppModel
- resources: ucuda_adaptive.cuh
- plotting: PlotRenderer
- cuda: numb
- ui: plot_widgets.cpp
- ui: item_w
- application: SystemEditor
- domain: SystemRecord
- ?: gui_common.h
- resources: ucuda_hp.h
- resources: UcudaBdfCore
- resources: neural.template.cu
- application: app_broadcast.cpp
- plotting: Plot2DView
- ui: readable_text
- cuda: fail
- analysis: neural_session.cpp
- domain: NeuralConfig
- domain: NeuralRequest
- domain: NeuralOutcome
- equations: adaptive_codegen.cpp
- cuda: ParametricEngine::Impl
- cuda: engine_runtime.cpp
- domain: BifurcationDiagramConfig
- plotting: HeatmapView
- storage: data_export.cpp
- domain: OrderConfig
- tests: codegen.hpp
- plotting: plot_legend.cpp
- ui: tree_tab.cpp
- domain: map
- domain: CustomTabSharedConfig
- ui: gui_plot.h
- plotting: plot_axis.cpp
- desktop: ui_test_script.cpp
- cuda: KrsCpuStep
- analysis: BasinsAnalysisSession
- domain: adaptive_settings.h
- resources: cudaLibrary.cuh
- ui: draw_gui
- analysis: CustomScheme
- domain: FastSyncConfig
- numerics: krs_cpu.cpp
- analysis: TreeSession
- domain: LSCurveConfig
- domain: PhaseAnalysisState
- storage: AppConfig
- application: AppSettings
- resources: PeakStreamNU
- tests: neural_classifier_test.cpp
- tests: artifacts.h
- domain: BasinsConfig
- cuda: isinf
- domain: configCUDA.h
- equations: codegen_scheme
- equations: Parser
- cuda: EngineModuleCache
- equations: System
- domain: BasinsAnalysisState
- equations: PN
- cuda: engine_impl.h
- domain: Dft1DConfig
- domain: LLECurveConfig
- numerics: neural_readout.h
- analysis: tree_session.cpp
- domain: SignalMetricsConfig
- cuda: NvrtcEngine
- domain: NeuralState
- numerics: string
- resources: MetricsAccum
- domain: TreeNodeKind
- domain: NeuralTask
- numerics: SystemEvaluator
- ui: widgets.cpp
- resources: NeuralSpikeArgs
- plotting: Plot2DView::render
- domain: NeuralTaskResult
- numerics: Builder
- domain: Projection
- ui: field_names.cpp
- tools: gen_lorenz_reference.py
- equations: SystemEvaluator::Impl
- domain: AdaptiveRequest
- domain: FastSyncRequest
- numerics: IntScheme
- ?: TEST
- analysis: custom_session.cpp
- domain: NeuralResult
- storage: session_json.cpp
- domain: NeuralSource
- numerics: circuit_synth.cpp
- application: app_queues.cpp
- domain: PerfResult
- ui: draw_projection_windows
- domain: OrderPlotWindow
- cuda: EngineSources
- ui: tree_tab_windows.cpp
- equations: sysparse.hpp
- storage: system_library.cpp
- domain: PerfRequest
- cuda: PhaseAdaptiveRequest
- domain: FastSyncSnapshot
- tests: dae_test.cpp
- resources: NeuralStepArgs
- desktop: app_main.cpp
- domain: SignalMetricsRequest
- cuda: parametric_engine.cpp
- equations: Scheme
- analysis: PhaseRunInputs
- domain: AnalysisResult
- tests: spice_test.cpp
- plotting: plot_renderer.cpp
- plotting: Plot3DView
- storage: OrderSnapshot
- desktop: Sweep
- analysis: neural_results_test.cpp
- analysis: OrderAnalysisSession
- ui: order.cpp
- cuda: PeakStream
- domain: Bifurcation2DRequest
- domain: string
- storage: JP
- analysis: basins_session.cpp
- domain: NeuralProjection
- application: dae_ir.h
- domain: CircuitGraph
- analysis: SignalMetricsAnalysisSession
- domain: StabilityRequest
- domain: NetworkConfig
- domain: Metrics
- tests: compare
- cuda: AdaptiveStats
- application: TrajTimeEstimator
- cuda: RunSignals
- domain: LLE2DRequest
- ui: ParametricPlotWindow
- domain: CustomState
- domain: BasinsRequest
- domain: Dft1DRequest
- tests: neural_cuba_test.cpp
- domain: ErrTimeRequest
- domain: LS2DRequest
- domain: MnaLayout
- ?: kicad_import.cpp
- domain: num_parse.h
- domain: LLE1DRequest
- domain: OrderRequest
- domain: AnalysisTree
- domain: StabilityResult
- equations: draw_library_editor
- domain: Bifurcation1DRequest
- numerics: CircuitSolver
- desktop: hud_theme.cpp
- domain: AdaptiveSettings
- cuda: BdfGpuRequest
- domain: BasinsResult
- domain: NeuralSpiking
- domain: param_groups.h
- ?: TEST_F
- analysis: dft_session.cpp
- analysis: network_session.cpp
- domain: OrderResult
- domain: NeuralReadoutSaved
- tests: network_test.cpp
- analysis: TrajWork
- cuda: CircuitGpuRunner
- domain: EliminationPlan
- numerics: CpuAdaptiveKrs
- equations: FuncId
- tests: architecture_test.cpp
- ocr: ocr_client_win.cpp
- tests: neural_forecast_test.cpp
- domain: ErrTimeResult
- numerics: circuit_solver.cpp
- domain: Config
- plotting: AxisInfo
- ui: draw_composition_builder
- tests: library_test.cpp
- tests: Comparison
- application: NetworkViewState
- domain: BasinsSnapshot
- plotting: PlotWindowPrefs
- tests: test_util.h
- plotting: main
- desktop: paint_jedi_scene
- ui: dock_layout.cpp
- analysis: PhaseAnalysisSession
- cuda: ParametricEngine
- cuda: CUfunction
- domain: BifurcationAnalysisState
- domain: FastSyncResult
- domain: NetworkRequest
- numerics: NetlistOptions
- numerics: .element
- ui: CfgFieldScope
- domain: SignalMetricsAnalysisState
- numerics: Emitter
- numerics: SpiceImportResult
- numerics: Deck
- ui: dock_layout_process
- domain: Kind
- application: .generate
- domain: LLEAnalysisState
- domain: SignalMetricsResult
- domain: Bif2DSnapshot
- domain: NetworkState
- plotting: LegendLocation
- plotting: PlotSeriesInput
- tests: SolverWorkload
- analysis: BifurcationAnalysisSession
- analysis: LLEAnalysisSession
- analysis: LyapunovSpectrumAnalysisSession
- application: Dft1DPlotWindow
- application: NeuralViewState
- cuda: NvrtcEngine::run_adaptive_endpoint
- domain: FastSyncAnalysisState
- domain: LS2DSnapshot
- domain: OrderAnalysisState
- numerics: CondRewriter
- desktop: paint_sith_scene
- numerics: AdaptiveCpuModule
- storage: data_export.h
- analysis: NetworkSession
- analysis: build_perf_request
- application: AppMode
- application: compute_services.cpp
- application: DaeEditorState
- equations: DaeSystem
- cuda: MetricsAxes
- domain: Dft1DAnalysisState
- domain: NetworkResult
- domain: LLE1DSnapshot
- domain: LLE2DSnapshot
- domain: LS1DSnapshot
- equations: DaeScheme
- equations: Node
- numerics: bdf_integrate
- ui: BasinsPlotViews
- ui: BuildCtx
- ui: LeafViews
- desktop: hud_scene.h
- analysis: Dft1DAnalysisSession
- analysis: TreeLeafRuntime
- analysis: order_session.cpp
- domain: Bif1DSnapshot
- domain: Dft1DSnapshot
- domain: NeuralGraph
- equations: adaptive_emb_body
- resources: UcudaCtlConst
- analysis: phase_session.cpp
- application: app_model.cpp
- domain: LS2DResult
- domain: SignalMetric
- storage: record_from_json
- desktop: Painter
- application: string
- plotting: GLuint
- domain: Bifurcation2DResult
- domain: Dft1DResult
- domain: LLE2DResult
- domain: CircuitRunResult
- domain: PhaseSnapshot
- domain: NeuralSweep
- equations: dae_devices.cpp
- equations: SparseLu
- plotting: GpuLineSeriesSet
- ui: ScatterClusterCache
- ui: LNode
- ui: LineStyleFields
- resources: basins.template.cu
- tests: fastsync_anderson_test.cpp
- tests: observations.cpp
- domain: NeuralDeviceModel
- domain: NewtonSettings
- cuda: CpuMetricsAccum
- domain: BasinFeature
- domain: Bifurcation1DResult
- plotting: Plot3DView::render
- desktop: CamoPalette
- desktop: hud_theme.h
- application: CamoTheme
- domain: net_default_law
- equations: CompositionSpec
- equations: OpCode
- numerics: BdfStats
- platform: FileImageSource
- platform: Process
- ui: DockWindowFactory
- ui: Request
- desktop: Handle
- analysis: NeuralRunPhase
- application: run_next_queued
- plotting: PlotSeriesInput3D
- ui: LibraryListCache
- desktop: string
- ?: AppModel::tick
- analysis: bifurcation_session.cpp
- analysis: fastsync_session.cpp
- application: PrewarmWatch
- cuda: CircuitGpuRunner::build
- domain: Kind #2
- numerics: Eval
- plotting: plot_camera_3d.cpp
- plotting: PlotCamera3D
- ui: gui_tree_state.h
- ui: workspace.cpp
- resources: ExtremaInterp
- desktop: Options
- domain: NetTopology
- application: ParamGroupsUi
- application: Result
- cuda: CachedNeuralModule
- domain: ProjType
- domain: GpuCalibration
- numerics: SpiceImportOptions
- plotting: HeatmapColormap
- plotting: ImVec2
- ui: OrderCurveData
- application: ParametricQueueItem
- cuda: CpuExtremaInterp
- cuda: CachedAdModule
- domain: PeakConfig
- numerics: EmittedKernel
- numerics: Model
- plotting: GpuLineSeriesSet3D
- plotting: PlotXBand
- tests: NetworkFixture
- desktop: Flight
- cuda: CachedBif2dModule
- domain: RqaJob
- domain: RegimeCounts
- domain: NetEdge
- equations: CdKind
- plotting: PointMarker
- plotting: prefs_write_all
- storage: write_network_config
- ui: TreeColumn
- application: PendingScreenshot
- application: ThemeColorSlot
- application: cleanup_plot_windows_after_removal
- cuda: CachedModule
- domain: CircuitMultiplier
- plotting: PlotShowItems
- plotting: PlotRenderer::PlotRenderer
- plotting: ImU32
- ui: dock_layout_menu
- ui: ProjectionViews
- resources: lyapunov_adaptive_part.cu
- desktop: .next_tab
- analysis: ClassSteps
- application: OcrState
- cuda: CachedContModule
- cuda: CachedFastSyncModule
- cuda: CachedOrderModule
- domain: AdaptiveAxisKind
- numerics: Inductor
- plotting: GpuLineSeries3D
- plotting: InkBox
- ui: DockLayoutPreset
- ui: PhaseSeriesStyle
- resources: lle1dContinuationKernel
- desktop: ShipDef
- cuda: CachedLyapAdModule
- cuda: CachedMetricsModule
- domain: OrderStatus
- domain: EpsMode
- numerics: ErkTable
- plotting: digit_input.cpp
- plotting: SeriesPaletteId
- plotting: MathMark
- ui: SplitMemo
- resources: bifurcation1d.template.cu
- resources: fastsync_grid.template.cu
- resources: lle1d.template.cu
- resources: lle2d.template.cu
- tests: PhaseModule
- application: LibraryEditMode
- application: InputMode
- ?: rqa::compute
- equations: ImplicitKind
- equations: SchemeRow
- numerics: DopriTable
- numerics: Edge
- plotting: MathExtent
- plotting: .ensure_polyline_aux
- vcpkg.json: vcpkg.json
- application: OcrFn
- plotting: PrefsField
- application: BasinsQueueItem
- application: Dft1DQueueItem
- application: FastSyncQueueItem
- application: NetworkQueueItem
- application: OrderQueueItem
- plotting: .effective_scale
- U-CUDA.sln: U-CUDA.sln

## God Nodes (most connected - your core abstractions)
1. `numb` - 287 edges
2. `AppModel` - 219 edges
3. `NeuralConfig` - 176 edges
4. `PlotRenderer` - 162 edges
5. `SystemEditor` - 144 edges
6. `Plot2DView` - 117 edges
7. `SystemRecord` - 115 edges
8. `map` - 114 edges
9. `CustomTabSharedConfig` - 101 edges
10. `draw_gui()` - 101 edges

## Surprising Connections (you probably didn't know these)
- `main()` --calls--> `texture`  [INFERRED]
  libs/plotting/src/plot_renderer.cpp → apps/desktop/app_main.cpp
- `main()` --calls--> `rgb`  [INFERRED]
  apps/desktop/app_main.cpp → libs/application/include/ucuda/application/app_settings.h
- `main()` --calls--> `release_gui_resources()`  [INFERRED]
  apps/desktop/app_main.cpp → libs/ui/src/ui_resources.cpp
- `paint_jedi_scene()` --calls--> `ring`  [INFERRED]
  apps/desktop/hud_jedi.cpp → resources/kernels/neural.template.cu
- `register_tests()` --calls--> `why`  [INFERRED]
  apps/desktop/ui_test/ui_tests.cpp → libs/domain/include/ucuda/domain/traj_work.h

## Import Cycles
- None detected.

## Communities (404 total, 22 thin omitted)

### Community 0 - "application: AppModel"
Cohesion: 0.01
Nodes (93): AppModel, app_mode, basins_queue_, basins_session, bifurcation_session, broadcast_pick, broadcast_pick_open_all, broadcast_pick_sig (+85 more)

### Community 1 - "resources: ucuda_adaptive.cuh"
Cohesion: 0.03
Nodes (137): ucuda_ctrl_custom(), ucuda_ctrl_custom_prep(), attempt(), ucuda_ad_advance_to(), ucuda_ad_apply_axis(), ucuda_ad_dae_project(), ucuda_ad_eval(), ucuda_ad_h0() (+129 more)

### Community 2 - "plotting: PlotRenderer"
Cohesion: 0.02
Nodes (110): PlotRenderer, color_tex_, depth_rbo_, fbo_, fbo_h_, fbo_has_depth_, fbo_w_, frame_clear_alpha_ (+102 more)

### Community 3 - "cuda: numb"
Cohesion: 0.05
Nodes (103): log, avgPeakFinderCUDA(), avgPeakFinderCUDA_for2Dbif(), avgPeakFinderCUDA_logMaximas(), calculateDiscreteModelAvgPeaksCUDA(), calculateDiscreteModelforFastSynchroCUDA(), compute_basin_feature(), CUDA_dbscan_kernel() (+95 more)

### Community 4 - "ui: plot_widgets.cpp"
Cohesion: 0.05
Nodes (97): regime_is_cancelled(), regime_is_fixed_point(), regime_is_oscillation(), regime_is_unbound(), signal_metric_axis_label(), plot_toolbar_in_menu(), plot_toolbar_menu_add(), plot_toolbar_menu_mark_changed() (+89 more)

### Community 5 - "ui: item_w"
Cohesion: 0.04
Nodes (86): NeuralSession, cancel_token, compute_start_time, in_flight, last_run_completed_at, progress_phase_token, progress_token, result_serial (+78 more)

### Community 6 - "application: SystemEditor"
Cohesion: 0.02
Nodes (107): SystemEditor, alg_text, alphabet_text, cd_fp_iters, circuit_ideal_bjts, circuit_ideal_diodes, circuit_ideal_opamps, circuit_netlist (+99 more)

### Community 7 - "domain: SystemRecord"
Cohesion: 0.03
Nodes (91): BifurcationAnalysisSession::load_from_record(), Dft1DAnalysisSession::load_from_record(), FastSyncAnalysisSession::load_from_record(), LLEAnalysisSession::load_from_record(), LyapunovSpectrumAnalysisSession::load_from_record(), SignalMetricsAnalysisSession::load_from_record(), NeuralSession::load_from_record(), OrderAnalysisSession::load_from_record() (+83 more)

### Community 8 - "?: gui_common.h"
Cohesion: 0.05
Nodes (22): popup_item(), show_menu_ctrl_shift_click(), set, nvrtc_check_ctrl_body(), nvrtc_ok(), NvrtcEngine::compile_adaptive(), read_adaptive_header(), read_kernel_text() (+14 more)

### Community 9 - "resources: ucuda_hp.h"
Cohesion: 0.08
Nodes (82): ucudaAdNodeVertex(), dft1dContinuationKernel(), dft_window(), abs(), acos(), aint(), asin(), atan() (+74 more)

### Community 10 - "resources: UcudaBdfCore"
Cohesion: 0.04
Nodes (91): ucuda_ad_advance_to(), ucuda_ad_eval(), ucuda_ad_init(), ucuda_ad_restart(), ucuda_ad_step(), ucuda_bdf_begin(), ucuda_bdf_finite(), ucuda_bdf_fixed_collect() (+83 more)

### Community 11 - "resources: neural.template.cu"
Cohesion: 0.03
Nodes (93): curand_init(), curand_uniform(), curandState_t, curandStateXORWOW_t, neuralArcArrive(), neuralArcClip(), neuralArcSpike(), neuralArcTraces() (+85 more)

### Community 12 - "application: app_broadcast.cpp"
Cohesion: 0.04
Nodes (80): BroadcastField, CdFpIters, InitCondition, MaxValue, Param, PreScaller, Resolution, Scheme (+72 more)

### Community 13 - "plotting: Plot2DView"
Cohesion: 0.02
Nodes (83): LineIdxCache, built, count, first, key, xys, Plot2DView, crosshair_along_y (+75 more)

### Community 14 - "ui: readable_text"
Cohesion: 0.08
Nodes (61): order_steps_for_h(), cpu_compiler_available(), draw_basins_controls(), draw_bifurcation_controls(), draw_diagram_controls(), custom_win_suffix(), draw_custom_controls(), draw_level1d_detail() (+53 more)

### Community 15 - "cuda: fail"
Cohesion: 0.10
Nodes (48): ParametricEngine::Impl::run_basins(), ParametricEngine::Impl::prewarm_bif2d(), ParametricEngine::Impl::run_bif1d(), ParametricEngine::Impl::run_bif1d_continuation(), ParametricEngine::Impl::run_bif1d_continuation_ad(), ParametricEngine::Impl::run_bif1d_cpu_ad(), ParametricEngine::Impl::run_bif2d(), ParametricEngine::Impl::run_dft1d_classical() (+40 more)

### Community 16 - "analysis: neural_session.cpp"
Cohesion: 0.08
Nodes (73): build_rows(), class_config(), class_evaluate(), class_input_hold(), class_protocol(), class_split(), class_steps(), dataset_classes() (+65 more)

### Community 17 - "domain: NeuralConfig"
Cohesion: 0.02
Nodes (87): NeuralConfig, arcs, build_seconds, cd_fp_iters, checkpoint, checkpoint_from_result, checkpoint_path, classifier (+79 more)

### Community 18 - "domain: NeuralRequest"
Cohesion: 0.03
Nodes (83): NeuralCheckpoint, data, shape, step, NeuralDevices, a, b, current_body (+75 more)

### Community 19 - "domain: NeuralOutcome"
Cohesion: 0.03
Nodes (78): NeuralOutcome, arcs, build_seconds, context, degree_max, degree_min, hash, hash_mismatch (+70 more)

### Community 20 - "equations: adaptive_codegen.cpp"
Cohesion: 0.09
Nodes (73): perf_rhs_per_step(), adaptive_code_for_scheme(), extrapolation_symmetric(), adaptive_scheme_name_supported(), adaptive_scheme_q_guess(), builtin_scheme_rank(), builtin_scheme_rhs_per_step(), builtin_scheme_traits() (+65 more)

### Community 21 - "cuda: ParametricEngine::Impl"
Cohesion: 0.03
Nodes (14): ParametricEngine::Impl::prewarm_basins(), ParametricEngine::Impl::run_basins_recluster(), ParametricEngine::Impl::prewarm_bif1d(), ParametricEngine::Impl::run_dft_1d(), OrderDevBuf, p, ParametricEngine::Impl, kAdNodesModulePrefix (+6 more)

### Community 22 - "cuda: engine_runtime.cpp"
Cohesion: 0.09
Nodes (58): nvrtc_compile_ptx(), env_value(), compile_into(), SrcSnapshot, adaptive_cuh, bdf_cuh, config_h, lib_cu (+50 more)

### Community 23 - "domain: BifurcationDiagramConfig"
Cohesion: 0.03
Nodes (76): BifurcationDiagramConfig, ad_axis, ad_axis_2, adaptive, cd_fp_iters, colored_1d, colored_1d_b_text, colored_1d_built_from (+68 more)

### Community 24 - "plotting: HeatmapView"
Cohesion: 0.03
Nodes (67): HeatmapView, autoscale, cell_not_computed, cell_regime, colormap, colormap_override, crosshair_x, crosshair_x_color (+59 more)

### Community 25 - "storage: data_export.cpp"
Cohesion: 0.07
Nodes (57): param_value_at(), curve1d_x(), error_estim_name(), export_basins(), export_bif1d(), export_bif2d(), export_dft1d(), export_errt() (+49 more)

### Community 26 - "domain: OrderConfig"
Cohesion: 0.03
Nodes (71): OrderConfig, adaptive, axis_x_hi_text, axis_x_lo_text, axis_x_log, axis_x_n_text, axis_x_target, axis_y_hi_text (+63 more)

### Community 27 - "tests: codegen.hpp"
Cohesion: 0.05
Nodes (27): exe_dir(), integer(), read_file(), UcudaAdaptParams, UcudaCtlIn, UcudaCtlMem, UcudaCtlOut, cuda_include_dir() (+19 more)

### Community 28 - "plotting: plot_legend.cpp"
Cohesion: 0.05
Nodes (62): app_model(), ImGuiTestEngine, register_tests(), register_sweep_tests(), LegendEntry, color, label, LegendFrame (+54 more)

### Community 29 - "ui: tree_tab.cpp"
Cohesion: 0.06
Nodes (64): TreeNode, cfg, children, enabled, expanded, extra_views, follow_cursor, id (+56 more)

### Community 30 - "domain: map"
Cohesion: 0.09
Nodes (13): ParametricEngine, ParametricEngine, SystemLibrary, NetworkNodeStatus, NET_ST_DIVERGED, NET_ST_OK, StabilityStatus, STAB_ST_BAD (+5 more)

### Community 31 - "domain: CustomTabSharedConfig"
Cohesion: 0.03
Nodes (70): CustomTabSharedConfig, adaptive, auto_recompute_1d, autorun_on_drilldown, axis_x_hi_text, axis_x_lo_text, axis_x_log, axis_x_over_h (+62 more)

### Community 32 - "ui: gui_plot.h"
Cohesion: 0.03
Nodes (55): configure_plot_view(), to_param_plot_kind(), AdaptiveUiOpt, kAdUiInterp, kAdUiMaxPts, kAdUiMinMax, kAdUiRaw, kAdUiRenorm (+47 more)

### Community 33 - "plotting: plot_axis.cpp"
Cohesion: 0.07
Nodes (59): ImFont, append_layout(), decode_utf8(), digit_step_input_callback(), draw_layout(), emit(), emit_tex_run(), emit_trailing_digits() (+51 more)

### Community 34 - "desktop: ui_test_script.cpp"
Cohesion: 0.06
Nodes (38): app_library(), AppModel, bind_app(), capture_gl(), configure_window(), exe_dir_of(), file_dialog(), GLFWwindow (+30 more)

### Community 35 - "cuda: KrsCpuStep"
Cohesion: 0.07
Nodes (41): run_performance_cpu_t(), compute_phase_portrait_unchecked(), cpu_build_window(), cpu_curand_init(), cpu_curand_uniform(), cpu_dft_block(), cpu_gram_schmidt(), cpu_gram_schmidt_dae() (+33 more)

### Community 36 - "analysis: BasinsAnalysisSession"
Cohesion: 0.03
Nodes (32): BasinsAnalysisSession, cancel_token, compute_start_time, in_flight, last_run_completed_at, phase_slots, progress_phase_token, progress_token (+24 more)

### Community 37 - "domain: adaptive_settings.h"
Cohesion: 0.05
Nodes (60): adaptive_builtin_ctrls(), adaptive_ctrl_defaults(), adaptive_ctrl_effective(), adaptive_ctrl_from_preset(), adaptive_ctrl_pack(), adaptive_ctrl_presets(), adaptive_ctrl_unpack(), adaptive_find_builtin() (+52 more)

### Community 38 - "resources: cudaLibrary.cuh"
Cohesion: 0.05
Nodes (47): calculateDiscreteModelP(), chua_inner(), chua_multistep_extended(), psi_m(), psi_two_scale(), sign(), UcudaKrsPre, ucudaKrsPrep() (+39 more)

### Community 39 - "ui: draw_gui"
Cohesion: 0.05
Nodes (44): slancm_id(), dock_install_window_menu(), set_field_labels(), set_field_latex(), busy_from(), BusyInfo, cancelling, kind (+36 more)

### Community 40 - "analysis: CustomScheme"
Cohesion: 0.08
Nodes (45): build_bif1d_request(), build_bif2d_request(), apply_lle1d_result(), apply_lle2d_result(), build_lle1d_request(), build_lle2d_request(), LLEAnalysisSession::poll(), LLEAnalysisSession::run() (+37 more)

### Community 41 - "domain: FastSyncConfig"
Cohesion: 0.03
Nodes (62): FastSyncConfig, alpha, anderson, anderson_beta_text, anderson_m, anderson_tau_text, autoscale_color, axis_x_hi_text (+54 more)

### Community 42 - "numerics: krs_cpu.cpp"
Cohesion: 0.08
Nodes (46): f, CpuScalarTraits<numb>, prec, CpuScalarTraits<ucuda::dd>, prec, CpuScalarTraits<ucuda::qd>, prec, KrsCpuDiag (+38 more)

### Community 43 - "analysis: TreeSession"
Cohesion: 0.08
Nodes (29): TreeSession, custom_schemes, dirty, enabled_builtin_schemes, leaves, loaded_system_name, params, record (+21 more)

### Community 44 - "domain: LSCurveConfig"
Cohesion: 0.03
Nodes (56): LSCurveConfig, ad_axis, ad_axis_2, adaptive, cd_fp_iters, colormap_idx, continuation, continuation_reverse (+48 more)

### Community 45 - "domain: PhaseAnalysisState"
Cohesion: 0.04
Nodes (56): InitialConditionSet, label, values, visible, PhaseAnalysisState, adaptive, auto_recompute, cd_fp_iters (+48 more)

### Community 46 - "storage: AppConfig"
Cohesion: 0.05
Nodes (47): AppConfig, basins_avgint_colormap, basins_avgpk_colormap, basins_colormap, basins_states_colormap, camo_theme, contrast_theme, dark_theme (+39 more)

### Community 47 - "application: AppSettings"
Cohesion: 0.05
Nodes (40): AppSettings, basins_avgint_colormap, basins_avgpk_colormap, basins_colormap, basins_states_colormap, camo_theme, colormap_filter, contrast_theme (+32 more)

### Community 48 - "resources: PeakStreamNU"
Cohesion: 0.06
Nodes (43): ucudaProgressTopUp(), calculateDiscreteModelAvgPeaksAdCUDA(), calculateDiscreteModelPeaksAdContCUDA(), calculateDiscreteModelPeaksAdCUDA(), PeakStreamNU, anchorTime, capacity, d1 (+35 more)

### Community 49 - "tests: neural_classifier_test.cpp"
Cohesion: 0.10
Nodes (41): BatchSystemEditor, main(), load_neural_dataset_csv(), jarr(), jarr_read(), jnum(), jnum_read(), neural_readout_export() (+33 more)

### Community 50 - "tests: artifacts.h"
Cohesion: 0.08
Nodes (26): get_gpu_block_size(), config(), sample(), TEST(), Context, baseline_manifest(), compare_case(), Json (+18 more)

### Community 51 - "domain: BasinsConfig"
Cohesion: 0.04
Nodes (55): BasinsConfig, active_plot_tab, adaptive, axis_x_hi_text, axis_x_lo_text, axis_x_symlog, axis_x_var, axis_y_hi_text (+47 more)

### Community 52 - "cuda: isinf"
Cohesion: 0.08
Nodes (53): as_d(), order_bad_vec_cpu(), order_steps_for_cpu(), run_errt_cpu_t(), run_order_cpu_t(), run_stability_cpu_t(), fsBenettinCycleExponent(), loopCalculateDiscreteModelForFastSynchro() (+45 more)

### Community 53 - "domain: configCUDA.h"
Cohesion: 0.13
Nodes (51): abs(), acos(), asin(), atan(), cbrt(), ceil(), copysign(), cos() (+43 more)

### Community 54 - "equations: codegen_scheme"
Cohesion: 0.16
Nodes (49): dae_scheme_body(), zb_prelude(), codegen_scheme(), scheme_supports_time(), system_uses_time(), build_namemap(), fmtnum(), jac_over() (+41 more)

### Community 55 - "equations: Parser"
Cohesion: 0.07
Nodes (35): normalize_value(), ByteCompiler, ExtrAdWeights, alpha, diff, NameMap, m, Parser (+27 more)

### Community 56 - "cuda: EngineModuleCache"
Cohesion: 0.04
Nodes (51): EngineModuleCache, cache_mu, cached, cached_ad, cached_ad_cont, cached_basins, cached_bif2d, cached_cont (+43 more)

### Community 57 - "equations: System"
Cohesion: 0.06
Nodes (50): SystemEditor::circuit_layout_defaults(), cd_fp_slot(), newton_slot(), System, cd_fp_iters, dae_index, dae_nx, is_map (+42 more)

### Community 58 - "domain: BasinsAnalysisState"
Cohesion: 0.05
Nodes (42): BasinsAnalysisState, active_config_index, configs, custom_schemes, enabled_builtin_schemes, last_run_label, last_run_seconds, last_run_succeeded (+34 more)

### Community 59 - "equations: PN"
Cohesion: 0.15
Nodes (48): dae_deriv_array(), pn_print(), pn_total_dt(), sys_augmented(), sys_augmented_b(), dae_ggl_system(), dae_reduce_to_ode(), dae_stabilized_index1() (+40 more)

### Community 60 - "cuda: engine_impl.h"
Cohesion: 0.05
Nodes (30): set_fs_anderson_params(), cache_activate(), cache_publish(), cache_store(), CachedKrsPtx, key, ptx, CachedLibPtx (+22 more)

### Community 61 - "domain: Dft1DConfig"
Cohesion: 0.04
Nodes (52): Dft1DConfig, cd_fp_iters, colormap_idx, continuation, continuation_reverse, csv_output_path, csv_save_enabled, data_generation (+44 more)

### Community 62 - "domain: LLECurveConfig"
Cohesion: 0.04
Nodes (51): LLECurveConfig, ad_axis, ad_axis_2, adaptive, cd_fp_iters, colormap_idx, continuation, continuation_reverse (+43 more)

### Community 63 - "numerics: neural_readout.h"
Cohesion: 0.08
Nodes (36): neural_task_evaluate(), check(), check_cancel(), DeviceBuffer, ptr_, neural_ridge_gpu(), cholesky(), cholesky_solve() (+28 more)

### Community 64 - "analysis: tree_session.cpp"
Cohesion: 0.07
Nodes (34): put_sweep(), region_axis(), sa(), sa_adaptive(), sa_axis(), sa_map(), sab(), skip_axis() (+26 more)

### Community 65 - "domain: SignalMetricsConfig"
Cohesion: 0.04
Nodes (51): SignalMetricsConfig, ad_axis, ad_axis_2, adaptive, cd_fp_iters, colormap_idx, continuation, continuation_reverse (+43 more)

### Community 66 - "cuda: NvrtcEngine"
Cohesion: 0.07
Nodes (37): NvrtcEngine, amountOfX_, cache_, cancel_dev_, cancel_host_, cc_major_, cc_minor_, compiled_ (+29 more)

### Community 67 - "domain: NeuralState"
Cohesion: 0.04
Nodes (49): NeuralLink, fraction_text, gain_spread_text, gain_text, population, source, NeuralPlasticRule, a_minus_text (+41 more)

### Community 68 - "numerics: string"
Cohesion: 0.11
Nodes (27): Card, line, text, tok, Ctx, depth, group, pins (+19 more)

### Community 69 - "resources: MetricsAccum"
Cohesion: 0.04
Nodes (45): ucudaAdObs(), MetricsAccumNU, bMax, bMin, box, d1, fp, i1 (+37 more)

### Community 70 - "domain: TreeNodeKind"
Cohesion: 0.06
Nodes (42): TreeSession::ensure_layout_leaf(), TreeLayoutNode, kind, name, occurrence, slice_dir, TreeNodeKind, Basins (+34 more)

### Community 71 - "domain: NeuralTask"
Cohesion: 0.04
Nodes (47): NeuralDataset, channels, samples, values, NeuralDatasetSplit, Test, Train, Validation (+39 more)

### Community 72 - "numerics: SystemEvaluator"
Cohesion: 0.10
Nodes (35): SystemEvaluator, impl_, complex_cd_pass(), complex_cd_pass_any(), complex_cd_pass_implicit_first(), computePhasePortraitCPU(), int_scheme_complex_state(), lu_factor() (+27 more)

### Community 73 - "ui: widgets.cpp"
Cohesion: 0.09
Nodes (40): auto_label_sweep(), auto_label_dft1d(), auto_label_window(), cfg_field_popup(), combo_fit_width(), combo_var_label(), combo_var_value(), current_width_block() (+32 more)

### Community 74 - "resources: NeuralSpikeArgs"
Cohesion: 0.04
Nodes (50): NeuralSpikeArgs, badFlag, decay, decayHalf, h, inChannel, inChannels, inGain (+42 more)

### Community 75 - "plotting: Plot2DView::render"
Cohesion: 0.12
Nodes (41): ImDrawList, ColorbarTick, frac, label, axis_effective(), axis_px(), dim_grid_col(), fill_col_px() (+33 more)

### Community 76 - "domain: NeuralTaskResult"
Cohesion: 0.04
Nodes (48): NeuralBatchClassification, extraction_ms, graph_hash, peak_device_bytes, task, NeuralTaskResult, applied, ar_error (+40 more)

### Community 77 - "numerics: Builder"
Cohesion: 0.04
Nodes (48): Builder, any_ic, branch, couplings, cur_elem, cur_group, dc_edges, gs (+40 more)

### Community 78 - "domain: Projection"
Cohesion: 0.04
Nodes (46): next_projection_id(), Projection, alpha, axis_x, axis_y, axis_z, custom_line_style, draw_points (+38 more)

### Community 79 - "ui: field_names.cpp"
Cohesion: 0.10
Nodes (39): cfg_field_scope_model(), cfg_menu_field(), cfg_scope_of(), draw_field_name(), draw_param_tree(), field_label(), field_label_auto(), field_lib_record() (+31 more)

### Community 80 - "tools: gen_lorenz_reference.py"
Cohesion: 0.08
Nodes (19): convergence_check(), integrate(), lle(), main(), ranges(), rhs(), rk4(), trajectory() (+11 more)

### Community 81 - "equations: SystemEvaluator::Impl"
Cohesion: 0.05
Nodes (35): T, Instr, idx, op, val, run_program(), codegen_scheme_complex_core(), gbs_substeps() (+27 more)

### Community 82 - "domain: AdaptiveRequest"
Cohesion: 0.04
Nodes (45): ParametricEngine::Impl::ad_nodes_module(), AdaptiveRequest, axis_kind, ctrl_body, desc, deval, dprep, emb (+37 more)

### Community 83 - "domain: FastSyncRequest"
Cohesion: 0.04
Nodes (45): ParametricEngine::run_fastsync(), FastSyncRequest, amountOfX, anderson_beta, anderson_m, anderson_tau, axis_x_hi, axis_x_lo (+37 more)

### Community 84 - "numerics: IntScheme"
Cohesion: 0.04
Nodes (43): UcudaCtrlCustomFn, UcudaCtrlPrepFn, IntScheme, CD, CD10, CDFast, CDFastFP, CDFP (+35 more)

### Community 85 - "?: TEST"
Cohesion: 0.06
Nodes (13): CustomStepFn, computePhasePortraitCPU_custom(), run_trajectory(), analysis_matrix_methods(), compile(), exe_dir(), explicit_time_trajectory(), families() (+5 more)

### Community 86 - "analysis: custom_session.cpp"
Cohesion: 0.14
Nodes (36): apply_shared_to_basins(), apply_shared_to_bif1d(), apply_shared_to_bif2d(), apply_shared_to_lle1d(), apply_shared_to_lle2d(), apply_shared_to_ls1d(), apply_shared_to_ls2d(), apply_shared_to_phase() (+28 more)

### Community 87 - "domain: NeuralResult"
Cohesion: 0.05
Nodes (43): NeuralResult, block_size, cancelled, checkpoint, device_bytes, device_clips, device_trace, diverged (+35 more)

### Community 88 - "storage: session_json.cpp"
Cohesion: 0.14
Nodes (35): esc(), import_session_ctrl(), jmap(), jstr(), load_ctrl_library(), read_basins_phase_projections(), read_dft1d_field(), read_fastsync_field() (+27 more)

### Community 89 - "domain: NeuralSource"
Cohesion: 0.05
Nodes (42): neural_source_name(), SourceSeries, a, h, half_steps, index, offset, phase (+34 more)

### Community 90 - "numerics: circuit_synth.cpp"
Cohesion: 0.10
Nodes (33): append_circuit_trajectory(), PolyExtractConfig, probe_radius, residual_samples, residual_tol, zero_tol, PolyRhs, terms (+25 more)

### Community 91 - "application: app_queues.cpp"
Cohesion: 0.05
Nodes (4): AppModel::any_gpu_job_in_flight(), AppModel::run_neural(), AppModel::start_next_in_parametric_queue(), basins_portraits_in_flight()

### Community 92 - "domain: PerfResult"
Cohesion: 0.05
Nodes (41): PerfResult, ad_desc, adaptive, axis, axis_vals, cancelled, e1, e1_max (+33 more)

### Community 93 - "ui: draw_projection_windows"
Cohesion: 0.10
Nodes (27): regime_label(), is_slancm_id(), colormap_id_or(), basins_base_oid(), basins_id_color(), basins_phase_tick(), basins_plot_color_range(), draw_basins_phase_controls() (+19 more)

### Community 94 - "domain: OrderPlotWindow"
Cohesion: 0.05
Nodes (41): OrderPlotWindow, bound_dash, bound_dash_pref, bound_which, bound_width, colormap_idx, custom_line_style, error_source (+33 more)

### Community 95 - "cuda: EngineSources"
Cohesion: 0.05
Nodes (37): EngineContext, cc_major, cc_minor, context, device, inited, EngineSources, src_adaptive_part (+29 more)

### Community 96 - "ui: tree_tab_windows.cpp"
Cohesion: 0.12
Nodes (32): TreeSession::cursor_leaves(), TreeSession::enable_own_integration(), TreeSession::leaf_window_visible(), TreeSession::open_or_add_leaf_window(), TreeSession::remove_extra_view(), TreeSession::show_leaf_window(), tree_kind_is_1d_leaf(), tree_kind_is_2d_leaf() (+24 more)

### Community 97 - "equations: sysparse.hpp"
Cohesion: 0.10
Nodes (28): SystemEditor::build_system(), DetectedAlphabet, params, vars, FuncDef, args, body, FuncDefs (+20 more)

### Community 98 - "storage: system_library.cpp"
Cohesion: 0.11
Nodes (23): SystemLibrary, dir_, esc(), kv(), kvbool(), kvmap(), record_to_json(), sessions_dir() (+15 more)

### Community 99 - "domain: PerfRequest"
Cohesion: 0.06
Nodes (36): run_performance_adaptive(), run_performance_any(), run_performance_cpu(), ParametricEngine::run_performance(), PerfRequest, ad_ctrl_body, ad_desc, ad_emb (+28 more)

### Community 100 - "cuda: PhaseAdaptiveRequest"
Cohesion: 0.06
Nodes (35): AdaptiveEndpointRequest, amountOfX, cancel, ctrl_body, emb, ic, params, repeats (+27 more)

### Community 101 - "domain: FastSyncSnapshot"
Cohesion: 0.05
Nodes (39): FastSyncSnapshot, anderson_beta, anderson_m, anderson_tau, axis_x_hi, axis_x_lo, axis_x_var, axis_y_hi (+31 more)

### Community 102 - "tests: dae_test.cpp"
Cohesion: 0.17
Nodes (32): adaptive_scheme_name_ok(), parse_dae(), codegen_dae_scheme(), ad_params(), adaptive_cpu(), adaptive_doubling_cpu(), adaptive_gpu(), bdf_fixed_cpu() (+24 more)

### Community 103 - "resources: NeuralStepArgs"
Cohesion: 0.05
Nodes (39): NeuralStepArgs, badFlag, d0, d1, d2, d3, devA, devB (+31 more)

### Community 104 - "desktop: app_main.cpp"
Cohesion: 0.10
Nodes (27): BackdropExtremes, c, valid, com_file_dialog(), dir_exists(), enforce_text_contrast(), exe_dir(), file_exists() (+19 more)

### Community 105 - "domain: SignalMetricsRequest"
Cohesion: 0.05
Nodes (37): ParametricEngine::run_signal_metrics(), SignalMetricsRequest, adaptive, amountOfX, base_values, cancel, continuation, continuation_reverse (+29 more)

### Community 106 - "cuda: parametric_engine.cpp"
Cohesion: 0.12
Nodes (30): EngineSources::load_sources(), exe_dir(), peak_config_defines(), read_text_file(), NvrtcEngine::compile(), calib_source(), estimate_device(), gpu_calibrate() (+22 more)

### Community 107 - "equations: Scheme"
Cohesion: 0.05
Nodes (38): Scheme, CD, CD10, CDFast, CDFastFP, CDFP, ComplexCD, ComplexCD10 (+30 more)

### Community 108 - "analysis: PhaseRunInputs"
Cohesion: 0.05
Nodes (32): PhaseRunInputs, adaptive, cancel, cd_fp_iters, circuit_gbw_mhz, circuit_ideal_opamp, circuit_show, circuit_substeps (+24 more)

### Community 109 - "domain: AnalysisResult"
Cohesion: 0.06
Nodes (36): AnalysisResult, adaptive, cancelled, circuit_graph, circuit_h_ode, circuit_opamp, circuit_scale, circuit_status (+28 more)

### Community 110 - "tests: spice_test.cpp"
Cohesion: 0.16
Nodes (29): dae_dc_operating_point(), spice_import(), SpiceError, b_conditionals(), chua(), clamp01(), device_simplifications(), devices() (+21 more)

### Community 111 - "plotting: plot_renderer.cpp"
Cohesion: 0.07
Nodes (23): arc_s(), capsule_cov(), cmap_lut_sample(), dash_cov(), default_enabled_slancm(), marker_coverage(), marker_sdf(), operator+() (+15 more)

### Community 112 - "plotting: Plot3DView"
Cohesion: 0.05
Nodes (31): Plot3DView, aspect_, auto_fit, axis_bbox_, axis_cache_, axis_scale, camera, custom_line_style (+23 more)

### Community 113 - "storage: OrderSnapshot"
Cohesion: 0.06
Nodes (34): OrderSnapshot, adaptive_desc, axis_x_name, axis_y_name, endpoint_only, gpu_fmad, gpu_rdc, h (+26 more)

### Community 114 - "desktop: Sweep"
Cohesion: 0.06
Nodes (33): Sweep, action_failed, actions, checked, conflicts, ctx, edit, edit_changed (+25 more)

### Community 115 - "analysis: neural_results_test.cpp"
Cohesion: 0.09
Nodes (32): NeuralBinnedRates, bin_width, points, t0, t_end, values, NeuralResultView, Activity (+24 more)

### Community 116 - "analysis: OrderAnalysisSession"
Cohesion: 0.07
Nodes (16): OrderAnalysisSession, cancel_token, compute_start_time, errt_future, in_flight, last_run_completed_at, perf_future, progress_token (+8 more)

### Community 117 - "ui: order.cpp"
Cohesion: 0.14
Nodes (31): plot_toolbar_hidden(), bound_dash_pattern(), builtin_scheme_order(), draw_order_bounds_window(), draw_order_curve_window(), draw_order_errt_window(), draw_order_export_items(), draw_order_map_window() (+23 more)

### Community 118 - "cuda: PeakStream"
Cohesion: 0.06
Nodes (29): PeakStream, anchorTime, capacity, d21, done, emitAll, emitted, endN (+21 more)

### Community 119 - "domain: Bifurcation2DRequest"
Cohesion: 0.06
Nodes (35): ParametricEngine::run_bifurcation_2d(), Bifurcation2DRequest, adaptive, amountOfX, base_values, cancel, csv_output_path, emit_all_samples (+27 more)

### Community 120 - "domain: string"
Cohesion: 0.06
Nodes (34): ParametricEngine::run_basins_recluster(), BasinsReclusterResult, basin_idx, cancelled, error, min_cluster_idx, n_clusters, n_pts (+26 more)

### Community 121 - "storage: JP"
Cohesion: 0.12
Nodes (19): drop_foreign_ctrl_axes(), JP, i, s, read_adaptive(), read_basins_field(), read_diagram_field(), read_lle_curve_field() (+11 more)

### Community 122 - "analysis: basins_session.cpp"
Cohesion: 0.10
Nodes (22): apply_basins_config_to_phase(), apply_basins_result(), basins_display_ids(), basins_fmt_num(), basins_grid_value(), BasinsAnalysisSession::add_config(), BasinsAnalysisSession::load_from_record(), BasinsAnalysisSession::phase_projections() (+14 more)

### Community 123 - "domain: NeuralProjection"
Cohesion: 0.06
Nodes (35): neural_rule_name(), NeuralNorm, None, Projection, Total, NeuralProjection, degree_text, delay_text (+27 more)

### Community 124 - "application: dae_ir.h"
Cohesion: 0.09
Nodes (18): AppModel::add_dft1d_plot_window(), AppModel::add_order_plot_window(), AppModel::add_parametric_plot_window(), AppSettings::sync_peak_text(), fmt_peak_num(), dae_parse_index_text(), identifiers(), is_zero_lhs() (+10 more)

### Community 125 - "domain: CircuitGraph"
Cohesion: 0.08
Nodes (30): CircuitCapacitor, a, b, farad, CircuitGraph, capacitors, multipliers, nodes (+22 more)

### Community 126 - "analysis: SignalMetricsAnalysisSession"
Cohesion: 0.06
Nodes (14): FastSyncAnalysisSession, cancel_token, compute_start_time, in_flight, last_run_completed_at, progress_token, run_future, SignalMetricsAnalysisSession (+6 more)

### Community 127 - "domain: StabilityRequest"
Cohesion: 0.07
Nodes (28): ParametricEngine::Impl::run_stability(), ParametricEngine::run_network(), ParametricEngine::run_neural(), stab_norm2(), stability_fill_axes(), stability_step_error(), stability_summarize(), stability_validate() (+20 more)

### Community 128 - "domain: NetworkConfig"
Cohesion: 0.06
Nodes (34): NetworkConfig, cd_fp_iters, coupling_text, data_generation, edges, gen_directed, gen_h_text, gen_k_text (+26 more)

### Community 129 - "domain: Metrics"
Cohesion: 0.06
Nodes (32): Metrics, clustering, DET, DIV, ENTR, L, L_max, LAM (+24 more)

### Community 130 - "tests: compare"
Cohesion: 0.08
Nodes (22): HMODULE, compare(), interp(), main(), Ngspice, ngspice_compare(), h, log (+14 more)

### Community 131 - "cuda: AdaptiveStats"
Cohesion: 0.08
Nodes (29): PhaseAnalysisSession::prewarm_gpu(), AdaptiveEndpointResult, stats, t_avg, t_max, t_min, y_end, PhaseAdaptiveResult (+21 more)

### Community 132 - "application: TrajTimeEstimator"
Cohesion: 0.09
Nodes (18): TrajTimeEstimator, calib_, calib_err_, calib_future_, calib_state_, calib_tmp_, calib_tmp_err_, cost_errors_ (+10 more)

### Community 133 - "cuda: RunSignals"
Cohesion: 0.09
Nodes (19): RunSignals, copyPending, dev, devTicks, host, hostTicks, lastTicks, pollStream (+11 more)

### Community 134 - "domain: LLE2DRequest"
Cohesion: 0.06
Nodes (32): ParametricEngine::run_lle_2d(), LLE2DRequest, adaptive, amountOfX, base_values, cancel, csv_output_path, eps (+24 more)

### Community 135 - "ui: ParametricPlotWindow"
Cohesion: 0.10
Nodes (23): signal_metric_name(), ParametricPlotWindow, colored_1d, id, kind, label, label_is_manual, members (+15 more)

### Community 136 - "domain: CustomState"
Cohesion: 0.07
Nodes (29): CustomState, custom_schemes, enabled_builtin_schemes, last_error, layout_generation, loaded_system_name, params, shared (+21 more)

### Community 137 - "domain: BasinsRequest"
Cohesion: 0.06
Nodes (31): ParametricEngine::run_basins(), BasinsRequest, adaptive, amountOfX, axis_x_hi, axis_x_lo, axis_x_symlog, axis_x_var (+23 more)

### Community 138 - "domain: Dft1DRequest"
Cohesion: 0.06
Nodes (31): ParametricEngine::run_dft_1d(), Dft1DRequest, amountOfX, base_values, cancel, continuation, continuation_reverse, csv_output_path (+23 more)

### Community 139 - "tests: neural_cuba_test.cpp"
Cohesion: 0.13
Nodes (28): analytic(), base_case(), Case, edges, name, request, steps, cases() (+20 more)

### Community 140 - "domain: ErrTimeRequest"
Cohesion: 0.07
Nodes (29): BasinsReclusterRequest, amountOfX, avg_intervals, avg_peaks, cancel, eps_dbscan, helpful_array, krs_body (+21 more)

### Community 141 - "domain: LS2DRequest"
Cohesion: 0.06
Nodes (31): LS2DRequest, adaptive, amountOfX, base_values, cancel, csv_output_path, eps, h (+23 more)

### Community 142 - "domain: MnaLayout"
Cohesion: 0.08
Nodes (27): Branch, elem, kind, out, pole, BranchKind, Multiplier, OpAmpIdeal (+19 more)

### Community 143 - "?: kicad_import.cpp"
Cohesion: 0.12
Nodes (14): circuit_source_is_kicad(), circuit_source_load(), circuit_source_mtime(), env(), kicad_find_cli(), lower_ext(), narrow(), newest_under() (+6 more)

### Community 144 - "domain: num_parse.h"
Cohesion: 0.11
Nodes (15): fmt_num_si(), is_letter(), parse_expr(), parse_factor(), parse_num_checked(), parse_num_int(), parse_primary(), parse_term() (+7 more)

### Community 145 - "domain: LLE1DRequest"
Cohesion: 0.07
Nodes (29): ParametricEngine::prewarm(), ParametricEngine::run_lle_1d(), LLE1DRequest, adaptive, amountOfX, base_values, cancel, continuation (+21 more)

### Community 146 - "domain: OrderRequest"
Cohesion: 0.07
Nodes (29): ParametricEngine::run_order(), OrderAxis, hi, index, kind, lo, log_scale, n_pts (+21 more)

### Community 147 - "domain: AnalysisTree"
Cohesion: 0.07
Nodes (15): AnalysisTree, active_tab_id, next_id, next_tab_id, nodes, selected_id, tabs, TreeWorkspaceTab (+7 more)

### Community 148 - "domain: StabilityResult"
Cohesion: 0.07
Nodes (29): stability_cell_preferred(), stability_count_preferred(), StabilityResult, cancelled, err, err_max, err_min, error (+21 more)

### Community 149 - "equations: draw_library_editor"
Cohesion: 0.12
Nodes (15): run_adaptive_phase(), adaptive_scheme_hint(), codegen_adaptive_dae(), codegen_bdf_bodies(), codegen_rhs_body(), dae_consistent_z(), dae_index1_structural(), dae_structural_index() (+7 more)

### Community 150 - "domain: Bifurcation1DRequest"
Cohesion: 0.07
Nodes (28): ParametricEngine::run_bifurcation_1d(), Bifurcation1DRequest, adaptive, amountOfX, base_values, cancel, continuation, continuation_reverse (+20 more)

### Community 151 - "numerics: CircuitSolver"
Cohesion: 0.08
Nodes (17): CircuitSolver, cfg_, delta_, jac_, lay_, n_v_, pivot_, q_prev_ (+9 more)

### Community 152 - "desktop: hud_theme.cpp"
Cohesion: 0.14
Nodes (19): base_col(), cell_phase(), Core, c, s, cores_for(), cyan(), dashed_arc() (+11 more)

### Community 153 - "domain: AdaptiveSettings"
Cohesion: 0.07
Nodes (27): AdaptiveSettings, atol, ctrl, ctrl_params, ctrl_replaced, enabled, h0, hmax (+19 more)

### Community 154 - "cuda: BdfGpuRequest"
Cohesion: 0.07
Nodes (27): BdfGpuRequest, amountOfX, atol, cancel, dt, h0, hfix, hmax (+19 more)

### Community 155 - "domain: BasinsResult"
Cohesion: 0.07
Nodes (27): BasinsResult, ad_stats, avg_intervals, avg_intervals_max, avg_intervals_min, avg_peaks, avg_peaks_max, avg_peaks_min (+19 more)

### Community 156 - "domain: NeuralSpiking"
Cohesion: 0.07
Nodes (27): NeuralSpiking, edge_delay, edge_rule, log_capacity, receptors, refractory_steps, rules, seed (+19 more)

### Community 157 - "domain: param_groups.h"
Cohesion: 0.25
Nodes (23): FieldLabels, fl_from_text(), fl_to_text(), ParamGroup, params, path, ParamGroups, pg_find() (+15 more)

### Community 158 - "?: TEST_F"
Cohesion: 0.09
Nodes (5): apply_nvrtc_rdc(), set_nvrtc_rdc(), DaeGpu, TEST(), TEST_F()

### Community 159 - "analysis: dft_session.cpp"
Cohesion: 0.11
Nodes (13): apply_dft1d_result(), build_dft1d_request(), Dft1DAnalysisSession::poll(), Dft1DAnalysisSession::run(), Dft1DAnalysisSession::run_async(), LyapunovSpectrumAnalysisSession::poll(), LyapunovSpectrumAnalysisSession::run(), apply_metrics_result() (+5 more)

### Community 160 - "analysis: network_session.cpp"
Cohesion: 0.18
Nodes (18): build_network_request(), edge_key(), log_run_completed(), net_build_csr(), net_coupling_body(), net_generate_topology(), net_monolithic_snapshot(), NetworkSession::add_config() (+10 more)

### Community 161 - "domain: OrderResult"
Cohesion: 0.08
Nodes (26): OrderResult, axis_x, axis_x_vals, axis_y, axis_y_vals, cancelled, e1, e1_max (+18 more)

### Community 162 - "domain: NeuralReadoutSaved"
Cohesion: 0.08
Nodes (26): NeuralReadoutSaved, class_bins, class_input_norm, class_protocol, classes, feature_var, features_requested, filter (+18 more)

### Community 163 - "tests: network_test.cpp"
Cohesion: 0.18
Nodes (19): append(), append_text(), append_vec(), benchmark(), Clock, cuda_ok(), environment(), equal_bytes() (+11 more)

### Community 164 - "analysis: TrajWork"
Cohesion: 0.16
Nodes (20): BasinsAnalysisSession::traj_work(), BifurcationAnalysisSession::traj_work(), Dft1DAnalysisSession::traj_work(), LLEAnalysisSession::traj_work(), lyap_steps(), LyapunovSpectrumAnalysisSession::traj_work(), make_traj_work(), SignalMetricsAnalysisSession::traj_work() (+12 more)

### Community 165 - "cuda: CircuitGpuRunner"
Cohesion: 0.09
Nodes (18): CircuitGpuRunner, comp_, device_, emit_, func_, lay_, lmem_, module_ (+10 more)

### Community 166 - "domain: EliminationPlan"
Cohesion: 0.09
Nodes (23): elimination_report(), EliminationPlan, diagonal_free, filled, max_row_len, mul_ops, n, nnz_factor (+15 more)

### Community 167 - "numerics: CpuAdaptiveKrs"
Cohesion: 0.09
Nodes (19): adaptive_err_weights(), CpuAdaptiveKrs, a_host, AE, B, DD, ev, kind (+11 more)

### Community 168 - "equations: FuncId"
Cohesion: 0.08
Nodes (25): FuncId, F_ACOS, F_ASIN, F_ATAN, F_ATAN2, F_CBRT, F_CEIL, F_COPYSIGN (+17 more)

### Community 169 - "tests: architecture_test.cpp"
Cohesion: 0.16
Nodes (17): cancellation(), engine_is_public, engine_is_public<T, std::void_t<decltype(std::declval<T&>().parametric_engine)>>, exe_dir(), generated_method_selection(), headless_method_availability(), main(), make_model() (+9 more)

### Community 170 - "ocr: ocr_client_win.cpp"
Cohesion: 0.13
Nodes (14): OcrClient, hChildStdinWr_, hChildStdoutRd_, hProcess_, rbuf_, b64encode(), H(), OcrClient::OcrClient() (+6 more)

### Community 171 - "tests: neural_forecast_test.cpp"
Cohesion: 0.18
Nodes (20): neural_schedule_name(), NeuralSchedule, Heun, Old, Post, Spike, Stage, attractor_stats() (+12 more)

### Community 172 - "domain: ErrTimeResult"
Cohesion: 0.08
Nodes (24): ErrTimeResult, cancelled, diverged, e_norm, e_rich, e_var, error, h_eff (+16 more)

### Community 173 - "numerics: circuit_solver.cpp"
Cohesion: 0.12
Nodes (20): CircuitSolverConfig, newton_fixed, newton_max_iters, newton_max_step, newton_tol, opamp, opamp_cpole, pivot_min (+12 more)

### Community 174 - "domain: Config"
Cohesion: 0.08
Nodes (24): Config, eps, eps_frac, eps_mode, l_min, m, network_measures, norm (+16 more)

### Community 175 - "plotting: AxisInfo"
Cohesion: 0.11
Nodes (20): AxisInfo, display_log, edge_tick_tol, invert, lock, log_scale, name, symlog (+12 more)

### Community 176 - "ui: draw_composition_builder"
Cohesion: 0.18
Nodes (20): preset, BuiltinScheme, group, name, order, SystemEditor, tooltip, scheme_group_title() (+12 more)

### Community 177 - "tests: library_test.cpp"
Cohesion: 0.17
Nodes (19): any_finite(), count(), main(), num(), record_model(), report(), run_custom(), run_system() (+11 more)

### Community 178 - "tests: Comparison"
Cohesion: 0.13
Nodes (15): compare(), Comparison, absolute, bit_differences, details, exact, failures, max_absolute (+7 more)

### Community 179 - "application: NetworkViewState"
Cohesion: 0.09
Nodes (23): NetworkViewState, color_var, custom_line_style, drag_from, first_series_node, graph_colormap, line_alpha, line_width (+15 more)

### Community 180 - "domain: BasinsSnapshot"
Cohesion: 0.09
Nodes (23): BasinsSnapshot, axis_x_hi, axis_x_lo, axis_x_symlog, axis_x_var, axis_y_hi, axis_y_lo, axis_y_symlog (+15 more)

### Community 181 - "plotting: PlotWindowPrefs"
Cohesion: 0.09
Nodes (22): PlotWindowPrefs, axes3d, colorbar, fit3d, fit_pane, grid, grid_on_top, has_scope (+14 more)

### Community 182 - "tests: test_util.h"
Cohesion: 0.15
Nodes (13): add(), compare(), main(), Run, run_all(), seconds, v, tail() (+5 more)

### Community 183 - "plotting: main"
Cohesion: 0.10
Nodes (17): disable_console_quick_edit(), inject_window_backdrops(), load_ppm_texture(), main(), apply_gpu_block_size(), apply_nvrtc_fmad(), apply_peak_config(), set_gpu_block_size() (+9 more)

### Community 184 - "desktop: paint_jedi_scene"
Cohesion: 0.21
Nodes (16): draw_fighter(), fighter_pose(), gun_tip(), hazed(), leader_at(), paint_jedi_scene(), Pose, c (+8 more)

### Community 185 - "ui: dock_layout.cpp"
Cohesion: 0.23
Nodes (18): assign_chain(), axis_len(), capture(), chain_items(), collect_separators(), count_leaves(), dock_unhide_all_on_modifier(), equalize() (+10 more)

### Community 186 - "analysis: PhaseAnalysisSession"
Cohesion: 0.09
Nodes (9): PhaseAnalysisSession, cancel_token, compute_start_time, continuation_last_frame, in_flight, prewarm_future, recompute_future, PhaseAnalysisSession::append_result_peaks() (+1 more)

### Community 188 - "cuda: CUfunction"
Cohesion: 0.11
Nodes (20): CachedBasinsModule, kernel_fused, key, module, CachedLleModule, kernel_lle, key, module (+12 more)

### Community 189 - "domain: BifurcationAnalysisState"
Cohesion: 0.10
Nodes (19): BifurcationAnalysisState, active_diagram_index, custom_schemes, diagrams, enabled_builtin_schemes, is_2d_run, last_run_label, last_run_seconds (+11 more)

### Community 190 - "domain: FastSyncResult"
Cohesion: 0.09
Nodes (22): FastSyncResult, amountOfX_traj, axis_x_hi, axis_x_lo, axis_x_var, axis_y_hi, axis_y_lo, axis_y_var (+14 more)

### Community 191 - "domain: NetworkRequest"
Cohesion: 0.09
Nodes (22): NetworkRequest, amountOfValues, amountOfX, cancel, coupling_body, edge_law, edge_src, edge_start (+14 more)

### Community 192 - "numerics: NetlistOptions"
Cohesion: 0.09
Nodes (20): OpAmpModel, a0, gbw_hz, ideal, slew, vsat, NetlistDialect, Behavioral (+12 more)

### Community 193 - "numerics: .element"
Cohesion: 0.22
Nodes (6): IdealJunction, ron, vf, ideal_junction_fit(), at, sanitize()

### Community 194 - "ui: CfgFieldScope"
Cohesion: 0.11
Nodes (17): cfg_field_menu_items(), pop_cfg_scope(), push_cfg_scope(), CfgFieldScope, active, at, base, count (+9 more)

### Community 195 - "domain: SignalMetricsAnalysisState"
Cohesion: 0.11
Nodes (18): SignalMetricsAnalysisState, active_config_index, configs, custom_schemes, enabled_builtin_schemes, is_2d_run, last_run_label, last_run_seconds (+10 more)

### Community 196 - "numerics: Emitter"
Cohesion: 0.17
Nodes (10): CircuitVSource, node, volt, cdbl(), emit_circuit_step(), Emitter, comp, declared (+2 more)

### Community 197 - "numerics: SpiceImportResult"
Cohesion: 0.10
Nodes (19): SpiceImportResult, alg_text, field_labels, has_ic, ic_groups, init_conditions, node_vars, notes (+11 more)

### Community 198 - "numerics: Deck"
Cohesion: 0.10
Nodes (18): Deck, base_dir, global, ic_nodes, ignored, include_depth, models, subckts (+10 more)

### Community 199 - "ui: dock_layout_process"
Cohesion: 0.19
Nodes (15): build(), dock_keep_split_ratios(), dock_layout_forget_target(), dock_layout_has_request(), dock_layout_process(), dock_layout_request(), dock_layout_request_saved(), dock_snap_dragged_split() (+7 more)

### Community 200 - "domain: Kind"
Cohesion: 0.12
Nodes (19): CustomSession::enqueue_level_1d(), CustomSession::enqueue_level_1d_partial(), CustomSession::enqueue_level_2d(), CustomSession::enqueue_level_3(), AppModel::enqueue_custom(), CustomQueueItem, kind, Kind (+11 more)

### Community 201 - "application: .generate"
Cohesion: 0.13
Nodes (5): RhsPreview, error, key, text, SystemEditor::from_record()

### Community 202 - "domain: LLEAnalysisState"
Cohesion: 0.11
Nodes (17): LLEAnalysisState, active_curve_index, curves, custom_schemes, enabled_builtin_schemes, is_2d_run, last_run_label, last_run_seconds (+9 more)

### Community 203 - "domain: SignalMetricsResult"
Cohesion: 0.10
Nodes (20): SignalMetricsResult, ad_stats, cancelled, continuation, continuation_reverse, dimension, error, flags (+12 more)

### Community 204 - "domain: Bif2DSnapshot"
Cohesion: 0.10
Nodes (20): Bif2DSnapshot, eps_dbscan, gpu_fmad, h, indexOfMutVar, indexOfMutVar2, initial_conditions, mult_interval (+12 more)

### Community 205 - "domain: NetworkState"
Cohesion: 0.10
Nodes (19): NetworkMonolithic, record, sys, NetworkState, active_config_index, configs, custom_schemes, enabled_builtin_schemes (+11 more)

### Community 206 - "plotting: LegendLocation"
Cohesion: 0.10
Nodes (20): LegendLocation, kLegendBest, kLegendEast, kLegendEastOutside, kLegendLocationCount, kLegendNone, kLegendNorth, kLegendNorthEast (+12 more)

### Community 207 - "plotting: PlotSeriesInput"
Cohesion: 0.10
Nodes (20): PlotSeriesInput, bar_width, cmax, cmin, color, colormap, dash_on_px, dash_period_px (+12 more)

### Community 208 - "tests: SolverWorkload"
Cohesion: 0.12
Nodes (15): solver_case_id(), solver_cases(), SolverWorkload, a_, ad_, adaptive_, bdf_, engine_ (+7 more)

### Community 209 - "analysis: BifurcationAnalysisSession"
Cohesion: 0.11
Nodes (8): BifurcationAnalysisSession, cancel_token, compute_start_time, in_flight, last_run_completed_at, progress_token, run_future, run_future_2d

### Community 210 - "analysis: LLEAnalysisSession"
Cohesion: 0.11
Nodes (8): LLEAnalysisSession, cancel_token, compute_start_time, in_flight, last_run_completed_at, progress_token, run_future, run_future_2d

### Community 211 - "analysis: LyapunovSpectrumAnalysisSession"
Cohesion: 0.11
Nodes (8): LyapunovSpectrumAnalysisSession, cancel_token, compute_start_time, in_flight, last_run_completed_at, progress_token, run_future, run_future_2d

### Community 212 - "application: Dft1DPlotWindow"
Cohesion: 0.12
Nodes (10): AppModel::load_or_init_dft1d_plot_windows(), AppModel::load_or_init_order_plot_windows(), AppModel::load_or_init_parametric_plot_windows(), Dft1DPlotWindow, id, label, label_is_manual, members (+2 more)

### Community 213 - "application: NeuralViewState"
Cohesion: 0.11
Nodes (17): NeuralViewState, instance, map_kind, map_log, map_pop, phase_x, phase_y, rate_bin_text (+9 more)

### Community 214 - "cuda: NvrtcEngine::run_adaptive_endpoint"
Cohesion: 0.18
Nodes (11): cu_ok(), from_numb(), NvrtcEngine::cancel_flag_reset(), NvrtcEngine::prewarm_adaptive(), NvrtcEngine::run_adaptive_endpoint(), NvrtcEngine::run_phase_portraits(), NvrtcEngine::run_phase_portraits_adaptive(), NvrtcEngine::run_phase_portraits_bdf() (+3 more)

### Community 215 - "domain: FastSyncAnalysisState"
Cohesion: 0.12
Nodes (16): FastSyncAnalysisState, active_config_index, configs, custom_schemes, enabled_builtin_schemes, last_run_label, last_run_seconds, last_run_succeeded (+8 more)

### Community 216 - "domain: LS2DSnapshot"
Cohesion: 0.11
Nodes (19): LS2DSnapshot, eps, gpu_fmad, h, indexOfMutVar, indexOfMutVar2, initial_conditions, n_exponents (+11 more)

### Community 217 - "domain: OrderAnalysisState"
Cohesion: 0.11
Nodes (16): OrderAnalysisState, active_config_index, auto_compute, configs, custom_schemes, enabled_builtin_schemes, last_run_label, last_run_seconds (+8 more)

### Community 218 - "numerics: CondRewriter"
Cohesion: 0.36
Nodes (5): CondRewriter, p, V, boolean, s

### Community 219 - "desktop: paint_sith_scene"
Cohesion: 0.24
Nodes (13): fract(), beam(), draw_ship(), fire(), hot(), make_bolt(), paint_sith_scene(), red() (+5 more)

### Community 220 - "numerics: AdaptiveCpuModule"
Cohesion: 0.15
Nodes (4): AdaptiveCpuModule, module_, AdCpu, mod

### Community 221 - "storage: data_export.h"
Cohesion: 0.11
Nodes (14): AnalysisResult, BasinsResult, Bifurcation1DResult, Bifurcation2DResult, Dft1DResult, ErrTimeResult, FastSyncResult, LLE1DResult (+6 more)

### Community 222 - "analysis: NetworkSession"
Cohesion: 0.11
Nodes (7): NetworkSession, cancel_token, compute_start_time, in_flight, last_run_completed_at, progress_token, run_future

### Community 223 - "analysis: build_perf_request"
Cohesion: 0.22
Nodes (16): build_errt_request(), build_order_request(), build_perf_request(), build_stability_request(), compile_cpu_step(), order_axis_nodes_cpu(), order_errt_effective_order(), order_krs_empty_error() (+8 more)

### Community 224 - "application: AppMode"
Cohesion: 0.11
Nodes (18): AppMode, Analysis, Basins, Custom, Dft1D, FastSync, Library, Network (+10 more)

### Community 225 - "application: compute_services.cpp"
Cohesion: 0.14
Nodes (11): BodyIndexDiag, line, message, PeakConfig, PhaseAnalysisSession, SignalMetricsResult, check_body_indices(), check_controller_body() (+3 more)

### Community 226 - "application: DaeEditorState"
Cohesion: 0.11
Nodes (18): DaeEditorState, circuit_error, circuit_import_now, circuit_mtime, circuit_path, circuit_poll_t, circuit_report, circuit_watch (+10 more)

### Community 227 - "equations: DaeSystem"
Cohesion: 0.12
Nodes (13): SystemEditor::dae_operating_point(), SystemEditor::ic_fields(), SystemEditor::import_circuit(), DaeSystem, alg, diff, f, g (+5 more)

### Community 228 - "cuda: MetricsAxes"
Cohesion: 0.12
Nodes (15): MetricsAxes, hi_x, hi_y, hSweepAxis, idx_x, idx_y, lo_x, lo_y (+7 more)

### Community 229 - "domain: Dft1DAnalysisState"
Cohesion: 0.12
Nodes (16): Dft1DAnalysisState, active_config_index, configs, custom_schemes, enabled_builtin_schemes, last_run_label, last_run_seconds, last_run_succeeded (+8 more)

### Community 230 - "domain: NetworkResult"
Cohesion: 0.11
Nodes (18): NetworkResult, cancelled, data, dt, error, gpu_ms, h, launch_count (+10 more)

### Community 231 - "domain: LLE1DSnapshot"
Cohesion: 0.11
Nodes (18): LLE1DSnapshot, continuation, continuation_reverse, eps, gpu_fmad, h, indexOfMutVar, initial_conditions (+10 more)

### Community 232 - "domain: LLE2DSnapshot"
Cohesion: 0.11
Nodes (18): LLE2DSnapshot, eps, gpu_fmad, h, indexOfMutVar, indexOfMutVar2, initial_conditions, n_pts (+10 more)

### Community 233 - "domain: LS1DSnapshot"
Cohesion: 0.11
Nodes (18): LS1DSnapshot, continuation, continuation_reverse, eps, gpu_fmad, h, indexOfMutVar, initial_conditions (+10 more)

### Community 234 - "equations: DaeScheme"
Cohesion: 0.11
Nodes (18): DaeScheme, BDF1, BDF1GGL, CD, CDIndex2, CDYoshida4, ExplicitEuler, ExplicitMidpoint (+10 more)

### Community 235 - "equations: Node"
Cohesion: 0.11
Nodes (17): Kind, Add, Call, Div, Mul, Neg, Num, Pow (+9 more)

### Community 236 - "numerics: bdf_integrate"
Cohesion: 0.14
Nodes (15): bdf_eval(), bdf_integrate(), bdf_prepare_system(), BdfSettings, atol, h0, hfix, hmax (+7 more)

### Community 237 - "ui: BasinsPlotViews"
Cohesion: 0.11
Nodes (14): BasinsPlotViews, clusters, has_diverged, heatmap_generation, heatmap_source, heatmap_states, heatmap_values, heatmaps (+6 more)

### Community 238 - "ui: BuildCtx"
Cohesion: 0.14
Nodes (16): BuildCtx, created, factory, first_leaf, matched, missing, Builtin, mode (+8 more)

### Community 239 - "ui: LeafViews"
Cohesion: 0.11
Nodes (16): SweepCurveCache, LeafViews, basins_owner, bif_points, bufs, cmap_seen, custom_line_style, display_exponent (+8 more)

### Community 240 - "desktop: hud_scene.h"
Cohesion: 0.21
Nodes (10): beam(), glow_at(), inside(), rgba(), Rng, s, Tint, body (+2 more)

### Community 241 - "analysis: Dft1DAnalysisSession"
Cohesion: 0.12
Nodes (7): Dft1DAnalysisSession, cancel_token, compute_start_time, in_flight, last_run_completed_at, progress_token, run_future

### Community 242 - "analysis: TreeLeafRuntime"
Cohesion: 0.12
Nodes (10): TreeLeafRuntime, basins, bif, committed, committed_ok, lle, ls, pending (+2 more)

### Community 243 - "analysis: order_session.cpp"
Cohesion: 0.18
Nodes (10): apply_errt_result(), apply_order_result(), apply_perf_result(), apply_stability_result(), CpuScalarTraits, log_run_completed(), OrderAnalysisSession::poll(), run_order_cpu() (+2 more)

### Community 244 - "domain: Bif1DSnapshot"
Cohesion: 0.12
Nodes (17): Bif1DSnapshot, continuation, continuation_reverse, gpu_fmad, h, indexOfMutVar, initial_conditions, log_scale (+9 more)

### Community 245 - "domain: Dft1DSnapshot"
Cohesion: 0.12
Nodes (16): Dft1DSnapshot, freq_hi, freq_lo, gpu_fmad, h, indexOfMutVar, initial_conditions, n_freq (+8 more)

### Community 246 - "domain: NeuralGraph"
Cohesion: 0.12
Nodes (17): NeuralGraph, degree_max, degree_min, delay, dev_a, dev_b, dev_gain, dev_two_way (+9 more)

### Community 247 - "equations: adaptive_emb_body"
Cohesion: 0.18
Nodes (16): MultiDoubleCoef, c, EmbSpec, A, b, lc, ld, lo (+8 more)

### Community 248 - "resources: UcudaCtlConst"
Cohesion: 0.12
Nodes (17): UcudaCtlConst, b1, b2, b3, expo, expo1, facc1, facc2 (+9 more)

### Community 249 - "analysis: phase_session.cpp"
Cohesion: 0.17
Nodes (6): compute_phase_portrait(), PhaseAnalysisSession::poll(), PhaseAnalysisSession::rebuild_peaks_from_result(), PhaseAnalysisSession::recompute(), PhaseAnalysisSession::recompute_async(), snapshot_phase()

### Community 250 - "application: app_model.cpp"
Cohesion: 0.38
Nodes (12): AppModel::propagate_to_sessions(), AppModel::start_basins_analysis(), AppModel::start_custom_analysis(), AppModel::start_dft1d_analysis(), AppModel::start_fastsync_analysis(), AppModel::start_network_analysis(), AppModel::start_neural_analysis(), AppModel::start_order_analysis() (+4 more)

### Community 251 - "domain: LS2DResult"
Cohesion: 0.12
Nodes (16): LS2DResult, ad_stats, cancelled, error, flags, max_val, min_val, n_exponents (+8 more)

### Community 252 - "domain: SignalMetric"
Cohesion: 0.12
Nodes (16): SignalMetric, SIGM_COUNT, SIGM_HJORTH_COMPLEXITY, SIGM_HJORTH_MOBILITY, SIGM_INT_MAX, SIGM_INT_MEAN, SIGM_INT_MIN, SIGM_INT_RANGE (+8 more)

### Community 253 - "storage: record_from_json"
Cohesion: 0.22
Nodes (7): JParser, i, s, record_from_json(), main(), read(), rt()

### Community 254 - "desktop: Painter"
Cohesion: 0.13
Nodes (11): Painter, anim_time_, compute_start_, font_, glow_tex_, glow_tried_, last_time_, note_size_ (+3 more)

### Community 255 - "application: string"
Cohesion: 0.20
Nodes (12): scan, AppModel::enqueue_tree(), AppModel::neural_result_settings_key(), AppModel::poll_parametric_prewarm(), fmt_num_for_input(), pin_fixed_h(), pin_fixed_ic(), pin_fixed_param() (+4 more)

### Community 256 - "plotting: GLuint"
Cohesion: 0.17
Nodes (11): compile(), link_program(), link_program_3(), PlotRenderer::compile_shaders(), PlotRenderer::draw_heatmap(), PlotRenderer::draw_line(), PlotRenderer::draw_line_3d(), PlotRenderer::draw_line_3d_cmap() (+3 more)

### Community 257 - "domain: Bifurcation2DResult"
Cohesion: 0.13
Nodes (15): Bifurcation2DResult, ad_stats, cancelled, error, flags, max_val, min_val, n_pts (+7 more)

### Community 258 - "domain: Dft1DResult"
Cohesion: 0.13
Nodes (15): Dft1DResult, ak_cos, bk_sin, cancelled, continuation_reverse, error, flags, freq_hi (+7 more)

### Community 259 - "domain: LLE2DResult"
Cohesion: 0.13
Nodes (15): LLE2DResult, ad_stats, cancelled, error, flags, max_val, min_val, n_pts (+7 more)

### Community 260 - "domain: CircuitRunResult"
Cohesion: 0.13
Nodes (13): CircuitRunResult, error, ok, stats, t, x, CircuitSolverStats, converged_always (+5 more)

### Community 261 - "domain: PhaseSnapshot"
Cohesion: 0.13
Nodes (14): PhaseSnapshot, a, adaptive, decimator, gpu_fmad, h, ic_flat, ic_labels (+6 more)

### Community 262 - "domain: NeuralSweep"
Cohesion: 0.13
Nodes (15): NeuralSweep, enabled, hi_text, kind, lo_text, log, param, points_text (+7 more)

### Community 263 - "equations: dae_devices.cpp"
Cohesion: 0.27
Nodes (12): BjtCurrents, ib, ic, bjt_currents(), dev_explim(), diode_current(), ideal_diode_current(), jfet_drain_current() (+4 more)

### Community 264 - "equations: SparseLu"
Cohesion: 0.15
Nodes (13): SparseLu, Cb, id, n1, nb, nnz, ops1, orig (+5 more)

### Community 265 - "plotting: GpuLineSeriesSet"
Cohesion: 0.16
Nodes (6): GpuLineSeries, point_count, vbo, GpuLineSeriesSet, bbox_data_, series_

### Community 266 - "ui: ScatterClusterCache"
Cohesion: 0.13
Nodes (13): ScatterClusterCache, bufs, gen, ids, labels, renumber, src_idx, src_x (+5 more)

### Community 267 - "ui: LNode"
Cohesion: 0.14
Nodes (12): LNode, a, axis, b, objects, prefs, ratio, selected (+4 more)

### Community 268 - "ui: LineStyleFields"
Cohesion: 0.18
Nodes (14): LineStyleFields, custom_line_style, draw_points, line_alpha, line_width, point_alpha, point_marker, point_size (+6 more)

### Community 269 - "resources: basins.template.cu"
Cohesion: 0.17
Nodes (12): curand_init(), curand_uniform(), curandState_t, curandStateXORWOW_t, curand_init(), curand_uniform(), curandState_t, curandStateXORWOW_t (+4 more)

### Community 270 - "tests: fastsync_anderson_test.cpp"
Cohesion: 0.20
Nodes (12): base_request(), dump(), exe_dir(), main(), rho_table(), run(), Stat, hit (+4 more)

### Community 271 - "tests: observations.cpp"
Cohesion: 0.35
Nodes (12): compatibility_observations(), disk_formats(), exe_dir(), generated_sources(), interpreted_cpu(), Json, main(), number() (+4 more)

### Community 272 - "domain: NeuralDeviceModel"
Cohesion: 0.15
Nodes (14): neural_device_preset(), neural_device_preset_name(), NeuralDeviceModel, current_text, initial_text, max_text, min_text, params_text (+6 more)

### Community 273 - "domain: NewtonSettings"
Cohesion: 0.31
Nodes (12): order_newton_settings(), order_newton_tol_for_precision(), cd_fp_append_slot(), cd_fp_iters_from_text(), newton_iters_from_text(), newton_tol_from_text(), NewtonSettings, full (+4 more)

### Community 274 - "cuda: CpuMetricsAccum"
Cohesion: 0.14
Nodes (13): CpuMetricsAccum, dPrev, mn, mx, n, s1, s2, sd (+5 more)

### Community 275 - "domain: BasinFeature"
Cohesion: 0.14
Nodes (14): BasinFeature, AvgIntervals, AvgPeaks, LogAvgIntervals, LogAvgPeaks, LogRMSIntervals, LogRMSPeaks, LogStDevIntervals (+6 more)

### Community 276 - "domain: Bifurcation1DResult"
Cohesion: 0.14
Nodes (14): Bifurcation1DResult, ad_stats, bifurcation_points, cancelled, continuation_reverse, error, flags, n_pts (+6 more)

### Community 277 - "plotting: Plot3DView::render"
Cohesion: 0.24
Nodes (10): plot_bg_color(), plot_bg_is_custom(), plot_legend_menu(), plot_series_color_spread(), plot_series_colors_changed(), plot_show_menu(), prefs_item(), same_color() (+2 more)

### Community 278 - "desktop: CamoPalette"
Cohesion: 0.15
Nodes (12): apply_camo_palette(), CamoPalette, accent, accent_dark, frame, light, plot, popup (+4 more)

### Community 279 - "desktop: hud_theme.h"
Cohesion: 0.23
Nodes (12): hud_variant(), apply_style(), backdrop_extremes(), ImGuiStyle, is_light(), is_sith(), Variant, Cyan (+4 more)

### Community 280 - "application: CamoTheme"
Cohesion: 0.15
Nodes (13): CamoTheme, kCamoCount, kCamoDdpm, kCamoDpm, kCamoFlecktarn, kCamoFlora, kCamoHud, kCamoHudLight (+5 more)

### Community 281 - "domain: net_default_law"
Cohesion: 0.18
Nodes (11): net_default_law(), NetCouplingLaw, expr, name, NetNode, initial_conditions, label, param_values (+3 more)

### Community 282 - "equations: CompositionSpec"
Cohesion: 0.17
Nodes (11): CompositionSpec, base, gammas, label, dae_nx_tag(), ExtrapolationSpec, base, label (+3 more)

### Community 283 - "equations: OpCode"
Cohesion: 0.15
Nodes (13): OpCode, OP_ADD, OP_DIV, OP_FUNC1, OP_FUNC2, OP_MUL, OP_NEG, OP_POW (+5 more)

### Community 284 - "numerics: BdfStats"
Cohesion: 0.15
Nodes (13): BdfStats, diverged, hmax, hmin, hsum, max_q, nacc, nforced (+5 more)

### Community 285 - "platform: FileImageSource"
Cohesion: 0.17
Nodes (4): ClipboardImageSource, FileImageSource, path, ImageSource

### Community 286 - "platform: Process"
Cohesion: 0.26
Nodes (5): Process, input_, output_, pid_, run()

### Community 287 - "ui: DockWindowFactory"
Cohesion: 0.15
Nodes (9): DockWindowFactory, apply_matched, available_windows, create, describe, load_state, resolve, save_state (+1 more)

### Community 288 - "ui: Request"
Cohesion: 0.15
Nodes (13): ReqKind, Apply, None, Preset, Remove, Save, Request, delay (+5 more)

### Community 289 - "desktop: Handle"
Cohesion: 0.20
Nodes (5): width, Handle, clipped, id, rect

### Community 290 - "analysis: NeuralRunPhase"
Cohesion: 0.17
Nodes (12): neural_phase_has_step_progress(), NeuralRunPhase, Baseline, Classifying, Control, Features, Finalizing, Forecast (+4 more)

### Community 291 - "application: run_next_queued"
Cohesion: 0.18
Nodes (8): AppModel::start_next_in_basins_queue(), AppModel::start_next_in_dft1d_queue(), AppModel::start_next_in_fastsync_queue(), AppModel::start_next_in_network_queue(), AppModel::start_next_in_neural_queue(), AppModel::start_next_in_order_queue(), run_next_queued(), run_next_queued_with()

### Community 292 - "plotting: PlotSeriesInput3D"
Cohesion: 0.17
Nodes (10): PlotSeriesInput3D, cmap_reverse, cmax, cmin, color, colormap, label, n_points (+2 more)

### Community 293 - "ui: LibraryListCache"
Cohesion: 0.17
Nodes (10): LibraryListCache, custom_counts, filled_at, names, sel_desc, sel_name, sel_ok, sel_rec (+2 more)

### Community 294 - "desktop: string"
Cohesion: 0.22
Nodes (3): MenuActions, reset, restore

### Community 295 - "?: AppModel::tick"
Cohesion: 0.25
Nodes (5): AppModel::tick(), autosave_order_session(), basins_phase_tick(), session_from_json_parametric_windows(), session_to_json_parametric_windows()

### Community 296 - "analysis: bifurcation_session.cpp"
Cohesion: 0.27
Nodes (5): apply_bif1d_result(), apply_bif2d_result(), BifurcationAnalysisSession::poll(), BifurcationAnalysisSession::run(), BifurcationAnalysisSession::run_async()

### Community 297 - "analysis: fastsync_session.cpp"
Cohesion: 0.27
Nodes (5): apply_fastsync_result(), build_fastsync_request(), FastSyncAnalysisSession::poll(), FastSyncAnalysisSession::run(), FastSyncAnalysisSession::run_async()

### Community 298 - "application: PrewarmWatch"
Cohesion: 0.24
Nodes (6): PrewarmWatch, changed_at, fired, kRemembered, pending, sigs

### Community 299 - "cuda: CircuitGpuRunner::build"
Cohesion: 0.22
Nodes (8): CircuitGpuRunner::build(), CircuitGpuRunner::run(), cu_err(), read_template(), EmitConfig, newton_iters, newton_max_step, pivot_min

### Community 300 - "domain: Kind #2"
Cohesion: 0.18
Nodes (11): Kind, Bifurcation, Bounds, Error, ErrT, LLE, LS, Map (+3 more)

### Community 302 - "plotting: plot_camera_3d.cpp"
Cohesion: 0.20
Nodes (3): mat_mul(), PlotCamera3D::build_mvp(), project_to_screen()

### Community 303 - "plotting: PlotCamera3D"
Cohesion: 0.18
Nodes (6): PlotCamera3D, aspect, distance, phi, target, theta

### Community 304 - "ui: gui_tree_state.h"
Cohesion: 0.33
Nodes (5): Pairs, read_line(), read_open(), write_all(), write_pairs()

### Community 305 - "ui: workspace.cpp"
Cohesion: 0.27
Nodes (6): WsRenameState, buf, target_id, draw_custom_controls_panel(), draw_custom_mode_layout(), gui_process_deferred()

### Community 306 - "resources: ExtremaInterp"
Cohesion: 0.18
Nodes (9): ExtremaInterp, haveMax, haveMin, __host__, mn, mx, n, y0 (+1 more)

### Community 307 - "desktop: Options"
Cohesion: 0.20
Nodes (10): Options, enabled, filter, height, keep_open, list, out_dir, script (+2 more)

### Community 308 - "domain: NetTopology"
Cohesion: 0.20
Nodes (10): net_topology_name(), NetTopology, AllToAll, Chain, Custom, Grid, King, Ring (+2 more)

### Community 309 - "application: ParamGroupsUi"
Cohesion: 0.20
Nodes (10): ParamGroupsUi, filter, kind, kind_req, new_path, open, rename_from, rename_to (+2 more)

### Community 310 - "application: Result"
Cohesion: 0.20
Nodes (9): Result, detail, rough, seconds, state, State, Pending, Ready (+1 more)

### Community 311 - "cuda: CachedNeuralModule"
Cohesion: 0.20
Nodes (10): CachedNeuralModule, feedback, key, lyap, mean, module, observe, order (+2 more)

### Community 312 - "domain: ProjType"
Cohesion: 0.20
Nodes (10): ProjType, ContinuationDiagram, FeatureDiagram, Phase2D, Phase3D, RecurrencePlot, Rejections, StepSize (+2 more)

### Community 313 - "domain: GpuCalibration"
Cohesion: 0.20
Nodes (10): GpuCalibration, c0_lat, c0_thr, calib_ops, device, kernel_factor, ns_lat, ns_thr (+2 more)

### Community 314 - "numerics: SpiceImportOptions"
Cohesion: 0.20
Nodes (8): SpiceImportOptions, base_dir, ideal_bjts, ideal_diodes, ideal_opamps, no_junction_caps, nullor_gain_min, vcvs_as_nullor

### Community 315 - "plotting: HeatmapColormap"
Cohesion: 0.20
Nodes (10): HeatmapColormap, LegacyGistNcar, LegacyGistRainbow, LegacyGistStern, LegacyGnuPlot, LegacyGray, LegacyInferno, LegacyNipySpectral (+2 more)

### Community 316 - "plotting: ImVec2"
Cohesion: 0.22
Nodes (7): plot_probe_note(), plot_probe_to_screen(), request_plot_screenshot(), set_screenshot_request_sink(), ToolbarMenuEntry, frame, items

### Community 317 - "ui: OrderCurveData"
Cohesion: 0.20
Nodes (9): OrderCurveData, bufs, colors, got_x, labels, markers, tags, xhi (+1 more)

### Community 318 - "application: ParametricQueueItem"
Cohesion: 0.22
Nodes (9): Kind, Bifurcation, LLE, LS, Metrics, ParametricQueueItem, index, kind (+1 more)

### Community 319 - "cuda: CpuExtremaInterp"
Cohesion: 0.22
Nodes (8): CpuExtremaInterp, haveMax, haveMin, mn, mx, n, y0, y1

### Community 320 - "cuda: CachedAdModule"
Cohesion: 0.22
Nodes (9): CachedAdModule, kernel_avg, kernel_dbscan, kernel_dbscan_warp, kernel_dbscan_warp2d, kernel_max_peaks, kernel_peaks, key (+1 more)

### Community 321 - "domain: PeakConfig"
Cohesion: 0.22
Nodes (9): clamp_peak_config(), PeakConfig, do_calculate_peaks, do_interpolate_peaks, eps_fixed_point, eps_interPeak_delta, eps_peak_delta, max_amount_of_peaks (+1 more)

### Community 322 - "numerics: EmittedKernel"
Cohesion: 0.22
Nodes (7): EmittedKernel, body, comp, n_caps, n_comp, n_vars, size

### Community 323 - "numerics: Model"
Cohesion: 0.22
Nodes (8): Model, bad, flags, in_subckt, name, p, raw, type

### Community 324 - "plotting: GpuLineSeriesSet3D"
Cohesion: 0.25
Nodes (3): GpuLineSeriesSet3D, bbox_data_, series_

### Community 325 - "plotting: PlotXBand"
Cohesion: 0.22
Nodes (7): PlotXBand, begin, color, end, label, short_label, tooltip

### Community 326 - "tests: NetworkFixture"
Cohesion: 0.28
Nodes (6): network_fixtures(), NetworkFixture, initial, name, parameters, sys

### Community 327 - "desktop: Flight"
Cohesion: 0.25
Nodes (8): Flight, dir, haze, n, off, s, seed, v

### Community 329 - "cuda: CachedBif2dModule"
Cohesion: 0.25
Nodes (8): CachedBif2dModule, kernel_dbscan, kernel_dbscan_warp, kernel_dbscan_warp2d, kernel_fused, kernel_max_peaks, key, module

### Community 330 - "domain: RqaJob"
Cohesion: 0.25
Nodes (7): operator==(), RqaJob, cfg, ic, RqaOutcome, job, res

### Community 331 - "domain: RegimeCounts"
Cohesion: 0.25
Nodes (8): RegimeCounts, data, fp, gen, osc, size, stopped, unb

### Community 332 - "domain: NetEdge"
Cohesion: 0.25
Nodes (7): NetEdge, bidirectional, from, law, to, weight_text, net_validate_laws()

### Community 333 - "equations: CdKind"
Cohesion: 0.25
Nodes (8): CdKind, Cx, Cx4, Cx4s3, Cx4s4, Cx4ss01, Cx4ss10, Real

### Community 334 - "plotting: PointMarker"
Cohesion: 0.25
Nodes (8): PointMarker, Circle, Cross, Diamond, Plus, Square, TriangleDown, TriangleUp

### Community 335 - "plotting: prefs_write_all"
Cohesion: 0.36
Nodes (5): prefs_default(), prefs_read_line(), prefs_read_open(), prefs_write_all(), legend_placement_default()

### Community 336 - "storage: write_network_config"
Cohesion: 0.50
Nodes (5): jmap_nonempty(), read_network_field(), session_from_json_network(), session_to_json_network(), write_network_config()

### Community 337 - "ui: TreeColumn"
Cohesion: 0.25
Nodes (8): TreeColumn, AddColumn, CloseColumn, DuplicateColumn, LevelColumn, NodeColumn, PowerColumn, TreeColumnCount

### Community 338 - "application: PendingScreenshot"
Cohesion: 0.29
Nodes (7): PendingScreenshot, active, frames_left, max_x, max_y, min_x, min_y

### Community 339 - "application: ThemeColorSlot"
Cohesion: 0.29
Nodes (7): ThemeColorSlot, kThemeAccent, kThemeBg, kThemeColorCount, kThemeFrame, kThemePlotBg, kThemeText

### Community 340 - "application: cleanup_plot_windows_after_removal"
Cohesion: 0.48
Nodes (6): AppModel::remove_bifurcation_diagram(), AppModel::remove_lle_curve(), AppModel::remove_ls_curve(), AppModel::remove_metrics_config(), cleanup_plot_windows_after_removal(), cleanup_queue_after_removal()

### Community 341 - "cuda: CachedModule"
Cohesion: 0.29
Nodes (7): CachedModule, kernel_dft, kernel_fused, kernel_peak, kernel_traj, key, module

### Community 342 - "domain: CircuitMultiplier"
Cohesion: 0.29
Nodes (7): CircuitMultiplier, out, x1, x2, y1, y2, z

### Community 343 - "plotting: PlotShowItems"
Cohesion: 0.29
Nodes (7): PlotShowItems, PlotShowAxes2D, PlotShowAxes3D, PlotShowColorbar, PlotShowGrid, PlotShowLegend, PlotShowSmooth

### Community 344 - "plotting: PlotRenderer::PlotRenderer"
Cohesion: 0.29
Nodes (3): PlotRenderer::ensure_fbo(), PlotRenderer::ensure_polyline_aux(), PlotRenderer::PlotRenderer()

### Community 345 - "plotting: ImU32"
Cohesion: 0.62
Nodes (6): plot_col_axis(), plot_col_border(), plot_col_grid(), plot_col_text(), plot_contrast_active(), plot_light_theme()

### Community 346 - "ui: dock_layout_menu"
Cohesion: 0.38
Nodes (6): dock_layout_menu(), file_stem(), has_file(), layouts_dir(), mode_dir(), refresh_saved()

### Community 347 - "ui: ProjectionViews"
Cohesion: 0.29
Nodes (6): ProjectionViews, fitted_generation, last_frame, view2d, view3d, viewrp

### Community 348 - "resources: lyapunov_adaptive_part.cu"
Cohesion: 0.38
Nodes (4): lyapunovLLEAdContCUDA(), lyapunovLLEAdCUDA(), lyapunovLSAdContCUDA(), lyapunovLSAdCUDA()

### Community 349 - "desktop: .next_tab"
Cohesion: 0.33
Nodes (3): ModeButton, label, mode

### Community 350 - "analysis: ClassSteps"
Cohesion: 0.33
Nodes (6): ClassSteps, bin, bins, cycle, rest, stim

### Community 351 - "application: OcrState"
Cohesion: 0.33
Nodes (5): OcrState, Done, Failed, Idle, Running

### Community 352 - "cuda: CachedContModule"
Cohesion: 0.33
Nodes (6): CachedContModule, kernel_cont, kernel_dft, kernel_peak, key, module

### Community 353 - "cuda: CachedFastSyncModule"
Cohesion: 0.33
Nodes (6): CachedFastSyncModule, kernel_fs_fill, kernel_fs_grid, kernel_fs_traj, key, module

### Community 354 - "cuda: CachedOrderModule"
Cohesion: 0.33
Nodes (6): CachedOrderModule, kernel, kernel_perf, kernel_stab, key, module

### Community 355 - "domain: AdaptiveAxisKind"
Cohesion: 0.33
Nodes (6): AdaptiveAxisKind, kAdAxisAtol, kAdAxisCtrl, kAdAxisRtol, kAdAxisSystem, kAdAxisTol

### Community 356 - "numerics: Inductor"
Cohesion: 0.33
Nodes (6): Inductor, a, b, name, p, row

### Community 357 - "plotting: GpuLineSeries3D"
Cohesion: 0.33
Nodes (4): GpuLineSeries3D, point_count, vbo, vbo_val

### Community 358 - "plotting: InkBox"
Cohesion: 0.33
Nodes (6): InkBox, skew, top, top_center, x0, x1

### Community 359 - "ui: DockLayoutPreset"
Cohesion: 0.33
Nodes (6): DockLayoutPreset, kDockColumns, kDockGrid, kDockPresetCount, kDockRows, kDockTabs

### Community 360 - "ui: PhaseSeriesStyle"
Cohesion: 0.33
Nodes (5): PhaseSeriesStyle, as_point, color, marker, point_size

### Community 361 - "resources: lle1dContinuationKernel"
Cohesion: 0.60
Nodes (5): curand_init(), curand_uniform(), curandState_t, curandStateXORWOW_t, lle1dContinuationKernel()

### Community 362 - "desktop: ShipDef"
Cohesion: 0.40
Nodes (5): ShipDef, off, s, seed, v

### Community 363 - "cuda: CachedLyapAdModule"
Cohesion: 0.40
Nodes (5): CachedLyapAdModule, kernel_lle, kernel_ls, key, module

### Community 364 - "cuda: CachedMetricsModule"
Cohesion: 0.40
Nodes (5): CachedMetricsModule, kernel, kernel_cont, key, module

### Community 365 - "domain: OrderStatus"
Cohesion: 0.40
Nodes (5): OrderStatus, ORDER_ST_DIVERGED, ORDER_ST_FLOOR, ORDER_ST_NOCONTRACT, ORDER_ST_OK

### Community 366 - "domain: EpsMode"
Cohesion: 0.40
Nodes (5): EpsMode, Absolute, FracMaxDist, FracStd, TargetRR

### Community 367 - "numerics: ErkTable"
Cohesion: 0.40
Nodes (4): ErkTable, B, M, S

### Community 369 - "plotting: SeriesPaletteId"
Cohesion: 0.40
Nodes (5): SeriesPaletteId, kSeriesPaletteCount, kSeriesPaletteDeep, kSeriesPaletteGem12, kSeriesPaletteGlow12

### Community 370 - "plotting: MathMark"
Cohesion: 0.40
Nodes (5): MathMark, r, x0, x1, y

### Community 371 - "ui: SplitMemo"
Cohesion: 0.40
Nodes (5): SplitMemo, c0, c1, len, ratio

### Community 372 - "resources: bifurcation1d.template.cu"
Cohesion: 0.60
Nodes (4): curand_init(), curand_uniform(), curandState_t, curandStateXORWOW_t

### Community 373 - "resources: fastsync_grid.template.cu"
Cohesion: 0.60
Nodes (4): curand_init(), curand_uniform(), curandState_t, curandStateXORWOW_t

### Community 374 - "resources: lle1d.template.cu"
Cohesion: 0.60
Nodes (4): curand_init(), curand_uniform(), curandState_t, curandStateXORWOW_t

### Community 375 - "resources: lle2d.template.cu"
Cohesion: 0.60
Nodes (4): curand_init(), curand_uniform(), curandState_t, curandStateXORWOW_t

### Community 376 - "tests: PhaseModule"
Cohesion: 0.40
Nodes (5): PhaseModule, engine, ready, setup_ms, step

### Community 377 - "application: LibraryEditMode"
Cohesion: 0.50
Nodes (4): LibraryEditMode, AddNew, EditExisting, None

### Community 378 - "application: InputMode"
Cohesion: 0.50
Nodes (4): InputMode, Image, Latex, Plain

### Community 380 - "equations: ImplicitKind"
Cohesion: 0.50
Nodes (4): ImplicitKind, ComplexEuler, Euler, Midpoint

### Community 381 - "equations: SchemeRow"
Cohesion: 0.50
Nodes (4): SchemeRow, name, order, symmetric

### Community 382 - "numerics: DopriTable"
Cohesion: 0.50
Nodes (3): DopriTable, B, M

### Community 383 - "numerics: Edge"
Cohesion: 0.50
Nodes (4): Edge, a, b, name

### Community 384 - "plotting: MathExtent"
Cohesion: 0.50
Nodes (4): MathExtent, ascent, descent, width

### Community 386 - "vcpkg.json: vcpkg.json"
Cohesion: 0.50
Nodes (3): dependencies, name, version-string

### Community 388 - "plotting: PrefsField"
Cohesion: 0.67
Nodes (3): PrefsField, key, PlotWindowPrefs

## Knowledge Gaps
- **5797 isolated node(s):** `light`, `veil`, `popup`, `text`, `frame` (+5792 more)
  These have ≤1 connection - possible missing edges. (Counts symbols only; 6872 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **22 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `map` connect `domain: map` to `application: AppModel`, `domain: NetworkConfig`, `tests: compare`, `application: TrajTimeEstimator`, `ui: plot_widgets.cpp`, `application: SystemEditor`, `domain: SystemRecord`, `?: gui_common.h`, `equations: SparseLu`, `ui: item_w`, `application: app_broadcast.cpp`, `ui: readable_text`, `equations: adaptive_codegen.cpp`, `equations: draw_library_editor`, `plotting: Plot3DView::render`, `domain: BifurcationDiagramConfig`, `domain: net_default_law`, `domain: OrderConfig`, `tests: codegen.hpp`, `plotting: plot_legend.cpp`, `domain: param_groups.h`, `domain: CustomTabSharedConfig`, `analysis: network_session.cpp`, `plotting: plot_axis.cpp`, `domain: FastSyncConfig`, `analysis: TreeSession`, `domain: LSCurveConfig`, `domain: PhaseAnalysisState`, `application: AppSettings`, `ui: gui_tree_state.h`, `ui: draw_composition_builder`, `tests: artifacts.h`, `domain: BasinsConfig`, `tests: library_test.cpp`, `plotting: PlotWindowPrefs`, `equations: Parser`, `domain: Dft1DConfig`, `domain: LLECurveConfig`, `analysis: tree_session.cpp`, `domain: SignalMetricsConfig`, `domain: NeuralState`, `numerics: string`, `numerics: SpiceImportResult`, `numerics: Deck`, `numerics: Model`, `plotting: Plot2DView::render`, `numerics: Builder`, `ui: field_names.cpp`, `storage: write_network_config`, `analysis: custom_session.cpp`, `storage: session_json.cpp`, `domain: NeuralSource`, `numerics: circuit_synth.cpp`, `equations: sysparse.hpp`, `storage: system_library.cpp`, `tests: dae_test.cpp`, `analysis: PhaseRunInputs`, `tests: spice_test.cpp`, `desktop: Sweep`, `storage: JP`, `application: dae_ir.h`, `storage: record_from_json`, `application: string`?**
  _High betweenness centrality (0.183) - this node is a cross-community bridge._
- **What connects `light`, `veil`, `popup` to the rest of the system?**
  _5797 weakly-connected nodes found - possible missing edges._
- **Should `application: AppModel` be split into smaller, more focused modules?**
  _Cohesion score 0.011299435028248588 - nodes in this community are weakly interconnected._
- **Why does `numb` connect `cuda: numb` to `resources: ucuda_adaptive.cuh`, `domain: BasinsRequest`, `resources: ucuda_hp.h`, `resources: neural.template.cu`, `resources: UcudaBdfCore`, `cuda: fail`, `cuda: CpuMetricsAccum`, `cuda: engine_runtime.cpp`, `cuda: KrsCpuStep`, `resources: cudaLibrary.cuh`, `numerics: CpuAdaptiveKrs`, `numerics: krs_cpu.cpp`, `domain: Config`, `resources: PeakStreamNU`, `resources: ExtremaInterp`, `cuda: isinf`, `domain: configCUDA.h`, `cuda: CpuExtremaInterp`, `resources: MetricsAccum`, `resources: NeuralSpikeArgs`, `domain: FastSyncRequest`, `cuda: NvrtcEngine::run_adaptive_endpoint`, `cuda: MetricsAxes`, `resources: NeuralStepArgs`, `resources: lle1dContinuationKernel`, `cuda: PeakStream`, `resources: UcudaCtlConst`?**
  _High betweenness centrality (0.105) - this node is a cross-community bridge._
- **Should `resources: ucuda_adaptive.cuh` be split into smaller, more focused modules?**
  _Cohesion score 0.03257270693512304 - nodes in this community are weakly interconnected._
- **Why does `AppModel` connect `application: AppModel` to `application: TrajTimeEstimator`, `ui: item_w`, `application: BasinsQueueItem`, `application: Dft1DQueueItem`, `application: FastSyncQueueItem`, `application: NetworkQueueItem`, `application: OrderQueueItem`, `ui: ParametricPlotWindow`, `application: app_broadcast.cpp`, `domain: map`, `application: run_next_queued`, `analysis: BasinsAnalysisSession`, `analysis: TrajWork`, `application: PrewarmWatch`, `analysis: TreeSession`, `application: NetworkViewState`, `application: ParametricQueueItem`, `domain: Kind`, `analysis: BifurcationAnalysisSession`, `analysis: LLEAnalysisSession`, `analysis: LyapunovSpectrumAnalysisSession`, `application: Dft1DPlotWindow`, `application: NeuralViewState`, `application: PendingScreenshot`, `application: app_queues.cpp`, `analysis: NetworkSession`, `domain: OrderPlotWindow`, `application: AppMode`, `analysis: Dft1DAnalysisSession`, `analysis: OrderAnalysisSession`, `application: LibraryEditMode`, `analysis: SignalMetricsAnalysisSession`?**
  _High betweenness centrality (0.077) - this node is a cross-community bridge._
- **Should `plotting: PlotRenderer` be split into smaller, more focused modules?**
  _Cohesion score 0.015625 - nodes in this community are weakly interconnected._