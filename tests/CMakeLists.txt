# Historical CTest names retained for existing scripts; the suite checks fixed and upstream adaptive integration.
add_executable(adaptive_test adaptive_test.cpp)
target_link_libraries(adaptive_test PRIVATE nlohmann_json::nlohmann_json ucuda::application ucuda::analysis ucuda::cuda ucuda::numerics ucuda::storage ucuda::platform CUDA::cuda_driver)
ucuda_runtime(adaptive_test)
# Численные сравнения пишутся в эталон регрессии (кейсы upstream.adaptive.*), см. approx().
target_compile_definitions(adaptive_test PRIVATE UCUDA_TEST_ARTIFACTS)
add_test(NAME adaptive_cpu COMMAND adaptive_test)
add_test(NAME adaptive_gpu COMMAND adaptive_test --gpu)
set_tests_properties(adaptive_gpu PROPERTIES SKIP_RETURN_CODE 77)
set_tests_properties(adaptive_cpu adaptive_gpu PROPERTIES RUN_SERIAL TRUE TIMEOUT 180)
# The full GPU suite also compiles each generated scheme with NVRTC.
set_tests_properties(adaptive_gpu PROPERTIES TIMEOUT 600)

# Module boundaries the compiler cannot see (includes that compile through a transitive path).
add_test(NAME layer_rules COMMAND ${CMAKE_COMMAND} -DROOT=${PROJECT_SOURCE_DIR} -P ${CMAKE_CURRENT_SOURCE_DIR}/layer_rules.cmake)
# The classic Visual Studio project compiles the same library sources as CMake.
add_test(NAME vcxproj_sync COMMAND ${CMAKE_COMMAND} -DROOT=${PROJECT_SOURCE_DIR} -P ${CMAKE_CURRENT_SOURCE_DIR}/vcxproj_sync.cmake)

add_executable(architecture_test architecture_test.cpp)
target_link_libraries(architecture_test PRIVATE ucuda::application ucuda::storage)
ucuda_runtime(architecture_test)
add_test(NAME architecture COMMAND architecture_test)

add_executable(tree_test tree_test.cpp)
target_link_libraries(tree_test PRIVATE ucuda::application ucuda::storage)
ucuda_runtime(tree_test)
add_test(NAME tree COMMAND tree_test)

if(WIN32)
    add_executable(vector_codegen_test vector_codegen_test.cpp)
    target_link_libraries(vector_codegen_test PRIVATE ucuda::analysis ucuda::platform)
    ucuda_runtime(vector_codegen_test)
    add_test(NAME vector_codegen_cpu COMMAND vector_codegen_test)
    set_tests_properties(vector_codegen_cpu PROPERTIES LABELS "regression;cpu")

    add_executable(native_precision_test native_precision_test.cpp)
    target_link_libraries(native_precision_test PRIVATE ucuda::platform ucuda::analysis ucuda::cuda ucuda::storage)
    ucuda_runtime(native_precision_test)
    add_test(NAME native_precision_gpu COMMAND native_precision_test)
    set_tests_properties(native_precision_gpu PROPERTIES LABELS "regression;gpu" SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 300)

    # This executable supplies its own mock worker and a private GPU lock.
    add_executable(precision_jobs_test precision_jobs_test.cpp)
    target_include_directories(precision_jobs_test PRIVATE ../libs/application/include ../libs/platform/include)
    add_test(NAME precision_jobs_cpu COMMAND precision_jobs_test)
    set_tests_properties(precision_jobs_cpu PROPERTIES LABELS "regression;cpu" RUN_SERIAL TRUE TIMEOUT 60)
    set(precision_tests vector_codegen_test native_precision_test precision_jobs_test)
endif()

add_executable(lyapclass_cpu lyapclass_cpu.cpp)
add_test(NAME lyapclass_cpu COMMAND lyapclass_cpu)
if(TARGET ucuda_run)
    set_property(TARGET ucuda_run PROPERTY EXCLUDE_FROM_ALL FALSE)
    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME lyapclass_gpu COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/lyapclass_gpu.py" "$<TARGET_FILE:ucuda_run>")
        set_tests_properties(lyapclass_gpu PROPERTIES RUN_SERIAL TRUE SKIP_RETURN_CODE 77 TIMEOUT 900)
    endif()
endif()

add_executable(gpu_smoke gpu_smoke.cpp)
target_link_libraries(gpu_smoke PRIVATE ucuda::cuda ucuda::platform CUDA::cuda_driver)
ucuda_runtime(gpu_smoke)
add_test(NAME gpu_smoke COMMAND gpu_smoke)
set_tests_properties(gpu_smoke PROPERTIES SKIP_RETURN_CODE 77)

add_executable(fastsync_anderson_test fastsync_anderson_test.cpp)
target_link_libraries(fastsync_anderson_test PRIVATE ucuda::cuda ucuda::platform CUDA::cuda_driver)
ucuda_runtime(fastsync_anderson_test)
add_test(NAME fastsync_anderson_gpu COMMAND fastsync_anderson_test)
set_tests_properties(fastsync_anderson_gpu PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu")

add_executable(fastsync_riccati_test fastsync_riccati_test.cpp)
target_link_libraries(fastsync_riccati_test PRIVATE ucuda::cuda ucuda::equations ucuda::platform CUDA::cuda_driver)
ucuda_runtime(fastsync_riccati_test)
add_test(NAME fastsync_riccati_gpu COMMAND fastsync_riccati_test)
set_tests_properties(fastsync_riccati_gpu PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu")

add_executable(neural_cuba_test neural_cuba_test.cpp)
target_link_libraries(neural_cuba_test PRIVATE ucuda::cuda ucuda::platform CUDA::cuda_driver)
ucuda_runtime(neural_cuba_test)
add_test(NAME neural_cuba_oracle COMMAND neural_cuba_test --oracle-only)
add_test(NAME neural_cuba_gpu COMMAND neural_cuba_test)
set_tests_properties(neural_cuba_oracle PROPERTIES LABELS "regression;cpu" TIMEOUT 30)
set_tests_properties(neural_cuba_gpu PROPERTIES LABELS "regression;gpu" RUN_SERIAL TRUE TIMEOUT 120 SKIP_RETURN_CODE 77)

add_executable(neural_classifier_test neural_classifier_test.cpp)
target_link_libraries(neural_classifier_test PRIVATE ucuda::analysis ucuda::cuda ucuda::storage ucuda::platform CUDA::cuda_driver)
ucuda_runtime(neural_classifier_test)
add_test(NAME neural_classifier_cpu COMMAND neural_classifier_test --cpu)
add_test(NAME neural_classifier_gpu COMMAND neural_classifier_test)
set_tests_properties(neural_classifier_cpu PROPERTIES LABELS "regression;cpu" TIMEOUT 30)
set_tests_properties(neural_classifier_gpu PROPERTIES LABELS "regression;gpu" RUN_SERIAL TRUE TIMEOUT 120 SKIP_RETURN_CODE 77)

add_executable(neural_results_test neural_results_test.cpp)
target_link_libraries(neural_results_test PRIVATE ucuda::application ucuda::analysis ucuda::storage ucuda::platform CUDA::cuda_driver)
ucuda_runtime(neural_results_test)
add_test(NAME neural_results_cpu COMMAND neural_results_test)
add_test(NAME neural_results_gpu COMMAND neural_results_test --gpu)
set_tests_properties(neural_results_cpu PROPERTIES LABELS "regression;cpu" TIMEOUT 30)
set_tests_properties(neural_results_gpu PROPERTIES LABELS "regression;gpu" RUN_SERIAL TRUE TIMEOUT 120 SKIP_RETURN_CODE 77)

add_executable(neural_forecast_test neural_forecast_test.cpp)
target_link_libraries(neural_forecast_test PRIVATE ucuda::analysis ucuda::cuda ucuda::platform CUDA::cuda_driver)
ucuda_runtime(neural_forecast_test)
add_test(NAME neural_forecast_gpu COMMAND neural_forecast_test)
add_test(NAME neural_closed_loop_lyapunov_gpu COMMAND neural_forecast_test --lyapunov)
add_test(NAME neural_conditional_lyapunov_gpu COMMAND neural_forecast_test --conditional)
set_tests_properties(neural_forecast_gpu neural_closed_loop_lyapunov_gpu neural_conditional_lyapunov_gpu PROPERTIES
    LABELS "regression;gpu" RUN_SERIAL TRUE TIMEOUT 180 SKIP_RETURN_CODE 77)

if(UNIX)
    add_executable(platform_test platform_test.cpp)
    target_link_libraries(platform_test PRIVATE ucuda::numerics ucuda::ocr ucuda::platform)
    ucuda_runtime(platform_test)
    target_compile_definitions(platform_test PRIVATE U_CUDA_TEST_SOURCE="$<TARGET_FILE_DIR:platform_test>/kernels")
    add_test(NAME platform COMMAND platform_test)
endif()

include(TestDependencies.cmake)
include(GoogleTest)
find_package(Git REQUIRED)
find_program(ucuda_nvidia_smi nvidia-smi)
if(NOT ucuda_nvidia_smi)
    set(ucuda_nvidia_smi "")
endif()
add_executable(ucuda_regression regression_main.cpp regression_test.cpp artifacts_test.cpp parity/compare_test.cpp)
target_link_libraries(ucuda_regression PRIVATE GTest::gtest nlohmann_json::nlohmann_json
    ucuda::analysis ucuda::cuda ucuda::storage ucuda::numerics ucuda::platform CUDA::cuda_driver)
ucuda_runtime(ucuda_regression)
target_compile_definitions(ucuda_regression PRIVATE UCUDA_TEST_SOURCE="${PROJECT_SOURCE_DIR}")
add_executable(ucuda_parity_compare parity/compare.cpp)
target_link_libraries(ucuda_parity_compare PRIVATE nlohmann_json::nlohmann_json)
add_executable(ucuda_parity_observations parity/observations.cpp)
target_link_libraries(ucuda_parity_observations PRIVATE nlohmann_json::nlohmann_json ucuda::application ucuda::cuda ucuda::numerics ucuda::storage ucuda::platform CUDA::cuda_driver)
ucuda_runtime(ucuda_parity_observations)
add_test(NAME parity_observations COMMAND ucuda_parity_observations)
set_tests_properties(parity_observations PROPERTIES LABELS "regression;gpu" RUN_SERIAL TRUE TIMEOUT 120)
set_target_properties(ucuda_parity_compare PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/$<CONFIG>")
if(WIN32)
    target_sources(ucuda_parity_compare PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/utf8.manifest")
    target_sources(ucuda_parity_observations PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/utf8.manifest")
endif()
gtest_discover_tests(ucuda_regression TEST_PREFIX "numerical." TEST_LIST UC_REGRESSION_TESTS
    DISCOVERY_MODE PRE_TEST NO_PRETTY_VALUES)
add_executable(ucuda_dae_tests regression_main.cpp dae_gtest.cpp)
target_link_libraries(ucuda_dae_tests PRIVATE GTest::gtest nlohmann_json::nlohmann_json ucuda::analysis ucuda::cuda ucuda::storage ucuda::numerics ucuda::platform CUDA::cuda_driver)
target_compile_definitions(ucuda_dae_tests PRIVATE UCUDA_TEST_ARTIFACTS UCUDA_TEST_GTEST UCUDA_TEST_SUITE="dae")
ucuda_runtime(ucuda_dae_tests)
gtest_discover_tests(ucuda_dae_tests TEST_PREFIX "numerical." TEST_LIST UC_DAE_TESTS DISCOVERY_MODE PRE_TEST)
set_property(DIRECTORY APPEND PROPERTY TEST_INCLUDE_FILES "${CMAKE_CURRENT_SOURCE_DIR}/LabelTests.cmake")

set(upstream_targets)
# adaptive / architecture / gpu_smoke checks live in the canonical tests above (one file each).
foreach(test krs_cpu sessions tabs network library spice prune)
    add_executable(upstream_${test} u-cuda/${test}_test.cpp)
    target_link_libraries(upstream_${test} PRIVATE nlohmann_json::nlohmann_json ucuda::application ucuda::cuda ucuda::storage ucuda::numerics ucuda::platform CUDA::cuda_driver CUDA::nvrtc)
    ucuda_runtime(upstream_${test})
    target_compile_definitions(upstream_${test} PRIVATE UCUDA_TEST_SOURCE="${PROJECT_SOURCE_DIR}" UCUDA_TEST_ARTIFACTS UCUDA_TEST_SUITE="${test}")
    if(test STREQUAL network)
        target_compile_definitions(upstream_${test} PRIVATE UCUDA_NETWORK_DIAGNOSTICS)
    endif()
    add_test(NAME upstream_${test} COMMAND upstream_${test})
    if(test MATCHES "^(krs_cpu|architecture|sessions|spice)$")
        set(backend cpu)
    else()
        set(backend gpu)
    endif()
    set_tests_properties(upstream_${test} PROPERTIES LABELS "regression;${backend}" RUN_SERIAL TRUE TIMEOUT 3600 SKIP_RETURN_CODE 77)
    list(APPEND upstream_targets upstream_${test})
endforeach()
if(WIN32)
    add_executable(upstream_kicad u-cuda/kicad_test.cpp)
    target_link_libraries(upstream_kicad PRIVATE ucuda::analysis ucuda::cuda ucuda::numerics ucuda::platform CUDA::cuda_driver)
    ucuda_runtime(upstream_kicad)
    add_test(NAME upstream_kicad COMMAND upstream_kicad)
    set_tests_properties(upstream_kicad PROPERTIES LABELS "regression;cpu;external" TIMEOUT 1800 SKIP_RETURN_CODE 77)
    list(APPEND upstream_targets upstream_kicad)
endif()

add_executable(ucuda_benchmark performance_benchmark.cpp)
target_link_libraries(ucuda_benchmark PRIVATE benchmark::benchmark ucuda::analysis ucuda::cuda ucuda::numerics ucuda::platform CUDA::cuda_driver)
ucuda_runtime(ucuda_benchmark)

add_executable(ucuda_test_tool test_tool.cpp)
target_link_libraries(ucuda_test_tool PRIVATE nlohmann_json::nlohmann_json ucuda::cuda ucuda::platform CUDA::nvrtc CUDA::cuda_driver)
ucuda_runtime(ucuda_test_tool)
string(SHA256 ucuda_test_flags "${CMAKE_CXX_FLAGS}|${CMAKE_CXX_FLAGS_RELEASE}|${CMAKE_CUDA_FLAGS}|${CMAKE_CUDA_FLAGS_RELEASE}|${CMAKE_CUDA_ARCHITECTURES}")
target_compile_definitions(ucuda_test_tool PRIVATE
    UCUDA_TEST_SOURCE="${PROJECT_SOURCE_DIR}"
    UCUDA_TEST_BUILD="${CMAKE_BINARY_DIR}"
    UCUDA_TEST_CTEST="${CMAKE_CTEST_COMMAND}"
    UCUDA_TEST_GIT="${GIT_EXECUTABLE}"
    UCUDA_TEST_COMPILER="${CMAKE_CXX_COMPILER_ID}-${CMAKE_CXX_COMPILER_VERSION}"
    UCUDA_TEST_CUDA_COMPILER="${CMAKE_CUDA_COMPILER_VERSION}"
    UCUDA_TEST_SYSTEM="${CMAKE_SYSTEM_NAME}-${CMAKE_SYSTEM_VERSION}"
    UCUDA_TEST_NVIDIA_SMI="${ucuda_nvidia_smi}"
    UCUDA_TEST_CONFIGURATION="$<CONFIG>"
    UCUDA_TEST_BUILD_FLAGS="${ucuda_test_flags}"
    UCUDA_BENCHMARK_NAME="$<TARGET_FILE_NAME:ucuda_benchmark>")
target_compile_definitions(ucuda_regression PRIVATE UCUDA_TEST_TOOL="$<TARGET_FILE:ucuda_test_tool>")
add_dependencies(ucuda_regression ucuda_test_tool)
set_tests_properties(adaptive_cpu architecture tree PROPERTIES LABELS "regression;cpu")
set_tests_properties(adaptive_gpu PROPERTIES LABELS "regression;gpu")
set_tests_properties(gpu_smoke PROPERTIES LABELS "smoke;regression;gpu")
if(UNIX)
    set_tests_properties(platform PROPERTIES LABELS "regression;cpu")
endif()
set(U_CUDA_TEST_BACKEND "all" CACHE STRING "Test backend: all, cpu, gpu")
if(WIN32)
    # Keep CRT argv, filesystem paths and JSON reasons UTF-8 on Windows too.
    foreach(test_target adaptive_test architecture_test tree_test gpu_smoke neural_cuba_test neural_classifier_test neural_results_test neural_forecast_test ucuda_regression ucuda_dae_tests
            ucuda_benchmark ucuda_test_tool ${upstream_targets} ${precision_tests})
        target_sources(${test_target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/utf8.manifest")
    endforeach()

    # Match the desktop file dialog's CP_ACP environment, without utf8.manifest.
    add_executable(precision_export_test precision_export_test.cpp)
    target_link_libraries(precision_export_test PRIVATE ucuda_export_format)
    target_compile_options(precision_export_test PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/utf-8>)
    add_test(NAME precision_export_cpu COMMAND precision_export_test)
    set_tests_properties(precision_export_cpu PROPERTIES LABELS "regression;cpu")
    add_test(NAME precision_cleanup COMMAND powershell.exe -NoProfile -File "${PROJECT_SOURCE_DIR}/tools/precision/test_clear_results.ps1")
    set_tests_properties(precision_cleanup PROPERTIES LABELS "regression;cpu")
    list(APPEND precision_tests precision_export_test)
endif()
set_property(CACHE U_CUDA_TEST_BACKEND PROPERTY STRINGS all cpu gpu)
set(U_CUDA_TEST_CASES "" CACHE STRING "Optional CTest name regular expression")
set(U_CUDA_TEST_BENCHMARKS "" CACHE STRING "Optional Google Benchmark name regular expression")
set(U_CUDA_TEST_BASELINE "${PROJECT_SOURCE_DIR}/tests/baselines/active.json" CACHE FILEPATH "Accepted baseline")
foreach(mode smoke regression performance all)
    set(check_targets ucuda_test_tool ucuda_regression gpu_smoke)
    if(mode STREQUAL regression OR mode STREQUAL all)
        list(APPEND check_targets ucuda_dae_tests ucuda_parity_observations adaptive_test architecture_test tree_test neural_cuba_test neural_classifier_test neural_results_test neural_forecast_test ${upstream_targets} ${precision_tests})
    endif()
    if(mode STREQUAL performance OR mode STREQUAL all)
        list(APPEND check_targets ucuda_benchmark)
    endif()
    add_custom_target(check-${mode}
        COMMAND $<TARGET_FILE:ucuda_test_tool> run --mode ${mode} --backend "${U_CUDA_TEST_BACKEND}"
            --baseline "${U_CUDA_TEST_BASELINE}" --cases "${U_CUDA_TEST_CASES}" --benchmarks "${U_CUDA_TEST_BENCHMARKS}"
        DEPENDS ${check_targets}
        USES_TERMINAL VERBATIM)
endforeach()
