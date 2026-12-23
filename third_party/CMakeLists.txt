find_package(OpenGL REQUIRED)
find_package(Threads REQUIRED)

# Pin all GUI dependencies to compatible revisions on both platforms.
FetchContent_Declare(imgui GIT_REPOSITORY https://github.com/ocornut/imgui.git
    GIT_TAG b61e56346a92cfcaf1f43a545ca37b0b32239654 SOURCE_SUBDIR ucuda-no-cmake)
FetchContent_Declare(implot GIT_REPOSITORY https://github.com/epezent/implot.git
    GIT_TAG 524f9fcd48d76c13fdf94c5ffbba8787a1ff7e39 SOURCE_SUBDIR ucuda-no-cmake)
FetchContent_Declare(implot3d GIT_REPOSITORY https://github.com/brenocq/implot3d.git
    GIT_TAG 41ae3e447c0de20ecab95d38a4b4dc0835a3efc2 SOURCE_SUBDIR ucuda-no-cmake)
# These libraries are built below, avoiding their demo/test subprojects.
FetchContent_MakeAvailable(imgui implot implot3d)
find_package(glfw3 3.3 QUIET)
if(NOT TARGET glfw)
    set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
    set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(glfw GIT_REPOSITORY https://github.com/glfw/glfw.git
        GIT_TAG a74efa0d5628b74adc0426af4c5710e287fa7c2c)
    FetchContent_MakeAvailable(glfw)
endif()
set(ucuda_imgui_widgets ${imgui_SOURCE_DIR}/imgui_widgets.cpp)
if(U_CUDA_UI_TESTS OR WIN32)
    # BeginCombo reports no label to the Test Engine (InputText, Checkbox and the rest do), so UI
    # scripts and live MCP inspection need the label. Compile a copy with this one hook added.
    file(READ ${imgui_SOURCE_DIR}/imgui_widgets.cpp ucuda_widgets_src)
    set(ucuda_combo_anchor "    bool popup_open = IsPopupOpen(popup_id, ImGuiPopupFlags_None);\n    if (pressed && !popup_open)")
    string(FIND "${ucuda_widgets_src}" "${ucuda_combo_anchor}" ucuda_combo_at)
    if(ucuda_combo_at EQUAL -1)
        message(FATAL_ERROR "imgui_widgets.cpp changed: BeginCombo anchor for the Test Engine label hook not found")
    endif()
    string(REPLACE "${ucuda_combo_anchor}"
        "    bool popup_open = IsPopupOpen(popup_id, ImGuiPopupFlags_None);\n    IMGUI_TEST_ENGINE_ITEM_INFO(id, label, g.LastItemData.StatusFlags | ImGuiItemStatusFlags_Openable | (popup_open ? ImGuiItemStatusFlags_Opened : 0)); // U-CUDA UI tests\n    if (pressed && !popup_open)"
        ucuda_widgets_src "${ucuda_widgets_src}")
    set(ucuda_imgui_widgets ${CMAKE_CURRENT_BINARY_DIR}/imgui_widgets_te.cpp)
    file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/imgui_widgets_te.cpp.in "${ucuda_widgets_src}")
    configure_file(${CMAKE_CURRENT_BINARY_DIR}/imgui_widgets_te.cpp.in ${ucuda_imgui_widgets} COPYONLY)
endif()
add_library(ucuda_gui_dependencies STATIC
    ${imgui_SOURCE_DIR}/imgui.cpp ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp ${ucuda_imgui_widgets}
    ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp
    ${implot_SOURCE_DIR}/implot.cpp ${implot_SOURCE_DIR}/implot_items.cpp
    ${implot3d_SOURCE_DIR}/implot3d.cpp ${implot3d_SOURCE_DIR}/implot3d_items.cpp
    ${implot3d_SOURCE_DIR}/implot3d_meshes.cpp)
target_include_directories(ucuda_gui_dependencies PUBLIC ${imgui_SOURCE_DIR} ${imgui_SOURCE_DIR}/backends
    ${implot_SOURCE_DIR} ${implot3d_SOURCE_DIR})
target_link_libraries(ucuda_gui_dependencies PUBLIC glfw OpenGL::GL ${CMAKE_DL_LIBS})
if(U_CUDA_UI_TESTS)
    # Dear ImGui Test Engine, tag v1.92.8 to match imgui v1.92.8-docking above.
    # Licence: imgui_test_engine/LICENSE.txt (free for individuals and educational use).
    FetchContent_Declare(imgui_test_engine GIT_REPOSITORY https://github.com/ocornut/imgui_test_engine.git
        GIT_TAG 7be88e7fa267f251c7271a33d72b1aa5ca04a4cb SOURCE_SUBDIR ucuda-no-cmake)
    FetchContent_MakeAvailable(imgui_test_engine)
    set(ucuda_te_dir ${imgui_test_engine_SOURCE_DIR}/imgui_test_engine)
    target_sources(ucuda_gui_dependencies PRIVATE
        ${ucuda_te_dir}/imgui_capture_tool.cpp ${ucuda_te_dir}/imgui_te_context.cpp
        ${ucuda_te_dir}/imgui_te_coroutine.cpp ${ucuda_te_dir}/imgui_te_engine.cpp
        ${ucuda_te_dir}/imgui_te_exporters.cpp ${ucuda_te_dir}/imgui_te_perftool.cpp
        ${ucuda_te_dir}/imgui_te_ui.cpp ${ucuda_te_dir}/imgui_te_utils.cpp)
    target_include_directories(ucuda_gui_dependencies PUBLIC ${imgui_test_engine_SOURCE_DIR} ${ucuda_te_dir})
    # Its stb_image_write copy stays file-local: ucuda_platform links its own implementation.
    set_source_files_properties(${ucuda_te_dir}/imgui_capture_tool.cpp PROPERTIES COMPILE_DEFINITIONS STB_IMAGE_WRITE_STATIC)
    # The hooks must be compiled into imgui itself and seen identically by every user of imgui.h.
    target_compile_definitions(ucuda_gui_dependencies PUBLIC
        "IMGUI_USER_CONFIG=\"imgui_te_imconfig.h\""
        IMGUI_TEST_ENGINE_ENABLE_COROUTINE_STDTHREAD_IMPL=1)
elseif(WIN32)
    # Only the item callbacks, implemented in the desktop app. No test engine runtime.
    target_compile_definitions(ucuda_gui_dependencies PUBLIC IMGUI_ENABLE_TEST_ENGINE UCUDA_LIVE_ITEMS)
endif()
if(MSVC)
    # MSBuild expects an actual PDB filename when copying static-library symbols.
    set_target_properties(glfw PROPERTIES COMPILE_PDB_NAME glfw)
    set_target_properties(ucuda_gui_dependencies PROPERTIES COMPILE_PDB_NAME ucuda_gui_dependencies)
endif()


add_library(ucuda_glad STATIC glad/src/glad.c)
if(MSVC)
    set_target_properties(ucuda_glad PROPERTIES COMPILE_PDB_NAME ucuda_glad)
endif()
target_include_directories(ucuda_glad PUBLIC glad/include)
target_link_libraries(ucuda_glad PUBLIC OpenGL::GL ${CMAKE_DL_LIBS})
