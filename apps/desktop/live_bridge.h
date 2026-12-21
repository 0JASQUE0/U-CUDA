#pragma once
#ifdef _WIN32
#include "live_native.h"
#include "live_precision.h"
#include "live_ui.h"

// Enabled explicitly (--mcp or Ctrl+Shift+M). No access to other windows or
// desktop contents. A screenshot is taken from this context's back buffer.
namespace ucuda_live {
inline std::string title() {
    const auto name = native_precision();
    if (name == "quad") return "U-CUDA [Experimental TL Quad GPU trajectory (ParametricEngine), f64 I/O]";
    if (name == "octuple") return "U-CUDA [Experimental TL Octuple GPU trajectory (ParametricEngine), f64 I/O]";
    return name == "double" ? "U-CUDA" : "U-CUDA [Invalid TL mode]";
}

class Bridge {
    Pipe pipe_;
    Native native_;
    LiveUi ui_;
    ucuda::precision::Lab jobs_;
    fs::path output_;
    bool isolated_ = false, capturing_ = false;
    unsigned frame_ = 0;

    std::string dispatch(AppModel& m, SystemLibrary& lib, GuiCallbacks& cb,
                         const std::string& action, const Fields& args) {
        if (action == "state") {
            std::string out = "{\"instance\":" + quote(pipe_.instance) + ",\"system\":" + quote(m.name)
                + ",\"isolated\":" + (isolated_ ? "true" : "false")
                + ",\"native_precision\":" + quote(native_precision())
                + ",\"tab\":" + quote(tabs().at((int)m.app_mode))
                + ",\"tabs\":" + visible_tabs(m)
                + ",\"output\":" + quote(output_.u8string())
                + ",\"busy\":" + (m.any_gpu_job_in_flight() ? "true" : "false")
                + ",\"systems\":" + list_json(lib.list());
            out += ",\"precision\":" + precision_jobs::command(jobs_, m, "tl_status", {});
            return out + "}";
        }
        if (action == "select_system" || action == "native_open" ||
            action == "native_run" || action == "native_edit") ui_.invalidate();
        if (action == "select_system") {
            if (!isolated_) return error("Open a separate managed instance for another system");
            if (m.any_gpu_job_in_flight()) return error("Busy");
            auto system = field(args, "system");
            auto names = lib.list();
            if (std::find(names.begin(), names.end(), system) == names.end()) return error("System not in library");
            apply_system_switch(m, lib, system);
            if (m.name != system || m.loaded_name != system) return error("Could not open system");
            return "{\"system\":" + quote(m.name) + "}";
        }
        if (action == "screenshot") { capturing_ = true; return {}; }
        if (action.rfind("ui_", 0) == 0) return ui_.request(m, cb, action, args, isolated_);
        if (action.rfind("native_", 0) == 0) return native_.request(m, cb, action, args, output_);
        if (action == "tl_run" || action == "tl_status" || action == "tl_cancel" ||
            action == "tl_view" || action == "tl_compare" || action == "tl_export")
            return precision_jobs::command(jobs_, m, action, args);
        return error("Unknown operation");
    }
public:
    bool enable(GLFWwindow* window) {
        if (pipe_.enabled()) return true;
        try {
            const char* local = std::getenv("LOCALAPPDATA");
            if (!local || !*local) return false;
            const char* profile = std::getenv("U_CUDA_MCP_PROFILE");
            const char* library = std::getenv("U_CUDA_LIBRARY");
            isolated_ = profile && *profile && library && *library &&
                        fs::equivalent(fs::path(profile) / "library", fs::path(library));
            output_ = fs::path(local) / "U-CUDA" / "Research" / pipe_.instance / "exports";
            fs::create_directories(output_);
            // Sharing an existing window must preserve its precision results and resumable grids.
            if (isolated_ && _wputenv_s(L"U_CUDA_MCP_OUTPUT", output_.c_str())) return false;
            if (!pipe_.start()) return false;
            glfwSetWindowTitle(window, (title() + " | MCP " + pipe_.instance).c_str());
            return true;
        } catch (const std::exception& e) { std::fprintf(stderr, "MCP: %s\n", e.what()); return false; }
    }

    void poll(GLFWwindow* window, AppModel& m, SystemLibrary& lib, GuiCallbacks& cb) {
        jobs_.tick(m.any_gpu_job_in_flight());
        native_.tick(m);
        cb.requested_mode = cb.requested_parametric_group = cb.requested_layout = -1;
        if (ImGui::GetIO().KeyCtrl && ImGui::GetIO().KeyShift && ImGui::IsKeyPressed(ImGuiKey_M, false)) {
            if (pipe_.enabled()) {
                ui_.cancel();
                pipe_.stop();
                glfwSetWindowTitle(window, title().c_str());
            } else if (!enable(window)) std::fprintf(stderr, "MCP endpoint unavailable\n");
        }
        pipe_.poll([&](const std::string& op, const Fields& fields) { return dispatch(m, lib, cb, op, fields); });
    }

    void before_frame() { ui_.before_frame(pipe_); }
    void shutdown() { jobs_.stop(); }

    void after_render(int width, int height, const AppModel& m) {
        ui_.rendered(pipe_, m);
        if (!capturing_) return;
        capturing_ = false;
        try {
            if (width <= 0 || height <= 0 || width > 8192 || height > 8192)
                throw std::runtime_error("Restore the application window before taking a screenshot");
            std::vector<unsigned char> data((size_t)width * height * 4);
            GLint alignment = 0;
            glGetIntegerv(GL_PACK_ALIGNMENT, &alignment);
            glPixelStorei(GL_PACK_ALIGNMENT, 1);
            glReadPixels(0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, data.data());
            glPixelStorei(GL_PACK_ALIGNMENT, alignment);
            if (glGetError() != GL_NO_ERROR) throw std::runtime_error("OpenGL capture failed");
            const auto file = output_ / ("window-" + std::to_string(++frame_) + ".rgba");
            if (fs::exists(file)) throw std::runtime_error("Image file exists");
            std::ofstream out(file, std::ios::binary);
            out.write(reinterpret_cast<const char*>(data.data()), data.size());
            out.close();
            if (!out) throw std::runtime_error("Image write failed");
            pipe_.answer("{\"width\":" + std::to_string(width) + ",\"height\":" + std::to_string(height)
                        + ",\"name\":" + quote(file.filename().u8string()) + "}");
        } catch (const std::exception& e) { pipe_.answer(error(e.what())); }
    }
};
}
#endif
