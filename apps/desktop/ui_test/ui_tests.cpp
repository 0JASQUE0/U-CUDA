// Compiled UI tests of the desktop app. Run: U-CUDA.exe --ui-test all (or a name filter).
// Add a test: IM_REGISTER_TEST(engine, "<category>", "<name>")->TestFunc = [](ImGuiTestContext* ctx) { ... };
// Item paths start at a window: "//MainHost/Phase analysis"; "**/Label" searches any depth.
#include "ui_test_host.h"

#include "ui_test_modes.h"

#include "imgui.h"
#include "imgui_te_engine.h"
#include "imgui_te_context.h"

#include "ucuda/application/app_model.h"
#include "ucuda/domain/configCUDA.h"
#include "ucuda/domain/num_parse.h"
#include "ucuda/plotting/plot_axis.h"
#include "imgui_internal.h"   // ImGuiSettingsHandler (чтение строк imgui.ini в тесте легенды)

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <vector>

namespace ui_test {

void register_sweep_tests(ImGuiTestEngine* engine);   // ui_tests_sweep.cpp

// Пункт по метке в открытых попапах (меню и его подменю), сверху стека вниз; 0 — нет такого.
static ImGuiID popup_item(ImGuiTestContext* ctx, const char* label) {
    ImGuiContext& g = *ImGui::GetCurrentContext();
    for (int i = g.OpenPopupStack.Size - 1; i >= 0; --i) {
        ImGuiWindow* w = g.OpenPopupStack[i].Window;
        if (!w) continue;
        ImGuiTestItemList items;
        ctx->GatherItems(&items, ImGuiTestRef(w->ID), 1);
        for (int k = 0; k < items.GetSize(); ++k)
            if (std::strcmp(items.GetByIndex(k)->DebugLabel, label) == 0) return items.GetByIndex(k)->ID;
    }
    return 0;
}

// Меню вида открыто: Show -> Ctrl+Shift+клик по пункту label, меню закрыть.
static void show_menu_ctrl_shift_click(ImGuiTestContext* ctx, const char* label) {
    const ImGuiID show = popup_item(ctx, "Show");
    IM_CHECK_NO_RET(show != 0);
    if (!show) { ctx->PopupCloseAll(); return; }
    ctx->ItemClick(show);
    ctx->Yield(2);
    const ImGuiID item = popup_item(ctx, label);
    IM_CHECK_NO_RET(item != 0);
    if (!item) { ctx->PopupCloseAll(); return; }
    ctx->KeyDown(ImGuiMod_Ctrl | ImGuiMod_Shift);
    ctx->ItemClick(item);
    ctx->KeyUp(ImGuiMod_Ctrl | ImGuiMod_Shift);
    ctx->PopupCloseAll();
    ctx->Yield(3);
}

void register_tests(ImGuiTestEngine* engine) {
    ImGuiTest* t = nullptr;

    // Custom: Stop while the levels run cancels every sub-session, drops all level signatures and
    // the slider timers, so a slider moved just before Stop does not queue slices once the cancelled
    // runs end. Then an engine reset while Custom runs: it waits for the job, and the next Run
    // computes and commits the level. Needs a loaded ODE system (Chen) and a GPU.
    t = IM_REGISTER_TEST(engine, "custom", "stop_and_engine_reset");
    t->TestFunc = [](ImGuiTestContext* ctx) {
        AppModel* m = app_model();
        IM_CHECK_NO_RET(m != nullptr);
        if (!m) return;
        ctx->SetRef("//MainHost");
        ctx->ItemClick("Custom");
        ctx->Yield(10);
        // Run and Stop of the Custom controls: the window that holds "Stop / clear queue".
        ImGuiID run_id = 0, stop_id = 0;
        {
            ImGuiContext& g = *ImGui::GetCurrentContext();
            for (ImGuiWindow* w : g.Windows) {
                if (!w->WasActive || w->Hidden) continue;
                ImGuiTestItemList items;
                ctx->GatherItems(&items, ImGuiTestRef(w->ID), 2);
                ImGuiID run = 0, stop = 0;
                for (int i = 0; i < items.GetSize(); ++i) {
                    const ImGuiTestItemInfo* it = items.GetByIndex(i);
                    if (std::strcmp(it->DebugLabel, "Run") == 0) run = it->ID;
                    if (std::strcmp(it->DebugLabel, "Stop / clear queue") == 0) stop = it->ID;
                }
                if (run && stop) { run_id = run; stop_id = stop; break; }
            }
        }
        IM_CHECK_NO_RET(run_id != 0 && stop_id != 0);
        if (!run_id || !stop_id) return;
        auto& cs = m->custom_session;
        auto busy = [&] { return cs.any_in_flight() || !m->custom_queue().empty(); };
        auto wait_idle = [&] { for (int i = 0; i < 20000 && busy(); ++i) ctx->Yield(); };
        auto sig_empty = [](const CustomSession::LevelSig& s) {
            return s.committed.empty() && s.pending.empty() && !s.pending_armed && !s.committed_ok;
        };
        wait_idle();

        // 1. Stop during the run, with a slider "moved" just before it.
        ctx->ItemClick(run_id);
        ctx->Yield(2);
        IM_CHECK_NO_RET(busy());
        // The crosshair moves along X just before Stop: the held move must still reach the
        // shared parameter field (when X sweeps a parameter), but run nothing.
        const EffectiveSweep esx = effective_sweep_x(cs.shared);
        const bool x_is_param = !esx.over_h && !esx.over_var
                             && esx.par_index >= 0 && esx.par_index < (int)cs.params.size();
        const double lo = parse_num(cs.shared.axis_x_lo_text, 0.0), hi = parse_num(cs.shared.axis_x_hi_text, 1.0);
        const double new_fix = lo + 0.37 * (hi - lo);
        cs.shared.fix_x_value = new_fix;
        cs.shared.last_fix_x_change_time = ImGui::GetTime();
        cs.shared.last_fix_y_change_time = ImGui::GetTime();
        ctx->ItemClick(stop_id);
        ctx->Yield(2);
        IM_CHECK(m->custom_queue().empty());
        IM_CHECK(cs.shared.last_fix_x_change_time <= 0.0 && cs.shared.last_fix_y_change_time <= 0.0);
        for (int i = 0; i < 20000 && cs.any_in_flight(); ++i) ctx->Yield();
        IM_CHECK(!cs.any_in_flight());
        // Well past the slider debounce: nothing may be queued again.
        const double t_end = ImGui::GetTime() + 1.5;
        bool requeued = false;
        while (ImGui::GetTime() < t_end) { ctx->Yield(); requeued |= busy(); }
        IM_CHECK(!requeued);
        ctx->LogInfo("[custom] X sweeps a parameter: %d", (int)x_is_param);
        if (x_is_param)
            IM_CHECK(cs.shared.param_values[cs.params[esx.par_index]] == fmt_num_shortest(new_fix));
        IM_CHECK(cs.shared.last_fix_x_change_time == 0.0 && cs.shared.last_fix_y_change_time == 0.0);
        IM_CHECK(sig_empty(cs.sig_l2d) && sig_empty(cs.sig_l1d) && sig_empty(cs.sig_l3));

        // 2. Engine reset while Custom runs.
        ctx->ItemClick(run_id);
        ctx->Yield(2);
        IM_CHECK_NO_RET(busy());
        m->clear_custom_queue();          // the reset stops the running item; the rest must not start
        m->reset_engine();   // returns once the job has stopped; its session is polled next frame
        for (int i = 0; i < 30 && m->any_gpu_job_in_flight(); ++i) ctx->Yield();
        IM_CHECK(!m->any_gpu_job_in_flight());
        ctx->Yield(5);
        wait_idle();
        cs.invalidate_signatures();       // the cancelled run left its level pending: start clean

        // 3. A full Run after the reset computes and commits every enabled level.
        ctx->ItemClick(run_id);
        ctx->Yield(2);
        wait_idle();
        ctx->Yield(5);
        IM_CHECK(!busy());
        ctx->LogInfo("[custom] committed: 2d %d, 1d %d, l3 %d",
                     (int)cs.sig_l2d.committed_ok, (int)cs.sig_l1d.committed_ok, (int)cs.sig_l3.committed_ok);
        if (cs.shared.level_2d_enabled) IM_CHECK(cs.sig_l2d.committed_ok);
        if (cs.shared.level_1d_enabled) IM_CHECK(cs.sig_l1d.committed_ok);
        if (cs.shared.level_phase_enabled) IM_CHECK(cs.sig_l3.committed_ok);
    };

    t = IM_REGISTER_TEST(engine, "smoke", "startup");
    t->TestFunc = [](ImGuiTestContext* ctx) {
        ctx->Yield(5);
        IM_CHECK(ctx->WindowInfo("//MainHost").Window != nullptr);
        IM_CHECK(ctx->ItemExists("//MainHost/Library"));
        IM_CHECK(ctx->ItemExists("//MainHost/Settings"));
    };

    // Every visible mode button switches AppModel::app_mode and the next frames draw without errors.
    t = IM_REGISTER_TEST(engine, "smoke", "mode_tabs");
    t->TestFunc = [](ImGuiTestContext* ctx) {
        AppModel* model = app_model();
        IM_CHECK_NO_RET(model != nullptr);
        if (!model) return;
        const AppModel::AppMode initial = model->app_mode;
        ctx->SetRef("//MainHost");
        for (const ModeButton& b : kModeButtons) {
            if (!ctx->ItemExists(b.label)) {
                ctx->LogInfo("mode button '%s' hidden, skipped", b.label);
                continue;
            }
            ctx->ItemClick(b.label);
            ctx->Yield(3);
            IM_CHECK_EQ((int)model->app_mode, (int)b.mode);
        }
        for (const ModeButton& b : kModeButtons)
            if (b.mode == initial && ctx->ItemExists(b.label)) ctx->ItemClick(b.label);
    };

    // Parametric/Bifurcation "Param lo" -> "Apply to..." -> All -> "Apply to N selected":
    // every bifurcation config (active or not) receives the value. Needs a system with
    // two bifurcation configs (Chen: run with a script that loads it).
    t = IM_REGISTER_TEST(engine, "parametric", "apply_param_lo_to_all");
    t->TestFunc = [](ImGuiTestContext* ctx) {
        AppModel* m = app_model();
        IM_CHECK_NO_RET(m != nullptr);
        if (!m) return;
        ctx->SetRef("//MainHost");
        ctx->ItemClick("Parametric");
        ctx->Yield(3);
        ctx->SetRef("//Parametric Controls");
        auto log_configs = [&](const char* when) {
            for (size_t i = 0; i < m->bifurcation_session.diagrams.size(); ++i) {
                const auto& d = m->bifurcation_session.diagrams[i];
                ctx->LogInfo("[%s] bif config %d \"%s\": lo=%s hi=%s 2d=%d", when, (int)i, d.label.c_str(),
                             d.param_lo_text.c_str(), d.param_hi_text.c_str(), (int)d.mode_2d);
            }
        };
        log_configs("before");
        ctx->ItemInputValue("**/Param lo", "31");
        ctx->ItemClick("**/Param lo", ImGuiMouseButton_Right);
        ctx->Yield(2);
        // The "active config of each tab" item is gone: targets are chosen only in "Apply to...".
        ImGuiTestItemList items;
        ctx->GatherItems(&items, "//##Popup_a4503e11", 1);
        for (const ImGuiTestItemInfo& it : items)
            IM_CHECK(std::strncmp(it.DebugLabel, "Apply to active", 15) != 0 &&
                     std::strncmp(it.DebugLabel, "Apply to all calc", 17) != 0);
        ctx->ItemClick("//##Popup_a4503e11/Apply to...");
        ctx->Yield(2);
        ctx->ItemClick("//###Menu_00/All");
        ctx->Yield(2);
        items.Clear();
        ctx->GatherItems(&items, "//###Menu_00", 1);
        ImGuiID apply_id = 0;
        for (const ImGuiTestItemInfo& it : items)
            if (std::strncmp(it.DebugLabel, "Apply to ", 9) == 0) { apply_id = it.ID; ctx->LogInfo("button: %s", it.DebugLabel); }
        IM_CHECK_NO_RET(apply_id != 0);
        if (apply_id) ctx->ItemClick(apply_id);
        ctx->Yield(3);
        log_configs("after");
        const auto& ds = m->bifurcation_session.diagrams;
        IM_CHECK_NO_RET(ds.size() >= 2);
        for (const auto& d : ds) IM_CHECK_STR_EQ(d.param_lo_text.c_str(), "31");
    };

    // A right-hand side that does not parse must give the portrait an error, not end the app:
    // the parser throws on the recompute_async worker, and the exception used to come out of
    // future.get() in poll() on the GUI thread (Plain lines without "\\": "trailing input at pos N").
    // Needs a loaded ODE system (Chen).
    t = IM_REGISTER_TEST(engine, "phase", "unparsable_rhs_no_crash");
    t->TestFunc = [](ImGuiTestContext* ctx) {
        AppModel* m = app_model();
        IM_CHECK_NO_RET(m != nullptr);
        if (!m) return;
        auto& s = m->phase_session;
        IM_CHECK_NO_RET(!s.sys.rhs.empty());
        if (s.sys.rhs.empty()) return;
        ctx->SetRef("//MainHost");
        ctx->ItemClick("Phase analysis");
        ctx->Yield(3);
        const std::vector<std::string> saved = s.sys.rhs;
        const bool saved_cont = s.continuation_mode;
        s.continuation_mode = false;
        s.sys.rhs[0] = "-y - z y' = x";   // two equations run together, as without "\\"
        IM_CHECK_NO_RET(s.recompute_async());
        for (int i = 0; i < 600 && s.in_flight; ++i) ctx->Yield();
        IM_CHECK_NO_RET(!s.in_flight);
        ctx->LogInfo("phase error: %s", s.result.error.c_str());
        IM_CHECK(!s.result.ok);
        IM_CHECK(s.result.error.find("trailing input") != std::string::npos);
        s.sys.rhs = saved;
        s.continuation_mode = saved_cont;
    };

    // Basins -> "Run portraits": the IC of every portrait must be bit for bit the start point the
    // map kernel used for that cell (BasinsResult::axis_*_nodes, computed by the same module).
    // Linear and ±log grids. Also checks that the host node formula now equals the kernel's.
    // Needs a loaded ODE system (Chen) and a GPU.
    t = IM_REGISTER_TEST(engine, "basins", "portrait_ic_bitwise");
    t->TestFunc = [](ImGuiTestContext* ctx) {
        AppModel* m = app_model();
        IM_CHECK_NO_RET(m != nullptr);
        if (!m) return;
        ctx->SetRef("//MainHost");
        ctx->ItemClick("Basins");   // the tab loads its session from the system on first visit
        ctx->Yield(10);
        BasinsAnalysisSession& s = m->basins_session;
        ctx->LogInfo("[basins] configs %d, vars %d", (int)s.configs.size(), (int)s.vars.size());
        IM_CHECK_NO_RET(!s.configs.empty() && s.vars.size() >= 2);
        if (s.configs.empty() || s.vars.size() < 2) return;
        auto wait = [&](auto done, int max_frames) {
            for (int f = 0; f < max_frames && !done(); ++f) { ctx->Yield(); ctx->SleepNoSkip(0.01f, 0.01f); }
            return done();
        };
        auto bits_eq = [](double a, double b) { return std::memcmp(&a, &b, sizeof a) == 0; };
        for (int symlog = 0; symlog < 2; ++symlog) {
            BasinsConfig& c = s.configs[0];
            c.n_pts_text = "120";
            c.t_max_text = "50"; c.transient_text = "20";
            c.pp_t_max_text = "5"; c.pp_transient_text = "0";
            c.pp_max_attractors_text = "8";
            c.pp_use_gpu = true;
            c.axis_x_symlog = c.axis_y_symlog = (symlog != 0);
            c.axis_x_lo_text = symlog ? "0.01" : "-17.3"; c.axis_x_hi_text = symlog ? "20" : "13.1";
            c.axis_y_lo_text = symlog ? "0.02" : "-9.7";  c.axis_y_hi_text = symlog ? "25" : "21.9";
            IM_CHECK_NO_RET(m->run_basins(0));
            IM_CHECK_NO_RET(wait([&] { return !s.in_flight; }, 6000));
            IM_CHECK_NO_RET(c.last_run_ok);
            if (!c.last_run_ok) { ctx->LogError("basins: %s", c.last_error.c_str()); return; }
            const BasinsResult& r = c.result;
            const int n = r.n_pts;
            IM_CHECK_EQ_NO_RET((int)r.axis_x_nodes.size(), n);
            IM_CHECK_EQ_NO_RET((int)r.axis_y_nodes.size(), n);
            if ((int)r.axis_x_nodes.size() != n || (int)r.axis_y_nodes.size() != n) return;
            // Host formula vs kernel nodes: both grids must match exactly (linear — explicit fma,
            // ±log — ucuda_log10_det / ucuda_exp10_det instead of the library log10/pow).
            int host_diff = 0, old_diff = 0;
            for (int k = 0; k < n; ++k) {
                const double t = (double)k / (double)(n - 1);
                const double hx = symlog ? (double)ucuda_node_value_symlog(k, n, r.axis_x_lo, r.axis_x_hi)
                                         : (double)ucuda_node_value(k, n, r.axis_x_lo, r.axis_x_hi);
                if (!bits_eq(hx, r.axis_x_nodes[(size_t)k])) ++host_diff;
                if (!symlog && !bits_eq((1.0 - t) * r.axis_x_lo + t * r.axis_x_hi, r.axis_x_nodes[(size_t)k])) ++old_diff;
            }
            ctx->LogInfo("[basins] %s: host formula differs from kernel in %d/%d X nodes (old lerp copy: %d)",
                         symlog ? "±log" : "linear", host_diff, n, old_diff);
            IM_CHECK_EQ(host_diff, 0);
            // Portraits.
            BasinsPhaseSlot& sl = s.phase_slot(0);
            s.request_phase_run(0);
            IM_CHECK_NO_RET(wait([&] { return s.phase_queue.empty() && !sl.phase.in_flight; }, 6000));
            IM_CHECK_NO_RET(!sl.cells.empty() && sl.cells.size() == sl.phase.ic_sets.size());
            const std::string& vx = s.vars[(size_t)r.axis_x_var];
            const std::string& vy = s.vars[(size_t)r.axis_y_var];
            int mismatches = 0;
            for (size_t k = 0; k < sl.cells.size(); ++k) {
                const int cell = sl.cells[k], ix = cell % n, iy = cell / n;
                const auto& vals = sl.phase.ic_sets[k].values;
                const double x = parse_num(vals.at(vx), 0.0), y = parse_num(vals.at(vy), 0.0);
                const bool ok = bits_eq(x, r.axis_x_nodes[(size_t)ix]) && bits_eq(y, r.axis_y_nodes[(size_t)iy]);
                if (!ok) ++mismatches;
                ctx->LogInfo("[basins] %s cell (%d,%d) basin %s: x=%s y=%s %s", symlog ? "±log" : "linear", ix, iy,
                             sl.phase.ic_sets[k].label.c_str(), vals.at(vx).c_str(), vals.at(vy).c_str(),
                             ok ? "== kernel" : "!= KERNEL");
            }
            IM_CHECK_EQ(mismatches, 0);
            IM_CHECK(sl.has_result);
        }
        // Back to the linear defaults the system had (the session is the isolated copy).
        BasinsConfig& c = s.configs[0];
        c.axis_x_symlog = c.axis_y_symlog = false;
    };

    t = IM_REGISTER_TEST(engine, "plot", "log_axis_decade_labels");
    t->TestFunc = [](ImGuiTestContext*) {
        const bool was_math_enabled = plot_math_enabled();
        set_plot_math_enabled(true);
        const bool formatted = fmt_log_tick(1e-10) == "10^{-10}"
                            && fmt_log_tick(100.0) == "10^{2}"
                            && fmt_log_tick(-1e-10) == "-10^{-10}";
        set_plot_math_enabled(false);
        const bool plain = fmt_log_tick(1e-10) == "10^-10";
        const auto ticks = log_axis_ticks(1e-4, 1e-1, 1000.0f, true);
        set_plot_math_enabled(was_math_enabled);

        IM_CHECK(formatted);
        IM_CHECK(plain);
        int decades = 0;
        bool has_minor = false;
        for (const auto& tick : ticks) {
            if (!tick.major) {
                has_minor = true;
                continue;
            }
            const double exponent = std::log10(tick.value);
            IM_CHECK(std::abs(exponent - std::round(exponent)) < 1e-8);
            ++decades;
        }
        IM_CHECK_EQ(decades, 4);
        IM_CHECK(has_minor);
    };

    t = IM_REGISTER_TEST(engine, "order", "performance_axis_defaults");
    t->TestFunc = [](ImGuiTestContext* ctx) {
        AppModel* m = app_model();
        IM_CHECK(m != nullptr);
        const auto previous_mode = m->app_mode;
        m->app_mode = AppModel::AppMode::Order;
        ctx->Yield(3);

        const int index = (int)m->order_plot_windows.size();
        m->add_order_plot_window(OrderPlotWindow::Kind::Perf, {});
        auto& plot = m->order_plot_windows.back();
        plot.label = "Performance axis defaults";
        plot.label_is_manual = true;
        IM_CHECK(plot.x_log && plot.y_log);
        const std::string path = "//" + plot.label + "###orderwin" + std::to_string(plot.id)
                               + "_g" + std::to_string(m->order_layout_generation);
        ctx->Yield(3);
        ctx->WindowFocus(path.c_str());
        ImGuiTestItemList items;
        ctx->GatherItems(&items, path.c_str(), -1);
        bool found_error_source = false;
        bool found_log_checkbox = false;
        for (const ImGuiTestItemInfo& item : items) {
            found_error_source |= std::strncmp(item.DebugLabel, "Eref", 4) == 0;
            found_log_checkbox |= std::strcmp(item.DebugLabel, "log X") == 0
                               || std::strcmp(item.DebugLabel, "log Y") == 0;
        }
        m->remove_order_plot_window(index);
        m->app_mode = previous_mode;
        IM_CHECK(found_error_source);
        IM_CHECK(!found_log_checkbox);
    };

    t = IM_REGISTER_TEST(engine, "tree", "phase_projection_style");
    t->TestFunc = [](ImGuiTestContext* ctx) {
        AppModel* m = app_model();
        IM_CHECK(m != nullptr);
        ctx->SetRef("//MainHost");
        ctx->ItemClick("Tree");
        ctx->Yield(5);

        auto& tree = m->tree_session;
        IM_CHECK(!tree.tree.nodes.empty());
        const int point = tree.add_node(tree.tree.nodes.front().id, TreeNodeKind::Point);
        const int leaf = tree.add_node(point, TreeNodeKind::Phase);
        IM_CHECK(leaf != 0);
        auto& phase = *tree.leaves.at(leaf).phase;
        IM_CHECK(!phase.projections.empty());
        auto& projection = phase.projections.front();
        projection.type = ProjType::Phase2D;
        projection.axis_x = 0;
        projection.axis_y = 1;
        projection.label = "Tree phase style regression";
        IM_CHECK(tree.show_leaf_window(leaf));

        const int tab = tree.tree.active_tab().id;
        const std::string suffix = (tab == 1 ? "" : "_tab_" + std::to_string(tab))
            + (m->loaded_name.empty() ? "" : "_sys_" + m->loaded_name);
        const std::string window = "//" + projection.label + "##proj0_g" +
            std::to_string(phase.layout_generation) + "_tree" + std::to_string(leaf) + suffix;
        ctx->Yield(3);
        ctx->WindowFocus(window.c_str());

        phase.result.trajectories = {{{0.0, 0.0}, {1.0, 1.0}, {2.0, 0.0}}};
        phase.result.ok = true;
        ++phase.data_generation;
        ctx->Yield(3);
        IM_CHECK(ctx->WindowInfo(window.c_str()).Window != nullptr);
        IM_CHECK(m->remove_tree_node(point));
    };

    // Diagnostic: the same basins config computed by a Tree leaf and by the Basins tab, twice each
    // (the first run includes NVRTC). Logs wall time, frame count and frame time while running;
    // the engine prints its own compile/sim/DBSCAN split.
    t = IM_REGISTER_TEST(engine, "tree", "basins_speed");
    t->TestFunc = [](ImGuiTestContext* ctx) {
        AppModel* m = app_model();
        IM_CHECK_NO_RET(m != nullptr);
        if (!m) return;
        ctx->SetRef("//MainHost");
        ctx->ItemClick("Basins");   // loads the Basins session (reference config)
        ctx->Yield(10);
        ctx->ItemClick("Tree");
        ctx->Yield(10);
        TreeSession& ts = m->tree_session;
        IM_CHECK_NO_RET(!ts.tree.nodes.empty());
        if (ts.tree.nodes.empty()) return;
        int leaf = 0;
        for (const auto& n : ts.tree.nodes) if (n.kind == TreeNodeKind::Basins) { leaf = n.id; break; }
        const bool own_tree = (leaf == 0);   // an existing leaf (user's session) is measured as is
        if (!leaf) {   // Basins lives under a Point
            int point = 0;
            for (const auto& n : ts.tree.nodes) if (n.kind == TreeNodeKind::Point) { point = n.id; break; }
            if (!point) point = ts.add_node(ts.tree.nodes.front().id, TreeNodeKind::Point);
            leaf = ts.add_node(point, TreeNodeKind::Basins);
        }
        ts.ensure_leaf_runtimes();
        IM_CHECK_NO_RET(leaf != 0 && ts.leaves.count(leaf) && ts.leaves[leaf].basins);
        if (!leaf || !ts.leaves[leaf].basins) return;
        BasinsAnalysisSession& tb = *ts.leaves[leaf].basins;
        if (own_tree) { tb.configs[0].n_pts_text = "300"; tb.configs[0].pp_autorun = false; }
        ctx->LogInfo("[speed] leaf pp_autorun %d, pp tt %s ct %s, max attractors %s", (int)tb.configs[0].pp_autorun,
                     tb.configs[0].pp_transient_text.c_str(), tb.configs[0].pp_t_max_text.c_str(),
                     tb.configs[0].pp_max_attractors_text.c_str());
        const BasinsConfig tab_own = m->basins_session.configs.empty() ? BasinsConfig{} : m->basins_session.configs[0];
        // Integration of the Basins tab defaults (Chen: two basins), so both sides do real work.
        if (own_tree && !m->basins_session.configs.empty()) {
            const BasinsConfig& ref = m->basins_session.configs[0];
            for (auto& n : ts.tree.nodes) {
                CustomTabSharedConfig& c = n.cfg;
                c.scheme = ref.scheme; c.symmetry_s = ref.symmetry_s; c.cd_fp_iters = ref.cd_fp_iters;
                c.newton = ref.newton; c.h_text = ref.h_text; c.adaptive = ref.adaptive;
                c.transient_text = "50"; c.t_max_text = "100";
                c.max_value_text = ref.max_value_text; c.pre_scaller_text = ref.pre_scaller_text;
                c.initial_conditions = ref.initial_conditions; c.param_values = ref.param_values;
                // The point pins the two region axes (Chen: a, b) to its cursor: put it on the tab's values.
                auto pv = [&](const char* p) { auto it = ref.param_values.find(p); return it == ref.param_values.end() ? 0.0 : parse_num(it->second, 0.0); };
                c.fix_x_value = pv("a"); c.fix_y_value = pv("b");
                c.axis_x_lo_text = "0"; c.axis_x_hi_text = "60";   // clamp_cursors keeps them inside
                c.axis_y_lo_text = "0"; c.axis_y_hi_text = "10";
                n.own_integration = false;
            }
        }
        ctx->LogInfo("[speed] tree leaf %d, scheme %s h %s tt %s ct %s", leaf, ts.tree.nodes.front().cfg.scheme.c_str(),
                     ts.tree.nodes.front().cfg.h_text.c_str(), ts.tree.nodes.front().cfg.transient_text.c_str(),
                     ts.tree.nodes.front().cfg.t_max_text.c_str());
        using clk = std::chrono::steady_clock;
        // A user tree: compute every other leaf first, so the Tree tab draws what it normally shows.
        auto fill_tree = [&] {
            std::vector<int> others;
            for (int id : ts.dirty_leaves(ts.tree.nodes.front().id)) if (id != leaf) others.push_back(id);
            ctx->LogInfo("[speed] computing %d other leaves first", (int)others.size());
            m->enqueue_tree(others);
            for (int f = 0; f < 2000000 && (ts.any_in_flight() || !m->tree_queue().empty()); ++f) ctx->Yield();
        };
        auto measure = [&](const char* what, auto start, auto busy) {
            const auto t0 = clk::now();
            start();
            int frames = 0;
            double worst = 0.0;
            auto prev = clk::now();
            for (; frames < 200000; ++frames) {
                ctx->Yield();
                const auto now = clk::now();
                worst = std::max(worst, std::chrono::duration<double>(now - prev).count());
                prev = now;
                if (!busy()) break;
            }
            const double sec = std::chrono::duration<double>(clk::now() - t0).count();
            const double ms = frames ? 1000.0 * sec / frames : 0.0;
            ctx->LogInfo("[speed] %s: %.3f s wall, %d frames (%.1f ms/frame, worst %.1f ms)", what, sec, frames,
                         ms, 1000.0 * worst);
            return ms;
        };
        if (!own_tree) {
            const auto t0 = clk::now();
            fill_tree();
            ctx->LogInfo("[speed] other leaves: %.1f s", std::chrono::duration<double>(clk::now() - t0).count());
        }
        // Basins portraits (pp_autorun) start ~0.3 s after the map and run beside the next one.
        auto portraits_busy = [&] {
            for (const auto& sl : tb.phase_slots) if (sl && sl->phase.in_flight) return true;
            return !tb.phase_queue.empty();
        };
        auto wait_portraits = [&](const char* what) {
            const auto t0 = clk::now();
            while (std::chrono::duration<double>(clk::now() - t0).count() < 1.0) ctx->Yield();
            int f = 0;
            for (; f < 2000000 && portraits_busy(); ++f) ctx->Yield();
            ctx->LogInfo("[speed] %s: portraits done %.2f s after the map (%d frames), %d trajectories", what,
                         std::chrono::duration<double>(clk::now() - t0).count(), f,
                         tb.phase_slots.empty() ? 0 : (int)tb.phase_slots[0]->phase.result.trajectories.size());
        };
        for (int rep = 0; rep < 3; ++rep) {
            const char* names[] = { "tree run 1", "tree run 2", "tree run 2b" };
            const double ms = measure(names[rep],
                    [&] { m->enqueue_tree({leaf}); },
                    [&] { return ts.any_in_flight() || !m->tree_queue().empty(); });
            // The main loop throttles rendering while a GPU job runs (app_main.cpp, ~10 FPS), so
            // the window does not steal the GPU from the kernel. Tree was missing from that list:
            // frames came every 1.5-3 ms, and on a full-screen layout basins took ~3x longer.
            if (rep > 0) IM_CHECK_GT(ms, 50.0);
            wait_portraits(names[rep]);
        }
        const BasinsConfig leaf_cfg = tb.configs[0];
        for (const auto& kv : leaf_cfg.param_values) ctx->LogInfo("[speed] leaf param %s = %s", kv.first.c_str(), kv.second.c_str());
        for (const auto& kv : leaf_cfg.initial_conditions) ctx->LogInfo("[speed] leaf ic %s = %s", kv.first.c_str(), kv.second.c_str());
        for (const auto& kv : m->basins_session.configs[0].param_values) ctx->LogInfo("[speed] tab param %s = %s", kv.first.c_str(), kv.second.c_str());
        ctx->LogInfo("[speed] leaf axes %d [%s,%s] %d [%s,%s], max %s, clusters %d", leaf_cfg.axis_x_var,
                     leaf_cfg.axis_x_lo_text.c_str(), leaf_cfg.axis_x_hi_text.c_str(), leaf_cfg.axis_y_var,
                     leaf_cfg.axis_y_lo_text.c_str(), leaf_cfg.axis_y_hi_text.c_str(), leaf_cfg.max_value_text.c_str(),
                     leaf_cfg.result.n_clusters);
        ctx->LogInfo("[speed] leaf cfg: scheme %s h %s tt %s ct %s n %s adaptive %d, ok %d",
                     leaf_cfg.scheme.c_str(), leaf_cfg.h_text.c_str(), leaf_cfg.transient_text.c_str(),
                     leaf_cfg.t_max_text.c_str(), leaf_cfg.n_pts_text.c_str(), (int)leaf_cfg.adaptive.enabled,
                     (int)leaf_cfg.last_run_ok);
        ctx->SetRef("//MainHost");
        ctx->ItemClick("Basins");
        ctx->Yield(10);
        BasinsAnalysisSession& s = m->basins_session;
        IM_CHECK_NO_RET(!s.configs.empty());
        if (s.configs.empty()) return;
        s.configs[0] = leaf_cfg;
        s.configs[0].pp_autorun = false;
        for (int rep = 0; rep < 2; ++rep)
            measure(rep ? "basins tab run 2" : "basins tab run 1",
                    [&] { m->run_basins(0); },
                    [&] { return s.in_flight; });
        // Tree once more with the Tree tab hidden: separates GUI cost from compute.
        measure("tree run 3 (Basins tab shown)",
                [&] { m->enqueue_tree({leaf}); },
                [&] { return ts.any_in_flight() || !m->tree_queue().empty(); });
        // The tab's own config (its parameters / axes / IC) for comparison.
        s.configs[0] = tab_own;
        s.configs[0].pp_autorun = false;
        ctx->LogInfo("[speed] tab own cfg: scheme %s h %s tt %s ct %s n %s", tab_own.scheme.c_str(), tab_own.h_text.c_str(),
                     tab_own.transient_text.c_str(), tab_own.t_max_text.c_str(), tab_own.n_pts_text.c_str());
        measure("basins tab, its own config",
                [&] { m->run_basins(0); },
                [&] { return s.in_flight; });
    };

    // While any tab computes on the GPU, the main loop must throttle rendering (~10 FPS, see
    // AppModel::any_gpu_job_in_flight): a window drawing at full speed shares the GPU with the kernel
    // (Tree basins took ~3x longer). Starts each tab's job and checks the frame time while it runs.
    // Jobs that cannot start on the loaded system, or end within 3 frames, are reported as skipped.
    t = IM_REGISTER_TEST(engine, "throttle", "all_tabs");
    t->TestFunc = [](ImGuiTestContext* ctx) {
        AppModel* m = app_model();
        IM_CHECK_NO_RET(m != nullptr);
        if (!m) return;
        ctx->SetRef("//MainHost");
        // DFT, FastSync, Order, Network and Neural are hidden by default: show every tab.
        const std::vector<std::string> hidden_before = m->hidden_tabs;
        m->hidden_tabs.clear();
        ctx->Yield(3);
        for (const ModeButton& b : kModeButtons) {  // every tab loads its session on the first visit
            if (ctx->ItemExists(b.label)) { ctx->ItemClick(b.label); ctx->Yield(5); }
            else ctx->LogInfo("[throttle] tab button '%s' hidden", b.label);
        }
        auto why = [](const auto& s) -> std::string {
            if (s.configs.empty()) return "no configs";
            return "configs " + std::to_string(s.configs.size()) + ", last_error '" + s.configs[0].last_error + "'";
        };
        ctx->LogInfo("[throttle] DFT: %s", why(m->dft1d_session).c_str());
        ctx->LogInfo("[throttle] FastSync: %s", why(m->fastsync_session).c_str());
        ctx->LogInfo("[throttle] Order: %s", why(m->order_session).c_str());
        ctx->LogInfo("[throttle] Network: %s", why(m->network_session).c_str());
        ctx->LogInfo("[throttle] Neural: %s", why(m->neural_session).c_str());
        using clk = std::chrono::steady_clock;
        struct Job { const char* name; std::function<bool()> start; };
        // Phase analysis is the one tab whose job does not throttle rendering (live portrait).
        std::vector<Job> jobs = {
            { "Bifurcation", [&] { return m->run_bifurcation(0); } },
            { "LLE",         [&] { return m->run_lle(0); } },
            { "LS",          [&] { return m->run_ls(0); } },
            { "Metrics",     [&] { return m->run_metrics(0); } },
            { "DFT 1D",      [&] { return m->run_dft1d(0); } },
            { "Basins",      [&] { return m->run_basins(0); } },
            { "FastSync",    [&] { return m->run_fastsync(0); } },
            { "Order",       [&] { return m->run_order(0); } },
            { "Network",     [&] { return m->run_network(0); } },
            { "Neural",      [&] { return m->run_neural(0); } },
            { "Custom",      [&] { m->enqueue_custom_level_2d(); return true; } },
        };
        int checked = 0;
        for (const Job& j : jobs) {
            for (int f = 0; f < 600 && m->any_gpu_job_in_flight(); ++f) ctx->Yield();   // previous job's tail
            if (!j.start()) { ctx->LogInfo("[throttle] %s: did not start (skipped)", j.name); continue; }
            const auto t0 = clk::now();
            int frames = 0;
            ctx->Yield();   // the queue starts the job on the next tick
            while (m->any_gpu_job_in_flight() && frames < 100000) { ctx->Yield(); ++frames; }
            const double sec = std::chrono::duration<double>(clk::now() - t0).count();
            if (frames < 3) { ctx->LogInfo("[throttle] %s: %.2f s, %d frames - too short (skipped)", j.name, sec, frames); continue; }
            const double ms = 1000.0 * sec / frames;
            ctx->LogInfo("[throttle] %s: %.2f s, %d frames, %.1f ms/frame", j.name, sec, frames, ms);
            IM_CHECK_GT(ms, 50.0);
            ++checked;
        }
        ctx->LogInfo("[throttle] checked %d tabs", checked);
        IM_CHECK_GT(checked, 3);
        m->hidden_tabs = hidden_before;
    };

    // Plot menu -> Show: Ctrl+Shift+click sets the item in every plot window of the tab. Broke on
    // Tree: its scope was the dock id cast to int, negative for about half the ids, and a negative
    // scope means "not drawn yet" (PlotWindowPrefs::scope). Checks Phase and Tree (after a Run).
    // Needs a loaded system with plots on both tabs (Chen: prep script recomputes Phase).
    t = IM_REGISTER_TEST(engine, "plot", "show_menu_ctrl_shift");
    t->TestFunc = [](ImGuiTestContext* ctx) {
        AppModel* m = app_model();
        IM_CHECK_NO_RET(m != nullptr);
        if (!m) return;
        struct PlotArea { ImGuiID id; std::string window; };
        // Области диаграмм (2D, карты, 3D) всех видимых окон; окно — корневое (ключ вида окна).
        auto plot_areas = [&]() {
            std::vector<PlotArea> out;
            ImGuiContext& g = *ImGui::GetCurrentContext();
            for (ImGuiWindow* w : g.Windows) {
                if (!w->WasActive || w->Hidden || (w->Flags & ImGuiWindowFlags_ChildWindow)) continue;
                ImGuiTestItemList items;
                ctx->GatherItems(&items, ImGuiTestRef(w->ID), -1);
                for (int i = 0; i < items.GetSize(); ++i) {
                    const ImGuiTestItemInfo* it = items.GetByIndex(i);
                    const char* lb = it->DebugLabel;
                    if (std::strncmp(lb, "##plot_", 7) && std::strncmp(lb, "##hm_plot_", 10) && std::strncmp(lb, "##plot3d_", 9))
                        continue;
                    if (it->RectClipped.GetWidth() <= 0.0f || !it->Window) continue;
                    // Вид окна хранится по корневому окну элемента (plot_window_prefs_current).
                    const ImGuiWindow* root = it->Window->RootWindow ? it->Window->RootWindow : it->Window;
                    if (std::none_of(out.begin(), out.end(), [&](const PlotArea& a) { return a.window == root->Name; }))
                        out.push_back({ it->ID, root->Name });
                }
            }
            return out;
        };
        auto x_label_on = [](const std::string& win) {
            return plot_window_prefs_to_string(win).find(";xlabel=1;") != std::string::npos;
        };
        auto ctrl_shift_x_label = [&](const PlotArea& a) {
            ctx->ItemClick(a.id, ImGuiMouseButton_Right);
            ctx->Yield(2);
            show_menu_ctrl_shift_click(ctx, "X label");
        };
        auto check_tab = [&](const char* tab) {
            const std::vector<PlotArea> areas = plot_areas();
            ctx->LogInfo("[show] %s: %d plot windows", tab, (int)areas.size());
            IM_CHECK_NO_RET(areas.size() >= 2);
            if (areas.size() < 2) return;
            for (const PlotArea& a : areas) IM_CHECK(x_label_on(a.window));
            ctrl_shift_x_label(areas[0]);   // off everywhere
            for (const PlotArea& a : areas) {
                if (x_label_on(a.window)) ctx->LogError("[show] %s: '%s' kept X label", tab, a.window.c_str());
                IM_CHECK(!x_label_on(a.window));
            }
            ctrl_shift_x_label(areas[0]);   // back on everywhere
            for (const PlotArea& a : areas) IM_CHECK(x_label_on(a.window));
        };
        ctx->SetRef("//MainHost");
        ctx->ItemClick("Phase analysis");
        ctx->Yield(5);
        check_tab("Phase");
        ctx->SetRef("//MainHost");
        ctx->ItemClick("Tree");
        ctx->Yield(10);
        for (ImGuiWindow* w : ImGui::GetCurrentContext()->Windows)
            if (std::strncmp(w->Name, "Tree Controls", 13) == 0 && w->WasActive) {
                ctx->SetRef(ImGuiTestRef(w->ID));
                ctx->ItemClick("Run");
                break;
            }
        for (int f = 0; f < 5000 && (m->any_gpu_job_in_flight() || !m->tree_queue().empty() || f < 10); ++f) {
            ctx->Yield();
            ctx->SleepNoSkip(0.01f, 0.01f);
        }
        ctx->Yield(10);
        check_tab("Tree");
    };

    // The same with a negative tab scope, whatever system is loaded: Tree tabs use the dock id as the
    // scope, and about half of the ids are negative as int. Two test windows draw with scope
    // -123456789; Ctrl+Shift+click in the Show menu of one must reach the other.
    t = IM_REGISTER_TEST(engine, "plot", "show_menu_negative_scope");
    t->GuiFunc = [](ImGuiTestContext*) {
        plot_set_window_scope(-123456789);
        for (const char* name : { "Scope test A", "Scope test B" }) {
            ImGui::SetNextWindowSize(ImVec2(240, 120), ImGuiCond_Appearing);
            ImGui::Begin(name, nullptr, ImGuiWindowFlags_NoSavedSettings);
            PlotWindowPrefs& p = plot_window_prefs_current();
            if (ImGui::Button("menu")) ImGui::OpenPopup("##scope_menu");
            if (ImGui::BeginPopup("##scope_menu")) {
                plot_show_menu(p, PlotShowAxes2D);
                ImGui::EndPopup();
            }
            ImGui::End();
        }
    };
    t->TestFunc = [](ImGuiTestContext* ctx) {
        auto x_label_on = [](const char* win) {
            return plot_window_prefs_to_string(win).find(";xlabel=1;") != std::string::npos;
        };
        ctx->Yield(3);
        IM_CHECK(x_label_on("Scope test A") && x_label_on("Scope test B"));
        ctx->SetRef("Scope test A");
        ctx->ItemClick("menu");
        ctx->Yield(2);
        show_menu_ctrl_shift_click(ctx, "X label");
        IM_CHECK(!x_label_on("Scope test A"));
        IM_CHECK(!x_label_on("Scope test B"));
        ctx->SetRef("Scope test A");
        ctx->ItemClick("menu");
        ctx->Yield(2);
        show_menu_ctrl_shift_click(ctx, "X label");
        IM_CHECK(x_label_on("Scope test A") && x_label_on("Scope test B"));
    };

    // Legend placement: MATLAB location presets (geometry and the room *outside takes from the plot),
    // Box settings, their round trip through the window-layout string (old strings without legend
    // keys keep the defaults) and through imgui.ini, and moving the legend with the left mouse button.
    // The GUI part needs the Phase tab with 2D plots ("Projection 3" = Phase 2D, as in the Chen preset
    // after Recompute); without it only the non-GUI part runs.
    t = IM_REGISTER_TEST(engine, "plot", "legend_placement");
    t->TestFunc = [](ImGuiTestContext* ctx) {
        // 1. Geometry.
        LegendFrame f;
        f.plot_min = ImVec2(100, 100);  f.plot_max = ImVec2(500, 400);
        f.block_min = ImVec2(50, 60);   f.block_max = ImVec2(600, 480);
        const ImVec2 s(80, 50);
        LegendPlacement p;
        auto at = [&](int loc) { return legend_origin(loc, p, s, f); };
        auto eq = [](ImVec2 a, float x, float y) { return a.x == x && a.y == y; };
        IM_CHECK(eq(at(kLegendNorthEast), 414, 106));
        IM_CHECK(eq(at(kLegendNorthWest), 106, 106));
        IM_CHECK(eq(at(kLegendSouthEast), 414, 344));
        IM_CHECK(eq(at(kLegendSouthWest), 106, 344));
        IM_CHECK(eq(at(kLegendNorth), 260, 106));
        IM_CHECK(eq(at(kLegendWest), 106, 225));
        IM_CHECK(eq(at(kLegendNorthOutside), 260, 62));
        IM_CHECK(eq(at(kLegendSouthOutside), 260, 428));
        IM_CHECK(eq(at(kLegendEastOutside), 518, 225));
        IM_CHECK(eq(at(kLegendNorthEastOutside), 518, 100));
        IM_CHECK(eq(at(kLegendSouthWestOutside), 52, 350));
        f.best = kLegendSouthWest;
        IM_CHECK(eq(at(kLegendBest), 106, 344));
        p.pos[0] = 0.5f; p.pos[1] = 0.5f;
        IM_CHECK(eq(at(kLegendNone), 260, 225));
        for (int loc = 0; loc < kLegendLocationCount; ++loc) {
            float l = 0, t = 0, r = 0, b = 0;
            legend_reserve_margins(loc, s, l, t, r, b);
            const bool side = loc == kLegendEastOutside || loc == kLegendNorthEastOutside || loc == kLegendSouthEastOutside;
            const bool west = loc == kLegendWestOutside || loc == kLegendNorthWestOutside || loc == kLegendSouthWestOutside;
            IM_CHECK_EQ(r, side ? 86.0f : 0.0f);
            IM_CHECK_EQ(l, west ? 86.0f : 0.0f);
            IM_CHECK_EQ(t, loc == kLegendNorthOutside ? 56.0f : 0.0f);
            IM_CHECK_EQ(b, loc == kLegendSouthOutside ? 56.0f : 0.0f);
            IM_CHECK_EQ(legend_location_outside(loc), side || west || loc == kLegendNorthOutside || loc == kLegendSouthOutside);
        }
        IM_CHECK_STR_EQ(legend_location_name(kLegendNorthWestOutside), "northwestoutside");

        // 2. Window-layout string: an old string has no legend keys -> defaults; then a round trip.
        const char* win = "__legend_test_window";
        plot_window_prefs_from_string(win, "toolbar=1;legend=1;xlabel=1;");
        std::string str = plot_window_prefs_to_string(win);
        IM_CHECK(str.find("legloc=0;legpos=1.0000,0.0000;legbox=1,1.000,0.750;legstyle=1,1;") != std::string::npos);
        plot_window_prefs_from_string(win, "legend=1;legloc=12;legpos=0.2500,0.7500;legbox=0,0.500,0.250;legstyle=0,3;");
        str = plot_window_prefs_to_string(win);
        IM_CHECK(str.find("legloc=12;legpos=0.2500,0.7500;legbox=0,0.500,0.250;legstyle=0,3;") != std::string::npos);
        // Строка без legstyle (раскладка до столбцов) оставляет заливку и столбцы как были.
        plot_window_prefs_from_string(win, "legloc=12;legpos=0.2500,0.7500;legbox=0,0.500,0.250;");
        IM_CHECK(plot_window_prefs_to_string(win).find("legstyle=0,3;") != std::string::npos);

        // 3. imgui.ini: written by the UcudaPlot handler, read back line by line.
        size_t ini_len = 0;
        const std::string ini = ImGui::SaveIniSettingsToMemory(&ini_len);
        const size_t sec = ini.find("[UcudaPlot][__legend_test_window]");
        IM_CHECK_NO_RET(sec != std::string::npos);
        if (sec != std::string::npos) {
            const std::string body = ini.substr(sec, ini.find("\n\n", sec) + 1 - sec);
            IM_CHECK(body.find("LegendLoc=12\n") != std::string::npos);
            IM_CHECK(body.find("LegendPos=0.2500,0.7500\n") != std::string::npos);
            IM_CHECK(body.find("LegendBox=0,0.500,0.250\n") != std::string::npos);
            IM_CHECK(body.find("LegendStyle=0,3\n") != std::string::npos);
        }
        plot_window_prefs_from_string(win, "legloc=0;legpos=1,0;legbox=1,1,0.75;legstyle=1,1;");
        if (ImGuiSettingsHandler* h = ImGui::FindSettingsHandler("UcudaPlot")) {
            void* e = h->ReadOpenFn(ImGui::GetCurrentContext(), h, win);
            for (const char* line : { "LegendLoc=15", "LegendPos=0.1000,0.9000", "LegendBox=1,0.300,0.400",
                                      "LegendStyle=0,2",
                                      "LegendLoc=99" /* out of range: ignored */ })
                h->ReadLineFn(ImGui::GetCurrentContext(), h, e, line);
        }
        str = plot_window_prefs_to_string(win);
        IM_CHECK(str.find("legloc=15;legpos=0.1000,0.9000;legbox=1,0.300,0.400;legstyle=0,2;") != std::string::npos);
        plot_window_prefs_from_string(win, "legloc=0;legpos=1,0;legbox=1,1,0.75;legstyle=1,1;");

        // Столбцы: 5 записей в 1 столбец — 5 строк; в 2 — 3 строки, шире; 4 столбца дают 2 строки
        // и на деле 3 столбца (как 3); больше записей столбцов не бывает; скрытые места не занимают.
        {
            std::vector<LegendEntry> es;
            for (const char* lb : { "IC 1", "IC 2", "IC 3", "IC 4", "IC 5" }) es.push_back({ lb, ImVec4(1, 1, 1, 1) });
            const std::vector<bool> all;
            const ImVec2 c1 = legend_size(es, all, 1), c2 = legend_size(es, all, 2);
            const ImVec2 c3 = legend_size(es, all, 3), c4 = legend_size(es, all, 4);
            const ImVec2 c5 = legend_size(es, all, 5), c8 = legend_size(es, all, 8);
            const float row_h = (c1.y - c2.y) / 2.0f;
            IM_CHECK_GT(row_h, 0.0f);
            IM_CHECK_EQ(c3.y, c2.y - row_h);
            IM_CHECK_GT(c2.x, c1.x);
            IM_CHECK_EQ(c4.x, c3.x);  IM_CHECK_EQ(c4.y, c3.y);
            IM_CHECK_EQ(c8.x, c5.x);  IM_CHECK_EQ(c8.y, c5.y);
            const std::vector<bool> two_hidden = { true, false, true, false, true };
            IM_CHECK_EQ(legend_size(es, two_hidden, 3).y, c5.y);
        }

        // 4. GUI: a short click on a legend row keeps the location, a drag makes it manual (none).
        const char* proj = "Projection 3##proj2_g0";
        ctx->SetRef("//MainHost");
        ctx->ItemClick("Phase analysis");
        ctx->Yield(5);
        // Область графика — по метке среди всех элементов окна (она лежит в дочернем окне).
        auto find_plot = [&]() -> ImRect {
            ImGuiTestItemList items;
            if (ctx->WindowInfo("//Projection 3##proj2_g0", ImGuiTestOpFlags_NoError).Window)
                ctx->GatherItems(&items, "//Projection 3##proj2_g0", -1);
            for (int i = 0; i < items.GetSize(); ++i)
                if (std::strcmp(items.GetByIndex(i)->DebugLabel, "##plot_2") == 0) return items.GetByIndex(i)->RectFull;
            return ImRect();
        };
        if (find_plot().GetWidth() <= 0.0f) {
            ctx->LogWarning("[legend] no Phase 2D plot 'Projection 3' (run after a Chen recompute): GUI part skipped");
            return;
        }
        const std::string saved = plot_window_prefs_to_string(proj);
        plot_window_prefs_from_string(proj, "legloc=0;legpos=1,0;legbox=1,1,0.75;");
        ctx->Yield(3);
        const ImRect r = find_plot();
        const ImVec2 row(r.Max.x - 30.0f, r.Min.y + 16.0f);   // first row of a northeast legend
        ctx->MouseMoveToPos(row);
        ctx->MouseClick(ImGuiMouseButton_Left);
        ctx->Yield(3);
        IM_CHECK(plot_window_prefs_to_string(proj).find("legloc=0;") != std::string::npos);
        ctx->MouseClick(ImGuiMouseButton_Left);   // toggle the series back
        ctx->Yield(3);
        ctx->MouseMoveToPos(row);
        ctx->MouseDown(ImGuiMouseButton_Left);
        const ImVec2 to(r.Min.x + 0.3f * r.GetWidth(), r.Min.y + 0.6f * r.GetHeight());
        for (int k = 1; k <= 4; ++k)
            ctx->MouseMoveToPos(ImVec2(row.x + (to.x - row.x) * k / 4.0f, row.y + (to.y - row.y) * k / 4.0f));
        ctx->MouseUp(ImGuiMouseButton_Left);
        ctx->Yield(3);
        str = plot_window_prefs_to_string(proj);
        ctx->LogInfo("[legend] after drag: %s", str.c_str());
        IM_CHECK(str.find("legloc=17;") != std::string::npos);
        float px = -1, py = -1;
        const size_t pp = str.find("legpos=");
        if (pp != std::string::npos) std::sscanf(str.c_str() + pp, "legpos=%f,%f", &px, &py);
        IM_CHECK(px > 0.05f && px < 0.6f);
        IM_CHECK(py > 0.3f && py < 0.95f);
        plot_window_prefs_from_string(proj, saved);
        ctx->Yield(2);
    };

    register_sweep_tests(engine);
}

} // namespace ui_test
