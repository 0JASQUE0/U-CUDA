#include "gui_common.h"
#include "gui_inputs.h"
#include "gui_integration.h"
#include "gui_fields.h"
#include "gui_plot.h"
#include "tab_basins.h"
#include "tab_custom.h"
#include "tab_dft.h"
#include "tab_fastsync.h"
#include "tab_library.h"
#include "tab_network.h"
#include "tab_neural.h"
#include "tab_order.h"
#include "tab_parametric.h"
#include "tab_phase.h"
#include "tab_tree.h"
#include "dock_layout.h"
#include "ucuda/application/precision_jobs.h"
using namespace ucuda::ui_detail;

// Раскладки окон (кнопка Layout в шапке, dock_layout.h). У каждой вкладки приложения свой
// dockspace (MainDockspace_<mode>): перестройка одной вкладки не трогает окна других,
// а докинг вкладок перестаёт мешать друг другу в общем дереве узлов.
namespace {
int g_prev_frame_mode = -1;

ImGuiID tree_workspace_dock(const std::string& system, int tab) {
    const std::string name = "MainDockspace_" + std::to_string((int)AppModel::AppMode::Tree)
        + (tab == 1 ? "" : "_tab_" + std::to_string(tab)) + "_sys_" + system;
    return ImGui::GetID(name.c_str());
}

const char* controls_window_for(AppModel::AppMode m) {
    switch (m) {
    case AppModel::AppMode::Analysis:   return "Controls";
    case AppModel::AppMode::Parametric: return "Parametric Controls";
    case AppModel::AppMode::Dft1D:      return "DFT1D Controls";
    case AppModel::AppMode::Basins:     return "Basins Controls";
    case AppModel::AppMode::FastSync:   return "Fast Synchro Controls###FastSync Controls";
    case AppModel::AppMode::Order:      return "Order Controls";
    case AppModel::AppMode::Network:    return "Network Controls";
    case AppModel::AppMode::Neural:     return "Neural Controls";
    default:                            return nullptr;
    }
}

bool migrate_tree_layout(ImGuiID old_id, ImGuiID new_id, const std::string& system,
                         const std::string& controls) {
    const auto* old_root = ImGui::DockBuilderGetNode(old_id);
    if (!old_root) return false;
    const auto* old_controls = ImGui::FindWindowSettingsByID(ImHashStr("Tree Controls"));
    const ImGuiID controls_dock = old_controls ? old_controls->DockId : 0;

    const std::string suffix = system.empty() ? std::string{} : "_sys_" + system;
    std::vector<std::pair<std::string, ImGuiID>> plots;
    auto& settings = GImGui->SettingsWindows;
    for (auto* w = settings.begin(); w; w = settings.next_chunk(w)) {
        const std::string name = w->GetName();
        if (name.rfind("tree_", 0) != 0 && name.find("_tree") == std::string::npos) continue;
        if (suffix.empty() ? name.find("_sys_") != std::string::npos
                           : name.size() < suffix.size()
                             || name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0) continue;
        auto* node = ImGui::DockBuilderGetNode(w->DockId);
        if (node && ImGui::DockNodeGetRootNode(node) == old_root) plots.emplace_back(name, node->ID);
    }
    if (std::none_of(plots.begin(), plots.end(), [controls_dock](const auto& plot) {
        return plot.second != controls_dock;
    })) return false;

    ImVector<ImGuiID> dock_ids;
    ImGui::DockBuilderCopyNode(old_id, new_id, &dock_ids);
    const auto dock_copy = [&dock_ids](const char* name, ImGuiID old_dock) {
        for (int i = 0; i + 1 < dock_ids.Size; i += 2) {
            if (dock_ids[i] != old_dock) continue;
            ImGui::DockBuilderDockWindow(name, dock_ids[i + 1]);
            break;
        }
    };
    for (const auto& [name, dock] : plots) dock_copy(name.c_str(), dock);
    dock_copy(controls.c_str(), controls_dock);
    ImGui::DockBuilderFinish(new_id);
    return true;
}

// Окна-объекты вкладок Parametric / DFT1D / Order: заголовок "<label>###<tag><id>_g<gen>".
// Раскладка хранит JSON окна, а недостающее создаёт с новым id.
template <class Win, class ToJson, class FromJson>
DockWindowFactory window_list_factory(std::vector<Win>& wins, int& next_id, bool& dirty, const int& gen,
                                      const char* tag, ToJson to_json, FromJson from_json) {
    DockWindowFactory f;
    auto title = [tag, &gen](const Win& w) {
        return w.label + "###" + tag + std::to_string(w.id) + "_g" + std::to_string(gen);
    };
    f.describe = [&wins, title, to_json](const std::string& name) -> std::string {
        for (const Win& w : wins)
            if (title(w) == name) return to_json(std::vector<Win>{ w });
        return {};
    };
    f.create = [&wins, &next_id, &dirty, title, from_json](const std::string& json) -> std::string {
        std::vector<Win> v;
        if (!from_json(json, v) || v.empty()) return {};
        Win w = v.front();
        w.id = next_id++;
        wins.push_back(w);
        dirty = true;
        return title(w);
    };
    return f;
}

// Создание недостающих окон сохранённой раскладки — для вкладок, где окна — объекты модели.
bool layout_factory_for(AppModel& model, DockWindowFactory& f) {
    switch (model.app_mode) {
    case AppModel::AppMode::Analysis: {
        PhaseAnalysisSession& s = model.phase_session;
        auto title = [&s](const Projection& pr, size_t i) {
            return pr.label + "##proj" + std::to_string(i) + "_g" + std::to_string(s.layout_generation);
        };
        f.describe = [&s, title](const std::string& name) -> std::string {
            for (size_t i = 0; i < s.projections.size(); ++i)
                if (title(s.projections[i], i) == name)
                    return session_to_json_projection(s.projections[i]);
            return {};
        };
        f.create = [&s, title](const std::string& json) -> std::string {
            std::vector<Projection> v;
            if (!session_from_json_projections(json, v) || v.empty()) return {};
            s.projections.push_back(std::move(v.front()));
            return title(s.projections.back(), s.projections.size() - 1);
        };
        return true;
    }
    case AppModel::AppMode::Parametric:
        f = window_list_factory(model.parametric_plot_windows, model.next_parametric_plot_window_id,
                                model.parametric_plot_windows_dirty, model.parametric_layout_generation, "pwin",
                                session_to_json_parametric_windows, session_from_json_parametric_windows);
        return true;
    case AppModel::AppMode::Dft1D:
        f = window_list_factory(model.dft1d_plot_windows, model.next_dft1d_plot_window_id,
                                model.dft1d_plot_windows_dirty, model.dft1d_layout_generation, "dftwin",
                                session_to_json_dft1d_windows, session_from_json_dft1d_windows);
        return true;
    case AppModel::AppMode::FastSync:
        f = window_list_factory(model.fastsync_plot_windows, model.next_fastsync_plot_window_id,
                                model.fastsync_plot_windows_dirty, model.fastsync_layout_generation, "fswin",
                                session_to_json_fastsync_windows, session_from_json_fastsync_windows);
        return true;
    case AppModel::AppMode::Order:
        f = window_list_factory(model.order_plot_windows, model.next_order_plot_window_id,
                                model.order_plot_windows_dirty, model.order_layout_generation, "orderwin",
                                session_to_json_order_windows, session_from_json_order_windows);
        return true;
    case AppModel::AppMode::Tree:
        f.available_windows = [&model]() { return tree_layout_windows(model); };
        f.describe = [&model](const std::string& title) { return describe_tree_layout_window(model, title); };
        f.resolve = [&model](const std::string& descriptor) { return resolve_tree_layout_window(model, descriptor); };
        f.apply_matched = [&model](const std::vector<std::string>& windows) {
            apply_tree_layout_windows(model, windows);
        };
        return true;
    default:
        return false;
    }
}

// Окна вкладки — те, что рисовались в прошлом кадре (окна других вкладок не рисуются).
// Порядок — порядок Begin в кадре, т.е. как их перечисляет код вкладки.
void process_layout(AppModel& model, int mode, ImGuiID dock_id, ImVec2 size, const char* controls) {
    if (!dock_layout_has_request(mode, dock_id)) return;
    ImGuiContext& g = *GImGui;
    const int last_frame = ImGui::GetFrameCount() - 1;
    std::vector<ImGuiWindow*> wins;
    const bool tree = model.app_mode == AppModel::AppMode::Tree;
    std::unordered_set<ImGuiID> tree_windows;
    if (tree)
        for (const auto& name : tree_layout_windows(model)) tree_windows.insert(ImHashStr(name.c_str()));
    const char* side = tree ? controls : nullptr;
    for (ImGuiWindow* w : g.Windows) {
        if (w->RootWindow != w || w->LastFrameActive < last_frame) continue;
        if (w->Flags & (ImGuiWindowFlags_Popup | ImGuiWindowFlags_Tooltip | ImGuiWindowFlags_ChildMenu |
                        ImGuiWindowFlags_DockNodeHost | ImGuiWindowFlags_NoDocking)) continue;
        if (std::strncmp(w->Name, "Debug##", 7) == 0) continue;
        if (controls && std::strcmp(w->Name, controls) == 0) { side = controls; continue; }
        if (tree && !tree_windows.count(w->ID)) continue;
        wins.push_back(w);
    }
    std::sort(wins.begin(), wins.end(), [](const ImGuiWindow* a, const ImGuiWindow* b) {
        return a->BeginOrderWithinContext < b->BeginOrderWithinContext;
    });
    DockWindowFactory factory;
    const bool has_factory = layout_factory_for(model, factory);
    dock_layout_process(mode, dock_id, size, side, wins, has_factory ? &factory : nullptr);
}
}  // namespace


namespace ucuda::ui_detail {
// Индикатор компьюта в верхней строке. Раньше состояние снималось лестницей из двенадцати
// почти одинаковых веток: каждая доставала из своей сессии одну и ту же четвёрку — подпись
// запущенного конфига, время старта, cancel_token, progress_token. Ветки успели разойтись:
// три подставляли запасное имя только при выходе индекса за границы, три — ещё и при пустом label.
enum class BusyKind { None, Bif, LLE, LS, Dft1D, Basins, Phase, FastSync, Custom, Order, Metrics, Neural, Tree };


struct BusyInfo {
    BusyKind    kind = BusyKind::None;
    std::string what;
    std::chrono::steady_clock::time_point start{};
    bool  cancelling = false;   // пользователь нажал Stop, ждём движок
    float progress   = 0.0f;    // 0..1 из session.progress_token
};


template <class Vec>
[[nodiscard]] static std::string running_label(const Vec& items, int idx, const char* fallback) {
    if (idx >= 0 && idx < (int)items.size() && !items[idx].label.empty())
        return items[idx].label;
    return fallback;
}


template <class Session>
[[nodiscard]] static BusyInfo busy_from(const Session& s, BusyKind kind, std::string what) {
    BusyInfo b;
    b.kind  = kind;
    b.what  = std::move(what);
    b.start = s.compute_start_time;
    b.cancelling = s.cancel_token && s.cancel_token->load(std::memory_order_relaxed);
    if (s.progress_token)
        b.progress = s.progress_token->load(std::memory_order_relaxed);
    return b;
}


[[nodiscard]] TrajWork running_traj_work(const AppModel& m);


[[nodiscard]] TrajWork current_tab_traj_work(const AppModel& m);
}

#ifdef _WIN32
static std::string job_time(double seconds) {
    if (!(seconds>=0 && seconds<1e11)) return "estimating...";
    const auto t=static_cast<long long>(std::ceil(seconds));
    char text[48];
    std::snprintf(text,sizeof text,"%02lld:%02lld:%02lld",t/3600,t/60%60,t%60);
    return text;
}

static bool draw_precision_jobs(AppModel& model) {
    const auto jobs=ucuda::precision::active_jobs();
    if (jobs.empty()) return false;
    auto* viewport=ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(ImVec2(viewport->WorkPos.x+16,
                                   viewport->WorkPos.y+viewport->WorkSize.y-18),ImGuiCond_FirstUseEver,ImVec2(0,1));
    ImGui::SetNextWindowBgAlpha(.98f);
    if (ImGui::Begin("Calculations",nullptr,ImGuiWindowFlags_AlwaysAutoResize |
                    ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoDocking)) {
        for (const auto& job:jobs) {
            auto& action=*job.commands;
            ImGui::PushID(&action);
            ImGui::TextUnformatted(job.label.c_str());
            ImGui::SameLine();
            ImGui::TextColored(ImVec4(.4f,.84f,1,1),"%s",job.stage.c_str());
            char percent[48];
            std::snprintf(percent,sizeof percent,"%.3f%%",job.percent);
            ImGui::ProgressBar(float(job.percent*.01),ImVec2(330,0),percent);
            ImGui::Text("Active %s   ETA %s",job_time(job.seconds).c_str(),job_time(job.eta).c_str());
            ImGui::BeginDisabled(action.stop.load() || job.stage=="stopping");
            const bool requested=action.pause.load();
            ImGui::BeginDisabled(!requested && !job.can_pause);
            if (ImGui::Button(requested?"Resume":"Pause",ImVec2(90,0))) action.pause.store(!requested);
            ImGui::EndDisabled();
            if (job.native_cancel && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
                ImGui::SetTooltip("Pauses between CUDA batches. The last batch cannot be paused.");
            ImGui::SameLine();
            if (ImGui::Button("Stop",ImVec2(70,0))) {
                action.stop.store(true);
                if (job.native_cancel) job.native_cancel->store(true);
            }
            ImGui::EndDisabled();
            if (job.checkpoint) {
                ImGui::SameLine();
                ImGui::TextDisabled("Checkpoint saved");
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("Run the same grid again to recover completed batches.");
            }
            ImGui::PopID();
            if (&job!=&jobs.back()) ImGui::Separator();
        }
        if (const auto queued = model.pending_job_count()) {
            ImGui::Separator();
            ImGui::Text("Queued: %zu",queued);
            ImGui::SameLine();
            if (ImGui::Button("Clear pending jobs")) model.clear_all_queues();
        }
    }
    ImGui::End();
    return true;
}
#endif

void draw_gui(AppModel& model, SystemLibrary& lib, const GuiCallbacks& cb) {
#ifdef _WIN32
    const bool managed=draw_precision_jobs(model);
#else
    constexpr bool managed=false;
#endif
    set_field_latex(model.field_latex);
    set_field_width_store(&model);
    // Ширины полей пишем, когда перетаскивание закончено, — не на каждом кадре. Read-modify-write:
    // save_app_config пишет файл целиком.
    if (model.field_widths_dirty && !ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
        AppConfig cfg;
        load_app_config(get_exe_dir_with_sep(), cfg);
        cfg.field_widths = AppSettings::field_widths_to_string(model.field_widths);
        save_app_config(get_exe_dir_with_sep(), cfg);
        model.field_widths_dirty = false;
    }
    set_field_labels(&model.field_labels);
    set_field_library(&lib);
    set_scheme_masks(&model);
    // полноэкранный dockspace-хост
    ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(vp->WorkPos);
    ImGui::SetNextWindowSize(vp->WorkSize);
    ImGui::SetNextWindowViewport(vp->ID);
    ImGuiWindowFlags host_flags = ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoCollapse |
        ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
        ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoNavFocus;
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    ImGui::Begin("MainHost", nullptr, host_flags);
    ImGui::PopStyleVar(2);

    refresh_auto_labels(model);
    prune_projection_views();

    // Ctrl+Z / Ctrl+Shift+Z — отмена и повтор МАССОВЫХ команд: "Calculation
    // range from view" (Ctrl+T / Ctrl+Shift+T) и "Apply to...".
    // Обычные правки полей в стек не идут. Стек свой у каждой вкладки, и
    // работают хоткеи по ОТКРЫТОЙ (см. AppModel::undo_stacks).
    // Условие !WantTextInput принципиально: внутри активного InputText Ctrl+Z —
    // это undo самого ImGui (stb_textedit, 99 шагов), и перехват здесь сломал бы
    // набор текста. Alt исключён, чтобы не срабатывать на Ctrl+Alt+Z.
    {
        const ImGuiIO& io = ImGui::GetIO();
        if (io.KeyCtrl && !io.KeyAlt && !io.WantTextInput &&
            ImGui::IsKeyPressed(ImGuiKey_Z, false)) {
            if (io.KeyShift) do_redo(model);
            else             do_undo(model);
        }
    }

    // Escape закрывает верхний попап или меню. Сама ImGui делает это только при
    // NavEnableKeyboard, а он включил бы ещё и навигацию стрелками/Tab по всему
    // интерфейсу. Модальные окна не трогаем: у них свои Cancel (они же ловят Escape).
    // Внутри активного InputText Escape принадлежит полю: откат набранного.
    {
        ImGuiContext& g = *GImGui;
        if (!ImGui::GetIO().WantTextInput && g.OpenPopupStack.Size > 0 &&
            ImGui::IsKeyPressed(ImGuiKey_Escape, false)) {
            const ImGuiWindow* top = g.OpenPopupStack.back().Window;
            if (!top || !(top->Flags & ImGuiWindowFlags_Modal))
                ImGui::ClosePopupToLevel(g.OpenPopupStack.Size - 1, true);
        }
    }

    // переключатель режимов. Скрытые в Settings вкладки пропускаем; SameLine
    // ставится ПЕРЕД кнопкой, иначе скрытая оставляла бы разрыв в ряду.
    // Если активной оказалась скрытая вкладка (маску принесли из конфига или
    // правкой файла) — уводим в Library: рисовать её содержимое без кнопки
    // в ряду значит запереть пользователя в режиме, из которого не видно выхода.
    for (const auto& t : kModeTabs)
        if (!t.always && t.mode == model.app_mode && model.tab_hidden(t.id))
            model.app_mode = AppModel::AppMode::Library;
    int mode = (int)model.app_mode;
    for (const auto& t : kModeTabs)
        if (cb.requested_mode == (int)t.mode && (t.always || !model.tab_hidden(t.id)))
            mode = (int)t.mode;
    {
        bool first_tab = true;
        for (const auto& t : kModeTabs) {
            if (!t.always && model.tab_hidden(t.id)) continue;
            if (!first_tab) ImGui::SameLine();
            first_tab = false;
            ImGui::RadioButton(t.label, &mode, (int)t.mode);
        }
    }

    // Правый край ряда вкладок, в координатах окна. Нужен системному комбо
    // ниже: оно центрируется, но не должно наезжать на вкладки. Снимаем
    // ИМЕННО ЗДЕСЬ, а не в самом комбо, потому что между ними рисуется
    // индикатор занятости — тот уводит курсор к правому краю окна, и
    // измеренный там "конец вкладок" выталкивал бы комбо за край экрана
    // на всё время расчёта.
    const float mode_tabs_end_x = ImGui::GetItemRectMax().x - ImGui::GetWindowPos().x
                                + ImGui::GetScrollX();

    // Битый файл сессии. Висит до следующей УСПЕШНОЙ загрузки, а не до конца
    // кадра: иначе сообщение о том, что настройки не восстановились, мелькнуло
    // бы один раз при старте и пропало. Раньше эта ошибка не показывалась
    // вообще — результат разбора игнорировался во всех точках вызова.
    if (!model.session_load_warning.empty()) {
        ImGui::SameLine();
        ImGui::TextColored(readable_text(ImVec4(1.0f, 0.55f, 0.3f, 1.0f)), "%s",
                           model.session_load_warning.c_str());
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("The saved session file could not be parsed and was ignored.\n"
                              "Settings from the system record are in use instead.\n"
                              "Running an analysis and switching systems will overwrite the file.");
    }

    // Индикатор компьюта — справа по границе окна, виден во всех режимах. Layout:
    // [text] [progress bar] [Stop] для отменяемых сессий, только [text] для phase и для
    // персистентного "Done/Cancelled". Stop заодно осушает parametric_queue и basins_queue,
    // чтобы остаток пачки не стартовал сам.
    BusyInfo busy;                    // подпись/старт/отмена/прогресс — см. busy_from
    bool   show_done    = false;      // not in flight — show persistent last-run info
    bool   last_ok      = true;       // for show_done: true = green "Done", false = red "Cancelled"
    double done_seconds = 0.0;
    int    basins_phase = 0;          // 1 = sim, 2 = cluster; 0 = not basins or not started
    NeuralRunPhase neural_phase = NeuralRunPhase::Preparing;

    {
        auto& bif = model.bifurcation_session;
        auto& lle = model.lle_session;
        auto& lsp = model.ls_session;
        auto& dft = model.dft1d_session;
        auto& bas = model.basins_session;
        auto& fsy = model.fastsync_session;
        auto& ord = model.order_session;
        auto& cus = model.custom_session;

    if (bif.in_flight)
        busy = busy_from(bif, BusyKind::Bif,
                         running_label(bif.diagrams, bif.running_diagram_index, "bifurcation"));
    else if (lle.in_flight)
        busy = busy_from(lle, BusyKind::LLE,
                         running_label(lle.curves, lle.running_curve_index, "LLE"));
    else if (lsp.in_flight)
        busy = busy_from(lsp, BusyKind::LS,
                         running_label(lsp.curves, lsp.running_curve_index, "LS"));
    else if (model.metrics_session.in_flight)
        busy = busy_from(model.metrics_session, BusyKind::Metrics,
                         running_label(model.metrics_session.configs,
                                       model.metrics_session.running_config_index, "metrics"));
    else if (dft.in_flight)
        busy = busy_from(dft, BusyKind::Dft1D,
                         running_label(dft.configs, dft.running_config_index, "dft1d"));
    else if (model.phase_session.in_flight) {
        // У phase нет ни отмены, ни прогресса — только время старта.
        busy.kind  = BusyKind::Phase;
        busy.what  = "phase";
        busy.start = model.phase_session.compute_start_time;
    }
    else if (bas.in_flight) {
        busy = busy_from(bas, BusyKind::Basins,
                         running_label(bas.configs, bas.running_config_index, "basins"));
        // Своя, только у Basins: 1 = моделирование, 2 = кластеризация.
        if (bas.progress_phase_token)
            basins_phase = bas.progress_phase_token->load(std::memory_order_relaxed);
    }
    else if (fsy.in_flight)
        busy = busy_from(fsy, BusyKind::FastSync,
                         running_label(fsy.configs, fsy.running_config_index, "fastsync"));
    else if (ord.in_flight)
        busy = busy_from(ord, BusyKind::Order,
                         running_label(ord.configs, ord.running_config_index, "order"));
    else if (model.neural_session.in_flight) {
        const auto& neural = model.neural_session;
        if (neural.progress_phase_token)
            neural_phase = neural.progress_phase_token->load(std::memory_order_acquire);
        busy = busy_from(neural, BusyKind::Neural,
                         running_label(neural.configs, neural.running_config_index, "neural"));
    }
    else if (cus.any_in_flight()) {
        // Custom-tab: queue is drained serially, so at most one sub-session is
        // in-flight at any time — pick whichever one it is and surface its
        // label/progress under a "Custom: ..." prefix.
        if (cus.bif_session.in_flight)
            busy = busy_from(cus.bif_session, BusyKind::Custom,
                             "Custom: " + running_label(cus.bif_session.diagrams,
                                                        cus.bif_session.running_diagram_index, "Bif"));
        else if (cus.lle_session.in_flight)
            busy = busy_from(cus.lle_session, BusyKind::Custom,
                             "Custom: " + running_label(cus.lle_session.curves,
                                                        cus.lle_session.running_curve_index, "LLE"));
        else if (cus.ls_session.in_flight)
            busy = busy_from(cus.ls_session, BusyKind::Custom,
                             "Custom: " + running_label(cus.ls_session.curves,
                                                        cus.ls_session.running_curve_index, "LS"));
        else if (cus.phase_session.in_flight) {
            busy.what  = "Custom: phase";
            busy.start = cus.phase_session.compute_start_time;
        }
        else if (cus.basins_session.in_flight)
            busy = busy_from(cus.basins_session, BusyKind::Custom,
                             "Custom: " + running_label(cus.basins_session.configs,
                                                        cus.basins_session.running_config_index, "basins"));
        busy.kind = BusyKind::Custom;   // в том числе для phase-ветки выше
    }
    else if (model.tree_session.any_in_flight()) {
        // Дерево считает по одному листу; подпись — имя узла.
        for (const auto& [id, rt] : model.tree_session.leaves) {
            if (!rt.in_flight()) continue;
            const TreeNode* n = model.tree_session.tree.find(id);
            const std::string what = "Tree: " + (n ? n->name : std::string("leaf"));
            if      (rt.bif)    busy = busy_from(*rt.bif, BusyKind::Tree, what);
            else if (rt.lle)    busy = busy_from(*rt.lle, BusyKind::Tree, what);
            else if (rt.ls)     busy = busy_from(*rt.ls, BusyKind::Tree, what);
            else if (rt.basins) busy = busy_from(*rt.basins, BusyKind::Tree, what);
            else if (rt.phase) {
                busy.what  = what;
                busy.start = rt.phase->compute_start_time;
            }
            busy.kind = BusyKind::Tree;
            break;
        }
    }
    else {
        // Nothing in flight — pick the session whose last run finished most
        // recently (across the cancellable ones) and show persistent info.
        // Под-сессии Custom-вкладки живут отдельно от одноимённых сессий
        // Parametric/Basins и тоже обязаны сюда попадать: без них после счёта
        // в Custom плашка показывала время ПРОШЛОГО запуска из Parametric.
        // Метки у них свои ("Custom 2D", "Custom 1D X", ...), так что префикс
        // не нужен.
        struct DoneCand { BusyKind kind; std::chrono::steady_clock::time_point ts; const std::string* label; bool ok; double secs; };
        std::vector<DoneCand> candidates = {
            { BusyKind::Bif,    model.bifurcation_session.last_run_completed_at,
              &model.bifurcation_session.last_run_label,
              model.bifurcation_session.last_run_succeeded,
              model.bifurcation_session.last_run_seconds },
            { BusyKind::LLE,    model.lle_session.last_run_completed_at,
              &model.lle_session.last_run_label,
              model.lle_session.last_run_succeeded,
              model.lle_session.last_run_seconds },
            { BusyKind::LS,     model.ls_session.last_run_completed_at,
              &model.ls_session.last_run_label,
              model.ls_session.last_run_succeeded,
              model.ls_session.last_run_seconds },
            { BusyKind::Metrics, model.metrics_session.last_run_completed_at,
              &model.metrics_session.last_run_label,
              model.metrics_session.last_run_succeeded,
              model.metrics_session.last_run_seconds },
            { BusyKind::Dft1D,  model.dft1d_session.last_run_completed_at,
              &model.dft1d_session.last_run_label,
              model.dft1d_session.last_run_succeeded,
              model.dft1d_session.last_run_seconds },
            { BusyKind::Basins, model.basins_session.last_run_completed_at,
              &model.basins_session.last_run_label,
              model.basins_session.last_run_succeeded,
              model.basins_session.last_run_seconds },
            { BusyKind::Order,  model.order_session.last_run_completed_at,
              &model.order_session.last_run_label,
              model.order_session.last_run_succeeded,
              model.order_session.last_run_seconds },
            { BusyKind::Neural, model.neural_session.last_run_completed_at,
              &model.neural_session.last_run_label,
              model.neural_session.last_run_succeeded,
              model.neural_session.last_run_seconds },
            { BusyKind::Custom, cus.bif_session.last_run_completed_at,
              &cus.bif_session.last_run_label,
              cus.bif_session.last_run_succeeded,
              cus.bif_session.last_run_seconds },
            { BusyKind::Custom, cus.lle_session.last_run_completed_at,
              &cus.lle_session.last_run_label,
              cus.lle_session.last_run_succeeded,
              cus.lle_session.last_run_seconds },
            { BusyKind::Custom, cus.ls_session.last_run_completed_at,
              &cus.ls_session.last_run_label,
              cus.ls_session.last_run_succeeded,
              cus.ls_session.last_run_seconds },
            { BusyKind::Custom, cus.basins_session.last_run_completed_at,
              &cus.basins_session.last_run_label,
              cus.basins_session.last_run_succeeded,
              cus.basins_session.last_run_seconds },
        };
        // Листья дерева: метка конфига — имя узла (ставит TreeSession::start_leaf).
        for (const auto& [id, rt] : model.tree_session.leaves) {
            auto add = [&](const auto& s) {
                candidates.push_back({ BusyKind::Tree, s.last_run_completed_at, &s.last_run_label,
                                       s.last_run_succeeded, s.last_run_seconds });
            };
            if      (rt.bif)    add(*rt.bif);
            else if (rt.lle)    add(*rt.lle);
            else if (rt.ls)     add(*rt.ls);
            else if (rt.basins) add(*rt.basins);
        }
        const DoneCand* best = nullptr;
        for (const auto& c : candidates) {
            if (c.label->empty()) continue;
            if (!best || c.ts > best->ts) best = &c;
        }
        if (best) {
            busy.what    = *best->label;
            busy.kind    = best->kind;
            show_done    = true;
            last_ok      = best->ok;
            done_seconds = best->secs;
        }
    }
    }   // область видимости ссылок на сессии

    // Оценка времени счёта траекторий (time_estimate.h). Пока идёт расчёт — его собственная,
    // снятая один раз на старте: правка настроек под следующий прогон её не трогает. В простое —
    // по настройкам открытой вкладки.
    TrajTimeEstimator::Result est;
    bool show_est = false;
    {
        // Время завершённого расчёта уточняет поправку оценщика на настоящие ядра. Смотрим саму
        // сессию, а не плашку Done: очередь запускает следующий элемент в том же кадре, и кадра
        // простоя между ними может не быть.
        if (model.traj_learn_pending) {
            auto learn_from = [&](const auto& s) {
                if (s.last_run_completed_at <= model.traj_running_start) return;   // ещё идёт
                if (s.last_run_succeeded)
                    model.traj_estimator.learn(model.traj_running_work, s.last_run_seconds);
                model.traj_learn_pending = false;
            };
            switch ((BusyKind)model.traj_running_kind) {
            case BusyKind::LLE:    learn_from(model.lle_session);    break;
            case BusyKind::LS:     learn_from(model.ls_session);     break;
            case BusyKind::Basins: learn_from(model.basins_session); break;
            default:               model.traj_learn_pending = false; break;
            }
        }
        const bool running = busy.kind != BusyKind::None && !show_done;
        if (running) {
            if (model.traj_running_start != busy.start) {
                model.traj_running_start = busy.start;
                model.traj_running_work  = running_traj_work(model);
                model.traj_running_kind  = (int)busy.kind;
                model.traj_learn_pending = model.traj_running_work.valid;
            }
            if (managed) model.traj_learn_pending=false;
            est = model.traj_estimator.estimate(model.traj_running_work, false);
            show_est = model.traj_running_work.valid || !model.traj_running_work.why.empty();
        } else {
            const auto now = std::chrono::steady_clock::now();
            if (now - model.traj_idle_at > std::chrono::milliseconds(300)) {
                model.traj_idle_at   = now;
                model.traj_idle_work = current_tab_traj_work(model);
            }
            est = model.traj_estimator.estimate(model.traj_idle_work, true);
            show_est = model.traj_idle_work.valid || !model.traj_idle_work.why.empty();
        }
    }
    const float after_tabs = mode_tabs_end_x + ImGui::GetStyle().ItemSpacing.x * 2.0f;
    const bool compact_header = ImGui::GetWindowSize().x-after_tabs < 590.0f;
    float status_width=0;
    if (compact_header) show_est=false;
    char   est_text[64] = "";
    ImVec4 est_col(0.55f, 0.55f, 0.55f, 1.0f);
    if (show_est) {
        if (est.state == TrajTimeEstimator::State::Ready) {
            std::snprintf(est_text, sizeof(est_text), "est. %s%s", est.rough ? "~" : "",
                          traj_format_seconds(est.seconds).c_str());
            est_col = ImVec4(0.55f, 0.78f, 1.0f, 1.0f);
        } else if (est.state == TrajTimeEstimator::State::Pending) {
            std::snprintf(est_text, sizeof(est_text), "est. ...");
        } else {
            std::snprintf(est_text, sizeof(est_text), "est. n/a");
        }
    }
    auto draw_est = [&]() {
        ImGui::TextColored(est_col, "%s", est_text);
        if (ImGui::IsItemHovered() && !est.detail.empty())
            ImGui::SetTooltip("Estimated trajectory integration time\n%s\nRight-click: recalibrate the GPU.",
                              est.detail.c_str());
        if (ImGui::BeginPopupContextItem("##traj_est_ctx")) {
            if (ImGui::MenuItem("Recalibrate GPU")) model.traj_estimator.recalibrate();
            ImGui::EndPopup();
        }
    };

    if (!managed && busy.kind == BusyKind::None && show_est) {
        ImGui::SameLine();
        status_width=ImGui::CalcTextSize(est_text).x+12.0f;
        ImGui::SetCursorPosX(ImGui::GetWindowSize().x-status_width);
        draw_est();
    }

    if (!managed && busy.kind != BusyKind::None) {
        char text[200];
        const char* phase_suffix = "";
        const bool neural_steps = neural_phase_has_step_progress(neural_phase) && busy.progress < 1.0f;
        if (busy.kind == BusyKind::Basins && !show_done && !busy.cancelling) {
            if      (basins_phase == 1) phase_suffix = " (1/2 sim)";
            else if (basins_phase == 2) phase_suffix = " (2/2 cluster)";
        }
        if (busy.kind == BusyKind::Neural && !show_done && !busy.cancelling) {
            switch (neural_phase) {
                case NeuralRunPhase::Preparing:   phase_suffix = " (preparing)"; break;
                case NeuralRunPhase::Simulating:  phase_suffix = " (simulation)"; break;
                case NeuralRunPhase::Features:    phase_suffix = " (extracting features)"; break;
                case NeuralRunPhase::Training:    phase_suffix = " (training)"; break;
                case NeuralRunPhase::Classifying: phase_suffix = " (classifying test samples)"; break;
                case NeuralRunPhase::Baseline:    phase_suffix = " (evaluating baseline)"; break;
                case NeuralRunPhase::Readout:     phase_suffix = " (evaluating readout)"; break;
                case NeuralRunPhase::Forecast:    phase_suffix = " (forecast)"; break;
                case NeuralRunPhase::Control:     phase_suffix = " (K = 0 simulation)"; break;
                case NeuralRunPhase::Finalizing:  phase_suffix = " (finalizing results)"; break;
            }
            if (neural_phase_has_step_progress(neural_phase) && !neural_steps)
                phase_suffix = " (collecting GPU results)";
        }
        if (show_done) {
            std::snprintf(text, sizeof(text), "%s %s in %.1fs",
                          last_ok ? "Done" : "Cancelled",
                          busy.what.c_str(), done_seconds);
        } else if (busy.cancelling) {
            double secs = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - busy.start).count();
            std::snprintf(text, sizeof(text), "Cancelling %s... %.1fs", busy.what.c_str(), secs);
        } else {
            double secs = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - busy.start).count();
            // Queue suffix: prefer the queue that matches the running session
            // (parametric for Bif/LLE/LS, basins for Basins, fastsync for FastSync).
            size_t queue_n = 0;
            if      (busy.kind == BusyKind::Basins)   queue_n = model.basins_queue().size();
            else if (busy.kind == BusyKind::FastSync) queue_n = model.fastsync_queue().size();
            else if (busy.kind == BusyKind::Dft1D)    queue_n = model.dft1d_queue().size();
            else if (busy.kind == BusyKind::Custom)   queue_n = model.custom_queue().size();
            else if (busy.kind == BusyKind::Tree)     queue_n = model.tree_queue().size();
            else if (busy.kind == BusyKind::Order)    queue_n = model.order_queue().size();
            else if (busy.kind == BusyKind::Neural)   queue_n = model.neural_queue().size();
            else                                      queue_n = model.parametric_queue().size();
            if (queue_n > 0)
                std::snprintf(text, sizeof(text), "Computing %s%s... %.1fs (+%zu)",
                              busy.what.c_str(), phase_suffix, secs, queue_n);
            else
                std::snprintf(text, sizeof(text), "Computing %s%s... %.1fs",
                              busy.what.c_str(), phase_suffix, secs);
        }

        const bool show_stop = (busy.kind != BusyKind::Phase) &&
                               !show_done && !busy.cancelling;
        const bool show_bar = show_stop && !compact_header;
        std::string full_status;
        if (compact_header) {
            full_status=text;
            const double seconds=show_done ? done_seconds : std::chrono::duration<double>(
                std::chrono::steady_clock::now()-busy.start).count();
            std::snprintf(text,sizeof(text),"%s%.1fs",show_done?(last_ok?"Done ":"Stopped "):"",seconds);
        }

        const float pad      = ImGui::GetStyle().ItemSpacing.x;
        const float bar_w    = 120.0f;
        const float bar_h    = ImGui::GetTextLineHeight();
        const float text_w   = ImGui::CalcTextSize(text).x;
        const float stop_w   = show_stop
                               ? (ImGui::CalcTextSize("Stop").x +
                                  ImGui::GetStyle().FramePadding.x * 2.0f)
                               : 0.0f;
        float total_w = text_w + 12.0f;
        if (show_bar)  total_w += bar_w + pad;
        if (show_stop) total_w += stop_w + pad;
        if (show_est)  total_w += ImGui::CalcTextSize(est_text).x + pad;

        ImGui::SameLine();
        status_width=total_w;
        ImGui::SetCursorPosX(ImGui::GetWindowSize().x - total_w);

        ImVec4 col;
        if (show_done) {
            col = last_ok ? ImVec4(0.55f, 0.95f, 0.55f, 1.0f)   // green
                          : ImVec4(0.95f, 0.45f, 0.45f, 1.0f);  // red
        } else {
            col = ImVec4(1.0f, 0.85f, 0.25f, 1.0f);              // yellow (running/cancelling)
        }
        ImGui::TextColored(col, "%s", text);
        if (compact_header && ImGui::IsItemHovered()) ImGui::SetTooltip("%s",full_status.c_str());

        if (show_bar) {
            ImGui::SameLine();
            const float f = busy.kind == BusyKind::Neural && !neural_steps
                ? -1.0f - static_cast<float>(ImGui::GetTime())
                : std::clamp(busy.progress, 0.0f, 1.0f);
            ImGui::ProgressBar(f, ImVec2(bar_w, bar_h), "");
        }
        if (show_est) {
            ImGui::SameLine();
            draw_est();
        }
        if (show_stop) {
            ImGui::SameLine();
            ImGui::PushStyleColor(ImGuiCol_Button,        ImVec4(0.55f, 0.15f, 0.15f, 1.0f));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.75f, 0.20f, 0.20f, 1.0f));
            ImGui::PushStyleColor(ImGuiCol_ButtonActive,  ImVec4(0.90f, 0.25f, 0.25f, 1.0f));
            if (ImGui::SmallButton("Stop")) {
                switch (busy.kind) {
                    case BusyKind::Bif:      model.bifurcation_session.request_cancel(); break;
                    case BusyKind::LLE:      model.lle_session.request_cancel();         break;
                    case BusyKind::LS:       model.ls_session.request_cancel();          break;
                    case BusyKind::Metrics:  model.metrics_session.request_cancel();     break;
                    case BusyKind::Dft1D:    model.dft1d_session.request_cancel();       break;
                    case BusyKind::Basins:   model.basins_session.request_cancel();      break;
                    case BusyKind::FastSync: model.fastsync_session.request_cancel();    break;
                    case BusyKind::Order:    model.order_session.request_cancel();       break;
                    case BusyKind::Neural:   model.neural_session.request_cancel();      break;
                    case BusyKind::Custom:   model.custom_session.request_cancel_all();  break;
                    case BusyKind::Tree:     model.tree_session.request_cancel_all();    break;
                    default: break;
                }
                // Drain all batch queues so remaining items don't auto-start.
                model.clear_all_queues();
            }
            ImGui::PopStyleColor(3);
        }
    }

    // Global system picker — centered on the top-bar. One combo replaces the
    // five per-tab System: combos that used to live in each draw_*_controls.
    // Disabled while ANY session is in-flight so a switch can't race a worker
    // that will apply its result to the already-swapped session.
    {
        // Тот же список, по которому главный цикл придерживает отрисовку (раньше их было два,
        // и в обоих не хватало вкладок).
        const bool any_in_flight = model.any_gpu_job_in_flight();
        const float layout_w=ImGui::CalcTextSize("Layout").x+2*ImGui::GetStyle().FramePadding.x
                             +2*ImGui::GetStyle().ItemSpacing.x;
        const float combo_w = std::clamp(ImGui::GetWindowSize().x-after_tabs-status_width-layout_w,60.0f,240.0f);
        std::string preview = model.name.empty() ? std::string("(select system)") : model.name;
        // Центрируем, но не левее конца ряда вкладок: с добавлением Order ряд
        // дорос до ширины, на которой жёсткий центр наезжал на "Settings".
        // Край ряда снят выше (mode_tabs_end_x) — здесь курсор уже сдвинут
        // индикатором занятости к правому краю окна и мерить по нему нельзя.
        float cx = (ImGui::GetWindowSize().x - combo_w) * 0.5f;
        if (cx < after_tabs) cx = after_tabs;
        ImGui::SameLine();
        ImGui::SetCursorPosX(cx);
        item_w(combo_w);
        if (any_in_flight) ImGui::BeginDisabled();
        if (ImGui::BeginCombo("##topsyssel", preview.c_str(), ImGuiComboFlags_HeightLarge)) {
            // Группы по вкладкам Library: ODE, DAE, MAP. ДАУ считает пока только
            // Analysis (схемы DAE BDF1 / Trapezoidal); другие вкладки откажут при Run.
            const LibraryListCache& cache = library_list_cached(lib);
            int listed = 0;
            for (int group = 0; group < kLibTabCount; ++group) {
                const bool dae = (LibTab)group == LibTab::Dae;
                bool header = false;
                for (size_t i = 0; i < cache.names.size(); ++i) {
                    const std::string& nm = cache.names[i];
                    if (cache.tab[i] != group) continue;
                    // Ticked off in the Library tab. The active system stays listed
                    // regardless, so the combo never previews a name it can't show.
                    if (model.system_hidden(nm) && model.name != nm) continue;
                    if (!header) { ucuda::ui_detail::block_separator(kLibTabName[group]); header = true; }
                    ++listed;
                    if (ImGui::Selectable(nm.c_str(), model.name == nm))
                        apply_system_switch(model, lib, nm);
                    if (dae && ImGui::IsItemHovered())
                        ImGui::SetTooltip("DAE: DAE methods in Analysis on the GPU;\n"
                                          "with 'Solve as ODE' (Library -> DAE) — every tab and ODE scheme");
                }
            }
            if (listed == 0) ImGui::TextDisabled("(all systems hidden in Library)");
            ImGui::EndCombo();
        }
        if (any_in_flight) ImGui::EndDisabled();
        if (compact_header && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
            ImGui::SetTooltip("%s",preview.c_str());

        // Пресеты раскладки окон текущей вкладки. В Custom — окна активной вкладки рабочей
        // области (панель Controls там своя, вне dockspace).
        {
            ImGui::SameLine();
            const bool tree = model.app_mode == AppModel::AppMode::Tree;
            const ImGuiID target = tree
                ? tree_workspace_dock(model.loaded_name, model.tree_session.tree.active_tab().id) : 0;
            if (ImGui::Button("Layout")) ImGui::OpenPopup("##layout_presets");
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip((tree || model.app_mode == AppModel::AppMode::Custom)
                    ? "Arrange the windows of the active workspace tab: tabs, columns, rows,\n"
                      "grid, or a layout you saved."
                    : "Arrange the windows of this tab: controls on the right, plots as tabs,\n"
                      "columns, rows, grid, or a layout you saved.");
            if (ImGui::BeginPopup("##layout_presets")) {
                dock_layout_menu((int)model.app_mode, target);
                if (tree) {
                    auto& tab = model.tree_session.tree.active_tab();
                    ImGui::Separator();
                    if (ImGui::MenuItem("Show all enabled plots", nullptr, false,
                                        !tab.show_enabled_windows || !tab.hidden_windows.empty())) {
                        tab.show_enabled_windows = true;
                        tab.hidden_windows.clear();
                        model.tree_session.dirty = true;
                    }
                }
                ImGui::EndPopup();
            }
        }

        // Что сделала последняя массовая команда / Ctrl+Z / Ctrl+Shift+Z.
        // Держим несколько секунд: "Apply to..." правит и невидимые сейчас
        // вкладки, и без строки в шапке это неотличимо от "ничего не произошло".
        //
        // Рисуем СТРОГО ПОСЛЕ комбо. Раньше строка стояла между рядом вкладок и
        // комбо и ломала ему раскладку: край ряда (mode_tabs_end_x) снимается
        // ДО неё, а комбо центрируется абсолютным SetCursorPosX — длинное
        // сообщение заезжало ровно туда, куда становится комбо. Здесь же оно
        // занимает свободное место справа и ни на что не влияет.
        if (!model.undo_note.empty()) {
            if (ImGui::GetTime() - model.undo_note_time > 4.0) {
                model.undo_note.clear();
            } else {
                ImGui::SameLine();
                ImGui::TextDisabled("%s", model.undo_note.c_str());
            }
        }
    }
    // При входе в Analysis/Parametric решаем, нужно ли (пере)инициализировать сессию. Init идёт,
    // когда: 1) система сменилась относительно той, для которой собиралась session; 2) session ещё
    // не инициализирована (vars пустой) — несохранённые системы, где model.name =
    // loaded_system_name = ""; 3) у model сменился алфавит / vars_text и session.vars/params уже не
    // совпадают с model.known_vars/known_params. Случай 3 раньше требовал перезапуска приложения.
    bool entering_phase  = (AppModel::AppMode)mode == AppModel::AppMode::Analysis &&
                           model.app_mode != AppModel::AppMode::Analysis;
    bool entering_par    = (AppModel::AppMode)mode == AppModel::AppMode::Parametric &&
                           model.app_mode != AppModel::AppMode::Parametric;
    bool entering_dft1d  = (AppModel::AppMode)mode == AppModel::AppMode::Dft1D &&
                           model.app_mode != AppModel::AppMode::Dft1D;
    bool entering_basins = (AppModel::AppMode)mode == AppModel::AppMode::Basins &&
                           model.app_mode != AppModel::AppMode::Basins;
    bool entering_fastsync = (AppModel::AppMode)mode == AppModel::AppMode::FastSync &&
                             model.app_mode != AppModel::AppMode::FastSync;
    bool entering_custom = (AppModel::AppMode)mode == AppModel::AppMode::Custom &&
                           model.app_mode != AppModel::AppMode::Custom;
    bool entering_order  = (AppModel::AppMode)mode == AppModel::AppMode::Order &&
                           model.app_mode != AppModel::AppMode::Order;
    bool entering_network = (AppModel::AppMode)mode == AppModel::AppMode::Network &&
                            model.app_mode != AppModel::AppMode::Network;
    bool entering_neural = (AppModel::AppMode)mode == AppModel::AppMode::Neural &&
                           model.app_mode != AppModel::AppMode::Neural;
    bool entering_tree = (AppModel::AppMode)mode == AppModel::AppMode::Tree &&
                         model.app_mode != AppModel::AppMode::Tree;
    if (entering_phase || entering_par || entering_dft1d || entering_basins || entering_fastsync
        || entering_custom || entering_order || entering_network || entering_neural || entering_tree) {
        // обновим known_vars/known_params из живого алфавита, чтобы сравнение
        // ниже было против актуального состояния
        model.refresh_symbols();
    }
    auto phase_need_init = model.phase_session.loaded_system_name != model.name
                        || model.phase_session.vars.empty()
                        || model.phase_session.vars   != model.known_vars
                        || model.phase_session.params != model.known_params;
    auto par_need_init   = model.bifurcation_session.loaded_system_name != model.name
                        || model.bifurcation_session.vars.empty()
                        || model.bifurcation_session.vars   != model.known_vars
                        || model.bifurcation_session.params != model.known_params;
    if (entering_phase && phase_need_init) {
        model.start_phase_analysis();
        if (!model.loaded_name.empty()) {
            std::string j = lib.load_session(model.loaded_name, "_last");
            apply_session_json(model, j, model.phase_session, session_from_json, "_last");
        }
    }
    if (entering_par && par_need_init) {
        model.start_parametric_analysis();
        if (!model.loaded_name.empty()) {
            std::string j = lib.load_session(model.loaded_name, "_last_parametric");
            apply_session_json(model, j, model.bifurcation_session, session_from_json_parametric, "_last_parametric");
            std::string jl = lib.load_session(model.loaded_name, "_last_lle");
            apply_session_json(model, jl, model.lle_session, session_from_json_lle, "_last_lle");
            std::string js = lib.load_session(model.loaded_name, "_last_ls");
            apply_session_json(model, js, model.ls_session, session_from_json_ls, "_last_ls");
            std::string jm = lib.load_session(model.loaded_name, "_last_metrics");
            apply_session_json(model, jm, model.metrics_session, session_from_json_metrics, "_last_metrics");
            std::string jw = lib.load_session(model.loaded_name, "_last_parametric_windows");
            model.load_or_init_parametric_plot_windows(jw);
        }
    }
    auto dft1d_need_init = model.dft1d_session.loaded_system_name != model.name
                        || model.dft1d_session.vars.empty()
                        || model.dft1d_session.vars   != model.known_vars
                        || model.dft1d_session.params != model.known_params;
    if (entering_dft1d && dft1d_need_init) {
        model.start_dft1d_analysis();
        if (!model.loaded_name.empty()) {
            std::string jd = lib.load_session(model.loaded_name, "_last_dft1d");
            apply_session_json(model, jd, model.dft1d_session, session_from_json_dft1d, "_last_dft1d");
            std::string jw = lib.load_session(model.loaded_name, "_last_dft1d_windows");
            model.load_or_init_dft1d_plot_windows(jw);
        }
    }
    auto basins_need_init = model.basins_session.loaded_system_name != model.name
                         || model.basins_session.vars.empty()
                         || model.basins_session.vars   != model.known_vars
                         || model.basins_session.params != model.known_params;
    if (entering_basins && basins_need_init) {
        model.start_basins_analysis();
        if (!model.loaded_name.empty()) {
            std::string jb = lib.load_session(model.loaded_name, "_last_basins");
            apply_session_json(model, jb, model.basins_session, session_from_json_basins, "_last_basins");
        }
    }
    auto order_need_init = model.order_session.loaded_system_name != model.name
                        || model.order_session.vars.empty()
                        || model.order_session.vars   != model.known_vars
                        || model.order_session.params != model.known_params;
    if (entering_order && order_need_init) {
        model.start_order_analysis();
        if (!model.loaded_name.empty()) {
            std::string jo = lib.load_session(model.loaded_name, "_last_order");
            apply_session_json(model, jo, model.order_session, session_from_json_order, "_last_order");
            std::string jw = lib.load_session(model.loaded_name, "_last_order_windows");
            model.load_or_init_order_plot_windows(jw);
            order_autosave_seed(model);
        }
    }
    auto network_need_init = model.network_session.loaded_system_name != model.name
                          || model.network_session.vars.empty()
                          || model.network_session.vars   != model.known_vars
                          || model.network_session.params != model.known_params;
    if (entering_network && network_need_init) {
        model.start_network_analysis();
        if (!model.loaded_name.empty()) {
            std::string jn = lib.load_session(model.loaded_name, "_last_network");
            apply_session_json(model, jn, model.network_session, session_from_json_network, "_last_network");
        }
    }
    auto neural_need_init = model.neural_session.loaded_system_name != model.name
                         || model.neural_session.vars.empty()
                         || model.neural_session.vars   != model.known_vars
                         || model.neural_session.params != model.known_params;
    if (entering_neural && neural_need_init) {
        model.start_neural_analysis();
        if (!model.loaded_name.empty()) {
            std::string jn = lib.load_session(model.loaded_name, "_last_neural");
            apply_session_json(model, jn, model.neural_session, session_from_json_neural, "_last_neural");
        }
    }
    // Окна могли не появиться вовсе: несохранённая система (loaded_name пуст,
    // грузить нечего), сессия из старой сборки без файла окон, вкладка открыта
    // впервые. Проверяем каждый кадр, а не только на входе, — иначе Order
    // рисовал бы пустой экран без единого окна и без способа его завести.
    if ((AppModel::AppMode)mode == AppModel::AppMode::Order
        && model.order_plot_windows.empty()
        && !model.order_session.configs.empty())
        model.load_or_init_order_plot_windows({});
    auto fastsync_need_init = model.fastsync_session.loaded_system_name != model.name
                           || model.fastsync_session.vars.empty()
                           || model.fastsync_session.vars   != model.known_vars
                           || model.fastsync_session.params != model.known_params;
    if (entering_fastsync && fastsync_need_init) {
        model.start_fastsync_analysis();
        if (!model.loaded_name.empty()) {
            std::string jf = lib.load_session(model.loaded_name, "_last_fastsync");
            apply_session_json(model, jf, model.fastsync_session, session_from_json_fastsync, "_last_fastsync");
        }
        model.load_or_init_fastsync_plot_windows(model.loaded_name.empty() ? std::string{}
            : lib.load_session(model.loaded_name, "_last_fastsync_windows"));
    }
    auto custom_need_init = model.custom_session.loaded_system_name != model.name
                         || model.custom_session.vars.empty()
                         || model.custom_session.vars   != model.known_vars
                         || model.custom_session.params != model.known_params;
    if (entering_custom && custom_need_init) {
        // Hard reset — mirrors the reset in apply_system_switch for the
        // Custom case. Prevents stale sub-session results / signature cache
        // from a previously-loaded system leaking into the fresh init.
        model.custom_session = CustomSession{};
        model.start_custom_analysis();
        if (!model.loaded_name.empty()) {
            std::string jc = lib.load_session(model.loaded_name, "_last_custom");
            apply_session_json(model, jc, model.custom_session, session_from_json_custom, "_last_custom");
        }
    }
    const bool tree_need_init = model.tree_session.loaded_system_name != model.name
                             || model.tree_session.tree.nodes.empty()
                             || model.tree_session.vars   != model.known_vars
                             || model.tree_session.params != model.known_params;
    if (entering_tree && tree_need_init) load_tree_session(model, lib);
    // Persist AppMode change so the next launch restores this tab. Compare
    // BEFORE overwriting so we only write on real transitions (not on every
    // frame while sitting in the same tab).
    if ((AppModel::AppMode)mode != model.app_mode) {
        AppConfig cfg;
        load_app_config(get_exe_dir_with_sep(), cfg);
        cfg.last_app_mode = mode;
        save_app_config(get_exe_dir_with_sep(), cfg);
    }
    model.app_mode = (AppModel::AppMode)mode;
    ImGui::Separator();

    const bool tree_mode = model.app_mode == AppModel::AppMode::Tree;
    auto& tree_dockspaces = ui_resource<std::unordered_set<ImGuiID>, 7702>();
    if (tree_mode) {
        draw_tree_workspace_tabs(model.tree_session, model.loaded_name, [&](int tab) {
            const ImGuiID dock = tree_workspace_dock(model.loaded_name, tab);
            ImGui::DockBuilderRemoveNode(dock);
            dock_layout_forget_target(dock);
            tree_dockspaces.erase(dock);
        });
        for (const auto& tab : model.tree_session.tree.tabs)
            tree_dockspaces.insert(tree_workspace_dock(model.loaded_name, tab.id));
    }
    const int tree_tab = model.tree_session.tree.active_tab().id;
    const std::string tree_controls = tree_mode ? tree_controls_title(model.loaded_name, tree_tab) : std::string{};
    const ImGuiID tree_dock = tree_mode ? tree_workspace_dock(model.loaded_name, tree_tab) : 0;
    if (mode == cb.requested_mode && cb.requested_layout >= 0 && cb.requested_layout < kDockPresetCount)
        dock_layout_request(mode, cb.requested_layout, tree_dock);
    const ImGuiID old_tree_dock = ImGui::GetID(("MainDockspace_" + std::to_string((int)AppModel::AppMode::Tree)).c_str());
    if (ImGui::DockBuilderGetNode(old_tree_dock)) tree_dockspaces.insert(old_tree_dock);
    for (ImGuiID id : tree_dockspaces) {
        if (id != tree_dock && ImGui::DockBuilderGetNode(id))
            ImGui::DockSpace(id, ImVec2(0, 0), ImGuiDockNodeFlags_KeepAliveOnly);
    }

    // Custom mode has its own two-pane layout (Controls | Workspace, split by
    // a draggable splitter) instead of the shared MainDockspace. Capture the
    // region below the AppMode radios so that layout can occupy exactly it.
    ImVec2 custom_area_pos{}, custom_area_size{};
    if (model.app_mode == AppModel::AppMode::Custom) {
        custom_area_pos  = ImGui::GetCursorScreenPos();
        custom_area_size = ImGui::GetContentRegionAvail();
        g_prev_frame_mode = (int)model.app_mode;
    } else {
        // dockspace для содержимого — свой у каждого режима, кроме Custom (у того своя раскладка).
        // Общий на все режимы ломал докинг: окна невидимых вкладок держали узлы общего дерева,
        // и перестройка на одной вкладке перекладывала окна другой.
        const int mode_i = (int)model.app_mode;
        const std::string ds_name = "MainDockspace_" + std::to_string(mode_i);
        const ImGuiID dockspace_id = tree_mode ? tree_dock : ImGui::GetID(ds_name.c_str());
        const char* controls = tree_mode ? tree_controls.c_str() : controls_window_for(model.app_mode);
        if (tree_mode && tree_tab == 1 && !ImGui::DockBuilderGetNode(dockspace_id))
            migrate_tree_layout(old_tree_dock, dockspace_id, model.loaded_name, tree_controls);
        // Для новой системы Tree начинаем с сетки; у остальных режимов — вкладки.
        const ImGuiID layout_target = tree_mode ? tree_dock : 0;
        if (!ImGui::DockBuilderGetNode(dockspace_id) && !dock_layout_has_request(mode_i, layout_target))
            dock_layout_request(mode_i, tree_mode ? kDockGrid : kDockTabs, layout_target);
        // Применяем со второго кадра на вкладке: список окон берётся из прошлого кадра.
        if (g_prev_frame_mode == mode_i && (!tree_mode || g_tree_dockspace_id == dockspace_id))
            process_layout(model, mode_i, dockspace_id, ImGui::GetContentRegionAvail(), controls);
        g_prev_frame_mode = mode_i;
        dock_install_window_menu();
        dock_unhide_all_on_modifier(dockspace_id);
        dock_snap_dragged_split(dockspace_id);
        if (tree_mode) g_tree_dockspace_id = dockspace_id;
        ImGui::DockSpace(dockspace_id, ImVec2(0, 0), ImGuiDockNodeFlags_None);
        dock_keep_split_ratios(dockspace_id, controls);
    }

    ImGui::End(); // MainHost

    // Окна диаграмм, нарисованные дальше, запоминают вкладку: Ctrl+Shift+клик в меню «Show»
    // применяет галку ко всем окнам этой вкладки (plot_show_menu).
    plot_set_window_scope(tree_mode ? static_cast<int>(tree_dock) : (int)model.app_mode);
    // Custom: 1D-сечения (Bif / LLE) считаются из той же точки, что и фазовый «IC 1», —
    // разнос цвета (Ctrl+Shift или «Apply to all plots») красит их вместе.
    static const bool custom_links = [] {
        plot_set_series_color_links((int)AppModel::AppMode::Custom,
            {{"IC 1", "Custom 1D X", "Custom 1D Y", "Custom LLE 1D X", "Custom LLE 1D Y"}});
        return true;
    }();
    (void)custom_links;

    if (model.app_mode == AppModel::AppMode::Library) {
        // Library mode: list view by default, editor view (System/Parameters sub-tabs +
        // Save/Cancel) after Edit or Add new. Switching top-level tabs during edit is safe — the
        // editor works on model.library_edit_buffer, a scratch SystemEditor, so it never touches the
        // system active in Parametric/Phase/Basins/FastSync.
        //
        // Две вкладки: ODE (бывшая Editor — "###Editor" сохраняет её место в
        // imgui.ini) и DAE. Редактор открывается в той вкладке, к которой
        // относится черновик; вторая в это время показывает свой список.
        // Три вкладки: ODE (бывшая Editor), DAE, MAP.
        const bool editing = model.library_edit_mode != AppModel::LibraryEditMode::None;
        const LibTab edit_tab = lib_tab_of(model.library_edit_buffer->is_dae,
                                           model.library_edit_buffer->is_map);
        static const char* const kLibWindow[kLibTabCount] =
            { "ODE###Editor", "DAE###LibraryDAE", "MAP###LibraryMAP" };
        ImGuiID ode_dock = 0;
        for (int t = 0; t < kLibTabCount; ++t) {
            // Впервые — в тот же узел дока, что и ODE, чтобы встать рядом вкладкой.
            if (t > 0 && ode_dock != 0) ImGui::SetNextWindowDockID(ode_dock, ImGuiCond_FirstUseEver);
            if (ImGui::Begin(kLibWindow[t])) {
                if (editing && edit_tab == (LibTab)t) draw_library_editor(model, lib, cb);
                else                                  draw_library_list(model, lib, (LibTab)t);
            }
            if (t == 0) ode_dock = ImGui::GetWindowDockID();
            ImGui::End();
        }
    }
    else if (model.app_mode == AppModel::AppMode::Analysis) {
        // режим анализа: панель настроек + окна проекций (докаются пользователем)
        if (ImGui::Begin("Controls", nullptr, ImGuiWindowFlags_HorizontalScrollbar)) {
            draw_phase_controls(model.phase_session, [&model, &lib]() {
                if (!model.loaded_name.empty()) {
                    model.from_record(lib.load(model.loaded_name));   // reference from disk
                    model.start_phase_analysis();
                }
            }, &model, &cb);
        }
        ImGui::End();
        draw_projection_windows(model.phase_session, cb);
    }
    else if (model.app_mode == AppModel::AppMode::Parametric) {
        // Parametric mode: controls window (Bif/LLE/LS config tabs + "Plot
        // windows" management, unchanged in shape) + a dynamic list of plot
        // windows the user opens/closes/docks freely, like Phase's
        // projection windows.
        if (ImGui::Begin("Parametric Controls", nullptr, ImGuiWindowFlags_HorizontalScrollbar)) {
            draw_parametric_controls(model, lib, cb.requested_parametric_group);
        }
        ImGui::End();
        draw_parametric_plot_windows(model, lib, cb);
    }
    else if (model.app_mode == AppModel::AppMode::Dft1D) {
        // DFT1D mode: controls window (system picker + Run/Run all + config
        // tab bar + Plot windows manager) + a dynamic list of heatmap plot
        // windows, mirrors Parametric mode's shape.
        if (ImGui::Begin("DFT1D Controls", nullptr, ImGuiWindowFlags_HorizontalScrollbar)) {
            draw_dft1d_controls(model, lib);
        }
        ImGui::End();
        draw_dft1d_plot_windows(model, lib, cb);
    }
    else if (model.app_mode == AppModel::AppMode::Basins) {
        if (ImGui::Begin("Basins Controls", nullptr, ImGuiWindowFlags_HorizontalScrollbar)) {
            draw_basins_controls(model, lib);
        }
        ImGui::End();
        if (ImGui::Begin("Basins of Attraction")) {
            draw_basins_plot(model, lib, cb);
        }
        ImGui::End();
        // Окна фазовых портретов активного config'а (2D / time domain).
        draw_basins_phase_windows(model, cb);
    }
    else if (model.app_mode == AppModel::AppMode::FastSync) {
        // Одно окно Controls, как в Parametric: общие Run / Run all, внутри вкладки
        // PID_TRS / GN_observer / BFN_vecK / TRS_Riccati и раздел Plot windows.
        if (ImGui::Begin("Fast Synchro Controls###FastSync Controls", nullptr, ImGuiWindowFlags_HorizontalScrollbar)) {
            draw_fastsync_controls(model, lib);
        }
        ImGui::End();
        // Окна графиков — список, как в Parametric (Plot windows в панелях вкладок).
        draw_fastsync_plot_windows(model, cb);
    }
    else if (model.app_mode == AppModel::AppMode::Order) {
        // Order mode: панель настроек + динамический список окон графика
        // (кривая p, кривая ошибки, 2D-карта, диаграмма производительности).
        if (ImGui::Begin("Order Controls", nullptr, ImGuiWindowFlags_HorizontalScrollbar)) {
            draw_order_controls(model, lib);
        }
        ImGui::End();
        draw_order_plot_windows(model, cb);
    }
    else if (model.app_mode == AppModel::AppMode::Network) {
        // Network mode: панель настроек + граф + кривые узлов + растр.
        // Окна фиксированные (в отличие от Order): собирать из них
        // произвольные комбинации пока незачем, а смотреть на сеть сразу в
        // трёх разрезах нужно всегда.
        auto& net_renderers = ui_resource<std::map<int, std::unique_ptr<PlotRenderer>>, 3011>();
        auto& net_series_view = ui_resource<Plot2DView, 3012>();
        auto& net_raster_view = ui_resource<HeatmapView, 3013>();
        static int seen_epoch = 0;
        if (session_reloaded(model, AppModel::AppMode::Network, seen_epoch)) {
            invalidate_view(net_series_view);
            invalidate_view(net_raster_view);
        }
        auto& rnd_series = net_renderers[0];
        if (!rnd_series) rnd_series = std::make_unique<PlotRenderer>();
        auto& rnd_raster = net_renderers[1];
        if (!rnd_raster) rnd_raster = std::make_unique<PlotRenderer>();

        if (ImGui::Begin("Network Controls", nullptr, ImGuiWindowFlags_HorizontalScrollbar)) {
            draw_network_controls(model, lib);
        }
        ImGui::End();
        if (ImGui::Begin("Network Graph")) {
            draw_network_graph_window(model);
        }
        ImGui::End();
        if (ImGui::Begin("Node Series")) {
            draw_network_series_window(model, *rnd_series, net_series_view);
        }
        ImGui::End();
        if (ImGui::Begin("Spatiotemporal")) {
            draw_network_raster_window(model, *rnd_raster, net_raster_view);
        }
        ImGui::End();
    }
    else if (model.app_mode == AppModel::AppMode::Neural) {
        if (ImGui::Begin("Neural Controls")) {
            draw_neural_controls(model, lib);
        }
        ImGui::End();
        const auto* vp = ImGui::GetMainViewport();
        const float left = (std::min)(470.0f, vp->WorkSize.x * 0.42f);
        ImGui::SetNextWindowPos(ImVec2(vp->WorkPos.x + left, vp->WorkPos.y + 85), ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize(ImVec2((std::max)(300.0f, vp->WorkSize.x - left - 20),
                                       (std::max)(380.0f, vp->WorkSize.y - 110)), ImGuiCond_FirstUseEver);
        if (ImGui::Begin("Neural Results")) draw_neural_results(model);
        ImGui::End();
    }
    else if (model.app_mode == AppModel::AppMode::Tree) {
        if (ImGui::Begin(tree_controls.c_str(), nullptr, ImGuiWindowFlags_HorizontalScrollbar)) {
            draw_tree_controls(model, lib);
        }
        ImGui::End();
        draw_tree_plot_windows(model, cb);
    }
    else if (model.app_mode == AppModel::AppMode::Custom) {
        // Custom mode: split-region layout (Controls | Workspace) drawn into
        // the area captured above. Plot windows live in per-tab dockspaces
        // inside the Workspace panel and are moved between tabs via native
        // ImGui drag&drop (see draw_custom_mode_layout).
        draw_custom_mode_layout(model, lib, cb, custom_area_pos, custom_area_size);
    }
    else { // AppMode::Settings
        // Settings состоит из независимых виджетов, а save_app_config пишет файл целиком —
        // поэтому read-modify-write, как в draw_top_bar. Раньше каждый обработчик собирал AppConfig
        // с нуля и терял last_app_mode / last_system_name, а слайдер UI scale и чекбокс шрифта —
        // ещё и dark_theme (тема сбрасывалась в Dark при правке масштаба).
        auto persist_settings = [](const AppModel& m) {
            AppConfig cfg;
            load_app_config(get_exe_dir_with_sep(), cfg);
            cfg.ui_scale_override      = m.ui_scale_override;
            cfg.use_builtin_font       = m.use_builtin_font;
            cfg.plot_math_font         = m.plot_math_font;
            cfg.field_latex            = m.field_latex;
            cfg.show_alg_ic            = m.show_alg_ic;
            cfg.plot_font_scale        = m.plot_font_scale;
            cfg.heatmap_colormap       = m.heatmap_colormap;
            cfg.basins_colormap        = m.basins_colormap;
            cfg.basins_avgpk_colormap  = m.basins_avgpk_colormap;
            cfg.basins_avgint_colormap = m.basins_avgint_colormap;
            cfg.basins_states_colormap = m.basins_states_colormap;
            cfg.slancm_enabled         = m.slancm_enabled;
            cfg.tick_precision         = m.tick_precision;
            cfg.series_palette         = m.series_palette;
            cfg.dark_theme             = m.dark_theme;
            cfg.contrast_theme         = m.contrast_theme;
            cfg.camo_theme             = m.camo_theme;
            cfg.theme_colors           = AppSettings::theme_colors_to_string(m.theme_colors);
            cfg.peak                   = m.peak;
            cfg.nvrtc_fmad             = m.nvrtc_fmad;
            cfg.nvrtc_rdc              = m.nvrtc_rdc;
            cfg.gpu_block_size         = m.gpu_block_size;
            cfg.hidden_tabs            = m.hidden_tabs;
            cfg.hidden_schemes         = m.hidden_schemes;
            cfg.hidden_dae_methods     = m.hidden_dae_methods;
            cfg.hidden_systems         = m.hidden_systems;
            save_app_config(get_exe_dir_with_sep(), cfg);
        };

        if (ImGui::Begin("Settings", nullptr, ImGuiWindowFlags_HorizontalScrollbar)) {
            ImGui::Text("Interface scale");
            ImGui::TextDisabled("Auto-detected at startup from glfwGetMonitorContentScale.");
            ImGui::TextDisabled("Override persists in _app_config.json next to exe.");
            ImGui::Separator();

            ImGui::TextUnformatted("UI scale:"); ImGui::SameLine();
            item_w(220);
            // Применяем НЕ во время drag'а, а на отпускание (IsItemDeactivatedAfterEdit) —
            // иначе UI пересобирается на каждом кадре, виджет уходит из-под курсора.
            static float ui_slider_value = -1.0f;
            if (ui_slider_value < 0.0f) ui_slider_value = model.effective_ui_scale();
            if (!ImGui::IsAnyItemActive())
                ui_slider_value = model.effective_ui_scale();
            ImGui::SliderFloat("##ui_scale", &ui_slider_value, 0.5f, 3.0f, "%.2fx");
            if (ImGui::IsItemDeactivatedAfterEdit()) {
                model.ui_scale_override = ui_slider_value;
                persist_settings(model);
            }
            ImGui::SameLine();
            if (ImGui::Button("Auto")) {
                model.ui_scale_override = 0.0f;
                ui_slider_value = model.ui_scale_auto;
                persist_settings(model);
            }
            ImGui::TextDisabled("Auto detected: %.2fx   |   Override: %s",
                model.ui_scale_auto,
                model.ui_scale_override > 0 ?
                    (std::to_string(model.ui_scale_override) + "x").c_str() :
                    "(off)");

            ImGui::Separator();
            ImGui::Text("Font");
            bool use_builtin = model.use_builtin_font;
            if (ImGui::Checkbox("Use built-in font (ProggyClean)", &use_builtin)) {
                model.use_builtin_font = use_builtin;
                persist_settings(model);
            }
            ImGui::TextDisabled("Off: Windows Segoe UI TTF (recommended, crisp at any scale).");
            ImGui::TextDisabled("On: built-in bitmap ProggyClean (compact, pixel-perfect at 1x/2x/3x).");

            float plot_fs = model.plot_font_scale;
            item_w(220);
            if (ImGui::SliderFloat("Plot font size", &plot_fs, 0.5f, 3.0f, "%.2fx")) {
                set_plot_font_scale(plot_fs);
                model.plot_font_scale = plot_font_scale();   // клампнутое значение
                persist_settings(model);
            }
            ImGui::TextDisabled("Size of every label on the plots (ticks, axis names,");
            ImGui::TextDisabled("legend, colorbar), relative to the UI font. Plot margins");
            ImGui::TextDisabled("follow it, so labels stay inside the diagram block.");

            bool math_font = model.plot_math_font;
            if (ImGui::Checkbox("LaTeX-style labels on plots", &math_font)) {
                model.plot_math_font = math_font;
                persist_settings(model);
            }
            ImGui::TextDisabled("On: serif math typesetting for every label on the plots —");
            ImGui::TextDisabled("\"sigma\" prints as a greek glyph, x1 as x with a subscript,");
            ImGui::TextDisabled("variables go italic, 1e-05 becomes a power of ten.");
            ImGui::TextDisabled("Computer Modern (the TeX face) is picked up from fonts\\ if");
            ImGui::TextDisabled("present; otherwise Times New Roman. Off: plain UI font.");

            bool field_tex = model.field_latex;
            if (ImGui::Checkbox("Use LaTeX for parameters and variables", &field_tex)) {
                model.field_latex = field_tex;
                persist_settings(model);
            }
            ImGui::TextDisabled("On: names next to the parameter and initial-condition fields and in the");
            ImGui::TextDisabled("projection lists are typeset as formulas (vc_c1 -> vc with subscript C1,");
            ImGui::TextDisabled("sigma -> greek), or with the labels set in Groups.... Off: the plain names.");

            bool alg_ic = model.show_alg_ic;
            if (ImGui::Checkbox("Initial conditions of algebraic variables (DAE)", &alg_ic)) {
                model.show_alg_ic = alg_ic;
                persist_settings(model);
            }
            ImGui::TextDisabled("Off: the tabs show initial conditions of the state variables x only. The algebraic");
            ImGui::TextDisabled("z are recomputed anyway (DC operating point / projection onto g = 0), their fields");
            ImGui::TextDisabled("are only Newton's starting guess. The library editor always shows all of them.");

            ImGui::Separator();
            ImGui::Text("Axes");
            int tp = model.tick_precision;
            item_w(220);
            if (ImGui::SliderInt("Tick precision (digits)", &tp, 2, 10)) {
                model.tick_precision = tp;
                set_tick_precision(tp);
                persist_settings(model);
            }
            ImGui::TextDisabled("Significant digits in axis tick and colorbar labels.");

            ImGui::Separator();
            ImGui::Text("Series colours");
            item_w(220);
            if (ImGui::BeginCombo("Default palette", series_palette_name(model.series_palette))) {
                for (int i = 0; i < kSeriesPaletteCount; ++i) {
                    ImGui::PushID(i);
                    if (ImGui::Selectable(series_palette_name(i), model.series_palette == i)) {
                        model.series_palette = i;
                        set_series_palette(i);
                        persist_settings(model);
                    }
                    // Образцы палитры прямо в строке списка.
                    ImGui::SameLine(ImGui::GetFontSize() * 8.0f);
                    for (int k = 0; k < series_palette_size(i); ++k) {
                        if (k > 0) ImGui::SameLine(0, 2);
                        ImGui::PushID(k);
                        ImGui::ColorButton("##pal", series_palette_color(i, k),
                                           ImGuiColorEditFlags_NoTooltip | ImGuiColorEditFlags_NoAlpha,
                                           ImVec2(ImGui::GetFontSize(), ImGui::GetFontSize()));
                        ImGui::PopID();
                    }
                    ImGui::PopID();
                }
                ImGui::EndCombo();
            }
            ImGui::TextDisabled("Colours of IC 1, IC 2, ... and other series without a colour of their own.");
            ImGui::TextDisabled("A colour picked in a legend (right-click its swatch) overrides the palette.");

            ImGui::Separator();
            ImGui::Text("Theme");
            // Радио по Dark/Light/High Contrast. app_main.cpp ловит изменение
            // через applied_dark_theme / applied_contrast и пересобирает style.
            // Индексы: 0 Dark, 1 Light, 2 High Contrast, 2 + camo — камуфляжные.
            int theme_idx = model.dark_theme ? (model.contrast_theme ? 2 : 0)
                          : (model.camo_theme > AppSettings::kCamoNone ? 2 + model.camo_theme : 1);
            bool theme_changed = false;
            if (ImGui::RadioButton("Dark", &theme_idx, 0)) theme_changed = true;
            ImGui::SameLine();
            if (ImGui::RadioButton("Light", &theme_idx, 1)) theme_changed = true;
            ImGui::SameLine();
            if (ImGui::RadioButton("High Contrast", &theme_idx, 2)) theme_changed = true;
            if (ImGui::RadioButton("Multicam", &theme_idx, 2 + AppSettings::kCamoMulticam)) theme_changed = true;
            ImGui::SameLine();
            if (ImGui::RadioButton("DPM", &theme_idx, 2 + AppSettings::kCamoDpm)) theme_changed = true;
            ImGui::SameLine();
            if (ImGui::RadioButton("DDPM", &theme_idx, 2 + AppSettings::kCamoDdpm)) theme_changed = true;
            ImGui::SameLine();
            if (ImGui::RadioButton("Flora", &theme_idx, 2 + AppSettings::kCamoFlora)) theme_changed = true;
            ImGui::SameLine();
            if (ImGui::RadioButton("Flecktarn", &theme_idx, 2 + AppSettings::kCamoFlecktarn)) theme_changed = true;
            if (ImGui::RadioButton("Cyan HUD", &theme_idx, 2 + AppSettings::kCamoHud)) theme_changed = true;
            ImGui::SameLine();
            if (ImGui::RadioButton("Cyan HUD Light", &theme_idx, 2 + AppSettings::kCamoHudLight)) theme_changed = true;
            ImGui::SameLine();
            if (ImGui::RadioButton("Dark Side", &theme_idx, 2 + AppSettings::kCamoSith)) theme_changed = true;
            ImGui::SameLine();
            if (ImGui::RadioButton("Dark Side II", &theme_idx, 2 + AppSettings::kCamoSith2)) theme_changed = true;
            ImGui::SameLine();
            if (ImGui::RadioButton("Light Side", &theme_idx, 2 + AppSettings::kCamoJedi)) theme_changed = true;
            if (theme_changed) {
                model.dark_theme     = (theme_idx == 0 || theme_idx == 2);
                model.contrast_theme = (theme_idx == 2);
                model.camo_theme     = theme_idx > 2 ? theme_idx - 2 : AppSettings::kCamoNone;
                persist_settings(model);
            }
            ImGui::TextDisabled("Color palette for ImGui controls. Plots use their own colormap.");

            // Основные цвета темы. Галочка включает свой цвет поверх темы;
            // без неё пипетка показывает текущий цвет темы, и первая же правка
            // включает галочку. Стиль применяется вживую (app_main сравнивает
            // theme_colors), а в файл пишем, когда пипетку отпустили.
            if (ImGui::TreeNode("Theme colors")) {
                static const char* kSlotLabels[AppSettings::kThemeColorCount] = {
                    "Window background", "Text", "Field background", "Accent", "Plot background" };
                static const ImGuiCol kSlotStyle[AppSettings::kThemeColorCount] = {
                    ImGuiCol_WindowBg, ImGuiCol_Text, ImGuiCol_FrameBg, ImGuiCol_CheckMark, ImGuiCol_COUNT };
                auto& tc = model.theme_colors;
                for (int s = 0; s < AppSettings::kThemeColorCount; ++s) {
                    ImGui::PushID(s);
                    float shown[3];
                    if (tc.set[s]) {
                        shown[0] = tc.rgb[s][0]; shown[1] = tc.rgb[s][1]; shown[2] = tc.rgb[s][2];
                    } else if (kSlotStyle[s] == ImGuiCol_COUNT) {
                        float a = 1.0f;
                        plot_bg_color(shown[0], shown[1], shown[2], a);
                    } else {
                        const ImVec4 v = ImGui::GetStyle().Colors[kSlotStyle[s]];
                        shown[0] = v.x; shown[1] = v.y; shown[2] = v.z;
                    }
                    bool on = tc.set[s];
                    if (ImGui::Checkbox("##on", &on)) {
                        tc.set[s] = on;
                        if (on) { tc.rgb[s][0] = shown[0]; tc.rgb[s][1] = shown[1]; tc.rgb[s][2] = shown[2]; }
                        model.theme_colors_dirty = true;
                    }
                    ImGui::SameLine();
                    if (ImGui::ColorEdit3(kSlotLabels[s], shown, ImGuiColorEditFlags_NoInputs)) {
                        tc.set[s] = true;
                        tc.rgb[s][0] = shown[0]; tc.rgb[s][1] = shown[1]; tc.rgb[s][2] = shown[2];
                        model.theme_colors_dirty = true;
                    }
                    ImGui::PopID();
                }
                if (ImGui::Button("Reset to theme")) {
                    tc = AppSettings::ThemeColors{};
                    model.theme_colors_dirty = true;
                }
                ImGui::TextDisabled("Ticked colours override the theme; untick to return to the theme colour.");
                ImGui::TreePop();
            }
            if (model.theme_colors_dirty && !ImGui::IsAnyItemActive()) {
                model.theme_colors_dirty = false;
                persist_settings(model);
            }

            // Видимость вкладок и схем. Обе маски — чисто интерфейсные: на
            // расчёты, сохранённые сессии и system.json они не влияют, только
            // убирают лишнее из виду. Живут в _app_config.json, одна на
            // приложение, как и остальные настройки этой вкладки.
            ImGui::Separator();
            ImGui::Text("Tabs");
            ImGui::TextDisabled("Which analysis tabs appear in the top row. Library and");
            ImGui::TextDisabled("Settings are always shown. Hiding a tab does not touch its");
            ImGui::TextDisabled("sessions: ticking it back brings everything as it was.");
            for (const auto& t : kModeTabs) {
                if (t.always) continue;
                bool on = !model.tab_hidden(t.id);
                ImGui::PushID(t.id);
                if (ImGui::Checkbox(t.label, &on)) {
                    AppModel::set_name_hidden(model.hidden_tabs, t.id, !on);
                    persist_settings(model);
                }
                ImGui::PopID();
            }

            ImGui::Separator();
            ImGui::Text("Integration schemes");
            ImGui::TextDisabled("Which built-in schemes are offered in \"Schemes to generate\"");
            ImGui::TextDisabled("on the System tab. Unticking one only hides the checkbox:");
            ImGui::TextDisabled("a system that already has the scheme enabled keeps generating");
            ImGui::TextDisabled("it, and the System tab says so.");
            {
                auto set_all_schemes = [&](bool shown) {
                    for (const auto& b : kBuiltinSchemes)
                        AppModel::set_name_hidden(model.hidden_schemes, b.name, !shown);
                    persist_settings(model);
                };
                if (ImGui::Button("Show all##schemes")) set_all_schemes(true);
                ImGui::SameLine();
                if (ImGui::Button("Hide all##schemes")) set_all_schemes(false);
                ImGui::SameLine();
                int n_on = 0;
                for (const auto& b : kBuiltinSchemes)
                    if (!model.scheme_hidden(b.name)) ++n_on;
                ImGui::Text("%d / %d shown", n_on, kBuiltinSchemeCount);

                // Раскладка — как в System tab: группа порядка одной строкой,
                // чтобы список читался теми же блоками, что и там.
                int  shown_order   = 0;
                bool first_in_line = true;
                for (const auto& b : kBuiltinSchemes) {
                    if (b.order != shown_order) {
                        ucuda::ui_detail::block_separator(("Order " + std::to_string(b.order)).c_str());
                        shown_order   = b.order;
                        first_in_line = true;
                    }
                    if (!first_in_line) ImGui::SameLine();
                    first_in_line = false;
                    bool on = !model.scheme_hidden(b.name);
                    ImGui::PushID(b.name);
                    if (ImGui::Checkbox(b.name, &on)) {
                        AppModel::set_name_hidden(model.hidden_schemes, b.name, !on);
                        persist_settings(model);
                    }
                    ImGui::PopID();
                    if (b.tooltip && ImGui::IsItemHovered()) ImGui::SetTooltip("%s", b.tooltip);
                }
            }

            // То же для методов ДАУ: список "DAE methods to generate" редактора ДАУ.
            ImGui::Separator();
            ImGui::Text("DAE methods");
            ImGui::TextDisabled("Which DAE methods are offered in the DAE editor. Unticking one");
            ImGui::TextDisabled("only hides the checkbox, as for the integration schemes.");
            {
                const std::vector<std::string> dae = dae_method_list();
                auto set_all_dae = [&](bool shown) {
                    for (const auto& n : dae) AppModel::set_name_hidden(model.hidden_dae_methods, n, !shown);
                    persist_settings(model);
                };
                if (ImGui::Button("Show all##dae_methods")) set_all_dae(true);
                ImGui::SameLine();
                if (ImGui::Button("Hide all##dae_methods")) set_all_dae(false);
                ImGui::SameLine();
                int n_on = 0;
                for (const auto& n : dae)
                    if (!model.dae_method_hidden(n)) ++n_on;
                ImGui::Text("%d / %d shown", n_on, (int)dae.size());
                for (size_t i = 0; i < dae.size(); ++i) {
                    if (i % 4 != 0) ImGui::SameLine();
                    bool on = !model.dae_method_hidden(dae[i]);
                    ImGui::PushID(("dae_m_" + dae[i]).c_str());
                    if (ImGui::Checkbox(dae[i].c_str(), &on)) {
                        AppModel::set_name_hidden(model.hidden_dae_methods, dae[i], !on);
                        persist_settings(model);
                    }
                    ImGui::PopID();
                }
            }

            // Colormaps: какие из 200 карт slanCM показывать в пикере.
            // Держать в combo все 200 неудобно, поэтому набор набирается
            // галочками здесь и живёт в _app_config.json (одна маска на
            // приложение, как и остальные настройки этой вкладки).
            ImGui::Separator();
            ImGui::Text("Colormaps");
            ImGui::TextDisabled("200 colormaps from slanCM (MATLAB File Exchange #120088),");
            ImGui::TextDisabled("numbered as in that library. Ticked ones show up in the");
            ImGui::TextDisabled("Colormap picker above every heatmap. Viridis / Inferno /");
            ImGui::TextDisabled("Turbo / Gray are built in and always available.");

            // Битая или отсутствующая маска (конфиг от старой версии, ручная
            // правка JSON) — молча чинится дефолтом, а не роняет вкладку.
            if (model.slancm_enabled.size() != (size_t)kSlanCmCount) {
                model.slancm_enabled = default_enabled_slancm();
                set_enabled_slancm(model.slancm_enabled);
            }
            auto apply_cmap_mask = [&]() {
                set_enabled_slancm(model.slancm_enabled);
                persist_settings(model);
            };

            InputTextStr("Filter##cmap_filter", model.colormap_filter, 220.0f);
            ImGui::SameLine();
            ImGui::TextDisabled("name, number or category");

            // Фильтрованный список номеров. 200 сравнений на кадр дешевле, чем
            // кэш с инвалидацией по каждому нажатию в поле фильтра.
            std::vector<int> shown;
            shown.reserve(kSlanCmCount);
            {
                auto lower = [](std::string s) {
                    // Имена и категории slanCM — чистый ASCII, поэтому обходимся
                    // без <cctype> и без вопросов к локали.
                    for (char& c : s) if (c >= 'A' && c <= 'Z') c = (char)(c + 32);
                    return s;
                };
                const std::string q = lower(model.colormap_filter);
                for (int n = 1; n <= kSlanCmCount; ++n) {
                    if (q.empty()) { shown.push_back(n); continue; }
                    const std::string hay = lower(std::string(slancm_name(n)) + ' '
                        + slancm_category_name(slancm_category(n)) + ' ' + std::to_string(n));
                    if (hay.find(q) != std::string::npos) shown.push_back(n);
                }
            }

            // Кнопки работают по ВИДИМОМУ списку: с фильтром "Diverging" это
            // даёт «включить всю категорию» одним нажатием, без фильтра —
            // обычные select all / clear all по всем 200.
            auto set_shown = [&](char v) {
                for (int n : shown) model.slancm_enabled[n - 1] = v;
                apply_cmap_mask();
            };
            if (ImGui::Button("Select all")) set_shown('1');
            ImGui::SameLine();
            if (ImGui::Button("Clear all")) set_shown('0');
            ImGui::SameLine();
            if (ImGui::Button("Reset to default")) {
                model.slancm_enabled = default_enabled_slancm();
                apply_cmap_mask();
            }
            ImGui::SameLine();
            {
                const int n_on = (int)std::count(model.slancm_enabled.begin(),
                                                 model.slancm_enabled.end(), '1');
                if (shown.size() == (size_t)kSlanCmCount)
                    ImGui::Text("%d / %d selected", n_on, kSlanCmCount);
                else
                    ImGui::Text("%d / %d selected   (buttons apply to the %d shown)",
                                n_on, kSlanCmCount, (int)shown.size());
            }

            {
                const float em      = ImGui::GetFontSize();
                const float strip_w = em * 6.0f;
                const float col_num   = em * 2.2f;
                const float col_strip = em * 4.4f;
                const float col_name  = col_strip + strip_w + em * 0.6f;
                const float col_cat   = col_name + em * 11.0f;
                const float row_h     = ImGui::GetFrameHeightWithSpacing();

                ImGui::BeginChild("##cmap_list", ImVec2(0, row_h * 12.0f), true);
                // Клиппер: 200 строк с градиентами рисовать каждый кадр незачем,
                // видно от силы дюжину. Высота строк одинаковая (её задаёт
                // чекбокс), поэтому хватает Begin(count) без items_height.
                ImGuiListClipper clip;
                clip.Begin((int)shown.size());
                while (clip.Step()) {
                    for (int i = clip.DisplayStart; i < clip.DisplayEnd; ++i) {
                        const int n = shown[i];
                        ImGui::PushID(n);
                        bool on = (model.slancm_enabled[n - 1] == '1');
                        if (ImGui::Checkbox("##on", &on)) {
                            model.slancm_enabled[n - 1] = on ? '1' : '0';
                            apply_cmap_mask();
                        }
                        ImGui::SameLine(col_num);
                        ImGui::TextDisabled("%d", n);
                        ImGui::SameLine(col_strip);
                        colormap_strip_item(slancm_id(n), strip_w, ImGui::GetFrameHeight());
                        ImGui::SameLine(col_name);
                        ImGui::TextUnformatted(slancm_name(n));
                        ImGui::SameLine(col_cat);
                        ImGui::TextDisabled("%s", slancm_category_name(slancm_category(n)));
                        ImGui::PopID();
                    }
                }
                ImGui::EndChild();
                if (shown.empty())
                    ImGui::TextDisabled("Nothing matches the filter.");
            }

            // Peak detection & regime thresholds — knobs configCUDA.h.
            // Уходят в NVRTC как #define, поэтому правка = перекомпиляция ядер
            // на следующем Run (set_peak_config бампает cache-epoch).
            ImGui::Separator();
            ImGui::Text("Peak detection & regime thresholds");
            ImGui::TextDisabled("Applies to every GPU calculation: bifurcations, LLE/LS,");
            ImGui::TextDisabled("basins, DFT. Changing a value recompiles the NVRTC");
            ImGui::TextDisabled("kernels on the next Run.");

            PeakConfig& pk = model.peak;
            bool pk_changed = false;

            pk_changed |= ImGui::Checkbox("Calculate peaks##do_calc_peaks", &pk.do_calculate_peaks);
            ImGui::TextDisabled("Off: the raw trajectory is passed downstream instead of its peaks.");
            pk_changed |= ImGui::Checkbox("Parabolic interpolation of peaks##do_interp_peaks", &pk.do_interpolate_peaks);
            ImGui::TextDisabled("Sub-sample peak position/amplitude from the 3-point parabola.");

            // Числовые поля — тем же виджетом, что и во вкладках анализа:
            // текстовый ввод с ↑/↓ по разряду, запятой вместо точки и дробями
            // "a/b", без навязанного "%.3e". Значение снимается на commit'е,
            // см. InputNumStrCommit.
            pk_changed |= InputNumStrCommit("eps fixed point##eps_fp",
                                            model.peak_eps_fixed_point_text,
                                            pk.eps_fixed_point, 220);
            ImGui::TextDisabled("Max sum|x(n)-x(n-1)| still reported as regime -1 (fixed point).");

            pk_changed |= InputNumStrCommit("eps peak delta##eps_pd",
                                            model.peak_eps_peak_delta_text,
                                            pk.eps_peak_delta, 220);
            ImGui::TextDisabled("Min rise/fall against a neighbour to accept a sample as a peak.");

            pk_changed |= InputNumStrCommit("eps inter-peak delta##eps_ipd",
                                            model.peak_eps_interPeak_delta_text,
                                            pk.eps_interPeak_delta, 220);
            ImGui::TextDisabled("Min interspike interval; closer peaks are merged. 0 = filter off.");

            pk_changed |= InputNumStrCommit("peak threshold##pk_thr",
                                            model.peak_threshold_text,
                                            pk.peak_threshold, 220);
            ImGui::TextDisabled("Peaks below this value are ignored.");

            // max peaks целочисленный, но поле — то же самое. Диапазон режем ДО
            // приведения к int: пользователь может ввести 1e30, а это уже UB на
            // касте. Ниже clamp_peak_config всё равно отработает — здесь только
            // защита самого каста.
            double max_peaks_val = (double)pk.max_amount_of_peaks;
            if (InputNumStrCommit("max peaks##pk_max", model.peak_max_amount_text,
                                  max_peaks_val, 220)) {
                max_peaks_val = std::max((double)kPeakCountMin,
                                std::min((double)kPeakCountMax, max_peaks_val));
                pk.max_amount_of_peaks = (int)std::llround(max_peaks_val);
                pk_changed = true;
            }
            ImGui::TextDisabled("Per-trajectory cap (%d..%d). Also sizes the device peak",
                                kPeakCountMin, kPeakCountMax);
            ImGui::TextDisabled("and interval buffers allocated for every sweep point.");
            if (pk.max_amount_of_peaks > 5000)
                ImGui::TextColored(readable_text(ImVec4(1.0f, 0.8f, 0.3f, 1.0f)),
                    "Large values raise GPU memory use for 2D bifurcation / basins.");

            if (ImGui::Button("Reset to configCUDA.h defaults")) {
                pk = PeakConfig{};
                model.sync_peak_text();
                pk_changed = true;
            }

            if (pk_changed) {
                const PeakConfig before = pk;
                clamp_peak_config(pk);
                // Кламп мог поправить введённое (отрицательный eps, потолок max
                // peaks) — тогда текст в поле уже врёт про конфиг, пересеиваем
                // буферы из значений.
                if (before.eps_fixed_point     != pk.eps_fixed_point ||
                    before.eps_peak_delta      != pk.eps_peak_delta ||
                    before.eps_interPeak_delta != pk.eps_interPeak_delta ||
                    before.max_amount_of_peaks != pk.max_amount_of_peaks)
                    model.sync_peak_text();
                apply_peak_config(pk);       // бампает epoch -> PTX-кэши инвалидируются
                persist_settings(model);
            }

            // GPU floating point — опция компиляции NVRTC, а не #define, но логика та же: смена
            // значения = другой PTX, кэши модулей обоих движков инвалидируются ключом (см.
            // parametric_engine.h). Настройка ОДНА на приложение сознательно: карта и фазовый
            // портрет по её ячейке обязаны считать одинаково.
            ImGui::Separator();
            ImGui::Text("GPU floating point");
            ImGui::TextDisabled("Applies to every NVRTC kernel: bifurcations, LLE/LS, basins,");
            ImGui::TextDisabled("DFT, fast synchro AND phase portraits. Changing it recompiles");
            ImGui::TextDisabled("the kernels on the next Run.");

            if (ImGui::Checkbox("FMA contraction (--fmad)##nvrtc_fmad", &model.nvrtc_fmad)) {
                apply_nvrtc_fmad(model.nvrtc_fmad);
                persist_settings(model);
            }
            if (model.nvrtc_fmad) {
                ImGui::TextDisabled("On (NVRTC default): a*b+c is fused, one rounding instead");
                ImGui::TextDisabled("of two. Faster and the usual choice.");
            } else {
                ImGui::TextDisabled("Off: multiply and add round separately. Closer to the CPU");
                ImGui::TextDisabled("fallback and to external references (MATLAB), slightly slower.");
            }
            ImGui::TextColored(readable_text(ImVec4(1.0f, 0.8f, 0.3f, 1.0f)),
                "Results computed with different settings are not bit-comparable;");
            ImGui::TextColored(readable_text(ImVec4(1.0f, 0.8f, 0.3f, 1.0f)),
                "on fractal basin boundaries they may differ visibly. The value in");
            ImGui::TextColored(readable_text(ImVec4(1.0f, 0.8f, 0.3f, 1.0f)),
                "effect at Run time is written into every exported _config.csv.");

            ImGui::Separator();
            ImGui::Text("Kernel compilation");
            ImGui::TextDisabled("Parametric analyses only; phase portraits build their own tiny");
            ImGui::TextDisabled("kernel and are unaffected.");

            if (ImGui::Checkbox("Split compilation (-rdc + link)##nvrtc_rdc", &model.nvrtc_rdc)) {
                apply_nvrtc_rdc(model.nvrtc_rdc);
                persist_settings(model);
            }
            if (model.nvrtc_rdc) {
                ImGui::TextDisabled("On: the NonLinAnal library compiles once and is reused, only");
                ImGui::TextDisabled("the step is rebuilt when the scheme changes. Measured on a 1D");
                ImGui::TextDisabled("bifurcation: 62 ms per scheme switch instead of 1700 ms.");
                ImGui::TextColored(readable_text(ImVec4(1.0f, 0.8f, 0.3f, 1.0f)),
                    "The step is called instead of being inlined, so FMA contraction");
                ImGui::TextColored(readable_text(ImVec4(1.0f, 0.8f, 0.3f, 1.0f)),
                    "across that boundary is gone. Measured on Lorenz: 13 of 14 schemes");
                ImGui::TextColored(readable_text(ImVec4(1.0f, 0.8f, 0.3f, 1.0f)),
                    "bit-identical, Complex Implicit Euler differs by up to 3e-10 (with");
                ImGui::TextColored(readable_text(ImVec4(1.0f, 0.8f, 0.3f, 1.0f)),
                    "FMA off both agree exactly). Maps and phase portraits may therefore");
                ImGui::TextColored(readable_text(ImVec4(1.0f, 0.8f, 0.3f, 1.0f)),
                    "disagree in the last digits on such schemes.");
            } else {
                ImGui::TextDisabled("Off: every kernel is built as one translation unit with only");
                ImGui::TextDisabled("the library kernels the analysis launches (the rest are cut,");
                ImGui::TextDisabled("same code as the full build). The step is inlined and results");
                ImGui::TextDisabled("stay bit-comparable with older runs; a scheme change costs a");
                ImGui::TextDisabled("few seconds (Lorenz, 11 analyses: 14 s instead of 95 s).");
            }

            // GPU launch width. В отличие от FMA и peak-knobs, на результат не влияет вовсе:
            // это аргумент cuLaunchKernel, а не опция компиляции, поэтому кэши модулей не
            // инвалидируются и перекомпиляции нет — новое значение действует со следующего Run.
            ImGui::Separator();
            ImGui::Text("GPU launch width");
            ImGui::TextDisabled("Threads per CUDA block. Affects speed only, never the numbers:");
            ImGui::TextDisabled("kernels are not recompiled, the new value applies on the next Run.");

            // Значения кратны варпу. Ширину сверх этого списка не предлагаем: за 256 занятость
            // упирается в регистры, а shared-бюджет режет блок обратно (см. launch_block_size).
            static const int kWidths[]      = { 32, 64, 96, 128, 192, 256 };
            static const char* kWidthNames[] = { "32 (default)", "64", "96", "128", "192", "256" };
            int widthIdx = 0;
            for (int i = 0; i < IM_ARRAYSIZE(kWidths); ++i)
                if (kWidths[i] == model.gpu_block_size) { widthIdx = i; break; }
            if (ImGui::Combo("Threads per block##gpu_block_size", &widthIdx, kWidthNames, IM_ARRAYSIZE(kWidthNames))) {
                model.gpu_block_size = clamp_gpu_block_size(kWidths[widthIdx]);
                apply_gpu_block_size(model.gpu_block_size);
                persist_settings(model);
            }
            ImGui::TextDisabled("Measured on a 30-SM Turing card: on large grids every width is");
            ImGui::TextDisabled("within a few percent, while on small 1D sweeps a wide block");
            ImGui::TextDisabled("leaves most SMs idle and loses up to 2.5x. Occupancy here is");
            ImGui::TextDisabled("capped by registers, not by blocks per SM, so 32 is a fine");
            ImGui::TextDisabled("default -- try wider only on a different GPU.");
            ImGui::TextDisabled("Wide systems are capped back down to fit 48 KB of shared memory");
            ImGui::TextDisabled("per block, so the value here is a request, not a guarantee.");

            ImGui::Separator();
            ImGui::Text("Step controllers");
#ifdef UCUDA_AD_HAIRER_ONLY
            ImGui::TextDisabled("Your own adaptive step controllers (C bodies), shared by all systems");
            ImGui::TextDisabled("and tabs (library\\step_controllers.json).");
#else
            ImGui::TextDisabled("Your own adaptive step controllers: C bodies and named Soderlind");
            ImGui::TextDisabled("filters, shared by all systems and tabs (library\\step_controllers.json).");
#endif
            if (ImGui::Button("Step controller library...")) model.show_ctrl_library = true;
        }
        ImGui::End();
    }
    track_dock_selection(model);
    draw_ctrl_library_window(model);
}


namespace ucuda::ui_detail {
[[nodiscard]] TrajWork running_traj_work(const AppModel& m) {
    const CustomSession& cus = m.custom_session;
    if (m.bifurcation_session.in_flight)
        return m.bifurcation_session.traj_work(m.bifurcation_session.running_diagram_index);
    if (m.lle_session.in_flight)     return m.lle_session.traj_work(m.lle_session.running_curve_index);
    if (m.ls_session.in_flight)      return m.ls_session.traj_work(m.ls_session.running_curve_index);
    if (m.metrics_session.in_flight) return m.metrics_session.traj_work(m.metrics_session.running_config_index);
    if (m.dft1d_session.in_flight)   return m.dft1d_session.traj_work(m.dft1d_session.running_config_index);
    if (m.phase_session.in_flight)   return {};
    if (m.basins_session.in_flight)  return m.basins_session.traj_work(m.basins_session.running_config_index);
    if (m.fastsync_session.in_flight || m.order_session.in_flight) return {};
    if (cus.bif_session.in_flight)    return cus.bif_session.traj_work(cus.bif_session.running_diagram_index);
    if (cus.lle_session.in_flight)    return cus.lle_session.traj_work(cus.lle_session.running_curve_index);
    if (cus.ls_session.in_flight)     return cus.ls_session.traj_work(cus.ls_session.running_curve_index);
    if (cus.basins_session.in_flight) return cus.basins_session.traj_work(cus.basins_session.running_config_index);
    return {};
}
}


namespace ucuda::ui_detail {
[[nodiscard]] TrajWork current_tab_traj_work(const AppModel& m) {
    switch (m.app_mode) {
    case AppModel::AppMode::Parametric:
        switch (m.parametric_active_analysis) {
        case 0:  return m.bifurcation_session.traj_work(m.bifurcation_session.active_diagram_index);
        case 1:  return m.lle_session.traj_work(m.lle_session.active_curve_index);
        case 2:  return m.ls_session.traj_work(m.ls_session.active_curve_index);
        case 3:  return m.metrics_session.traj_work(m.metrics_session.active_config_index);
        default: return {};
        }
    case AppModel::AppMode::Dft1D:  return m.dft1d_session.traj_work(m.dft1d_session.active_config_index);
    case AppModel::AppMode::Basins: return m.basins_session.traj_work(m.basins_session.active_config_index);
    default: return {};
    }
}
}
