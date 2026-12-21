#pragma once
#ifdef _WIN32
#include "live_native.h"
#include "imgui_internal.h"
#include <charconv>

// This adapter consumes only the selected ImGui context. It never moves the
// desktop pointer, uses SendInput or installs a system keyboard hook.
namespace ucuda_live {
struct UiItem {
    ImGuiID id, window;
    ImRect box;
    std::string label;
    bool disabled;
    int flags = 0;
};

#ifdef UCUDA_LIVE_ITEMS
using UiItems = std::vector<UiItem>;
}
void ImGuiTestEngineHook_ItemAdd(ImGuiContext* g, ImGuiID id, const ImRect& rect,
                                 const ImGuiLastItemData* data) {
    auto* w = g->CurrentWindow;
    if (!data || !w || !id || w->SkipItems || w->Hidden || !w->ClipRect.Overlaps(rect)) return;
    auto& items = *static_cast<ucuda_live::UiItems*>(g->TestEngine);
    if (items.size() >= 4096) return;
    ImRect box = rect;
    box.ClipWith(w->ClipRect);
    if (box.GetWidth() < 1 || box.GetHeight() < 1) return;
    items.push_back({id, w->ID, box, {}, (data->ItemFlags & ImGuiItemFlags_Disabled) != 0});
}
void ImGuiTestEngineHook_ItemInfo(ImGuiContext* g, ImGuiID id, const char* label, ImGuiItemStatusFlags flags) {
    auto& items = *static_cast<ucuda_live::UiItems*>(g->TestEngine);
    // Groups and composite controls can submit children before reporting the parent label.
    for (auto it = items.rbegin(); it != items.rend(); ++it) {
        if (it->id != id) continue;
        if (label) it->label = label;
        it->flags = flags;
        break;
    }
}
void ImGuiTestEngineHook_Log(ImGuiContext*, const char*, ...) {}
const char* ImGuiTestEngine_FindItemDebugLabel(ImGuiContext*, ImGuiID) { return nullptr; }
namespace ucuda_live {
#endif

inline std::string visible_tabs(const AppModel& m) {
    std::vector<std::string> names;
    for (const auto& tab : tabs())
        if (tab == "Library" || tab == "Settings" || !m.tab_hidden(tab)) names.push_back(tab);
    return list_json(names);
}

class LiveUi {
    std::vector<UiItem> items_, previous_;
    std::string revision_, context_, action_, text_;
    unsigned serial_ = 0;
    int step_ = 0, target_ = -1, button_ = 0;
    ImVec2 start_, end_, wheel_, original_;
    ImGuiKey key_ = ImGuiKey_None;
    ImGuiKeyChord mods_ = 0;
    bool inspect_ = false, verify_ = false;
    bool key_down_ = false, button_down_ = false, restore_ = false;
    std::string panel_;
    int settle_ = 0;

    void modifiers(bool down) const {
        for (auto bit : {ImGuiMod_Ctrl, ImGuiMod_Shift, ImGuiMod_Alt})
            if (mods_ & bit) ImGui::GetIO().AddKeyEvent(bit, down);
    }

    static int number(const Fields& f, const char* name, int min, int max) {
        const auto v = field(f, name);
        int n = 0;
        const auto r = std::from_chars(v.data(), v.data() + v.size(), n);
        if (r.ec != std::errc{} || r.ptr != v.data()+v.size() || n < min || n > max)
            throw std::invalid_argument(std::string("Invalid UI argument: ") + name);
        return n;
    }

    static std::string context(const AppModel& m) {
        const auto& g = *GImGui;
        std::string out = quote(m.name) + "/" + std::to_string((int)m.app_mode)
            + "/" + std::to_string(m.session_epoch[(int)m.app_mode])
            + "/" + std::to_string((int)g.IO.DisplaySize.x) + "/" + std::to_string((int)g.IO.DisplaySize.y)
            + "/" + std::to_string(g.ActiveId);
        auto* input = ImGui::GetInputTextState(g.ActiveId);
        if (input && !(input->Flags & (ImGuiInputTextFlags_Password | ImGuiInputTextFlags_ReadOnly)))
            out += "/" + std::to_string(ImHashData(input->GetText(), input->TextLen));
        for (const auto& p : g.OpenPopupStack) out += "/" + std::to_string(p.PopupId);
        for (const auto* w : g.Windows)
            if (w->Active && !w->Hidden && !(w->Flags & ImGuiWindowFlags_Tooltip))
                out += "/" + std::to_string(w->ID) + rect(w->Rect()) + "/" +
                       std::to_string((int)w->Scroll.x) + "," + std::to_string((int)w->Scroll.y);
        return out;
    }

    static std::string rect(const ImRect& b) {
        return "[" + std::to_string((int)b.Min.x) + "," + std::to_string((int)b.Min.y)
            + "," + std::to_string((int)b.Max.x) + "," + std::to_string((int)b.Max.y) + "]";
    }

    std::string snapshot(const AppModel& m, const std::string& instance) {
        auto& g = *GImGui;
        context_ = context(m);
        revision_ = instance + "-ui-" + std::to_string(++serial_);
        std::string out = "{\"revision\":" + quote(revision_) + ",\"tab\":" + quote(tabs().at((int)m.app_mode))
            + ",\"tabs\":" + visible_tabs(m) + ",\"system\":" + quote(m.name)
            + ",\"width\":" + std::to_string((int)g.IO.DisplaySize.x)
            + ",\"height\":" + std::to_string((int)g.IO.DisplaySize.y)
            + ",\"busy\":" + (m.any_gpu_job_in_flight() ? "true" : "false")
#ifdef UCUDA_LIVE_ITEMS
            + ",\"item_support\":true"
#else
            + ",\"item_support\":false"
#endif
            + ",\"windows\":[";
        bool first = true, truncated = items_.size() >= 4096;
        for (auto* w : g.Windows) {
            if (!w->Active || w->IsFallbackWindow) continue;
            if (out.size() > 60000) { truncated = true; break; }
            if (!first) out += ',';
            first = false;
            out += "{\"id\":" + std::to_string(w->ID) + ",\"name\":" + quote(w->Name)
                + ",\"rect\":" + rect(w->Rect()) + ",\"visible\":" + (w->Hidden ? "false" : "true") + "}";
        }
        out += "],\"items\":[";
        previous_.clear();
        for (auto& i : items_) {
            if (i.label.empty()) continue;
            if (out.size() > 210000) { truncated = true; break; }
            if (!previous_.empty()) out += ',';
            out += "{\"index\":" + std::to_string(previous_.size()) + ",\"window\":" + std::to_string(i.window)
                + ",\"label\":" + quote(i.label) + ",\"rect\":" + rect(i.box);
            if (i.disabled) out += ",\"disabled\":true";
            if (i.id == g.ActiveId) {
                out += ",\"active\":true";
                auto* input = ImGui::GetInputTextState(i.id);
                if (input && input->TextLen <= 4096 &&
                    !(input->Flags & (ImGuiInputTextFlags_Password | ImGuiInputTextFlags_ReadOnly)))
                    out += ",\"value\":" + quote(input->GetText());
            }
#ifdef UCUDA_LIVE_ITEMS
            if (i.flags & ImGuiItemStatusFlags_Inputable) out += ",\"input\":true";
            if (i.flags & ImGuiItemStatusFlags_Checkable)
                out += i.flags & ImGuiItemStatusFlags_Checked ? ",\"checked\":true" : ",\"checked\":false";
            if (i.flags & ImGuiItemStatusFlags_Openable)
                out += i.flags & ImGuiItemStatusFlags_Opened ? ",\"open\":true" : ",\"open\":false";
#endif
            out += "}";
            previous_.push_back(std::move(i));
        }
        return out + "],\"truncated\":" + (truncated ? "true" : "false") + "}";
    }

    void collect() {
        items_.clear();
#ifdef UCUDA_LIVE_ITEMS
        GImGui->TestEngine = &items_;
        GImGui->TestEngineHookItems = true;
#endif
    }

    bool unchanged(const AppModel& m) const {
        if (context_ != context(m)) return false;
        if (target_ < 0) return true;
        const auto& old = previous_[target_];
        return std::any_of(items_.begin(), items_.end(), [&](const UiItem& i) {
            return i.id == old.id && i.window == old.window && !i.disabled &&
                i.label == old.label && rect(i.box) == rect(old.box);
        });
    }

public:
    void invalidate() { revision_.clear(); }
    void cancel() {
        auto& io = ImGui::GetIO();
        if (button_down_) {
            ImGui::ClearActiveID();
            io.AddMouseButtonEvent(button_, false);
        }
        if (key_down_) io.AddKeyEvent(key_, false);
        modifiers(false);
        mods_ = 0;
        if (restore_) io.AddMousePosEvent(original_.x, original_.y);
        restore_ = key_down_ = button_down_ = false;
        settle_ = 0;
        panel_.clear();
        action_.clear();
        invalidate();
    }

    std::string request(AppModel& m, GuiCallbacks& cb, const std::string& op, const Fields& args, bool isolated) {
        if (op == "ui_open") {
            const auto tab = field(args, "tab");
            auto it = std::find(tabs().begin(), tabs().end(), tab);
            if (it == tabs().end() || (tab != "Library" && tab != "Settings" && m.tab_hidden(tab)))
                return error("Unknown or hidden tab; check state.tabs and Settings");
            if (GImGui->OpenPopupStack.Size) return error("Dismiss the popup first");
            if (args.count("layout")) {
                if (!isolated && field(args, "confirmed") != "1")
                    return error("Confirm layout changes in a shared window");
                cb.requested_layout = number(args,"layout",0,3);
            }
            panel_ = field(args,"panel");
            cb.requested_mode = (int)(it - tabs().begin());
            revision_.clear();
            settle_ = 3;  // Dock layout is applied on the second frame.
            return {};
        }
        if (op == "ui_inspect") {
            inspect_ = true;
            collect();
            return {};
        }
        if (op != "ui_action") return error("Unknown UI operation");
        if (!isolated && field(args, "confirmed") != "1")
            return error("Confirm direct interaction with this shared window");
        if (revision_.empty() || field(args, "revision") != revision_) return error("Stale UI; call ui_inspect");
        const auto& io = ImGui::GetIO();
        if (io.KeyMods || ImGui::IsAnyMouseDown()) return error("Release the mouse and modifier keys first");
        const auto a = field(args, "action");
        target_ = -1;
        if (a == "key") {
            static const std::map<std::string, ImGuiKey> keys = {
                {"enter",ImGuiKey_Enter}, {"escape",ImGuiKey_Escape}, {"tab",ImGuiKey_Tab},
                {"space",ImGuiKey_Space}, {"up",ImGuiKey_UpArrow}, {"down",ImGuiKey_DownArrow},
                {"left",ImGuiKey_LeftArrow}, {"right",ImGuiKey_RightArrow}, {"home",ImGuiKey_Home},
                {"end",ImGuiKey_End}, {"backspace",ImGuiKey_Backspace}, {"delete",ImGuiKey_Delete},
                {"page_up",ImGuiKey_PageUp}, {"page_down",ImGuiKey_PageDown},
                {"a",ImGuiKey_A}, {"r",ImGuiKey_R}, {"z",ImGuiKey_Z}
            };
            auto it = keys.find(field(args,"key"));
            if (it == keys.end()) return error("Unknown navigation key");
            key_ = it->second;
        } else if (a == "text" || a == "replace") {
            const auto* input = ImGui::GetInputTextState(GImGui->ActiveId);
            if (!input || input->Flags & (ImGuiInputTextFlags_ReadOnly | ImGuiInputTextFlags_Password))
                return error("Click an editable input first");
            text_ = field(args,"text");
            if (text_.empty()) return error("Missing text");
        } else {
            if (a != "click" && a != "double_click" && a != "hover" && a != "scroll" && a != "drag")
                return error("Unknown pointer action");
            auto size = ImGui::GetIO().DisplaySize;
            auto point = [&](const char* x, const char* y) {
                return ImVec2((float)number(args,x,0,(int)size.x-1), (float)number(args,y,0,(int)size.y-1));
            };
            if (args.count("index")) {
                target_ = number(args,"index",0,(int)previous_.size()-1);
                const auto& i = previous_[target_];
                if (i.disabled) return error("Item disabled");
                start_ = i.box.GetCenter();
                // Labels may extend well past the right edge of input fields.
                start_.x = (std::min)(start_.x, i.box.Min.x + 18.f);
            } else start_ = point("x","y");
            auto b = field(args,"button","left");
            if (b != "left" && b != "right" && b != "middle") return error("Unknown mouse button");
            button_ = b == "left" ? 0 : b == "right" ? 1 : 2;
            if (a == "drag") end_ = point("to_x","to_y");
            if (a == "scroll") {
                wheel_ = ImVec2((float)number(args,"dx",-30,30), (float)number(args,"dy",-30,30));
                if (!wheel_.x && !wheel_.y) return error("Specify wheel ticks");
            }
        }
        const auto mod = field(args,"modifier");
        if (mod.empty()) mods_ = 0;
        else if (mod == "ctrl") mods_ = ImGuiMod_Ctrl;
        else if (mod == "shift") mods_ = ImGuiMod_Shift;
        else if (mod == "alt") mods_ = ImGuiMod_Alt;
        else if (mod == "ctrl_shift") mods_ = ImGuiMod_Ctrl | ImGuiMod_Shift;
        else return error("Unknown modifier");
        revision_.clear();
        action_ = a;
        step_ = 0;
        verify_ = true;
        collect();
        return {};
    }

    // One transition per frame, after GLFW input and before ImGui::NewFrame.
    void before_frame(Pipe& pipe) {
        auto& io = ImGui::GetIO();
        if (action_.empty()) {
            if (mods_) { modifiers(false); mods_ = 0; }
            if (restore_) io.AddMousePosEvent(original_.x, original_.y);
            restore_ = false;
            return;
        }
        if (verify_) return;
        const int s = step_++;
        if (!s) modifiers(true);
        bool done = false;
        if (action_ == "key") {
            key_down_ = s == 0;
            io.AddKeyEvent(key_, key_down_);
            done = s == 1;
        } else if (action_ == "text" || action_ == "replace") {
            auto* input = ImGui::GetInputTextState(GImGui->ActiveId);
            if (!input) { action_.clear(); pipe.answer(error("Input lost focus")); return; }
            if (action_ == "replace") input->SelectAll();
            io.AddInputCharactersUTF8(text_.c_str());
            done = true;
        } else {
            if (!s) {
                original_ = io.MousePos;
                restore_ = action_ != "hover";
            }
            ImVec2 p = start_;
            if (action_ == "drag" && s > 1)
                p = ImLerp(start_,end_,(std::min)(1.f,(s-1)/5.f));
            io.AddMousePosEvent(p.x,p.y);
            if (s == 1 && target_ >= 0 && (!GImGui->HoveredWindow ||
                GImGui->HoveredWindow->ID != previous_[target_].window ||
                GImGui->HoveredId != previous_[target_].id)) {
                cancel();
                pipe.answer(error("Control covered or moved; call ui_inspect"));
                return;
            }
            if (action_ == "hover") done = s == 1;
            else if (action_ == "scroll") {
                if (s == 1) { io.AddMouseWheelEvent(wheel_.x,wheel_.y); done = true; }
            } else if (s) {
                const int last = action_ == "drag" ? 7 : action_ == "double_click" ? 4 : 2;
                if (s == 1 || s == last || action_ == "double_click") {
                    button_down_ = s % 2 == 1 && s != last;
                    io.AddMouseButtonEvent(button_, button_down_);
                }
                done = s == last;
            }
        }
        if (done) { action_.clear(); settle_ = 2; }
    }

    void rendered(Pipe& pipe, const AppModel& m) {
        if (inspect_ || verify_) {
#ifdef UCUDA_LIVE_ITEMS
            GImGui->TestEngineHookItems = false;
            GImGui->TestEngine = nullptr;
#endif
            if (inspect_) {
                inspect_ = false;
                pipe.answer(snapshot(m,pipe.instance));
            } else {
                verify_ = false;
                if (!unchanged(m)) {
                    mods_ = 0;
                    action_.clear();
                    pipe.answer(error("UI changed; call ui_inspect"));
                }
            }
        } else if (settle_ && --settle_ == 0) {
            if (!panel_.empty()) {
                auto* panel = ImGui::FindWindowByName(panel_.c_str());
                panel_.clear();
                if (!panel || !panel->Active || panel->IsFallbackWindow ||
                    (!panel->DockNode && (panel->Flags & ImGuiWindowFlags_ChildWindow))) {
                    pipe.answer(error("Panel not found on selected tab; check ui_inspect.windows"));
                    return;
                }
                if (panel->DockNode && panel->DockNode->TabBar)
                    panel->DockNode->TabBar->NextSelectedTabId = panel->TabId;
                ImGui::FocusWindow(panel);
                settle_ = 2;
                return;
            }
            pipe.answer("{\"tab\":" + quote(tabs().at((int)m.app_mode)) + ",\"delivered\":true}");
        }
    }
};
}
#endif
