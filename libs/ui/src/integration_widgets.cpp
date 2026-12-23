#include "gui_common.h"
#include "gui_inputs.h"
#include "gui_integration.h"
#include "gui_fields.h"
#include <cstdlib>
// Блок Integration: Apply to..., выбор схемы, адаптивный шаг, библиотека регуляторов, Newton; списки схем и методов ДАУ по умолчанию.
using namespace ucuda::ui_detail;


namespace ucuda::ui_detail {
[[nodiscard]] std::string scheme_group_title(const BuiltinScheme& b) {
    return b.group ? std::string(b.group) : "Order " + std::to_string(b.order);
}
}


namespace ucuda::ui_detail {
[[nodiscard]] bool scheme_is_map(const std::string& name) {
    return name == kMapSchemeName;
}
}


namespace ucuda::ui_detail {
[[nodiscard]] std::vector<const char*> c_str_list(const std::vector<std::string>& v) {
    std::vector<const char*> out;
    out.reserve(v.size());
    for (const auto& s : v) out.push_back(s.c_str());
    return out;
}
}


namespace ucuda::ui_detail {
static const AppModel* g_scheme_masks = nullptr;
}


namespace ucuda::ui_detail {
void set_scheme_masks(const AppModel* m) { g_scheme_masks = m; }
}


namespace ucuda::ui_detail {
bool draw_scheme_combo(const char* label, std::string& scheme,
                              const std::vector<CustomScheme>& custom_schemes,
                              const std::function<void(const std::string&)>& on_pick,
                              const std::vector<std::string>* enabled_builtins,
                              AppModel* bc,
                              bool is_map,
                              const std::vector<std::string>* wrapper_schemes,
                              bool broadcast, bool multistep) {
    // Nothing to choose for a discrete map: the step is the right-hand side.
    if (is_map) {
        scheme = kMapSchemeName;
        ImGui::TextDisabled("Map (x_{n+1} = f(x_n)) - no scheme");
        return false;
    }
    bool picked = false;
    auto choose = [&](const std::string& nm) {
        scheme = nm;
        if (on_pick) on_pick(nm);
        picked = true;
    };
    // ДАУ: сессия получила только схемы ДАУ (enabled_builtins_from_record) — их и показываем,
    // схемы ОДУ на такой системе не строятся. Скрытые в Settings не предлагаются (выбранная остаётся).
    if (enabled_builtins && !enabled_builtins->empty()
        && (dae_scheme_from_name((*enabled_builtins)[0], nullptr) || (*enabled_builtins)[0] == kBdfSchemeDae)) {
        item_w(kComboW);
        if (ImGui::BeginCombo(label, scheme.c_str())) {
            ucuda::ui_detail::block_separator("DAE");
            bool ms_header = false;
            for (const auto& nm : *enabled_builtins) {
                if (!multistep && scheme_is_multistep(nm)) continue;
                if (g_scheme_masks && g_scheme_masks->dae_method_hidden(nm) && scheme != nm) continue;
                if (scheme_is_multistep(nm) && !ms_header) {
                    ucuda::ui_detail::block_separator("multistep");
                    ms_header = true;
                }
                if (ImGui::Selectable(nm.c_str(), scheme == nm)) choose(nm);
                if (scheme_is_multistep(nm) && ImGui::IsItemHovered())
                    ImGui::SetTooltip("BDF orders 1-5 (DASSL form), its own driver; index 3 goes through GGL.\n"
                                      "Adaptive step: variable step and order. Fixed step: step h, order 1..5\n"
                                      "ramped up, no step controller. Newton: the tab's Newton fields.");
            }
            ImGui::EndCombo();
        }
        return picked;
    }
    // enabled_builtins null = no filter. Empty = no built-in is ticked: that is still
    // "no filter" only while the combo would otherwise be empty; a system that offers
    // custom KRS or wrappers (e.g. Izhikevich, whose reset lives in custom schemes)
    // gets just those. Currently-selected built-in stays visible even if not enabled,
    // so sessions saved with a now-disabled scheme aren't stranded.
    bool has_other = wrapper_schemes && !wrapper_schemes->empty();
    for (const auto& cs : custom_schemes) if (cs.enabled) { has_other = true; break; }
    const bool filter = enabled_builtins && (!enabled_builtins->empty() || has_other);
    auto is_enabled = [&](const char* m) {
        if (!filter) return true;
        for (const auto& n : *enabled_builtins) if (n == m) return true;
        return false;
    };
    item_w(kComboW);
    if (ImGui::BeginCombo(label, wrapper_display_name(scheme).c_str())) {
        // Заголовок порядка печатаем лениво — перед ПЕРВОЙ видимой схемой
        // группы, иначе отфильтрованная группа оставила бы пустую шапку.
        std::string shown_group;
        for (const auto& b : kBuiltinSchemes) {
            // Выключенная у системы или скрытая в Settings схема не предлагается, выбранная остаётся.
            if ((!is_enabled(b.name) || (g_scheme_masks && g_scheme_masks->scheme_hidden(b.name)))
                && scheme != b.name) continue;
            if (scheme_group_title(b) != shown_group) {
                ucuda::ui_detail::block_separator(scheme_group_title(b).c_str());
                shown_group = scheme_group_title(b);
            }
            if (ImGui::Selectable(b.name, scheme == b.name)) choose(b.name);
        }
        // Многошаговый BDF 1-5 — свой драйвер, флага scheme_* у него нет: показывается всегда
        // (enabled_builtins_from_record его тоже всегда добавляет), с фиксированным или адаптивным шагом.
        if (multistep && (is_enabled(kBdfSchemeOde) || scheme == kBdfSchemeOde)) {
            ucuda::ui_detail::block_separator("Multistep");
            if (ImGui::Selectable(kBdfSchemeOde, scheme == kBdfSchemeOde)) choose(kBdfSchemeOde);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("BDF orders 1-5 (DASSL), fixed or adaptive step for stiff problems.");
        }
        // Своя шапка, а не голая черта: у групп порядка и у обёрток заголовки
        // есть, и без неё кастомные читались как хвост последней Order-группы.
        // Выключенная галочкой КРС не предлагается, но уже выбранная остаётся
        // видна — как и у встроенных, чтобы сессия не осиротела.
        bool custom_header = false;
        for (const auto& cs : custom_schemes) {
            if (!cs.enabled && scheme != cs.name) continue;
            if (!custom_header) { ucuda::ui_detail::block_separator("Custom"); custom_header = true; }
            if (ImGui::Selectable((cs.name + "##custom").c_str(), scheme == cs.name))
                choose(cs.name);
        }
        // Обёртки — отдельной группой: паспортного порядка в таблице у них
        // нет (у Extr он считается из базы и числа стадий, у Comp вообще
        // известен только в рантайме), поэтому в группировку по Order выше
        // они не встают.
        // Сессии получают только включённые обёртки; выбранная, но выключенная
        // добавляется обратно по той же причине, что и КРС выше.
        std::vector<std::string> sorted;
        if (wrapper_schemes) sorted = *wrapper_schemes;
        {
            ExtrapolationSpec esp;
            CompositionSpec   csp;
            if ((parse_extrapolation_name(scheme, &esp) || parse_composition_name(scheme, &csp))
                && std::find(sorted.begin(), sorted.end(), scheme) == sorted.end())
                sorted.push_back(scheme);
        }
        if (!sorted.empty()) {
            ucuda::ui_detail::block_separator("Wrappers");
            // Порядок sort_wrapper_schemes: список сессии мог приехать из файла
            // в старом порядке добавления. Подзаголовок — на смене группы
            // "тип + опорник".
            sort_wrapper_schemes(sorted);
            std::string shown_wgroup;
            for (const auto& nm : sorted) {
                const std::string wg = wrapper_group_title(nm);
                if (wg != shown_wgroup) {
                    if (!wg.empty()) ImGui::TextDisabled("%s", wg.c_str());
                    shown_wgroup = wg;
                }
                const std::string shown = wrapper_display_name(nm);
                if (ImGui::Selectable((shown + "##" + nm).c_str(), scheme == nm))
                    choose(nm);
                // Коэффициенты прямо в списке выбора: именно здесь схему и
                // выбирают, а знать, какие числа за ней стоят, надо ДО того.
                // Значения параметров берутся у bc, когда он есть: символьная
                // gamma без них раскрыта не будет, и отчёт честно скажет "?".
                if (ImGui::IsItemHovered()) {
                    static const std::map<std::string, std::string> kNoParams;
                    const std::string rep = wrapper_coefficients_text(
                        nm, custom_schemes, bc ? bc->param_values : kNoParams);
                    if (!rep.empty())      ImGui::SetTooltip("%s", rep.c_str());
                    else if (shown != nm)  ImGui::SetTooltip("%s", nm.c_str());
                }
            }
        }
        ImGui::EndCombo();
    }
    // Меню вешаем ПОСЛЕ комбо: последним элементом остаётся оно само, и ПКМ
    // попадает по нему, а не по строке раскрытого списка.
    // broadcast = false — комбо не основной схемы (эталон вкладки Order):
    // рассылка BroadcastField::Scheme записала бы значение в ОСНОВНУЮ схему
    // чужих конфигов. PushID(label): ID popup'а собирается из "scheme", и две
    // комбо схемы на одном уровне ID-стека склеивали бы меню в одно окно,
    // рисуя его содержимое дважды (конфликт ID у галочек "Apply to...").
    if (broadcast) {
        ImGui::PushID(label);
        field_apply_all_menu(bc, BroadcastField::Scheme, {}, "scheme", scheme);
        ImGui::PopID();
    }
    return picked;
}
}


namespace ucuda::ui_detail {
void draw_sweep_target_combo(const char* label,
                                    const std::vector<std::string>& params,
                                    const std::vector<std::string>& vars,
                                    int& par_index, bool& over_var, int& var_index,
                                    bool& over_h,
                                    bool* other_over_h,
                                    bool note_when_empty,
                                    float width,
                                    bool allow_s,
                                    AppModel* bc,
                                    BroadcastField which,
                                    bool allow_h,
                                    int* ad_axis,
                                    const AdaptiveSettings* ad) {
    // Адаптивный шаг: h — шаг вывода, его не свипают; вместо него ось может свипать
    // настройку шага (*ad_axis — AdaptiveAxisKind движка, 0 — обычная цель).
    const bool ad_on = ad_axis && ad && ad->enabled;
    if (ad_axis && !ad_on) *ad_axis = 0;
    if (ad_on) allow_h = false;
    const bool ad_sel = ad_on && *ad_axis != 0;
    // A map has no step, so there is nothing to sweep over.
    if (!allow_h) over_h = false;
    if (params.empty() && vars.empty() && note_when_empty) {
        ImGui::TextDisabled("No parameters/variables (select a system first)");
        return;
    }
    // Кламп индексов: сохранённая сессия могла прийти от системы с другим
    // числом переменных/параметров. Отрицательный par_index — не мусор, а цель
    // "s"; сбрасываем его только там, где схема a[0] не читает (или сессия
    // пришла от схемы, которая читала).
    if (par_index < 0 && !allow_s) par_index = 0;
    if (par_index >= (int)params.size()) par_index = 0;
    if (var_index < 0 || var_index >= (int)vars.size())   var_index = 0;

    auto ad_name = [&](int kind) -> std::string {
        if (kind == kAdAxisRtol) return "rtol";
        if (kind == kAdAxisAtol) return "atol";
        if (kind == kAdAxisTol)  return "tol (atol = rtol x ratio)";
        AdaptiveCtrlResolved cr;
        std::string cerr;
        const bool known = ad && adaptive_resolve_ctrl(ad->ctrl, 7, cr, cerr);
        const int k = kind - kAdAxisCtrl;
        return "controller: " + ((known && k >= 0 && k < (int)cr.par.size()) ? cr.par[(size_t)k] : std::string("?"));
    };
    const std::string preview =
          ad_sel                      ? ad_name(*ad_axis)
        : over_h                      ? std::string("dt (h)")
        : (over_var && !vars.empty()) ? (vars[var_index] + " (IC)")
        : (par_index < 0)             ? std::string("s (a[0])")
        : (!params.empty())           ? params[par_index]
                                      : std::string("?");
    // Значение для ПКМ-рассылки: четыре поля цели одной строкой (см.
    // encode_sweep_target). Меню вешается на комбо в ОБОИХ случаях — и когда
    // список раскрыт, и когда нет: оно принадлежит комбо, а не его строкам.
    auto apply_all_menu = [&]() {
        field_apply_all_menu(bc, which, {}, label,
            encode_sweep_target(par_index, over_var, var_index, over_h));
    };
    item_w(width);
    if (!ImGui::BeginCombo(label, preview.c_str())) { apply_all_menu(); return; }

    for (int i = 0; i < (int)params.size(); ++i) {
        const bool sel = !ad_sel && !over_var && !over_h && par_index == i;
        if (ImGui::Selectable(params[i].c_str(), sel)) {
            par_index = i; over_var = false; over_h = false;
            if (ad_axis) *ad_axis = 0;
        }
    }
    if (!params.empty() && !vars.empty()) ImGui::Separator();
    for (int i = 0; i < (int)vars.size(); ++i) {
        const bool sel = !ad_sel && over_var && !over_h && var_index == i;
        if (ImGui::Selectable((vars[i] + " (IC)").c_str(), sel)) {
            var_index = i; over_var = true; over_h = false;
            if (ad_axis) *ad_axis = 0;
        }
    }

    if (allow_s) {
        ImGui::Separator();
        if (ImGui::Selectable("s (a[0])", !ad_sel && !over_var && !over_h && par_index < 0)) {
            par_index = -1; over_var = false; over_h = false;
            if (ad_axis) *ad_axis = 0;
        }
    }
    if (allow_h) {
        ImGui::Separator();
        if (ImGui::Selectable("dt (h)", over_h)) {
            over_h = true; over_var = false;
            if (other_over_h) *other_over_h = false;   // ровно одна ось = h
        }
    }
    if (ad_on) {
        ImGui::Separator();
        auto item = [&](int kind) {
            if (ImGui::Selectable(ad_name(kind).c_str(), *ad_axis == kind)) {
                *ad_axis = kind; over_var = false; over_h = false;
            }
        };
        item(kAdAxisRtol); item(kAdAxisAtol); item(kAdAxisTol);
        AdaptiveCtrlResolved cr;
        std::string cerr;
        if (adaptive_resolve_ctrl(ad->ctrl, 7, cr, cerr))
            for (int k = 0; k < (int)cr.par.size(); ++k) item(kAdAxisCtrl + k);
    }
    ImGui::EndCombo();
    apply_all_menu();
}
}


namespace ucuda::ui_detail {
std::vector<AdaptiveSettings*> collect_adaptive_slots(AppModel& m) {
    std::vector<AdaptiveSettings*> v;
    v.push_back(&m.phase_session.adaptive);
    // Custom: источник — общий конфиг вкладки (apply_shared_to_* раздаёт его уровням при
    // запуске); его Phase — вместе с ним, как это делает draw_shared_config.
    v.push_back(&m.custom_session.shared.adaptive);
    v.push_back(&m.custom_session.phase_session.adaptive);
    for (auto& d : m.bifurcation_session.diagrams) v.push_back(&d.adaptive);
    for (auto& c : m.lle_session.curves)           v.push_back(&c.adaptive);
    for (auto& c : m.ls_session.curves)            v.push_back(&c.adaptive);
    for (auto& c : m.basins_session.configs)       v.push_back(&c.adaptive);
    for (auto& c : m.metrics_session.configs)      v.push_back(&c.adaptive);
    return v;
}
}


namespace ucuda::ui_detail {
void broadcast_adaptive(AppModel& m, const AdaptiveSettings& a) {
    std::vector<AdaptiveSettings> old;
    for (AdaptiveSettings* p : collect_adaptive_slots(m)) { old.push_back(*p); *p = a; }
    AppModel* mp = &m;
    m.push_undo("adaptive step settings to all tabs",
        [mp, old]() {
            std::vector<AdaptiveSettings*> v = collect_adaptive_slots(*mp);
            if (v.size() == old.size())
                for (size_t i = 0; i < v.size(); ++i) *v[i] = old[i];
        },
        [mp, a]() { for (AdaptiveSettings* p : collect_adaptive_slots(*mp)) *p = a; });
}
}


namespace ucuda::ui_detail {
std::vector<std::pair<std::string, std::string>> user_ctrl_list() {
    AdaptiveCtrlLibrary& L = adaptive_ctrl_library();
    std::lock_guard<std::mutex> lk(L.mu);
    std::vector<std::pair<std::string, std::string>> v;
    for (const AdaptiveUserCtrl& u : L.items) {
#ifdef UCUDA_AD_HAIRER_ONLY
        if (u.kind == kUserCtrlFilter) continue;   // встроенный Filter не собран
#endif
        v.emplace_back(u.name, u.tip);
    }
    return v;
}
}


namespace ucuda::ui_detail {
static const char* const kCtrlBodyHelp =
    "void ucuda_ctrl_custom(const UcudaCtlIn& in, UcudaCtlMem& m, UcudaCtlOut& o) { <body> }\n"
    "\n"
    "in.h          size of this attempt;  in.t - t at the start of the step\n"
    "in.y0[i]      solution at t;  in.y1[i] - higher-order solution at t + h\n"
    "in.yerr[i]    error estimate y1 - yhat; in.nlo estimates of in.n values each\n"
    "              (DOP853: in.yerr[in.n + i] is the 3rd-order one)\n"
    "in.rtol, in.atol[i], in.c[k] - parameters of this controller, in.q - estimator order\n"
    "in.hmin, in.hmax (+inf: no limit; the driver clamps to it anyway), in.nrej - rejected attempts\n"
    "m.h[j], m.err[j]  accepted steps and their errors, j = 0 the latest (3 kept)\n"
    "m.nacc        accepted steps so far;  m.user[0..7] - free memory kept between steps\n"
    "o.err         error of the attempt (1 = on the tolerance): the norm or its square (Hairer\n"
    "              reports err^2); the driver only checks that it is finite; goes to the log\n"
    "o.accept      1 - take the step, 0 - retry it with o.h\n"
    "o.h           next step, or the step of the retry\n"
    "\n"
    "in.k[0..7]    constants computed by the prepare section (0 if not set)\n"
    "\n"
    "Prepare section (optional), once per trajectory:\n"
    "void ucuda_ctrl_custom_prep(const numb* c, int q, numb* k) { <prepare> }\n"
    "c[] - the parameters, q - estimator order, k[0..7] - constants for the body.\n"
    "Put divisions and powers that depend only on c[] and q here: double division\n"
    "costs as much as several RHS evaluations on GeForce cards.\n"
    "\n"
    "Helpers: ucuda_ctl_err(in) - RMS norm of the estimate, sc_i = atol_i + rtol max(|y0_i|, |y1_i|);\n"
    "ucuda_ctl_lg2err2(in, err2) - log2(err^2) in float, err^2 into err2, no sqrt (\"Hairer fast\");\n"
    "ucuda_ctl_lg2err2_numb(in, err2) - the same in numb (\"Hairer numb\");\n"
    "ucuda_ctl_pow(x, y) - fast x^y (float);  ucuda_ctl_log2(x), ucuda_ctl_exp2(f) - float;\n"
    "ucuda_clamp(x, lo, hi);  ucuda_fmin/fmax (double), ucuda_fminf/fmaxf (float).  numb is double.\n"
    "Index arrays (m.user, in.k, ...) with constants: a computed index puts the state of\n"
    "the GPU thread into local memory.\n"
    "The driver then clamps h to h_max, takes the step at h_min when it would go below\n"
    "(or after max rejects), and retries with at most 0.9 h.";
}


namespace ucuda::ui_detail {
void draw_ctrl_library_window(AppModel& m) {
    // Результат фонового Check — и при закрытом окне, чтобы future не висел.
    if (m.ctrl_lib_check_future.valid()
        && m.ctrl_lib_check_future.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
        const std::pair<bool, std::string> r = m.ctrl_lib_check_future.get();
        m.ctrl_lib_check_ok  = r.first;
        m.ctrl_lib_check_log = r.second;
    }
    if (!m.show_ctrl_library) return;
    ImGui::SetNextWindowSize(ImVec2(940.0f, 640.0f), ImGuiCond_FirstUseEver);
    if (!ImGui::Begin("Step controller library", &m.show_ctrl_library)) { ImGui::End(); return; }

    AdaptiveCtrlLibrary& L = adaptive_ctrl_library();
    bool edited = false;
    std::string check_body;
    bool do_check = false;
    {
        std::lock_guard<std::mutex> lk(L.mu);
        std::vector<AdaptiveUserCtrl>& items = L.items;
        if (m.ctrl_lib_sel >= (int)items.size()) m.ctrl_lib_sel = (int)items.size() - 1;

        auto taken = [&](const std::string& s, int self) {
            if (adaptive_find_builtin(s)) return true;
            for (int i = 0; i < (int)items.size(); ++i) if (i != self && items[(size_t)i].name == s) return true;
            return false;
        };
        auto add = [&](AdaptiveUserCtrl u) {
            std::string base = u.name.empty() ? std::string("controller") : u.name;
            u.name = base;
            for (int k = 2; taken(u.name, -1); ++k) u.name = base + " " + std::to_string(k);
            items.push_back(u);
            m.ctrl_lib_sel = (int)items.size() - 1;
            edited = true;
        };

        // Слева — список и кнопки.
        ImGui::BeginChild("##ctrl_list", ImVec2(230.0f, 0.0f), ImGuiChildFlags_Borders);
        if (ImGui::Button("New...")) ImGui::OpenPopup("##ctrl_new");
        if (ImGui::BeginPopup("##ctrl_new")) {
            if (ImGui::Selectable("empty C body")) {
                AdaptiveUserCtrl u;
                u.name = "my controller";
                u.body = "const numb err = ucuda_ctl_err(in);\n"
                         "o.err = err;\n"
                         "o.accept = err <= 1;\n"
                         "o.h = in.h * ucuda_clamp((numb)0.9 * ucuda_ctl_pow(err, (numb)-1 / (in.q + 1)),\n"
                         "                         (numb)0.2, o.accept ? (numb)5 : (numb)1);\n";
                add(u);
            }
#ifndef UCUDA_AD_HAIRER_ONLY   // фильтры — параметры встроенного Filter, а он не собран
            if (ImGui::Selectable("empty filter")) {
                AdaptiveUserCtrl u;
                u.name = "my filter"; u.kind = kUserCtrlFilter;
                for (double v : adaptive_ctrl_defaults(UCUDA_CTRL_FILTER, 7)) u.par_values.push_back(fmt_num_shortest(v));
                add(u);
            }
#endif
            int np = 0;
            const AdaptiveCtrlPreset* pr = adaptive_ctrl_presets(&np);
            ucuda::ui_detail::block_separator("C body presets");
            for (int i = 0; i < np; ++i) {
                if (pr[i].kind != kUserCtrlBody) continue;
                if (ImGui::Selectable(pr[i].name)) add(adaptive_ctrl_from_preset(pr[i]));
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", pr[i].tip);
            }
#ifndef UCUDA_AD_HAIRER_ONLY
            ucuda::ui_detail::block_separator("Soderlind filters");
            for (int i = 0; i < np; ++i) {
                if (pr[i].kind != kUserCtrlFilter) continue;
                if (ImGui::Selectable(pr[i].name)) add(adaptive_ctrl_from_preset(pr[i]));
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", pr[i].tip);
            }
#endif
            ImGui::EndPopup();
        }
        ImGui::SameLine();
        ImGui::BeginDisabled(m.ctrl_lib_sel < 0);
        if (ImGui::Button("Copy") && m.ctrl_lib_sel >= 0) add(items[(size_t)m.ctrl_lib_sel]);
        ImGui::SameLine();
        if (ImGui::Button("Delete") && m.ctrl_lib_sel >= 0) {
            items.erase(items.begin() + m.ctrl_lib_sel);
            if (m.ctrl_lib_sel >= (int)items.size()) m.ctrl_lib_sel = (int)items.size() - 1;
            edited = true;
        }
        ImGui::EndDisabled();
        ImGui::Separator();
        for (int i = 0; i < (int)items.size(); ++i) {
            ImGui::PushID(i);
            const AdaptiveUserCtrl& u = items[(size_t)i];
            const std::string label = u.name + (u.kind == kUserCtrlFilter ? "  (filter)" : "");
            if (ImGui::Selectable(label.c_str(), m.ctrl_lib_sel == i)) m.ctrl_lib_sel = i;
            if (!u.tip.empty() && ImGui::IsItemHovered()) ImGui::SetTooltip("%s", u.tip.c_str());
            ImGui::PopID();
        }
        if (items.empty()) ImGui::TextDisabled("Empty. New... adds a controller\nfrom scratch or from a preset.");
        ImGui::EndChild();

        // Справа — выбранная запись.
        ImGui::SameLine();
        ImGui::BeginChild("##ctrl_edit", ImVec2(0.0f, 0.0f), ImGuiChildFlags_Borders);
        if (m.ctrl_lib_sel >= 0) {
            AdaptiveUserCtrl& u = items[(size_t)m.ctrl_lib_sel];
            const ImVec4 warn(1.0f, 0.55f, 0.3f, 1.0f);
            edited |= InputTextStr("name", u.name, 260.0f);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Tabs refer to a controller by its name: after a rename they\n"
                                  "report the old name as unknown until you pick it again.");
            if (u.name.empty()) ImGui::TextColored(warn, "The name is empty.");
            else if (taken(u.name, m.ctrl_lib_sel))
                ImGui::TextColored(warn, "The name is taken (a built-in controller or another entry).");
            int kind = u.kind;
#ifdef UCUDA_AD_HAIRER_ONLY
            // Фильтр — параметры встроенного Filter, который в этой сборке не собран: такую
            // запись (из старой библиотеки) можно только перевести в C body или удалить.
            if (u.kind == kUserCtrlFilter) {
                ImGui::TextColored(warn, "Soderlind filters are not built in this version: the tabs do not offer it.");
                if (ImGui::SmallButton("make it a C body")) kind = kUserCtrlBody;
            }
#else
            ImGui::RadioButton("C body", &kind, kUserCtrlBody);
            ImGui::SameLine();
            ImGui::RadioButton("Soderlind filter", &kind, kUserCtrlFilter);
#endif
            if (kind != u.kind) {
                u.kind = kind;
                if (kind == kUserCtrlFilter) {
                    u.par_values.clear();
                    for (double v : adaptive_ctrl_defaults(UCUDA_CTRL_FILTER, 7)) u.par_values.push_back(fmt_num_shortest(v));
                } else if (u.par_names.size() != u.par_values.size()) {
                    u.par_values.resize(u.par_names.size());
                }
                edited = true;
            }
            edited |= InputTextStr("description", u.tip, 520.0f);

            if (u.kind == kUserCtrlFilter) {
#ifndef UCUDA_AD_HAIRER_ONLY   // иначе встроенного Filter нет (adaptive_find_builtin -> nullptr)
                const AdaptiveCtrlInfo* fi = adaptive_find_builtin("Filter");
                ImGui::TextDisabled("%s", fi->tip);
                if ((int)u.par_values.size() != fi->npar) {
                    const std::vector<double> d = adaptive_ctrl_defaults(UCUDA_CTRL_FILTER, 7);
                    u.par_values.resize((size_t)fi->npar);
                    for (int i = 0; i < fi->npar; ++i)
                        if (u.par_values[(size_t)i].empty()) u.par_values[(size_t)i] = fmt_num_shortest(d[(size_t)i]);
                    edited = true;
                }
                for (int i = 0; i < fi->npar; ++i) {
                    ImGui::PushID(i);
                    edited |= InputTextStr(fi->par[i], u.par_values[(size_t)i], kFieldW);
                    ImGui::PopID();
                }
#endif
            } else {
                bool hr = u.hairer_rules != 0;
                if (ImGui::Checkbox("Hairer's initial step and end-point rule", &hr)) { u.hairer_rules = hr; edited = true; }
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("On: initial step as hinit of dopri5 / dop853 and the last step\n"
                                      "stretched when x + 1.01 h passes the end (as the built-in Hairer).\n"
                                      "Off: scipy's initial step, the step is cut exactly at the end.");
                ImGui::Text("Parameters c[k] (name, default):");
                if (u.par_values.size() != u.par_names.size()) u.par_values.resize(u.par_names.size());
                int remove = -1;
                for (int i = 0; i < (int)u.par_names.size(); ++i) {
                    ImGui::PushID(i);
                    ImGui::Text("c[%d]", i);
                    ImGui::SameLine(60.0f);
                    edited |= InputTextStr("##pn", u.par_names[(size_t)i], 140.0f);
                    ImGui::SameLine();
                    edited |= InputTextStr("##pv", u.par_values[(size_t)i], kFieldW);
                    ImGui::SameLine();
                    if (ImGui::SmallButton("x")) remove = i;
                    ImGui::PopID();
                }
                if (remove >= 0) {
                    u.par_names.erase(u.par_names.begin() + remove);
                    u.par_values.erase(u.par_values.begin() + remove);
                    edited = true;
                }
                ImGui::BeginDisabled(u.par_names.size() >= (size_t)UCUDA_CTL_NPAR);
                if (ImGui::SmallButton("+ parameter")) {
                    u.par_names.push_back("p" + std::to_string(u.par_names.size()));
                    u.par_values.push_back("0");
                    edited = true;
                }
                ImGui::EndDisabled();
                ImGui::SameLine();
                ImGui::TextDisabled("(up to %d; each is also a sweep axis)", UCUDA_CTL_NPAR);

                ImGui::Text("Prepare:");
                ImGui::SameLine();
                ImGui::TextDisabled("once per trajectory: k[0..7] from c[] and q, read by the body as in.k[]");
                edited |= InputTextMultilineStr("##prep", u.prep,
                                                ImVec2(-1.0f, ImGui::GetTextLineHeightWithSpacing() * 6.5f));
                // Проверка и её результат — по паре (подготовка, тело), как их собирает модуль.
                const std::string packed = adaptive_ctrl_pack(u.prep, u.body);
                const bool checked = !m.ctrl_lib_check_body.empty() && m.ctrl_lib_check_body == packed;
                ImGui::Text("Body:");
                ImGui::SameLine();
                ImGui::TextDisabled("(?)");
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", kCtrlBodyHelp);
                ImGui::SameLine();
                const bool checking = m.ctrl_lib_check_future.valid();
                ImGui::BeginDisabled(checking);
                if (ImGui::SmallButton("Check")) { do_check = true; check_body = packed; }
                ImGui::EndDisabled();
                if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
                    ImGui::SetTooltip("Compile the prepare section and the body with NVRTC (no run). The CPU\n"
                                      "build with cl.exe happens on the first CPU run of Analysis.");
                if (checked) {
                    ImGui::SameLine();
                    if (checking)                 ImGui::TextDisabled("checking...");
                    else if (m.ctrl_lib_check_ok) ImGui::TextColored(readable_text(ImVec4(0.4f, 0.9f, 0.4f, 1.0f)), "compiles");
                    else                          ImGui::TextColored(warn, "does not compile:");
                }
                edited |= InputTextMultilineStr("##body", u.body, ImVec2(-1.0f, m.ctrl_lib_body_h));
                draw_resize_handle("##body_resize", m.ctrl_lib_body_h);
                if (checked && !m.ctrl_lib_check_log.empty())
                    ImGui::InputTextMultiline("##check_log", const_cast<char*>(m.ctrl_lib_check_log.c_str()),
                                              m.ctrl_lib_check_log.size() + 1, ImVec2(-1.0f, 110.0f),
                                              ImGuiInputTextFlags_ReadOnly);
                if (ImGui::TreeNode("API")) {
                    ImGui::TextUnformatted(kCtrlBodyHelp);
                    ImGui::TreePop();
                }
            }
        } else {
            ImGui::TextDisabled("Select a controller on the left, or add one with New...");
            ImGui::TextDisabled("Controllers of this library appear in the \"controller\" list of every tab.");
        }
        ImGui::EndChild();
    }
    if (do_check && !m.ctrl_lib_check_future.valid()) {
        // NVRTC в фоне: окно не замирает на время сборки. Результат забирается в начале кадра.
        m.ctrl_lib_check_body = check_body;
        m.ctrl_lib_check_ok   = false;
        m.ctrl_lib_check_log.clear();
        m.ctrl_lib_check_future = std::async(std::launch::async, [check_body]() {
            std::string log;
            const bool ok = check_controller_body(check_body, log);
            return std::make_pair(ok, log);
        });
    }
    if (edited) m.ctrl_lib_dirty = true;
    if (m.ctrl_lib_dirty && !ImGui::IsAnyItemActive()) {
        std::string err;
        m.ctrl_lib_status = save_ctrl_library(&err) ? std::string() : err;
        m.ctrl_lib_dirty = false;
    }
    if (!m.ctrl_lib_status.empty())
        ImGui::TextColored(readable_text(ImVec4(1.0f, 0.4f, 0.4f, 1.0f)), "%s", m.ctrl_lib_status.c_str());
    ImGui::End();
}
}


namespace ucuda::ui_detail {
bool draw_adaptive_block(const char* id, AdaptiveSettings& a, const std::string& scheme,
                                int opts, bool is_map, AppModel* bc,
                                const std::vector<CustomScheme>* custom) {
    if (is_map) return false;   // у отображения шага нет
    ImGui::PushID(id);
    bool changed = false;
    bool ok = adaptive_scheme_name_ok(scheme);
    int q = adaptive_scheme_q(scheme);
#ifdef _WIN32
    if (custom) for (const auto& entry : *custom)
        if (entry.name == scheme) { q = entry.order; ok = q > 0; break; }
#endif

    int mode = a.enabled ? 1 : 0;
    changed |= ImGui::RadioButton("Fixed step", &mode, 0);
    ImGui::SameLine();
    ImGui::BeginDisabled(!ok && !a.enabled);
    changed |= ImGui::RadioButton("Adaptive step", &mode, 1);
    ImGui::EndDisabled();
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
        ImGui::SetTooltip("Adaptive methods use their error estimate. Custom KRS schemes with a positive\n"
                          "order use step doubling on CPU. Only run trusted local C++ schemes.");
    a.enabled = (mode == 1);

    if (a.enabled) {
        if (!ok)
            ImGui::TextColored(readable_text(ImVec4(1.0f, 0.55f, 0.3f, 1.0f)),
                               "Choose an adaptive method or a custom scheme with a positive order.");
        if (opts & kAdUiRaw) {
            int out = a.raw_nodes ? 1 : 0;
            changed |= ImGui::RadioButton("uniform grid", &out, 0);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Output on a uniform time grid through the dense output of\n"
                                  "the scheme; the field h is the output step.");
            ImGui::SameLine();
            changed |= ImGui::RadioButton("step nodes", &out, 1);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Output exactly at the accepted steps (including the steps\n"
                                  "shortened at the end of the transient and of the interval);\n"
                                  "the decimator keeps every N-th node, h is not used.");
            a.raw_nodes = (out == 1);
        }
        changed |= InputNumStr("rtol", a.rtol, kFieldW);
        changed |= InputNumListStr("atol", a.atol, kFieldW);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("One value for all variables, or one per variable separated by ';'.");
        changed |= InputNumStr("h0", a.h0, kFieldW, {}, true);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Initial step. Empty: chosen automatically.");
        changed |= InputNumStr("h_min", a.hmin, kFieldW, {}, true);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Smallest step. A step that would go below it is taken at h_min\n"
                              "anyway and counted as forced. Empty: the larger of 10 ulp(t) and\n"
                              "1e-12 x the length of the whole interval (transient + record).\n"
                              "A set value is raised to 10 ulp(t) where it is smaller: below that\n"
                              "t + h_min == t and the step would not advance time.");
        changed |= InputNumStr("h_max", a.hmax, kFieldW, {}, true);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Largest step. Empty: no limit.");
        changed |= InputNumStr("max rejects", a.max_rej, kFieldW, {}, true);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Rejections allowed per step. After this many in a row the next\n"
                              "attempt is made at h_min and taken unconditionally. Empty: no limit.\n"
                              "0: no retries - every attempt is taken, a rejection only shrinks the\n"
                              "next step (counted as forced); the tolerance becomes a target, not a bound.");

        int nb = 0;
        const AdaptiveCtrlInfo* bi = adaptive_builtin_ctrls(&nb);
        item_w(kComboW);
        if (ImGui::BeginCombo("controller", a.ctrl.c_str())) {
            auto pick = [&](const std::string& name) {
                if (a.ctrl != name) { a.ctrl = name; a.ctrl_params.clear(); changed = true; }
            };
            for (int i = 0; i < nb; ++i) {
                if (ImGui::Selectable(bi[i].name, a.ctrl == bi[i].name)) pick(bi[i].name);
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", bi[i].tip);
            }
            const std::vector<std::pair<std::string, std::string>> users = user_ctrl_list();
            if (!users.empty()) ucuda::ui_detail::block_separator("library");
            for (size_t i = 0; i < users.size(); ++i) {
                ImGui::PushID((int)i);
                if (ImGui::Selectable(users[i].first.c_str(), a.ctrl == users[i].first)) pick(users[i].first);
                if (!users[i].second.empty() && ImGui::IsItemHovered())
                    ImGui::SetTooltip("%s", users[i].second.c_str());
                ImGui::PopID();
            }
            ImGui::Separator();
            // Окно библиотеки — флаг в AppModel; без модели (bc == nullptr) пункта нет.
            if (bc != nullptr && ImGui::Selectable("edit library...")) bc->show_ctrl_library = true;
            ImGui::EndCombo();
        }
        AdaptiveCtrlResolved cur;
        std::string cur_err;
        if (!adaptive_resolve_ctrl(a.ctrl, q, cur, cur_err)) {
            ImGui::TextColored(readable_text(ImVec4(1.0f, 0.55f, 0.3f, 1.0f)), "%s", cur_err.c_str());
        } else {
            const int npar = (int)cur.par.size();
            const std::vector<double>& def = cur.def;
            if ((int)a.ctrl_params.size() != npar) {
                std::string line;
                for (int i = 0; i < npar; ++i) {
                    char buf[96];
                    std::snprintf(buf, sizeof(buf), "%s%s = %g", i ? ", " : "", cur.par[(size_t)i].c_str(),
                                  i < (int)def.size() ? def[(size_t)i] : 0.0);
                    line += buf;
                }
                if (npar > 0) {
                    ImGui::TextDisabled("%s", line.c_str());
                    ImGui::SameLine();
                    if (ImGui::SmallButton("edit")) {
                        a.ctrl_params.clear();
                        for (int i = 0; i < npar; ++i) a.ctrl_params.push_back(fmt_num_shortest(def[(size_t)i]));
                        changed = true;
                    }
                }
            } else {
                for (int i = 0; i < npar; ++i) {
                    ImGui::PushID(i);
                    changed |= InputNumStr(cur.par[(size_t)i].c_str(), a.ctrl_params[(size_t)i], kFieldW);
                    ImGui::PopID();
                }
                if (ImGui::SmallButton("defaults")) { a.ctrl_params.clear(); changed = true; }
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip(cur.user ? "Back to the defaults stored in the controller library."
                                               : "Back to the defaults for this scheme.");
            }
        }
        if ((opts & kAdUiInterp) && a.raw_nodes) {
            const char* items[] = { "node", "parabola", "Hermite by f" };
            item_w(kComboW, combo_items_need(items, IM_ARRAYSIZE(items)));
            changed |= ImGui::Combo("peak interpolation", &a.peak_interp, items, IM_ARRAYSIZE(items));
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("How a peak (in Metrics also a min / max) is placed between step nodes:\n"
                                  "node - the largest node itself;\n"
                                  "parabola - vertex of the parabola through three nodes\n"
                                  "  (the fixed-step formula generalised to unequal steps);\n"
                                  "Hermite by f - cubic on the step where dx/dt changes sign,\n"
                                  "  built from the nodes and the exact derivatives.");
        }
        if ((opts & kAdUiMaxPts) && a.raw_nodes)
            changed |= InputNumStr("max points", a.max_points, kFieldW);
        if (opts & kAdUiRenorm) {
            const char* items[] = { "exactly at k*NT", "first node after NT" };
            item_w(kComboW, combo_items_need(items, IM_ARRAYSIZE(items)));
            changed |= ImGui::Combo("renormalization", &a.lyap_renorm, items, IM_ARRAYSIZE(items));
        }
    }
    if (opts & kAdUiMinMax) {
        changed |= ImGui::Checkbox("min/max by interpolated extrema in Fixed", &a.minmax_interp_fixed);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("With the adaptive step min/max always use interpolated extrema: on the\n"
                              "uniform grid the vertex of the parabola through three samples (as peaks\n"
                              "do), on step nodes the peak interpolation. This applies the parabola to\n"
                              "the fixed step too.");
    }
    if (bc && a.enabled) {
        if (ImGui::SmallButton("apply to all tabs")) broadcast_adaptive(*bc, a);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Copy these step settings to every tab that has them\n"
                              "(Analysis, Custom, Bifurcation, LLE, LS, Basins, Metrics). Ctrl+Z undoes.");
    }
    ImGui::PopID();
    return changed;
}
}


namespace ucuda::ui_detail {
bool draw_newton_fields(NewtonSettings& n, float w, const char* id) {
    bool changed = false;
    ImGui::PushID(id);
    int jac_mode = n.full ? 1 : 0;
    item_w(w * 2.0f, combo_items_need("modified (once per step)\0full (every iteration)\0"));
    if (ImGui::Combo("Newton jacobian", &jac_mode, "modified (once per step)\0full (every iteration)\0")) {
        n.full = (jac_mode == 1);
        changed = true;
    }
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("modified: Jacobian and LU reused across iterations and\n"
                          "refreshed when the correction stops shrinking.\n"
                          "Cheaper on GPU and the right default.\n"
                          "full: rebuilt every iteration. Quadratic convergence,\n"
                          "most robust at large h, ~k times the cost.\n"
                          "Passed at run time as a[M+4]: no recompilation.");
    changed |= InputNumStr("Newton tolerance", n.tol, w);
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Newton stops once ||dX|| falls below this (a[M+2], run time).\n"
                          "DAE methods also stop at ||dX|| < tol * |X| (relative).\n"
                          "With numb = float it also stops at the precision floor\n"
                          "||dX|| < 16 eps |X|: below that float cannot go.");
    changed |= InputNumStr("Newton max iterations", n.max_iters, w);
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Hard cap on Newton passes per step (a[M+3], run time).\n"
                          "2-3 is typical from the explicit-Euler predictor.\n"
                          "A step that hits the cap is accepted unconverged: on a DAE\n"
                          "the constraint then drifts. DAE: full Newton, ~25 iterations.");
    ImGui::PopID();
    return changed;
}
}


namespace ucuda::ui_detail {
bool draw_integration_block(const char* header,
                                   const std::string& scheme,
                                   const std::vector<CustomScheme>& custom_schemes,
                                   const IntegrationFields& f,
                                   AppModel* bc,
                                   bool is_map) {
    if (!ucuda::ui_detail::block_header(header, ImGuiTreeNodeFlags_DefaultOpen)) return false;
    bool changed = false;
    auto menu = [&](BroadcastField kind, const char* label, const std::string& v) {
        return [bc, kind, label, &v] { field_apply_all_menu(bc, kind, {}, label, v); };
    };
    // h is pinned to 1 for a map (see default_h_from_record), so the field is
    // gone and the engine's "time" is exactly the iteration count.
    const char* t_max_label     = is_map ? "iterations"           : "computing time";
    const char* transient_label = is_map ? "transient iterations" : "transient time";
    if (f.h && !is_map) changed |= InputNumStr("h", *f.h, kFieldW,
                                    menu(BroadcastField::StepH, "h", *f.h));
    if (f.h && !is_map && f.adaptive && f.adaptive->enabled) {
        ImGui::SameLine();
        // LLE/LS (перенормировка в узлах шага) h не используют вовсе.
        ImGui::TextDisabled((f.adaptive_opts & kAdUiRenorm) ? "(not used)"
                            : f.adaptive->raw_nodes ? "(not used on step nodes)" : "(output step)");
    }
    if (f.symmetry_s && scheme_uses_symmetry(scheme, custom_schemes))
        changed |= InputNumStr("symmetry s", *f.symmetry_s, kFieldW,
                               menu(BroadcastField::SymmetryS, "symmetry s", *f.symmetry_s));
    if (f.cd_fp_iters && scheme_uses_cd_fp_iters(scheme)) {
        changed |= InputNumStr("FP iterations n", *f.cd_fp_iters, kFieldW,
                               menu(BroadcastField::CdFpIters, "FP iterations n", *f.cd_fp_iters));
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", kCdFpItersTip);
    }
    if (f.newton && scheme_uses_newton(scheme))
        changed |= draw_newton_fields(*f.newton, kFieldW);
    if (f.t_max)      changed |= InputNumStr(t_max_label, *f.t_max,       kFieldW,
                               menu(BroadcastField::TMax, t_max_label, *f.t_max));
    if (f.transient)   changed |= InputNumStr(transient_label, *f.transient,   kFieldW,
                               menu(BroadcastField::Transient, transient_label, *f.transient));
    if (f.pre_scaller) changed |= InputNumStr("decimator",      *f.pre_scaller, kFieldW,
                               menu(BroadcastField::PreScaller, "decimator", *f.pre_scaller));
    if (f.max_value)   changed |= InputNumStr("max value",      *f.max_value,   kFieldW,
                               menu(BroadcastField::MaxValue, "max value", *f.max_value));
    if (f.adaptive) {
        ImGui::Separator();
        changed |= draw_adaptive_block(header, *f.adaptive, scheme, f.adaptive_opts, is_map, bc, &custom_schemes);
    }
    return changed;
}
}


std::vector<std::string> default_hidden_schemes() {
    static const char* const kShown[] = { "Euler", "Explicit Midpoint", "CD", "RK4", "DOPRI78", "GBS (n=2)" };
    std::vector<std::string> out;
    for (const auto& b : kBuiltinSchemes)
        if (std::find_if(std::begin(kShown), std::end(kShown),
                         [&](const char* s) { return std::strcmp(s, b.name) == 0; }) == std::end(kShown))
            out.push_back(b.name);
    return out;
}


std::vector<std::string> dae_method_list() {
    std::vector<std::string> v = dae_scheme_names();
    v.push_back(kBdfSchemeDae);
    return v;
}


std::vector<std::string> default_hidden_dae_methods() {
    std::vector<std::string> out;
    for (const std::string& n : dae_method_list())
        if (n != "DAE Trapezoidal" && n != kBdfSchemeDae) out.push_back(n);
    return out;
}


namespace ucuda::ui_detail {
std::string wrapper_coefficients_text(
        const std::string& name,
        const std::vector<CustomScheme>& custom_schemes,
        const std::map<std::string, std::string>& param_values) {
    // Паспорт базы: встроенная — из таблицы, кастомная — со слов автора.
    auto base_traits = [&](const std::string& base, int* p, bool* sym) {
        if (builtin_scheme_traits(base, p, sym)) return true;
        for (const auto& cs : custom_schemes)
            if (cs.name == base) { *p = cs.order; *sym = cs.symmetric; return true; }
        return false;
    };
    char buf[256];
    std::string o;

    ExtrapolationSpec esp;
    CompositionSpec   csp;

    if (parse_extrapolation_name(name, &esp)) {
        int p = 1; bool sym = false;
        const bool known = base_traits(esp.base, &p, &sym);
        sym = extrapolation_symmetric(esp.re_at_output, sym);
        const int  K = (int)esp.n.size();
        long long  cost = 0;
        for (int v : esp.n) cost += v;

        o += name;
        o += "\n";
        if (esp.re_at_output)
            o += "ExtrZ: complex state across all substeps, Re taken ONCE on the output;\n"
                 "the real part expands in even powers only, so the weights are symmetric\n";
        std::snprintf(buf, sizeof(buf), "base %s: order %d, %s%s",
                      esp.base.c_str(), p,
                      sym ? "symmetric" : "non-symmetric",
                      known ? "" : "  (UNRESOLVED - the figures below assume order 1)");
        o += buf; o += "\n";
        std::snprintf(buf, sizeof(buf),
                      "%d stages, %lld base steps per macro-step  ->  order %d",
                      K, cost, extrapolation_order(K, p, sym));
        o += buf; o += "\n";
        // Что именно гасят эти веса: разложение идёт по u_k = 1/n_k у обычной
        // базы и по 1/n_k^2 у симметричной — отсюда и разный прирост порядка.
        o += sym ? "the weights cancel h^p, h^(p+2), ... (expansion in even powers only)\n"
                 : "the weights cancel h^p, h^(p+1), ...\n";
        o += "\n";

        const std::vector<double> alpha = extrapolation_weights(esp.n, p, sym);
        std::vector<std::string>  exact;
        const bool has_exact = extrapolation_weights_exact(esp.n, p, sym, &exact);

        o += has_exact ? "  k   n_k   substep     alpha_k (exact)   alpha_k (double)\n"
                       : "  k   n_k   substep     alpha_k\n";
        double asum = 0.0, amax = 0.0;
        for (int k = 0; k < K; ++k) {
            asum += alpha[(size_t)k];
            if (std::fabs(alpha[(size_t)k]) > amax) amax = std::fabs(alpha[(size_t)k]);
            if (has_exact)
                std::snprintf(buf, sizeof(buf), "  %-3d %-5d h/%-9d %-17s %.17g",
                              k, esp.n[(size_t)k], esp.n[(size_t)k],
                              exact[(size_t)k].c_str(), alpha[(size_t)k]);
            else
                std::snprintf(buf, sizeof(buf), "  %-3d %-5d h/%-9d %.17g",
                              k, esp.n[(size_t)k], esp.n[(size_t)k], alpha[(size_t)k]);
            o += buf; o += "\n";
        }
        std::snprintf(buf, sizeof(buf), "sum(alpha) = %.17g   max|alpha| = %.6g", asum, amax);
        o += buf; o += "\n";
        if (!has_exact)
            o += "the exact fractions do not fit in 2^53 - the kernel gets the doubles above\n";
        if (amax > 20.0) {
            std::snprintf(buf, sizeof(buf),
                          "cancellation: about %.1f decimal digits are lost in the weighted sum\n",
                          std::log10(amax));
            o += buf;
        }
        return o;
    }

    if (parse_composition_name(name, &csp)) {
        int p = 1; bool sym = false;
        const bool known = base_traits(csp.base, &p, &sym);
        const int  K = (int)csp.gammas.size();

        o += name;
        o += "\n";
        std::snprintf(buf, sizeof(buf), "base %s: order %d, %s%s",
                      csp.base.c_str(), p,
                      sym ? "symmetric" : "non-symmetric",
                      known ? "" : "  (UNRESOLVED)");
        o += buf; o += "\n";
        std::snprintf(buf, sizeof(buf), "%d stages, %d base steps per macro-step", K, K);
        o += buf; o += "\n";
        o += "\n";

        // Значения — при ТЕКУЩИХ параметрах. Для постоянного коэффициента это
        // то же самое число, для символьного — единственный способ его увидеть.
        std::vector<double> val;
        std::string         verr;
        const bool all_val = composition_gamma_values(csp, param_values, &val, &verr);

        o += "  k   gamma (as written)        value                 stage step\n";
        double gsum = 0.0, gcube = 0.0, gmin = 0.0;
        bool   sums_ok = true;
        for (int k = 0; k < K; ++k) {
            const double v = val[(size_t)k];
            if (std::isfinite(v)) {
                gsum += v; gcube += v * v * v;
                if (v < gmin) gmin = v;
            } else sums_ok = false;
            char vb[64], sb[64];
            if (std::isfinite(v)) {
                std::snprintf(vb, sizeof(vb), "%.17g", v);
                std::snprintf(sb, sizeof(sb), "%.6g*h", v);
            } else {
                std::snprintf(vb, sizeof(vb), "?");
                std::snprintf(sb, sizeof(sb), "?");
            }
            std::snprintf(buf, sizeof(buf), "  %-3d %-25s %-21s %s",
                          k, csp.gammas[(size_t)k].c_str(), vb, sb);
            o += buf; o += "\n";
        }
        if (!all_val) {
            o += "\n";
            o += "not every stage is numeric: ";
            o += verr.empty() ? std::string("a coefficient did not resolve") : verr;
            o += "\n";
            o += "(give the parameter a value on the tab, or type a number in its place)\n";
        }
        if (sums_ok) {
            o += "\n";
            std::snprintf(buf, sizeof(buf), "sum(gamma)   = %.17g%s",
                          gsum, std::fabs(gsum - 1.0) < 1e-12
                                    ? "   (consistent)"
                                    : "   NOT 1 - this integrates a rescaled field");
            o += buf; o += "\n";
            std::snprintf(buf, sizeof(buf), "sum(gamma^3) = %.6g", gcube);
            o += buf;
            if (sym && std::fabs(gcube) < 1e-12) {
                std::snprintf(buf, sizeof(buf), "   ->  expected order %d", p + 2);
                o += buf;
            } else if (sym) {
                std::snprintf(buf, sizeof(buf), "   not 0 - the order stays %d", p);
                o += buf;
            } else {
                o += "   (the base is not symmetric: the p+2 conditions do not apply)";
            }
            o += "\n";
            if (gmin < 0.0) {
                std::snprintf(buf, sizeof(buf),
                              "most negative stage: %.6g*h - a step BACKWARD in time", gmin);
                o += buf; o += "\n";
            }
        }
        return o;
    }

    return std::string();   // не обёртка: выводить из имени нечего
}
}


namespace ucuda::ui_detail {
[[nodiscard]] bool is_custom_scheme(const std::string& scheme_name,
                              const std::vector<CustomScheme>& custom_schemes) {
    for (const auto& cs : custom_schemes) if (cs.name == scheme_name) return true;
    return false;
}
}


namespace ucuda::ui_detail {
[[nodiscard]] bool scheme_needs_compiled_body(const std::string& scheme_name,
                              const std::vector<CustomScheme>& custom_schemes) {
    return is_custom_scheme(scheme_name, custom_schemes)
        || parse_extrapolation_name(scheme_name, nullptr)
        || parse_composition_name(scheme_name, nullptr);
}
}


namespace ucuda::ui_detail {
[[nodiscard]] bool custom_scheme_uses_symmetry(const std::string& scheme_name,
                                         const std::vector<CustomScheme>& custom_schemes) {
    static const std::regex re(R"(a\s*\[\s*0\s*\])");
    for (const auto& cs : custom_schemes)
        if (cs.name == scheme_name) return std::regex_search(cs.body, re);
    return false;
}
}


namespace ucuda::ui_detail {
[[nodiscard]] bool scheme_uses_symmetry(const std::string& scheme_name,
                                         const std::vector<CustomScheme>& custom_schemes) {
    // Экстраполяционная обёртка читает a[0] ровно тогда, когда его читает база:
    // её тело — это тело базы, повторённое по стадиям. Без этой развёртки выбор
    // "Extr(CD|1,2)" прятал бы поле s, которым обёрнутый CD пользуется.
    ExtrapolationSpec spec;
    if (parse_extrapolation_name(scheme_name, &spec))
        return scheme_uses_symmetry(spec.base, custom_schemes);
    // Same for a composition: its body is the base repeated with scaled steps,
    // so hiding s under "Comp(CD|...)" would hide a knob the inner CD reads.
    CompositionSpec cspec;
    if (parse_composition_name(scheme_name, &cspec))
        return scheme_uses_symmetry(cspec.base, custom_schemes);
    return scheme_name == "CD" || scheme_name == "CD fast"
        || scheme_name == "CD FP" || scheme_name == "CD fast FP"
        || scheme_name == "Complex CD" || scheme_name == "Complex CD4"
        || scheme_name == "CCD4 (o4s3)" || scheme_name == "CCD4 (o4s4)"
        || scheme_name == "CD_{1-0}" || scheme_name == "Complex CD_{1-0}"
        || scheme_name == "Complex CD4_{1-0}" || scheme_name == "CCD4 (o4s3)_{1-0}"
        || scheme_name == "CCD4 (o4s4)_{1-0}"
        || scheme_name == "Complex Implicit Euler"
        || scheme_name == "SEMP" || scheme_name == "SIMP"
        || custom_scheme_uses_symmetry(scheme_name, custom_schemes);
}
}


namespace ucuda::ui_detail {
[[nodiscard]] bool scheme_uses_cd_fp_iters(const std::string& scheme_name) {
    ExtrapolationSpec spec;
    if (parse_extrapolation_name(scheme_name, &spec))
        return scheme_uses_cd_fp_iters(spec.base);
    CompositionSpec cspec;
    if (parse_composition_name(scheme_name, &cspec))
        return scheme_uses_cd_fp_iters(cspec.base);
    return scheme_name == "CD FP" || scheme_name == "CD fast FP";
}
}


namespace ucuda::ui_detail {
[[nodiscard]] bool scheme_uses_newton(const std::string& scheme_name) {
    ExtrapolationSpec spec;
    if (parse_extrapolation_name(scheme_name, &spec))
        return scheme_uses_newton(spec.base);
    CompositionSpec cspec;
    if (parse_composition_name(scheme_name, &cspec))
        return scheme_uses_newton(cspec.base);
    return scheme_name == "Implicit Euler" || scheme_name == "Implicit Midpoint"
        || scheme_name == "Complex Implicit Euler"
        || dae_scheme_from_name(scheme_name, nullptr)    // DAE BDF1 / Trapezoidal
        || scheme_is_multistep(scheme_name);             // BDF 1-5: корректор — тот же Ньютон
}

bool draw_numeric_precision(std::string& mode, const PrecisionOutput& output, bool coupled) {
#ifndef _WIN32
    if (mode=="double") return false;
#endif
    static const char* const values[] = {"float","double","quad_full","octuple_full"};
    static const char* const names[] = {"float  (32 bit)","double  (64 bit)","Quad  (128 bit)","Octuple  (256 bit)"};
    auto label=[](const std::string& value) {
        for (int i=0;i<IM_ARRAYSIZE(values);++i) if (value==values[i]) return names[i];
        return "Unknown precision";
    };
    bool changed=false;
    item_w(kComboW);
    if (ImGui::BeginCombo("Precision##numeric_precision",label(mode))) {
        for (int i=0;i<IM_ARRAYSIZE(values);++i) {
#ifndef _WIN32
            if (i!=1) continue;
#endif
            const bool active=mode==values[i];
            if (ImGui::Selectable(names[i],active) && !active) { mode=values[i]; changed=true; }
            if (active) ImGui::SetItemDefaultFocus();
        }
        ImGui::EndCombo();
    }
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Saved for this configuration. Run uses the selected format.\n"
                          "Full precision is retained in the precision CSV. Plot coordinates use double.\n"
                          "GPU runs compile local schemes with CUDA. CPU runs use MSVC and MPFR.");
    if (mode!="double")
        ImGui::TextDisabled(coupled ? "CUDA integration  |  CPU coupling" : "Full precision CSV");
    if (mode=="double" && !coupled) {
        const auto preset=std::getenv("UCUDA_TRAJECTORY_PRECISION");
        if (preset && *preset && std::string(preset)!="double")
            ImGui::TextWrapped("Experimental trajectory override: %s. Restart without UCUDA_TRAJECTORY_PRECISION for standard double.",preset);
    }
    if (!output.csv.empty()) {
        ImGui::TextDisabled("Last result: %s  |  %s",label(output.mode),
                            output.cuda ? "CUDA" : "CPU MPFR");
        if (ImGui::SmallButton("Copy full CSV path")) ImGui::SetClipboardText(output.csv.c_str());
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s",output.csv.c_str());
        if (!output.save_error.empty())
            ImGui::TextWrapped("CSV autosave failed. The original is available for export. %s",output.save_error.c_str());
    }
    return changed;
}
} // namespace ucuda::ui_detail
