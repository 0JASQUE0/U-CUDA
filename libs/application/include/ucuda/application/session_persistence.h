#pragma once
// Сохранение сессий, которые владеют другими сессиями (слоты портретов Basins, под-сессии
// Custom). storage видит только состояния (*State) и получает проекции слотов и под-состояния
// явно; здесь — те же функции над сессией целиком, с прежними именами.
#include "ucuda/analysis/analysis_session.h"
#include "ucuda/analysis/custom_session.h"
#include "ucuda/analysis/tree_session.h"
#include "ucuda/storage/session_io.h"
#include <map>

inline std::string session_to_json_basins(const BasinsAnalysisSession& s) {
    return basins_state_to_json(s, s.phase_projections());
}

inline void apply_basins_slots(BasinsAnalysisSession& s, BasinsSlotsAfterLoad slots,
                               std::vector<std::vector<Projection>>&& projs) {
    if (slots == BasinsSlotsAfterLoad::Ensure) s.ensure_phase_slots();
    else if (slots == BasinsSlotsAfterLoad::Reset) s.restore_phase_slots(std::move(projs));
}

inline bool session_from_json_basins(const std::string& json, BasinsAnalysisSession& s) {
    std::vector<std::vector<Projection>> projs;
    BasinsSlotsAfterLoad slots = BasinsSlotsAfterLoad::Keep;
    if (!basins_state_from_json(json, s, projs, slots)) return false;
    apply_basins_slots(s, slots, std::move(projs));
    return true;
}

inline std::string session_to_json_custom(const CustomSession& s) {
    const CustomSubStates sub{ s.bif_session, s.lle_session, s.ls_session, s.phase_session,
                               s.basins_session, s.basins_session.phase_projections() };
    return custom_state_to_json(s, sub);
}

inline std::string session_to_json_tree(const TreeSession& s) {
    std::map<int, std::string> leaf_json;
    for (const auto& [id, rt] : s.leaves) {
        if      (rt.bif)    leaf_json[id] = session_to_json_parametric(*rt.bif);
        else if (rt.lle)    leaf_json[id] = session_to_json_lle(*rt.lle);
        else if (rt.ls)     leaf_json[id] = session_to_json_ls(*rt.ls);
        else if (rt.phase)  leaf_json[id] = session_to_json(*rt.phase);
        else if (rt.basins) leaf_json[id] = session_to_json_basins(*rt.basins);
    }
    return tree_state_to_json(s.tree, leaf_json);
}

// Дерево и конфиги листов; vars/params/record сессии должны быть уже заданы load_from_record.
inline bool session_from_json_tree(const std::string& json, TreeSession& s) {
    AnalysisTree t;
    std::map<int, std::string> leaf_json;
    if (!tree_state_from_json(json, t, leaf_json)) return false;
    TreeSession tmp;
    tmp.tree = std::move(t);
    tmp.record = s.record;
    tmp.vars = s.vars;
    tmp.params = s.params;
    tmp.sys = s.sys;
    tmp.custom_schemes = s.custom_schemes;
    tmp.wrapper_schemes = s.wrapper_schemes;
    tmp.enabled_builtin_schemes = s.enabled_builtin_schemes;
    tmp.loaded_system_name = s.loaded_system_name;
    tmp.ensure_leaf_runtimes();
    for (auto& [id, rt] : tmp.leaves) {
        auto it = leaf_json.find(id);
        if (it == leaf_json.end()) continue;
        bool ok = false;
        if      (rt.bif)    ok = session_from_json_parametric(it->second, *rt.bif);
        else if (rt.lle)    ok = session_from_json_lle(it->second, *rt.lle);
        else if (rt.ls)     ok = session_from_json_ls(it->second, *rt.ls);
        else if (rt.phase)  ok = session_from_json(it->second, *rt.phase);
        else if (rt.basins) ok = session_from_json_basins(it->second, *rt.basins);
        if (!ok) return false;
    }
    tmp.propagate_identity();
    s.tree = std::move(tmp.tree);
    s.leaves = std::move(tmp.leaves);
    return true;
}

inline bool session_from_json_custom(const std::string& json, CustomSession& s) {
    CustomSubStatesMut sub{ s.bif_session, s.lle_session, s.ls_session, s.phase_session,
                            s.basins_session, {}, BasinsSlotsAfterLoad::Keep };
    const bool ok = custom_state_from_json(json, s, sub);
    // Как раньше: слоты применяются, даже если остальной разбор потом сорвался.
    apply_basins_slots(s.basins_session, sub.basins_slots, std::move(sub.basins_phase_projections));
    return ok;
}
