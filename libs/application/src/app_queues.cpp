#include "ucuda/application/app_model.h"
#include "ucuda/equations/codegen.hpp"
#include "ucuda/domain/num_parse.h"   // fmt_num_shortest — round-trip формат для пинов узлов
#include "ucuda/application/session_persistence.h"
#include "ucuda/application/time_estimate.h"
#include "ucuda/cuda/parametric_engine.h"
#include "ucuda/cuda/runtime_settings.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include "ucuda/equations/sysparse.hpp"
#include "ucuda/equations/dae_ir.h"       // build_system для ДАУ
#include "ucuda/equations/dae_devices.h"  // dae_dc_operating_point
#include "ucuda/numerics/kicad_import.h"
#include "ucuda/numerics/spice_parse.h"  // import_circuit
#include <filesystem>
#include <stdexcept>


// Cross-analysis batch queue

namespace {

// Всё, от чего зависит КЛЮЧ кэша модуля, и ничего больше: схема, система, размерность и вид свипа
// по каждой оси. Диапазоны, число точек, время интегрирования в ключ не входят — поэтому набор
// чисел в полях прогрев не перезапускает, а переключение схемы перезапускает.
std::string prewarm_session_id(const System& sys, const std::vector<std::string>& vars,
                               const std::vector<CustomScheme>& custom_schemes) {
    std::string joined;
    for (const std::string& r : sys.rhs) { joined += r; joined += '\x1f'; }
    // Тело кастомной схемы правится без смены имени, поэтому в идентификатор идёт и оно.
    for (const CustomScheme& cs : custom_schemes) { joined += cs.name; joined += cs.body; joined += '\x1f'; }
    return std::to_string(std::hash<std::string>{}(joined)) + ":" + std::to_string(vars.size());
}

template <class Cfg>
std::string prewarm_sig(const std::string& session_id, const Cfg& c) {
    std::string s = session_id;
    s += '\x1f';
    s += c.scheme;
    s += c.mode_2d              ? "|2d" : "|1d";
    s += c.sweep_over_var       ? 'v' : '-';
    s += c.sweep_over_h         ? 'h' : '-';
    s += c.sweep_over_var_2     ? 'V' : '-';
    s += c.sweep_over_h_2       ? 'H' : '-';
    s += c.continuation         ? 'c' : '-';
    s += c.use_gpu              ? 'g' : '-';
    // Настройки пиков и fmad тоже входят в ключ модуля (см. hash_key в parametric_engine.cpp).
    s += ":pk" + std::to_string(peak_config_epoch());
    s += get_nvrtc_fmad() ? ":fm1" : ":fm0";
    return s;
}

}  // namespace

// Прогрев ПЕРВОГО запуска. Зовётся каждый кадр рядом с тиками очередей; почти всегда это
// несколько сравнений строк и выход.
void AppModel::poll_parametric_prewarm() {
    // Не соревнуемся с идущим расчётом: пока он считает, хвост очереди греет
    // prewarm_rest_of_parametric_queue, а лишняя компиляция отняла бы у него CPU.
    if (bifurcation_session.in_flight || lle_session.in_flight || ls_session.in_flight ||
        metrics_session.in_flight) return;
    if (!parametric_queue_.empty()) return;
    if (parametric_prewarm_future.valid() &&
        parametric_prewarm_future.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
        return;

    const auto now = std::chrono::steady_clock::now();
    std::function<void(ParametricEngine&)> task;

    // Скан одной сессии. Решение «что и когда греть» живёт в PrewarmWatch::pick (prewarm_watch.h),
    // здесь — только сбор сигнатур и сборка задачи. Задача строится ЗДЕСЬ, на UI-потоке (внутри
    // codegen), фоновому потоку остаётся NVRTC.
    auto scan = [&](PrewarmWatch& w, const std::string& session_id,
                    size_t count, auto&& sig_of, auto&& make_task) {
        if (task) return;
        std::vector<std::string> current;
        current.reserve(count);
        for (size_t i = 0; i < count; ++i) current.push_back(sig_of(i, session_id));
        const int idx = w.pick(current, now, std::chrono::milliseconds(400));
        if (idx < 0) return;
        auto t = make_task(idx);
        if (t) task = std::move(t);
    };

    scan(prewarm_watch_bif,
         prewarm_session_id(bifurcation_session.sys, bifurcation_session.vars,
                            bifurcation_session.custom_schemes),
         bifurcation_session.diagrams.size(),
         [&](size_t i, const std::string& id) { return prewarm_sig(id, bifurcation_session.diagrams[i]); },
         [&](int i) { return bifurcation_session.prewarm_task(i); });
    scan(prewarm_watch_lle,
         prewarm_session_id(lle_session.sys, lle_session.vars, lle_session.custom_schemes),
         lle_session.curves.size(),
         [&](size_t i, const std::string& id) { return prewarm_sig(id, lle_session.curves[i]); },
         [&](int i) { return lle_session.prewarm_task(i); });
    scan(prewarm_watch_ls,
         prewarm_session_id(ls_session.sys, ls_session.vars, ls_session.custom_schemes),
         ls_session.curves.size(),
         [&](size_t i, const std::string& id) { return prewarm_sig(id, ls_session.curves[i]); },
         [&](int i) { return ls_session.prewarm_task(i); });
    scan(prewarm_watch_metrics,
         prewarm_session_id(metrics_session.sys, metrics_session.vars, metrics_session.custom_schemes),
         metrics_session.configs.size(),
         [&](size_t i, const std::string& id) { return prewarm_sig(id, metrics_session.configs[i]); },
         [&](int i) { return metrics_session.prewarm_task(i); });

    if (!task) return;
    // Движок создаётся тут же: CUDA-контекст он поднимает лениво, уже в фоновом потоке.
    if (!parametric_engine) parametric_engine = std::make_unique<ParametricEngine>();
    ParametricEngine* eng = parametric_engine.get();
    parametric_prewarm_future = std::async(std::launch::async,
                                           [eng, task = std::move(task)] { task(*eng); });
}

// Прогрев хвоста очереди. Запросы собираются ЗДЕСЬ, на UI-потоке: фоновому потоку нельзя читать
// сессии, их правит пользователь.
void AppModel::prewarm_rest_of_parametric_queue() {
    if (!parametric_engine || parametric_queue_.empty()) return;
    // Присваивание поверх работающего future заблокировало бы UI-поток в его деструкторе — в этом
    // случае просто пропускаем: не прогрелось, значит Run скомпилирует сам (см. analysis_session).
    if (parametric_prewarm_future.valid() &&
        parametric_prewarm_future.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
        return;

    std::vector<std::function<void(ParametricEngine&)>> tasks;
    for (const ParametricQueueItem& it : parametric_queue_) {
        std::function<void(ParametricEngine&)> t;
        switch (it.kind) {
        case ParametricQueueItem::Kind::Bifurcation: t = bifurcation_session.prewarm_task(it.index); break;
        case ParametricQueueItem::Kind::LLE:         t = lle_session.prewarm_task(it.index);         break;
        case ParametricQueueItem::Kind::LS:          t = ls_session.prewarm_task(it.index);          break;
        case ParametricQueueItem::Kind::Metrics:     t = metrics_session.prewarm_task(it.index);     break;
        }
        if (t) tasks.push_back(std::move(t));
        if ((int)tasks.size() >= kPrewarmAhead) break;
    }
    if (tasks.empty()) return;

    ParametricEngine* eng = parametric_engine.get();
    parametric_prewarm_future = std::async(std::launch::async, [eng, tasks = std::move(tasks)] {
        for (const auto& task : tasks) task(*eng);
    });
}

bool AppModel::start_next_in_parametric_queue() {
    if (bifurcation_session.in_flight ||
        lle_session.in_flight ||
        ls_session.in_flight ||
        metrics_session.in_flight) return false;
    if (parametric_queue_.empty()) return false;
    if (!parametric_engine) parametric_engine = std::make_unique<ParametricEngine>();
    while (!parametric_queue_.empty()) {
        ParametricQueueItem it = parametric_queue_.front();
        parametric_queue_.pop_front();
        bool ok = false;
        switch (it.kind) {
        case ParametricQueueItem::Kind::Bifurcation:
            if (it.index >= 0 && it.index < (int)bifurcation_session.diagrams.size())
                ok = bifurcation_session.run_async(*parametric_engine, it.index);
            break;
        case ParametricQueueItem::Kind::LLE:
            if (it.index >= 0 && it.index < (int)lle_session.curves.size())
                ok = lle_session.run_async(*parametric_engine, it.index);
            break;
        case ParametricQueueItem::Kind::LS:
            if (it.index >= 0 && it.index < (int)ls_session.curves.size())
                ok = ls_session.run_async(*parametric_engine, it.index);
            break;
        case ParametricQueueItem::Kind::Metrics:
            if (it.index >= 0 && it.index < (int)metrics_session.configs.size())
                ok = metrics_session.run_async(*parametric_engine, it.index);
            break;
        }
        if (ok) { prewarm_rest_of_parametric_queue(); return true; }
        // ok == false (например, krs пуст / индекс плохой) — last_error
        // выставлен соответствующим run_async; идём дальше.
    }
    return false;
}

// Custom-tab pipeline queue drainer

namespace {
// Format a double for insertion into a text-based numeric input field.
// Все три вызывающих (pin_fixed_param / _h / _ic) пиннят ЗНАЧЕНИЕ УЗЛА сетки, пришедшее из snap'а
// по карте или по 1D-графику, поэтому формат обязан быть round-trip: значение уходит в ядро через
// parse_num, и шесть значащих цифр (стояли здесь раньше) отрезали ~10 знаков — drill-down считался
// не в том параметре, в котором посчитана ячейка. См. fmt_num_shortest в num_parse.h.
std::string fmt_num_for_input(double v) {
    return fmt_num_shortest(v);
}

// Закреплённая ось (та, что держится фиксированной, пока свипуется другая)
// может идти по параметру, по начальному условию или по ШАГУ — и «зафиксировать»
// её значит подставить значение в РАЗНЫЕ поля конфига. Все три подстановки
// вызываются вместе и решают по одной и той же EffectiveSweep: срабатывает
// ровно одна.
//
// Флаги приходят одним объектом намеренно. Раньше каждая функция получала свои
// флаги отдельными аргументами, и pin_fixed_param проверяла только over_var —
// а при свипе по шагу over_var как раз false (см. draw_sweep_target_combo:
// выбор "dt (h)" ставит over_h и гасит over_var). В результате значение ШАГА
// уходило в параметр с индексом par_index — обычно первый в списке, — и в
// панели Parameters на глазах менялся посторонний параметр.
void pin_fixed_param(std::map<std::string,std::string>& pv,
                     const std::vector<std::string>& params,
                     const EffectiveSweep& e, double value) {
    if (e.over_var || e.over_h) return;
    if (e.par_index < 0 || e.par_index >= (int)params.size()) return;
    pv[params[e.par_index]] = fmt_num_for_input(value);
}

void pin_fixed_h(std::string& h_text, const EffectiveSweep& e, double value) {
    if (!e.over_h) return;
    if (value <= 0.0) return;             // шаг <= 0 бессмыслен, оставляем прежний
    h_text = fmt_num_for_input(value);
}

void pin_fixed_ic(std::map<std::string,std::string>& ic,
                  const std::vector<std::string>& vars,
                  const EffectiveSweep& e, double value) {
    if (!e.over_var || e.over_h) return;
    if (e.var_index < 0 || e.var_index >= (int)vars.size()) return;
    ic[vars[e.var_index]] = fmt_num_for_input(value);
}
} // namespace

bool AppModel::start_next_in_custom_queue() {
    if (custom_session.any_in_flight()) return false;
    if (custom_queue_.empty()) return false;
    if (!parametric_engine) parametric_engine = std::make_unique<ParametricEngine>();

    using K = CustomQueueItem::Kind;
    auto& cs = custom_session;
    const auto& shared = cs.shared;

    while (!custom_queue_.empty()) {
        CustomQueueItem it = custom_queue_.front();
        custom_queue_.pop_front();
        bool ok = false;

        switch (it.kind) {
        case K::Bif2D:
            if (cs.bif_session.diagrams.size() > 0) {
                apply_shared_to_bif2d(shared, cs.bif_session.diagrams[0]);
                ok = cs.bif_session.run_async(*parametric_engine, 0);
            }
            break;
        case K::LLE2D:
            if (cs.lle_session.curves.size() > 0) {
                apply_shared_to_lle2d(shared, cs.lle_session.curves[0]);
                ok = cs.lle_session.run_async(*parametric_engine, 0);
            }
            break;
        case K::LS2D:
            if (cs.ls_session.curves.size() > 0) {
                apply_shared_to_ls2d(shared, cs.ls_session.curves[0]);
                ok = cs.ls_session.run_async(*parametric_engine, 0);
            }
            break;

        case K::Bif1D_X:
            if (cs.bif_session.diagrams.size() > 1) {
                auto& c = cs.bif_session.diagrams[1];
                apply_shared_to_bif1d(shared, c, 0);
                // Pin the OTHER (Y) axis at fix_y.
                EffectiveSweep swy = effective_sweep_y(shared);
                pin_fixed_param(c.param_values, cs.params, swy, shared.fix_y_value);
                pin_fixed_ic   (c.initial_conditions, cs.vars, swy, shared.fix_y_value);
                pin_fixed_h    (c.h_text, swy, shared.fix_y_value);
                ok = cs.bif_session.run_async(*parametric_engine, 1);
            }
            break;
        case K::Bif1D_Y:
            if (cs.bif_session.diagrams.size() > 2) {
                auto& c = cs.bif_session.diagrams[2];
                apply_shared_to_bif1d(shared, c, 1);
                EffectiveSweep swx = effective_sweep_x(shared);
                pin_fixed_param(c.param_values, cs.params, swx, shared.fix_x_value);
                pin_fixed_ic   (c.initial_conditions, cs.vars, swx, shared.fix_x_value);
                pin_fixed_h    (c.h_text, swx, shared.fix_x_value);
                ok = cs.bif_session.run_async(*parametric_engine, 2);
            }
            break;
        case K::LLE1D_X:
            if (cs.lle_session.curves.size() > 1) {
                auto& c = cs.lle_session.curves[1];
                apply_shared_to_lle1d(shared, cs.lle_session.curves[0], c, 0);
                EffectiveSweep swy = effective_sweep_y(shared);
                pin_fixed_param(c.param_values, cs.params, swy, shared.fix_y_value);
                pin_fixed_ic   (c.initial_conditions, cs.vars, swy, shared.fix_y_value);
                pin_fixed_h    (c.h_text, swy, shared.fix_y_value);
                ok = cs.lle_session.run_async(*parametric_engine, 1);
            }
            break;
        case K::LLE1D_Y:
            if (cs.lle_session.curves.size() > 2) {
                auto& c = cs.lle_session.curves[2];
                apply_shared_to_lle1d(shared, cs.lle_session.curves[0], c, 1);
                EffectiveSweep swx = effective_sweep_x(shared);
                pin_fixed_param(c.param_values, cs.params, swx, shared.fix_x_value);
                pin_fixed_ic   (c.initial_conditions, cs.vars, swx, shared.fix_x_value);
                pin_fixed_h    (c.h_text, swx, shared.fix_x_value);
                ok = cs.lle_session.run_async(*parametric_engine, 2);
            }
            break;
        case K::LS1D_X:
            if (cs.ls_session.curves.size() > 1) {
                auto& c = cs.ls_session.curves[1];
                apply_shared_to_ls1d(shared, cs.ls_session.curves[0], c, 0);
                EffectiveSweep swy = effective_sweep_y(shared);
                pin_fixed_param(c.param_values, cs.params, swy, shared.fix_y_value);
                pin_fixed_ic   (c.initial_conditions, cs.vars, swy, shared.fix_y_value);
                pin_fixed_h    (c.h_text, swy, shared.fix_y_value);
                ok = cs.ls_session.run_async(*parametric_engine, 1);
            }
            break;
        case K::LS1D_Y:
            if (cs.ls_session.curves.size() > 2) {
                auto& c = cs.ls_session.curves[2];
                apply_shared_to_ls1d(shared, cs.ls_session.curves[0], c, 1);
                EffectiveSweep swx = effective_sweep_x(shared);
                pin_fixed_param(c.param_values, cs.params, swx, shared.fix_x_value);
                pin_fixed_ic   (c.initial_conditions, cs.vars, swx, shared.fix_x_value);
                pin_fixed_h    (c.h_text, swx, shared.fix_x_value);
                ok = cs.ls_session.run_async(*parametric_engine, 2);
            }
            break;

        case K::Phase: {
            apply_shared_to_phase(shared, cs.phase_session, cs.vars);
            cs.phase_session.regenerate_krs();
            ok = cs.phase_session.recompute_async();
            break;
        }
        case K::Basins:
            if (cs.basins_session.configs.size() > 0) {
                auto& c = cs.basins_session.configs[0];
                apply_shared_to_basins(shared, c);
                ok = cs.basins_session.run_async(*parametric_engine, 0);
            }
            break;
        }

        if (ok) return true;
        // ok == false — skip and try the next item. The level's sub-session still
        // holds its previous success flag, so keep it from committing the signature.
        switch (it.kind) {
        case K::Bif2D: case K::LLE2D: case K::LS2D:
            cs.sig_l2d.launch_failed = true; break;
        case K::Phase: case K::Basins:
            cs.sig_l3.launch_failed = true; break;
        default:
            cs.sig_l1d.launch_failed = true; break;
        }
    }
    return false;
}

namespace {
// Помощник: убрать из очереди элементы с (kind == k && index == removed),
// для оставшихся того же kind: index > removed → --index.
void cleanup_queue_after_removal(std::deque<ParametricQueueItem>& q,
                                 ParametricQueueItem::Kind k, int removed) {
    for (auto it = q.begin(); it != q.end(); ) {
        if (it->kind == k && it->index == removed) it = q.erase(it);
        else ++it;
    }
    for (auto& it : q)
        if (it.kind == k && it.index > removed) --it.index;
}

// Помощник: у окон того же kind убрать `removed` из members, у оставшихся
// индексов > removed сделать --index. Окно, у которого members опустел
// (был последний diagram/curve, его удалили) — удаляется целиком, чтобы не
// висело пустое окно без данных.
void cleanup_plot_windows_after_removal(std::vector<ParametricPlotWindow>& wins,
                                        ParametricPlotWindow::Kind k, int removed) {
    for (auto& w : wins) {
        if (w.kind != k) continue;
        auto& m = w.members;
        m.erase(std::remove(m.begin(), m.end(), removed), m.end());
        for (auto& idx : m) if (idx > removed) --idx;
    }
    wins.erase(std::remove_if(wins.begin(), wins.end(),
                              [k](const ParametricPlotWindow& w) {
                                  return w.kind == k && w.members.empty();
                              }),
               wins.end());
}
} // namespace


// Общий ход очередей вкладок с одной сессией: снять следующий элемент и запустить его.
// Элемент с устаревшим индексом или отказом run_async (last_error уже выставлен) пропускается.
template <class Session, class Item, class Run>
static bool run_next_queued_with(Session& s, std::deque<Item>& q, Run run) {
    if (s.in_flight) return false;
    if (q.empty()) return false;
    while (!q.empty()) {
        Item it = q.front();
        q.pop_front();
        if (it.index >= 0 && it.index < (int)s.configs.size()) {
            if (run(it.index)) return true;
        }
    }
    return false;
}

template <class Session, class Item>
static bool run_next_queued(Session& s, std::deque<Item>& q, std::unique_ptr<ParametricEngine>& engine) {
    return run_next_queued_with(s, q, [&](int idx) {
        if (!engine) engine = std::make_unique<ParametricEngine>();
        return s.run_async(*engine, idx);
    });
}

bool AppModel::start_next_in_dft1d_queue() {
    return run_next_queued(dft1d_session, dft1d_queue_, parametric_engine);
}

bool AppModel::start_next_in_basins_queue() {
    return run_next_queued(basins_session, basins_queue_, parametric_engine);
}

bool AppModel::start_next_in_order_queue() {
    return run_next_queued(order_session, order_queue_, parametric_engine);
}

bool AppModel::start_next_in_network_queue() {
    return run_next_queued(network_session, network_queue_, parametric_engine);
}

bool AppModel::start_next_in_neural_queue() {
    return run_next_queued_with(neural_session, neural_queue_, [&](int idx) { return run_neural(idx); });
}

bool AppModel::start_next_in_fastsync_queue() {
    if (run_next_queued(fastsync_session, fastsync_queue_, parametric_engine)) return true;
    // История ошибки выбранной точки (щелчок по траектории) — после очереди общих расчётов.
    if (fastsync_session.in_flight || !fastsync_queue_.empty()) return false;
    bool pending = false;
    for (const auto& c : fastsync_session.configs) pending = pending || c.trace_pending;
    return pending && fastsync_session.start_pending_trace(ensure_engine());
}

void AppModel::remove_bifurcation_diagram(int i) {
    bifurcation_session.remove_diagram(i);
    cleanup_queue_after_removal(parametric_queue_, ParametricQueueItem::Kind::Bifurcation, i);
    cleanup_plot_windows_after_removal(parametric_plot_windows, ParametricPlotWindow::Kind::Bifurcation, i);
    parametric_plot_windows_dirty = true;
}

void AppModel::remove_lle_curve(int i) {
    lle_session.remove_curve(i);
    cleanup_queue_after_removal(parametric_queue_, ParametricQueueItem::Kind::LLE, i);
    cleanup_plot_windows_after_removal(parametric_plot_windows, ParametricPlotWindow::Kind::LLE, i);
    parametric_plot_windows_dirty = true;
}

void AppModel::remove_metrics_config(int i) {
    metrics_session.remove_config(i);
    cleanup_queue_after_removal(parametric_queue_, ParametricQueueItem::Kind::Metrics, i);
    cleanup_plot_windows_after_removal(parametric_plot_windows, ParametricPlotWindow::Kind::Metrics, i);
    parametric_plot_windows_dirty = true;
}

void AppModel::remove_ls_curve(int i) {
    ls_session.remove_curve(i);
    cleanup_queue_after_removal(parametric_queue_, ParametricQueueItem::Kind::LS, i);
    cleanup_plot_windows_after_removal(parametric_plot_windows, ParametricPlotWindow::Kind::LS, i);
    parametric_plot_windows_dirty = true;
}

void AppModel::remove_basins_config(int i) {
    basins_session.remove_config(i);
    // Cleanup basins_queue_: drop items pointing at the removed index, shift
    // index > i down by one.
    for (auto it = basins_queue_.begin(); it != basins_queue_.end(); ) {
        if (it->index == i) it = basins_queue_.erase(it);
        else ++it;
    }
    for (auto& it : basins_queue_)
        if (it.index > i) --it.index;
}

void AppModel::remove_fastsync_config(int i) {
    fastsync_session.remove_config(i);
    // Cleanup fastsync_queue_: drop items pointing at the removed index, shift
    // index > i down by one.
    for (auto it = fastsync_queue_.begin(); it != fastsync_queue_.end(); ) {
        if (it->index == i) it = fastsync_queue_.erase(it);
        else ++it;
    }
    for (auto& it : fastsync_queue_)
        if (it.index > i) --it.index;

    // Закреплённые окна графиков: окно удалённого конфига закрывается, индексы
    // остальных сдвигаются (как у окон DFT1D).
    for (auto& w : fastsync_plot_windows) {
        auto& m = w.members;
        m.erase(std::remove(m.begin(), m.end(), i), m.end());
        for (auto& idx : m) if (idx > i) --idx;
    }
    fastsync_plot_windows.erase(std::remove_if(fastsync_plot_windows.begin(), fastsync_plot_windows.end(),
                                               [](const FastSyncPlotWindow& w) { return w.members.empty(); }),
                                fastsync_plot_windows.end());
    fastsync_plot_windows_dirty = true;
}

void AppModel::remove_order_config(int i) {
    order_session.remove_config(i);

    // Окна графиков: выкинуть i из members, сдвинуть большие индексы,
    // выбросить окна, оставшиеся вовсе без членов (как у DFT1D).
    for (auto& w : order_plot_windows) {
        auto& m = w.members;
        m.erase(std::remove(m.begin(), m.end(), i), m.end());
        for (auto& idx : m) if (idx > i) --idx;
    }
    order_plot_windows.erase(std::remove_if(order_plot_windows.begin(), order_plot_windows.end(),
                                            [](const OrderPlotWindow& w) { return w.members.empty(); }),
                             order_plot_windows.end());
    order_plot_windows_dirty = true;
    // Та же чистка очереди, что у Basins/FastSync: выкидываем элементы,
    // указывающие на удалённый конфиг, и сдвигаем те, что были правее.
    for (auto it = order_queue_.begin(); it != order_queue_.end(); ) {
        if (it->index == i) it = order_queue_.erase(it);
        else ++it;
    }
    for (auto& it : order_queue_)
        if (it.index > i) --it.index;
}

void AppModel::remove_network_config(int i) {
    network_session.remove_config(i);
    // Та же чистка очереди, что у Order: выкидываем элементы, указывающие на
    // удалённый конфиг, и сдвигаем те, что были правее.
    for (auto it = network_queue_.begin(); it != network_queue_.end(); ) {
        if (it->index == i) it = network_queue_.erase(it);
        else ++it;
    }
    for (auto& it : network_queue_)
        if (it.index > i) --it.index;
}

void AppModel::remove_neural_config(int i) {
    neural_session.remove_config(i);
    for (auto it = neural_queue_.begin(); it != neural_queue_.end(); ) {
        if (it->index == i) it = neural_queue_.erase(it);
        else ++it;
    }
    for (auto& it : neural_queue_)
        if (it.index > i) --it.index;
}


// ---- Команды UI: запуск на движке, очереди ----

AppModel::AppModel(OcrFn ocr)
    : SystemEditor(std::move(ocr)), library_edit_buffer(std::make_unique<SystemEditor>(ocr_)) {}

AppModel::~AppModel() { cancel_and_wait_all(); }

void AppModel::cancel_and_wait_all() {
    // Signal every worker before waiting for any one of them. Do not tick
    // during shutdown: polling may submit more work from a queue.
    auto visit = [&](auto on_session, auto on_future) {
        auto phase = [&](auto& s) {
            on_session(s);
            on_future(s.recompute_future);
            on_future(s.prewarm_future);
        };
        auto run = [&](auto& s) { on_session(s); on_future(s.run_future); };
        auto sweep = [&](auto& s) { run(s); on_future(s.run_future_2d); };
        auto basins = [&](auto& s) {
            run(s);
            for (auto& slot : s.phase_slots) if (slot) phase(slot->phase);
        };
        phase(phase_session);
        sweep(bifurcation_session);
        sweep(lle_session);
        sweep(ls_session);
        run(metrics_session);
        run(dft1d_session);
        basins(basins_session);
        run(fastsync_session);
        run(order_session);
        on_future(order_session.perf_future);
        on_future(order_session.stab_future);
        on_future(order_session.errt_future);
        run(network_session);
        run(neural_session);
        phase(custom_session.phase_session);
        sweep(custom_session.bif_session);
        sweep(custom_session.lle_session);
        sweep(custom_session.ls_session);
        basins(custom_session.basins_session);
        for (auto& [id, rt] : tree_session.leaves) {
            if (rt.bif) sweep(*rt.bif);
            if (rt.lle) sweep(*rt.lle);
            if (rt.ls) sweep(*rt.ls);
            if (rt.phase) phase(*rt.phase);
            if (rt.basins) basins(*rt.basins);
        }
        on_future(parametric_prewarm_future);
        on_future(ctrl_lib_check_future);
    };
    auto ignore = [](auto&) {};
    visit([](auto& s) { s.request_cancel(); }, ignore);
    visit(ignore, [](auto& f) { if (f.valid()) f.wait(); });
}

std::string TrajTimeEstimator::cost_key(const TrajWork& w) const {
    return std::to_string(std::hash<std::string>{}(w.krs_body)) + ":" + std::to_string(w.amountOfX)
         + (get_nvrtc_fmad() ? ":fm1" : ":fm0");
}

std::string TrajTimeEstimator::calib_path() { return gpu_calibration_path(); }

void TrajTimeEstimator::start_calibration() {
    calib_state_ = 1;
    const bool forget = forget_;
    forget_ = false;
    calib_future_ = std::async(std::launch::async, [this, forget]() -> bool {
        GpuCalibration me;
        if (!gpu_device_info(me.device, me.sm_count, calib_tmp_err_)) return false;
        me.numb_bytes = (int)sizeof(numb);
        std::vector<GpuCalibration> all = read_file();
        double learned = 0.0;   // повторная калибровка не сбрасывает выученную поправку
        for (const GpuCalibration& c : all)
            if (same_card(c, me)) {
                if (!forget) { calib_tmp_ = c; return true; }
                learned = c.kernel_factor;
            }
        if (!gpu_calibrate(calib_tmp_, calib_tmp_err_)) return false;
        if (learned > 0.0) calib_tmp_.kernel_factor = learned;
        all.erase(std::remove_if(all.begin(), all.end(),
                                 [&](const GpuCalibration& c) { return same_card(c, calib_tmp_); }),
                  all.end());
        all.push_back(calib_tmp_);
        write_file(all);
        return true;
    });
}

void TrajTimeEstimator::start_cost(const std::string& key, const std::string& body, int n) {
    cost_key_tmp_ = key;
    cost_future_ = std::async(std::launch::async, [this, body, n]() -> bool {
        return krs_step_cost(body, n, cost_tmp_, cost_tmp_err_);
    });
}

ParametricEngine& AppModel::ensure_engine() {
    if (!parametric_engine) parametric_engine = std::make_unique<ParametricEngine>();
    return *parametric_engine;
}

bool AppModel::run_bifurcation(int idx)  { return bifurcation_session.run_async(ensure_engine(), idx); }
bool AppModel::run_lle(int idx)          { return lle_session.run_async(ensure_engine(), idx); }
bool AppModel::run_ls(int idx)           { return ls_session.run_async(ensure_engine(), idx); }
bool AppModel::run_metrics(int idx)      { return metrics_session.run_async(ensure_engine(), idx); }
bool AppModel::run_dft1d(int idx)        { return dft1d_session.run_async(ensure_engine(), idx); }
bool AppModel::run_basins(int idx)       { return basins_session.run_async(ensure_engine(), idx); }
bool AppModel::recluster_basins(int idx) { return basins_session.run_recluster_async(ensure_engine(), idx); }
bool AppModel::run_fastsync(int idx)     { return fastsync_session.run_async(ensure_engine(), idx); }
bool AppModel::run_order(int idx)        { return order_session.run_async(ensure_engine(), idx); }
bool AppModel::run_network(int idx)      { return network_session.run_async(ensure_engine(), idx); }
std::string AppModel::neural_result_settings_key(int idx) const {
    if (idx < 0 || idx >= (int)neural_session.configs.size()) return {};
    const auto& s = neural_session;
    return neural_settings_key(s.configs[(size_t)idx]) + prewarm_session_id(s.sys, s.vars, s.custom_schemes)
         + (get_nvrtc_fmad() ? ":fm1" : ":fm0") + (get_nvrtc_rdc() ? ":rdc1" : ":rdc0");
}
bool AppModel::run_neural(int idx, bool resume) {
    if (idx < 0 || idx >= (int)neural_session.configs.size() || neural_session.in_flight) return false;
    return neural_session.run_async(ensure_engine(), idx, resume, neural_result_settings_key(idx));
}

namespace {
// Портреты бассейнов считаются в слотах phase_slots, а не под in_flight самой карты.
bool basins_portraits_in_flight(const BasinsAnalysisSession& s) {
    for (const auto& sl : s.phase_slots)
        if (sl && sl->phase.in_flight) return true;
    return false;
}
}

bool AppModel::any_gpu_job_in_flight(bool include_phase) const {
    if ((include_phase && phase_session.in_flight) || bifurcation_session.in_flight || lle_session.in_flight ||
        ls_session.in_flight || metrics_session.in_flight || dft1d_session.in_flight ||
        basins_session.in_flight || fastsync_session.in_flight || order_session.in_flight ||
        network_session.in_flight || neural_session.in_flight ||
        custom_session.any_in_flight() || tree_session.any_in_flight())
        return true;
    if (basins_portraits_in_flight(basins_session) || basins_portraits_in_flight(custom_session.basins_session))
        return true;
    for (const auto& [id, rt] : tree_session.leaves)
        if (rt.basins && basins_portraits_in_flight(*rt.basins)) return true;
    return false;
}

void AppModel::reset_engine() {
    // A job still running holds the engine by reference: stop it before the reset.
    cancel_and_wait_all();
    if (parametric_prewarm_future.valid()) parametric_prewarm_future.wait();
    parametric_engine.reset();
}

void AppModel::enqueue_parametric(ParametricQueueItem item) { parametric_queue_.push_back(item); }
void AppModel::enqueue_dft1d(int idx)    { dft1d_queue_.push_back({idx}); }
void AppModel::enqueue_basins(int idx)   { basins_queue_.push_back({idx}); }
void AppModel::enqueue_fastsync(int idx) { fastsync_queue_.push_back({idx}); }
void AppModel::enqueue_order(int idx)    { order_queue_.push_back({idx}); }
void AppModel::enqueue_network(int idx)  { network_queue_.push_back({idx}); }
void AppModel::enqueue_neural(int idx)   { neural_queue_.push_back({idx}); }
void AppModel::enqueue_custom(CustomQueueItem item) { custom_queue_.push_back(item); }

void AppModel::enqueue_custom_level_2d() { custom_session.enqueue_level_2d(custom_queue_); }
void AppModel::enqueue_custom_level_1d() { custom_session.enqueue_level_1d(custom_queue_); }
void AppModel::enqueue_custom_level_3()  { custom_session.enqueue_level_3(custom_queue_); }
void AppModel::enqueue_custom_level_1d_partial(bool x_slices, bool y_slices) {
    custom_session.enqueue_level_1d_partial(custom_queue_, x_slices, y_slices);
}

void AppModel::clear_neural_queue() { neural_queue_.clear(); }
void AppModel::clear_custom_queue() { custom_queue_.clear(); }

void AppModel::clear_all_queues() {
    // Custom items left in the queue will not run: its pending levels must not commit.
    if (!custom_queue_.empty()) custom_session.invalidate_signatures();
    custom_session.hold_auto_recompute();
    parametric_queue_.clear();
    dft1d_queue_.clear();
    basins_queue_.clear();
    fastsync_queue_.clear();
    order_queue_.clear();
    network_queue_.clear();
    neural_queue_.clear();
    custom_queue_.clear();
    tree_queue_.clear();
}

void AppModel::enqueue_tree(const std::vector<int>& leaf_ids) {
    for (int id : leaf_ids)
        if (std::find(tree_queue_.begin(), tree_queue_.end(), id) == tree_queue_.end())
            tree_queue_.push_back(id);
}

void AppModel::clear_tree_queue() { tree_queue_.clear(); }

bool AppModel::remove_tree_node(int id) {
    if (!tree_session.remove_node(id)) return false;
    // Из очереди уходят листья, которых больше нет.
    tree_queue_.erase(std::remove_if(tree_queue_.begin(), tree_queue_.end(),
                                     [&](int q) { return tree_session.tree.find(q) == nullptr; }),
                      tree_queue_.end());
    return true;
}

bool AppModel::recluster_tree_basins(int leaf_id) {
    auto it = tree_session.leaves.find(leaf_id);
    if (it == tree_session.leaves.end() || !it->second.basins || tree_session.any_in_flight()) return false;
    return it->second.basins->run_recluster_async(ensure_engine(), 0);
}

bool AppModel::start_next_in_tree_queue() {
    if (tree_session.any_in_flight()) return false;
    while (!tree_queue_.empty()) {
        const int id = tree_queue_.front();
        tree_queue_.pop_front();
        // Узел удалён или выключен после постановки в очередь — пропуск.
        if (!tree_session.tree.find(id) || !tree_session.tree.is_active(id)) continue;
        if (tree_session.start_leaf(id, ensure_engine())) return true;
    }
    return false;
}
