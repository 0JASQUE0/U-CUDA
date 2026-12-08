#pragma once
// Вкладка FastSync: настройки и график.
#include "gui_common.h"

namespace ucuda::ui_detail {
void draw_fastsync_controls(AppModel& model, SystemLibrary& lib);


// Окна графиков Fast Synchro (AppModel::fastsync_plot_windows), как в Parametric.
void draw_fastsync_plot_windows(AppModel& model, const GuiCallbacks& cb);
}
