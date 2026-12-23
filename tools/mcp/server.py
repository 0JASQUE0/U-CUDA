"""U-CUDA research tools. STDIO only. Each desktop process owns its calculations."""
import argparse
import time
from typing import Any, Literal

from mcp.server.fastmcp import FastMCP, Image
from mcp.types import ToolAnnotations
from pydantic import StrictBool
import pywintypes

from live import Client, instances


Native = Literal["bifurcation", "basins", "lle", "ls", "metrics", "dft", "fastsync", "network", "neural"]
Tab = Literal["Library", "Analysis", "Parametric", "Dft1D", "Basins", "FastSync", "Custom",
              "Settings", "Order", "Network", "Neural", "Tree"]
UiAction = Literal["click", "double_click", "hover", "scroll", "drag", "key", "text", "replace"]
Precision = Literal["float", "double", "quad_mixed", "quad_full", "octuple_mixed", "octuple_full"]
Analysis = Literal["trajectory", "phase", "bifurcation_1d", "bifurcation_2d", "basins",
                   "lle_1d", "lle_2d", "ls_1d", "ls_2d", "lyapclass_1d", "lyapclass_2d",
                   "dft", "metrics", "order", "performance", "stability", "fastsync",
                   "network", "neural", "rqa"]
Model = Literal["decay", "duffing", "logistic", "lorenz", "custom", "current"]
Style = Literal["auto", "line", "scatter", "map", "classes", "aux", "third"]
READ = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
CREATE = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False)
MODIFY = ToolAnnotations(readOnlyHint=False, destructiveHint=True, openWorldHint=False)


def checked(fields, **fixed):
    if fields and fields.keys() & {"method", "revision", "mode", "modes", "model", "id",
                                   "instance", "command", "confirmed", "self"}:
        raise ValueError("Use the named arguments for system, method, mode and revision")
    return {**fixed, **(fields or {})}


def mode_list(modes):
    if not 1 <= len(modes) <= 6 or len(modes) != len(set(modes)):
        raise ValueError("Select one to six distinct modes")
    return ",".join(modes)


def basin_counts(job):
    if job["state"] == "done" and job["mode"] == "compare" and job["method"] == "basins":
        comparable = job["rows"] - job["ambiguous"]
        same = comparable - job["changed"]
        if min(job["ambiguous"], job["changed"], same) < 0:
            raise ValueError("Inconsistent basin class totals")
        job["basin_cells"] = {"same": same, "different": job["changed"],
                              "undetermined": job["ambiguous"], "comparable": comparable}
    return job


def source_changes(reply):
    """Compare the original tab's saved fields only, excluding session selection."""
    if reply.get("status") != "available":
        return reply
    result = {k: reply[k] for k in ("id", "method", "source_index")}
    key = {"bifurcation": "diagrams", "lle": "curves", "ls": "curves"}.get(reply["method"], "configs")
    snapshots = [reply[side].get(key) for side in ("before", "after")]
    if not all(isinstance(s, list) and len(s) == 1 and isinstance(s[0], dict) for s in snapshots):
        return dict(result, status="unknown", reason="Incompatible configuration snapshots")
    changes = []
    missing = object()

    def compare(before, after, path):
        if isinstance(before, dict) and isinstance(after, dict):
            for name in sorted(before.keys() | after.keys()):
                suffix = name.replace("~", "~0").replace("/", "~1")
                compare(before.get(name, missing), after.get(name, missing), path + "/" + suffix)
        elif isinstance(before, list) and isinstance(after, list):
            for i in range(max(len(before), len(after))):
                compare(before[i] if i < len(before) else missing,
                        after[i] if i < len(after) else missing, f"{path}/{i}")
        elif type(before) is not type(after) or before != after:
            change = {"field": path, "before": None if before is missing else before,
                      "after": None if after is missing else after}
            if before is missing or after is missing:
                change["operation"] = "added" if before is missing else "removed"
            changes.append(change)

    compare(snapshots[0][0], snapshots[1][0], "")
    return dict(result, status="changed" if changes else "unchanged", changes=changes)


def build_server(client):
    server = FastMCP("U-CUDA", log_level="WARNING", instructions=(
        "Use list_instances to find the user's existing U-CUDA window and reuse its instance ID. "
        "If the target is unclear, ask which window to use. If unavailable, ask the user to "
        "enable MCP in the intended window with Ctrl+Shift+M. Never open a new window unless "
        "the user explicitly requests one. Use native_run on copies. "
        "Use ui_open, ui_inspect and ui_action to operate any tab directly. UI actions affect the "
        "current session. Use native_edit only for approved edits. Keep decimal parameters as strings. "
        "Poll by job ID. Use result_image for calculated plots and maps without screenshots. "
        "Export before closing the window. Never retry a timed-out run blindly."
    ))

    @server.tool(annotations=READ)
    def list_instances() -> dict[str, Any]:
        """Find existing MCP-enabled windows of the configured executable. Start here to choose a window."""
        windows = []
        for instance in instances():
            try:
                windows.append(client.request(instance, "state"))
            except (OSError, RuntimeError, ValueError, pywintypes.error):
                continue  # Different build, closed or inaccessible window.
        return {"windows": windows}

    @server.tool(annotations=CREATE)
    def launch_instance(system: str | None = None,
                        native_precision: Literal["double", "quad", "octuple"] = "double",
                        user_requested_new_window: StrictBool = False) -> dict[str, Any]:
        """Open a separate U-CUDA window with fresh templates (e.g. Lorenz, Rossler).
        Set user_requested_new_window=true only if the user explicitly requested a new window.
        Never use this as a fallback for an empty list_instances, a busy window or an error.
        Experimental quad/octuple affect supported stock GPU trajectories only.
        They retain double input and statistics. For full precision use native_run with precision or tl_run."""
        if not user_requested_new_window:
            raise ValueError("A separate window requires an explicit user request. Use list_instances "
                             "or ask the user to enable MCP with Ctrl+Shift+M in the intended window.")
        return client.launch(system, native_precision)

    @server.tool(annotations=READ)
    def state(instance: str) -> dict[str, Any]:
        """Get the selected system, tab, visible tabs, available systems, GPU status and TL job list."""
        return client.request(instance, "state")

    @server.tool(annotations=CREATE)
    def select_system(instance: str, system: str) -> dict[str, Any]:
        """Select a system listed by state in an isolated window. Shared windows refuse this operation."""
        return client.request(instance, "select_system", system=system)

    @server.tool(annotations=CREATE)
    def ui_open(instance: str, tab: Tab, panel: str | None = None,
                layout: Literal["tabs", "columns", "rows", "grid"] | None = None,
                confirmed: bool = False) -> dict[str, Any]:
        """Show any visible desktop tab, including Settings, Order, Tree and Custom.
        Analysis is Phase analysis. See state.tabs. Optional panel is the exact window name
        from ui_inspect, e.g. Network Graph. Layout arranges plots on the tab; in a shared
        window only request a layout with user approval and confirmed=true."""
        args = {"tab": tab}
        if panel:
            args["panel"] = panel
        if layout:
            args.update(layout=str(("tabs", "columns", "rows", "grid").index(layout)),
                        confirmed="1" if confirmed else "0")
        return client.request(instance, "ui_open", **args)

    @server.tool(annotations=READ)
    def ui_inspect(instance: str) -> dict[str, Any]:
        """Read windows, visible widget labels and indices, active input and single-use UI revision.
        Rectangles are [left,top,right,bottom] in ImGui pixels. Match item.window to windows[].id.
        Use result_image for calculated plots, screenshot for unlabeled canvas controls. If item_support=false
        use screenshot coordinates. Reinspect after each action."""
        return client.request(instance, "ui_inspect")

    @server.tool(annotations=MODIFY)
    def ui_action(instance: str, revision: str, action: UiAction, index: int | None = None,
                  x: int | None = None, y: int | None = None,
                  to_x: int | None = None, to_y: int | None = None,
                  button: Literal["left", "right", "middle"] = "left", dx: int = 0, dy: int = 0,
                  modifier: Literal["ctrl", "shift", "alt", "ctrl_shift"] | None = None,
                  key: str | None = None, text: str | None = None, confirmed: bool = False) -> dict[str, Any]:
        """Interact inside the selected U-CUDA window, without moving the system cursor.
        Use a fresh ui_inspect revision. Pointer actions take index OR x,y. Drag to to_x,to_y.
        Scroll in wheel ticks (positive dy up). To edit, click a field, reinspect, then replace
        its contents or insert text. Keys: enter,escape,tab,space,up,down,left,right,home,end,
        backspace,delete,page_up,page_down,a,r,z. Use modifier for shortcuts and pointer gestures.
        Verify the effect with ui_inspect or screenshot.
        Like manual input this can change or delete data. Use confirmed=true only with user
        approval in a shared window. Avoid OS file dialogs. Never replay a timed-out action."""
        args = dict(revision=revision, action=action, confirmed="1" if confirmed else "0")
        if modifier:
            if action in ("replace", "text"):
                raise ValueError("Text input cannot use a modifier")
            args["modifier"] = modifier
        pointer = action not in ("text", "replace", "key")
        if pointer:
            if index is not None and x is None and y is None:
                args["index"] = str(index)
            elif index is None and x is not None and y is not None:
                args.update(x=str(x), y=str(y))
            else:
                raise ValueError("Provide either an item index or both x and y")
            args["button"] = button
        elif any(v is not None for v in (index, x, y)):
            raise ValueError("Keyboard and text actions use the current focus")
        if action == "drag":
            if to_x is None or to_y is None:
                raise ValueError("Specify the drag endpoint")
            args.update(to_x=str(to_x), to_y=str(to_y))
        if action == "scroll":
            args.update(dx=str(dx), dy=str(dy))
        if action == "key":
            args["key"] = key or ""
        if action in ("text", "replace"):
            args["text"] = text or ""
        return client.request(instance, "ui_action", **args)

    @server.tool(annotations=CREATE)
    def screenshot(instance: str) -> dict[str, Any]:
        """Save the entire U-CUDA window as PNG. For results alone use result_image."""
        return client.screenshot(instance)

    @server.tool(annotations=CREATE)
    def result_image(instance: str, id: str | None = None, method: Native | None = None,
                     view: Literal["auto", "value", "classes", "aux", "third"] = "auto") -> Image:
        """Return a PNG plot or map directly from computed data, without screenshots or reruns.
        Supply either a completed native_run, tl_run or tl_compare id, OR a native method
        for the last result in the active configuration on the open tab (including manual runs).
        Native results create a fresh CSV export. TL view selects a column, e.g. classes for
        basin labels or value for the final coordinate. No need to call tl_view first."""
        return Image(data=client.result_image(instance, id, method, view), format="png")

    @server.tool(annotations=CREATE)
    def native_open(instance: str, method: Native) -> dict[str, Any]:
        """Show this analysis in the selected window, then call native_inspect."""
        return client.request(instance, "native_open", method=method)

    @server.tool(annotations=READ)
    def native_inspect(instance: str, method: Native) -> dict[str, Any]:
        """Return active settings, variables, parameters and a revision for native_run or native_edit.
        A new inspection or a manual change invalidates the previous revision."""
        return client.request(instance, "native_inspect", method=method)

    @server.tool(annotations=CREATE)
    def native_run(instance: str, method: Native, revision: str,
                   settings: dict[str, str] | None = None) -> dict[str, Any]:
        """Run a new copy of the inspected stock task and show its chart. Poll native_status by id.
        String overrides: n,h,t_max,transient,max_value,precision (float/double/Quad/Octuple),
        scheme (built-in or registered local scheme name), adaptive (0/1), rtol,atol,h0,hmin,hmax,
        raw_nodes (0/1) in analyses with step control, FastSync window,iterations,
        p.NAME, x.NAME. Where applicable: dimension (1/2), lo,hi,lo2,hi2, param,param2,
        variable,axis_x,axis_y (indices from 0), eps,nt,eps_dbscan,n_freq,freq_lo,freq_hi.
        Network: coupling,spread,ic_seed,normalize,pre_scaller. Supply topology to rebuild:
        ring,chain,star,grid,king,all_to_all,small_world; n,k,width,height,directed,periodic,seed,rewire.
        Neural: coupling,pre_scaller,seed,observed; n,degree for a single fixed-degree population.
        Example Network settings {"topology":"ring","n":"16","k":"1","scheme":"RK4","coupling":"0.1"}."""
        return client.request(instance, "native_run", **checked(settings, method=method, revision=revision))

    @server.tool(annotations=MODIFY)
    def native_edit(instance: str, method: Native, revision: str, confirmed: bool,
                    settings: dict[str, str]) -> dict[str, Any]:
        """Edit the active task in place without running it. Only with explicit user approval.
        Accepts native_run override keys. Previous plot remains from the previous calculation."""
        if not confirmed or not settings:
            raise ValueError("Confirm in-place editing and specify settings")
        return client.request(instance, "native_edit", confirmed="1",
                              **checked(settings, method=method, revision=revision))

    @server.tool(annotations=READ)
    def native_status(instance: str, id: str) -> dict[str, Any]:
        """Read a stock run's progress, state, message and directory with run.json."""
        return client.request(instance, "native_status", id=id)

    @server.tool(annotations=READ)
    def native_changes(instance: str, id: str) -> dict[str, Any]:
        """Check the original stock configuration since native_run copied it. Returns changed,
        unchanged or unknown, independent of overrides on the copy. Does not invalidate revision."""
        return source_changes(client.request(instance, "native_changes", id=id))

    @server.tool(annotations=MODIFY)
    def native_cancel(instance: str, id: str) -> dict[str, Any]:
        """Request cancellation of one active MCP-created stock run."""
        return client.request(instance, "native_cancel", id=id)

    @server.tool(annotations=CREATE)
    def native_export(instance: str, id: str) -> dict[str, Any]:
        """Export a completed stock run to a new directory and return paths of all CSV files."""
        return client.request(instance, "native_export", id=id)

    @server.tool(annotations=CREATE)
    def tl_run(instance: str, method: Analysis, modes: list[Precision], model: Model | None = None,
               settings: dict[str, str] | None = None) -> dict[str, Any]:
        """Queue one to six background precision runs. Returns ids for tl_status.
        Omit model for method defaults. current imports the selected compatible system.
        Use decimal strings for n,steps,transient,h,x0,y0,z0,p,lo,hi,lo2,hi2,eps,interval,coupling.
        scheme is rk4, midpoint, euler, map or symplectic. custom uses rhs_x[,rhs_y,rhs_z]:
        arithmetic expressions in x,y,z,t,p with integer powers. No executable code."""
        args = checked(settings, method=method, modes=mode_list(modes))
        if model is not None:
            args["model"] = model
        return client.request(instance, "tl_run", **args)

    @server.tool(annotations=READ)
    def tl_status(instance: str, id: str | None = None) -> dict[str, Any]:
        """List research jobs or get one status. For completed Duffing comparisons
        basin_cells gives same, different and undetermined counts for the whole grid."""
        if id is None:
            return {"jobs": [basin_counts(job) for job in client.request(instance, "tl_status")["jobs"]]}
        return basin_counts(client.request(instance, "tl_status", id=id))

    @server.tool(annotations=READ)
    def tl_inspect(instance: str, id: str) -> dict[str, Any]:
        """Read a completed TL job's exact decimal input and revision for tl_repeat.
        Select an original calculation ID from tl_status."""
        return client.inspect(instance, id)

    @server.tool(annotations=CREATE)
    def tl_repeat(instance: str, id: str, revision: str, modes: list[Precision]) -> dict[str, Any]:
        """Repeat an inspected TL run with only its modes changed.
        For Duffing use double, quad_full, octuple_full. Returns IDs by mode for tl_compare.
        Does not translate a native DBSCAN map into a Duffing well classifier."""
        return client.repeat(instance, id, revision, mode_list(modes))

    @server.tool(annotations=CREATE)
    def tl_compare(instance: str, left: str, right: str) -> dict[str, Any]:
        """Queue a comparison of two compatible completed research runs in the same window."""
        return client.request(instance, "tl_compare", left=left, right=right)

    @server.tool(annotations=MODIFY)
    def tl_cancel(instance: str, id: str) -> dict[str, Any]:
        """Cancel only this research job in this window."""
        return client.request(instance, "tl_cancel", id=id)

    @server.tool(annotations=CREATE)
    def tl_view(instance: str, id: str, view: Style = "auto",
                bounds: dict[str, str] | None = None) -> dict[str, Any]:
        """Select background TL data. When view_ready, csv gives the full result path.
        Poll tl_status by ID while loading. This opens no window and leaves screenshots unchanged.
        Legacy view and bounds are validated only. Bounds require xmin,xmax,ymin,ymax.
        Use result_image(instance, id) for an inline plot or map."""
        if bounds is not None and bounds.keys() != {"xmin", "xmax", "ymin", "ymax"}:
            raise ValueError("Provide all four plot limits")
        status = client.request(instance, "tl_view", id=id, view=view, **(bounds or {}))
        deadline = time.monotonic() + 5
        while status["state"] == "done" and not status.get("view_ready"):
            if not status.get("selected") or status.get("load_error") or time.monotonic() >= deadline:
                break
            time.sleep(.04)
            status = client.request(instance, "tl_status", id=id)
        return status

    @server.tool(annotations=CREATE)
    def tl_export(instance: str, id: str) -> dict[str, Any]:
        """Return local paths for this completed research run's CSV, settings and metadata."""
        return client.request(instance, "tl_export", id=id)

    @server.tool(annotations=READ)
    def tl_samples(instance: str, id: str, start: int = 0, count: int = 10) -> dict[str, Any]:
        """Read 1..100 CSV rows from a completed TL run, preserving every digit as text.
        start is a zero-based data row. next gives the following page offset or null."""
        return client.samples(instance, id, start, count)

    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True, help="Path to the U-CUDA.exe to launch or control")
    build_server(Client(parser.parse_args().exe)).run(transport="stdio")
