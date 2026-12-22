"""Run with U_CUDA_TEST_EXE set for the Windows GUI / stdio integration tests."""
import asyncio
import base64
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import sys
import time
import unittest
from unittest.mock import call, patch

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.server.fastmcp.exceptions import ToolError
import win32con
import win32gui
import win32process

from live import Client, instances, wire, save_png
from server import basin_counts, build_server, checked, source_changes


EXE = os.environ.get("U_CUDA_TEST_EXE")


class ProtocolTests(unittest.TestCase):
    def test_selected_executable_must_be_an_absolute_file(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            exe = Path(folder) / "U-CUDA.exe"
            exe.mkdir()
            with self.assertRaises(ValueError):
                Client(exe)
            exe.rmdir()
            exe.touch()
            with self.assertRaises(ValueError):
                Client(exe.relative_to(Path.cwd()))
            self.assertEqual(Client(exe).exe, exe.resolve())

    def test_launch_requires_explicit_new_window_request(self):
        client = Client.__new__(Client)
        server = build_server(client)
        with patch.object(client, "launch", return_value={"instance": "2-3"}) as launch:
            for args in ({}, {"system": "Lorenz"}, {"user_requested_new_window": False},
                         {"user_requested_new_window": "yes"}):
                with self.subTest(args=args), self.assertRaises(ToolError):
                    asyncio.run(server.call_tool("launch_instance", args))
            launch.assert_not_called()
            asyncio.run(server.call_tool("launch_instance", dict(
                user_requested_new_window=True, system="Lorenz", native_precision="quad")))
            launch.assert_called_once_with("Lorenz", "quad")

    def test_native_edit_forwards_explicit_confirmation(self):
        client = Client.__new__(Client)
        server = build_server(client)
        args = dict(instance="2-3", method="lle", revision="v", settings={"n": "8"})
        with patch.object(client, "request", return_value={"edited": 0}) as request:
            with self.assertRaises(ToolError):
                asyncio.run(server.call_tool("native_edit", dict(args, confirmed=False)))
            request.assert_not_called()
            asyncio.run(server.call_tool("native_edit", dict(args, confirmed=True)))
            request.assert_called_once_with("2-3", "native_edit", method="lle", revision="v",
                                            n="8", confirmed="1")

    def test_ui_targets(self):
        client = Client.__new__(Client)
        server = build_server(client)
        with patch.object(client, "request", return_value={"delivered": True}) as request:
            for args in (dict(action="click"), dict(action="click", index=1, x=5, y=8),
                         dict(action="drag", index=2, to_x=4), dict(action="key", key="enter", x=1)):
                with self.assertRaises(ToolError):
                    asyncio.run(server.call_tool("ui_action", dict(instance="2-3", revision="v", **args)))
            request.assert_not_called()
            asyncio.run(server.call_tool("ui_action", dict(instance="2-3", revision="v", action="drag",
                                                          index=0, to_x=90, to_y=80, button="right")))
            request.assert_called_once_with("2-3", "ui_action", revision="v", action="drag",
                                            confirmed="0", index="0", to_x="90", to_y="80", button="right")

    def test_tl_view_returns_csv_after_background_load(self):
        client = Client.__new__(Client)
        pending = dict(id="1-2-3", state="done", selected=True, view_ready=False, headless=True,
                       view_note="No window opens.")
        ready = dict(pending, view_ready=True, csv="result.csv")
        bounds = dict(xmin="-1", xmax="1", ymin="-2", ymax="2")
        args = dict(instance="2-3", id=pending["id"], view="line", bounds=bounds)
        with patch.object(client, "request", side_effect=[pending, ready]) as request:
            _, result = asyncio.run(build_server(client).call_tool("tl_view", args))
        self.assertEqual(result, ready)
        self.assertEqual(request.call_args_list, [
            call("2-3", "tl_view", id="1-2-3", view="line", **bounds),
            call("2-3", "tl_status", id="1-2-3")])

    def test_native_source_changes(self):
        reply = dict(id="job", method="lle", source_index=1, status="available",
                     before={"curves": [{"h": "0.01", "params": {"a": "2"}}], "active_curve_index": 1},
                     after={"curves": [{"h": "0.01", "params": {"a": "3"}}], "active_curve_index": 2})
        self.assertEqual(source_changes(reply)["changes"],
                         [{"field": "/params/a", "before": "2", "after": "3"}])
        reply["after"]["curves"][0]["params"]["a"] = "2"
        self.assertEqual(source_changes(reply)["status"], "unchanged")
        reply["after"]["curves"].clear()
        self.assertEqual(source_changes(reply)["status"], "unknown")
        unknown = dict(id="job", status="unknown", reason="closed")
        self.assertEqual(source_changes(unknown), unknown)

    def test_last_page(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            (path / "result.csv").write_bytes(b"x\n" + b"0\n" * 1048575 + b"1\n")
            with patch.object(Client, "_artifacts", return_value=path):
                client = Client.__new__(Client)
                page = client.samples("window", "job", 1048574, 1)
                self.assertEqual(page["next"], 1048575)
                last = client.samples("window", "job", page["next"], 1)
                self.assertEqual(last["rows"], [["1"]])
                self.assertIsNone(last["next"])
                with self.assertRaises(ValueError):
                    client.samples("window", "job", 1048576, 1)

    def test_comparison_classes(self):
        diff = basin_counts(dict(state="done", mode="compare", method="basins",
                                 rows=12, changed=3, ambiguous=5))
        self.assertEqual(diff["basin_cells"],
                         {"same": 4, "different": 3, "undetermined": 5, "comparable": 7})
        with self.assertRaises(ValueError):
            basin_counts(dict(state="done", mode="compare", method="basins",
                              rows=12, changed=8, ambiguous=5))

    def test_replay_rejects_mismatched_metadata(self):
        with tempfile.TemporaryDirectory() as d:
            job = Path(d)
            settings = dict(method="basins", model="duffing", mode="double", scheme="rk4",
                            n="5", steps="20", interval="1", transient="0", h="0.05",
                            x0="1", y0="1", z0="1", p="0.2", lo="-1", hi="1", lo2="-1",
                            hi2="1", eps="1e-6", coupling="0.1")
            text = "".join(f"{key}={value}\n" for key, value in settings.items()).replace("x0=1", "x0= 1 ")
            (job / "job.txt").write_text(text, encoding="utf-8")
            (job / "meta.json").write_text(json.dumps(dict(config=settings, complete=True, rows=25)))
            client = Client.__new__(Client)
            status = dict(id="1-2-3", state="done", mode="double", method="basins", rows=25, directory=d)
            with patch.object(client, "_artifacts", return_value=job), \
                    patch.object(client, "request", return_value=status) as request:
                inspect = client.inspect("2-3", "1-2-3")
                (job / "job.txt").write_text(text.replace("steps=20", "steps=99"), encoding="utf-8")
                with self.assertRaises(ValueError):
                    client.repeat("2-3", "1-2-3", inspect["revision"], "quad_full")
                self.assertTrue(all(call.args[1] == "tl_status" for call in request.call_args_list))

    def test_wire(self):
        self.assertEqual(wire("run", {"x.α": "1.0000000000000000001"}).decode(),
                         "run\nx.α=1.0000000000000000001")
        for action, fields in [("run\nedit", {}), ("a", {"x": "1\ny=2"}),
                               ("a", {"x": "\0"}), ("a", {"x=y": "z"}),
                               ("a", {"t": 1.0}), ("a", {"t": "0"*4096}),
                               ("a", {str(i): "0"*3000 for i in range(24)})]:
            with self.assertRaises(ValueError):
                wire(action, fields)
        for key in ["id", "instance", "revision", "model", "mode", "method", "command", "confirmed", "self"]:
            with self.assertRaises(ValueError):
                checked({key: "x"}, revision="real")

    def test_export_rejects_bad_frame_and_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            raw = Path(d) / "in"
            png = Path(d) / "out"
            raw.write_bytes(bytes(16))
            with self.assertRaises(ValueError):
                save_png(raw, png, 2, 3)
            save_png(raw, png, 2, 2)
            with self.assertRaises(FileExistsError):
                save_png(raw, png, 2, 2)


def cleanup(client):
    def close(hwnd, _):
        pid = win32process.GetWindowThreadProcessId(hwnd)[1]
        if (pid in client.children and client.children[pid].poll() is None
                and win32gui.GetClassName(hwnd) == "GLFW30"):
            win32gui.PostMessage(hwnd, win32con.WM_CLOSE, 0, 0)
    win32gui.EnumWindows(close, None)
    for child in client.children.values():
        code = child.wait(timeout=30)
        if code:
            raise RuntimeError(f"U-CUDA exited with code {code}")


@unittest.skipUnless(EXE, "Set U_CUDA_TEST_EXE to run with a packaged Windows U-CUDA and a GPU")
class WindowTests(unittest.TestCase):
    def setUp(self):
        old = os.environ.get("U_CUDA_MCP_SMOKE")
        os.environ["U_CUDA_MCP_SMOKE"] = "1"
        if old is None:
            self.addCleanup(os.environ.pop, "U_CUDA_MCP_SMOKE")
        else:
            self.addCleanup(os.environ.__setitem__, "U_CUDA_MCP_SMOKE", old)
        self.client = Client(EXE)
        self.addCleanup(cleanup, self.client)

    def assert_result_png(self, content):
        images = [item for item in content if item.type == "image"]
        self.assertEqual(len(images), 1)
        self.assertEqual(images[0].mimeType, "image/png")
        png = base64.b64decode(images[0].data, validate=True)
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertEqual(png[-8:-4], b"IEND")

    def test_stdio_and_isolation(self):
        with self.assertRaises(ValueError):
            self.client.launch("../Lorenz")
        one = self.client.launch("Lorenz")
        two = self.client.launch("Rossler", "quad")
        self.assertTrue(one["isolated"] and two["isolated"])
        self.assertEqual((one["system"], two["system"], two["native_precision"]),
                         ("Lorenz", "Rossler", "quad"))
        self.assertNotEqual(one["output"], two["output"])
        asyncio.run(self.sdk_test(one["instance"], two["instance"]))

    def test_shared_window_preserves_precision_root(self):
        # A separate library makes this a shared window. Keep settings, library and
        # checkpoints in a temporary profile so the test never opens the user's data.
        with tempfile.TemporaryDirectory() as folder:
            profile = Path(folder)
            (profile / "library").mkdir()
            library = shutil.copytree(self.client.exe.parent / "library_template", profile / "shared")
            env = dict(os.environ, U_CUDA_MCP_PROFILE=folder, U_CUDA_LIBRARY=str(library),
                       U_CUDA_MCP_OUTPUT=folder, UCUDA_TRAJECTORY_PRECISION="double")
            child = subprocess.Popen([self.client.exe, "--mcp"], env=env, cwd=folder,
                                     creationflags=subprocess.CREATE_NO_WINDOW)
            self.client.children[child.pid] = child
            try:
                deadline = time.monotonic() + 40
                while time.monotonic() < deadline and child.poll() is None:
                    instance = next((i for i in instances() if i.startswith(f"{child.pid}-")), None)
                    if instance:
                        break
                    time.sleep(.1)
                else:
                    self.fail("Shared test window did not start")
                self.assertFalse(self.client.request(instance, "state")["isolated"])
                job, = self.client.request(instance, "tl_run", method="trajectory", mode="double", steps="64")["ids"]
                status = self.client.request(instance, "tl_status", id=job)
                self.assertEqual(Path(status["directory"]), profile / "Precision" / job)
            finally:
                cleanup(self.client)
                self.client.children.pop(child.pid)

    async def sdk_test(self, first, second):
        params = StdioServerParameters(command=sys.executable, args=[
            "-B", "-X", "utf8", str(Path(__file__).with_name("server.py")), "--exe", EXE])
        async with stdio_client(params) as (r, w):
            async with ClientSession(r, w) as session:
                await session.initialize()
                async def call(tool, expect_error=False, **args):
                    reply = await session.call_tool(tool, args)
                    self.assertEqual(reply.isError, expect_error, (tool, reply.content))
                    return reply.structuredContent

                async def wait(id):
                    for _ in range(300):
                        job = await call("tl_status", instance=first, id=id)
                        if job["state"] not in ("running", "queued"):
                            self.assertEqual(job["state"], "done", job)
                            return job
                        await asyncio.sleep(.1)
                    self.fail("TL job timeout")

                async def result_image(id):
                    reply = await session.call_tool("result_image", {"instance": first, "id": id})
                    self.assertFalse(reply.isError, reply.content)
                    self.assert_result_png(reply.content)
                    self.assertEqual((await call("state", instance=first))["tab"], native_tab)

                names = {t.name for t in (await session.list_tools()).tools}
                self.assertTrue({"native_run", "launch_instance", "tl_compare", "screenshot", "result_image",
                                 "ui_open", "ui_inspect", "ui_action", "select_system"} <= names)
                await call("ui_open", instance=first, tab="Network")
                ui = await call("ui_inspect", instance=first)
                self.assertEqual(ui["tab"], "Network")
                await call("ui_action", instance=first, action="click", revision=ui["revision"],
                           x=-1, y=5, expect_error=True)
                found = await call("list_instances")
                self.assertTrue({first, second} <= {w["instance"] for w in found["windows"]})
                await call("state", expect_error=True, instance="..")
                task = {"instance": first, "method": "lle"}
                await call("native_open", **task)
                await call("result_image", **task, expect_error=True)
                previous = await call("native_inspect", **task)
                current = await call("native_inspect", **task)
                await call("native_run", expect_error=True, **task, revision=previous["revision"])
                change = dict(**task, settings={"n": "8"}, revision=current["revision"])
                await call("native_edit", expect_error=True, **change, confirmed=False)
                with self.assertRaisesRegex(ValueError, "Confirm"):
                    self.client.request(first, "native_edit", method="lle", revision=current["revision"], n="8")
                await call("native_edit", **change, confirmed=True)
                await call("native_run", expect_error=True, **change)
                self.assertEqual((await call("state", instance=second))["system"], "Rossler")
                self.assertEqual((await call("tl_status", instance=second))["jobs"], [])
                state = await call("state", instance=first)
                native_tab = state["tab"]
                await call("tl_run", expect_error=True, instance=first, method="trajectory",
                           model="custom", modes=["double"], settings={"rhs_x": "open('test')"})
                value = "1.00000000000000000001"
                ids = (await call("tl_run", instance=first, method="trajectory",
                                  modes=["double", "quad_full"], model="custom",
                                  settings={"x0": value, "steps": "64", "rhs_x": "-p*x"}))["ids"]
                for id in ids:
                    job = await wait(id)
                    self.assertEqual(Path(job["directory"]), Path(state["output"]) / "Precision" / id)
                    print("TL", job["method"], job["mode"], job["directory"], flush=True)
                await call("tl_cancel", expect_error=True, instance=second, id=ids[1])
                await call("tl_status", expect_error=True, instance=second, id=ids[1])
                await call("result_image", expect_error=True, instance=second, id=ids[1])
                await result_image(ids[1])
                out = await call("tl_export", instance=first, id=ids[1])
                for path in out.values():
                    self.assertTrue(Path(path).is_file())
                self.assertIn(value, Path(out["job"]).read_text(encoding="utf-8"))
                sample = await call("tl_samples", instance=first, id=ids[1], start=0, count=1)
                self.assertEqual(sample["next"], 1)
                self.assertEqual(len(sample["rows"]), 1)
                value_text = sample["rows"][0][sample["columns"].index("value")]
                self.assertGreater(len(value_text), 20)
                await call("tl_samples", expect_error=True, instance=first, id=ids[1], count=101)
                comparison = await call("tl_compare", instance=first, left=ids[0], right=ids[1])
                await wait(comparison["ids"][0])
                await result_image(comparison["ids"][0])
                await call("tl_view", instance=first, id=ids[1], view="map", expect_error=True)
                await call("tl_view", instance=first, id=ids[1], expect_error=True,
                           bounds=dict(xmin="1", xmax="0", ymin="-1", ymax="1"))

                async def show(id, view):
                    shown = await call("tl_view", instance=first, id=id, view=view)
                    self.assertTrue(shown["selected"] and shown["view_ready"], shown)
                    self.assertFalse(shown.get("load_error"))
                    self.assertTrue(shown["headless"] and shown["view_note"], shown)
                    self.assertEqual((await call("state", instance=first))["tab"], native_tab)
                    files = await call("tl_export", instance=first, id=id)
                    self.assertEqual(shown["csv"], files["csv"])
                    return Path(shown["csv"])

                await show(ids[1], "line")
                image = await call("screenshot", instance=first)
                print("PNG", image, flush=True)
                self.assertTrue(Path(image["path"]).read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

                # Reproduce a selected Duffing map. Compare all three pairs, checking the
                # classification independently against the two source CSVs for every cell.
                source = (await call("tl_run", instance=first, method="basins", model="duffing",
                                     modes=["double"], settings={"n": "17", "p": "0.2",
                                     "steps": "192", "h": "0.05", "scheme": "rk4"}))["ids"][0]
                await wait(source)
                await result_image(source)
                await show(source, "classes")
                original = await call("tl_inspect", instance=first, id=source)
                modes = ["double", "quad_full", "octuple_full"]
                await call("tl_repeat", instance=first, id=source, modes=modes, revision="stale",
                           expect_error=True)
                repeated = await call("tl_repeat", instance=first, id=source, modes=modes,
                                      revision=original["revision"])
                labels = {}
                async def record(id):
                    await wait(id)
                    path = await show(id, "classes")
                    print("Duffing", id, path, flush=True)
                    with path.open(encoding="utf-8") as src:
                        return [(row["i"], row["j"], int(row["class"])) for row in csv.DictReader(src)]
                for mode in modes:
                    id = repeated["by_mode"][mode]
                    labels[mode] = await record(id)
                    self.assertEqual(len(labels[mode]), 17 * 17)
                    copy = await call("tl_inspect", instance=first, id=id)
                    self.assertEqual(copy["settings"], dict(original["settings"], mode=mode))
                for a, b in [(0, 1), (0, 2), (1, 2)]:
                    lhs, rhs = modes[a], modes[b]
                    pair = await call("tl_compare", instance=first, left=repeated["by_mode"][lhs],
                                      right=repeated["by_mode"][rhs])
                    id = pair["ids"][0]
                    result = await record(id)
                    summary = (await wait(id))["basin_cells"]
                    print("Classes", lhs, rhs, summary, flush=True)
                    expected = []
                    for l, r in zip(labels[lhs], labels[rhs], strict=True):
                        self.assertEqual(l[:2], r[:2])
                        expected.append((*l[:2], -1 if l[2] == 0 or r[2] == 0 else int(l[2] != r[2])))
                    self.assertEqual(expected, result)
                    self.assertEqual(summary["undetermined"], sum(x[2] == -1 for x in expected))
                    self.assertGreater(summary["undetermined"], 0)
                    self.assertEqual(summary["different"], sum(x[2] == 1 for x in expected))
                    await call("tl_inspect", instance=first, id=id, expect_error=True)

    def test_precision_in_native_analyses(self):
        instance = self.client.launch("Lorenz")["instance"]
        server = build_server(self.client)
        def call(command, **args):
            return self.client.request(instance, command, **args)
        for method, precision in (("metrics", "Quad"), ("lle", "Octuple"), ("fastsync", "float")):
            with self.subTest(method=method):
                call("native_open", method=method)
                revision = call("native_inspect", method=method)["revision"]
                values = dict(precision=precision, n="3", h=".01", t_max="2", transient="0", scheme="RK4")
                if method == "metrics":
                    values.update(scheme="DOP853", adaptive="1", rtol="1e-10", atol="1e-12")
                if method == "fastsync":
                    values.update(window=".1", iterations="2")
                run = call("native_run", method=method, revision=revision, **values)
                for _ in range(300):
                    status = call("native_status", id=run["id"])
                    if status["state"] != "running":
                        break
                    time.sleep(.1)
                self.assertEqual(status["state"], "done", status)
                args = dict(instance=instance, id=run["id"])
                self.assert_result_png(asyncio.run(server.call_tool("result_image", args)))
                export = call("native_export", id=run["id"])
                with Path(export["files"][0]).open(newline="") as stream:
                    row = next(csv.DictReader(stream))
                if method == "metrics":
                    self.assertEqual(len(row), 18)
                    self.assertGreater(len(row["max"]), 30)
                if method == "lle":
                    self.assertGreater(len(row["value"]), 60)

    def test_desktop_ui(self):
        instance = self.client.launch("Lorenz")["instance"]
        server = build_server(self.client)

        def call(tool, **args):
            return asyncio.run(server.call_tool(tool, dict(instance=instance, **args)))[1]

        def item(state, label):
            return next(i for i in state["items"] if i["label"] == label)

        def act(action, label=None, **args):
            state = call("ui_inspect")
            if label:
                args["index"] = item(state, label)["index"]
            return call("ui_action", revision=state["revision"], action=action, **args)

        tabs = {"Library", "Analysis", "Parametric", "Dft1D", "Basins", "FastSync", "Custom",
                "Settings", "Order", "Network", "Neural", "Tree"}
        self.assertEqual(set(call("state")["tabs"]), tabs)
        for tab in sorted(tabs):
            self.assertEqual(call("ui_open", tab=tab)["tab"], tab)
            ui = call("ui_inspect")
            self.assertEqual(ui["tab"], tab)
            self.assertTrue(ui["windows"])
            if ui["item_support"]:
                self.assertTrue(ui["items"])

        call("ui_open", tab="Network", panel="Network Graph")
        ui = call("ui_inspect")
        self.assertTrue(any(w["name"] == "Network Graph" and w["visible"] for w in ui["windows"]))
        call("ui_open", tab="Network", layout="grid")
        grid = call("ui_inspect")
        self.assertTrue({"Network Graph", "Node Series", "Spatiotemporal"} <=
                        {w["name"] for w in grid["windows"] if w["visible"]})
        with self.assertRaises(ToolError):
            call("ui_action", action="click", revision=ui["revision"], x=10, y=10)
        with self.assertRaises(ToolError):
            act("click", x=grid["width"], y=0)
        with self.assertRaises(ToolError):
            act("replace", text="42")
        if grid["item_support"]:
            with self.assertRaises(ToolError):
                act("click", "Stop")
            act("click", "nodes")
            self.assertTrue(item(call("ui_inspect"), "nodes")["active"])
            act("key", key="a", modifier="ctrl")
            act("text", text="12")
            self.assertEqual(item(call("ui_inspect"), "nodes")["value"], "12")
            act("replace", text="9")
            self.assertEqual(item(call("ui_inspect"), "nodes")["value"], "9")
            act("key", key="enter")
            act("click", "Generate")
            config = call("native_inspect", method="network")["settings"]["configs"][0]
            self.assertEqual(len(config["nodes"]), 9)
            # A double click on empty graph space adds a node. Move that same
            # node, then use the canvas context action to restore the graph.
            left, top, right, bottom = item(call("ui_inspect"), "##net_canvas")["rect"]
            x, y = (left + right) // 2, (top + bottom) // 2

            def nodes():
                return call("native_inspect", method="network")["settings"]["configs"][0]["nodes"]

            act("double_click", x=x, y=y)
            created = nodes()
            self.assertEqual(len(created), 10)
            act("drag", x=x, y=y, to_x=x+38, to_y=y+16)
            self.assertGreater(nodes()[-1]["x"], created[-1]["x"])
            act("click", x=x+38, y=y+16, button="right")
            self.assertEqual(len(nodes()), 9)
            # Manual edits switch the preset to Custom and hide the nodes field.
            current = call("native_inspect", method="network")
            call("native_edit", method="network", revision=current["revision"],
                 settings={"topology": "ring", "n": "9"}, confirmed=True)
            act("click", "preset")
            self.assertTrue(item(call("ui_inspect"), "preset")["open"])
            act("key", key="escape")
            before = item(call("ui_inspect"), "nodes")["rect"]
            act("scroll", "nodes", dy=-2)
            self.assertLess(item(call("ui_inspect"), "nodes")["rect"][1], before[1])
        call("select_system", system="Rossler")
        self.assertEqual(call("state")["system"], "Rossler")

    def test_network_and_neural(self):
        from math import isfinite

        instance = self.client.launch("Lorenz")["instance"]
        server = build_server(self.client)

        def call(tool, **args):
            _, result = asyncio.run(server.call_tool(tool, dict(instance=instance, **args)))
            return result

        ring = dict(topology="ring", n="16", k="1", coupling="0.1", spread="0.1",
                    scheme="RK4", h="0.01", t_max="20")
        neural = dict(n="64", degree="4", h="0.01", t_max="1")
        # Neural generations count runs across the session, including new copies.
        for method, settings in (("network", ring), ("neural", neural), ("neural", neural)):
            with self.subTest(method=method):
                call("native_open", method=method)
                self.assertEqual(call("state")["tab"], method.capitalize())
                old = call("native_inspect", method=method)
                call("native_edit", method=method, revision=old["revision"],
                     settings={"coupling": "0.2"}, confirmed=True)
                with self.assertRaises(ToolError):
                    call("native_run", method=method, revision=old["revision"], settings=settings)
                source = call("native_inspect", method=method)
                original = source["settings"]["configs"][source["active"]]
                self.assertEqual(original["coupling_text"], "0.2")
                invalid = dict(ring, n="257") if method == "network" else dict(neural, degree="65")
                with self.assertRaises(ToolError):
                    call("native_run", method=method, revision=source["revision"], settings=invalid)
                run = call("native_run", method=method, revision=source["revision"], settings=settings)
                self.assertEqual(run["index"], len(source["settings"]["configs"]))
                deadline = time.monotonic() + 60
                while time.monotonic() < deadline:
                    job = call("native_status", id=run["id"])
                    if job["state"] not in ("running", "cancelling"):
                        break
                    time.sleep(.1)
                else:
                    self.fail(f"{method} timed out")
                self.assertEqual(job["state"], "done", job)
                changes = call("native_changes", id=run["id"])
                self.assertEqual(changes["status"], "unchanged", changes)
                self.assertEqual(changes["source_index"], source["active"])
                snapshot = json.loads((Path(job["directory"]) / "run.json").read_text(encoding="utf8"))
                config, = snapshot["settings"]["configs"]
                self.assertEqual(config["t_max_text"], settings["t_max"])
                if method == "network":
                    self.assertEqual(config["topology"], 2)
                    self.assertEqual(config["coupling_text"], "0.1")
                    self.assertEqual((len(config["nodes"]), len(config["edges"])), (16, 16))
                else:
                    self.assertEqual(config["populations"][0]["size"], "64")
                    self.assertEqual(config["projections"][0]["degree"], "4")
                path, = call("native_export", id=run["id"])["files"]
                args = dict(instance=instance, id=run["id"])
                self.assert_result_png(asyncio.run(server.call_tool("result_image", args)))
                with Path(path).open(newline="", encoding="utf8") as stream:
                    rows = csv.DictReader(stream)
                    self.assertEqual(rows.fieldnames, ["time", "node", "variable", "value"])
                    nodes = set()
                    for row in rows:
                        nodes.add(int(row["node"]))
                        self.assertTrue(isfinite(float(row["value"])))
                    self.assertTrue(nodes)
                    if method == "network":
                        self.assertEqual(nodes, set(range(16)))
                    else:
                        self.assertTrue(nodes <= set(range(64)))

    def test_stock(self):
        instance = self.client.launch("Lorenz")["instance"]
        def call(command, **args):
            return self.client.request(instance, command, **args)
        def wait(id):
            for _ in range(300):
                job = call("native_status", id=id)
                if job["state"] not in ("running", "cancelling"):
                    return job
                time.sleep(.1)
            self.fail("Native job timeout")
        parametric = ["lle", "bifurcation", "ls", "metrics"]
        methods = ["basins", *parametric, "dft", "fastsync"]
        cases = [(method, False) for method in methods] + [(method, True) for method in parametric]
        server = build_server(self.client)
        basins_id = None
        for method, grid in cases:
            with self.subTest(method=method, grid=grid):
                call("native_open", method=method)
                inspect = call("native_inspect", method=method)
                revision = inspect["revision"]
                if method == "lle" and basins_id:
                    # Different tab is ambiguous. This read must preserve the LLE revision.
                    self.assertEqual(call("native_changes", id=basins_id)["status"], "unknown")
                with self.assertRaises(ValueError):
                    call("native_run", method=method, revision=revision, n="-1")
                options = dict(n="8", h="0.01", t_max="2", transient="0", scheme="RK4")
                if grid:
                    options.update(dimension="2", param="0", param2="1", lo="8", hi="10",
                                   lo2="23", hi2="28")
                result = call("native_run", method=method, revision=revision, **options)
                self.assertNotEqual(inspect["active"], result["index"])
                job = wait(result["id"])
                print("Stock", method, "2D" if grid else "", job, flush=True)
                self.assertEqual(job["state"], "done", job)
                if method == "basins":
                    basins_id = result["id"]
                original = source_changes(call("native_changes", id=result["id"]))
                self.assertEqual(original["source_index"], inspect["active"])
                self.assertEqual(original["status"], "unchanged", original)
                snapshot = Path(job["directory"]) / "run.json"
                self.assertEqual(json.loads(snapshot.read_text(encoding="utf8"))["method"], method)
                tab = call("state")["tab"]
                args = dict(instance=instance, id=result["id"])
                self.assert_result_png(asyncio.run(server.call_tool("result_image", args)))
                self.assertEqual(call("state")["tab"], tab)
                if method == "basins":
                    active = call("native_inspect", method=method)["active"]
                    args = dict(instance=instance, method=method)
                    self.assert_result_png(asyncio.run(server.call_tool("result_image", args)))
                    self.assertEqual(call("native_inspect", method=method)["active"], active)
                    self.assertEqual(call("state")["tab"], tab)
                export = call("native_export", id=result["id"])
                self.assertTrue(export["files"])
                self.assertTrue(all(Path(path).stat().st_size for path in export["files"]))
                if method == "dft":
                    self.assertEqual(len(export["files"]), 3)
                with self.assertRaises(ValueError):
                    call("native_cancel", id=result["id"])
                time.sleep(.15)
                print(self.client.screenshot(instance), flush=True)

        # A long trajectory keeps the run active until the next polling frame.
        # Cancel only this copy. A previous export must remain available.
        call("native_open", method="lle")
        revision = call("native_inspect", method="lle")["revision"]
        running = call("native_run", method="lle", revision=revision, dimension="1",
                       n="8192", h="0.001", t_max="300", transient="0", scheme="RK4")
        call("native_cancel", id=running["id"])
        cancelled = wait(running["id"])
        print("Cancelled", cancelled, flush=True)
        self.assertEqual(cancelled["state"], "cancelled")
        self.assertEqual(call("native_status", id=result["id"])["state"], "done")


if __name__ == "__main__":
    unittest.main(verbosity=2)
