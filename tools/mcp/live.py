"""Bounded local messages to the GUI thread of one Windows U-CUDA instance."""
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import time
import uuid
import zlib

import pywintypes
import win32api
import win32con
import win32file
import win32pipe
import win32process

# Load NumPy before the Windows stdio reader starts blocking on stdin.
from result_image import render

PREFIX = "UCudaLive-"
INSTANCE = re.compile(r"[1-9][0-9]{0,9}-[0-9]{1,20}")
ROOT = Path(os.environ["LOCALAPPDATA"]) / "U-CUDA" / "Research"


def instances():
    return sorted(name[len(PREFIX):] for name in os.listdir("\\\\.\\pipe\\")
                  if name.startswith(PREFIX) and INSTANCE.fullmatch(name[len(PREFIX):]))


def wire(action, fields):
    if not re.fullmatch(r"[a-z_]{1,40}", action) or len(fields) > 128:
        raise ValueError("Invalid command")
    lines = [action]
    for key, value in fields.items():
        if not isinstance(key, str) or not key or "=" in key or len(key.encode()) > 128:
            raise ValueError("Invalid field name")
        if not isinstance(value, str):
            raise ValueError("Send parameters as decimal strings")
        line = key + "=" + value
        if any(ord(c) < 32 for c in line) or len(line.encode()) > 4096:
            raise ValueError("Multiline or oversized field")
        lines.append(line)
    data = "\n".join(lines).encode()
    if len(data) > 65536:
        raise ValueError("Request exceeds 64 KiB")
    return data


class Client:
    def __init__(self, exe):
        path = Path(exe)
        if not path.is_absolute() or not path.is_file():
            raise ValueError("An absolute path to the selected U-CUDA.exe is required")
        self.exe = path.resolve(strict=True)
        if self.exe.name.lower() != "u-cuda.exe":
            raise ValueError("The selected file must be U-CUDA.exe")
        self.children = {}

    def _connect(self, instance):
        if not INSTANCE.fullmatch(instance):
            raise ValueError("Use the instance string returned by list_instances")
        deadline = time.monotonic() + 3
        name = "\\\\.\\pipe\\" + PREFIX + instance
        while True:
            try:
                # SECURITY_IDENTIFICATION prevents the server from impersonating this client.
                pipe = win32file.CreateFile(name, win32con.GENERIC_READ | win32con.GENERIC_WRITE, 0,
                                            None, win32con.OPEN_EXISTING,
                                            win32con.SECURITY_SQOS_PRESENT | 0x10000, None)
                break
            except pywintypes.error as exc:
                if exc.winerror not in (2, 231) or time.monotonic() >= deadline:
                    raise RuntimeError("Window closed, busy or MCP access disabled") from exc
                time.sleep(.025)
        try:
            pid = win32pipe.GetNamedPipeServerProcessId(pipe)
            if pid != int(instance.split("-")[0]):
                raise RuntimeError("Instance changed")
            proc = win32api.OpenProcess(win32con.PROCESS_QUERY_INFORMATION | win32con.PROCESS_VM_READ, False, pid)
            try:
                image = Path(win32process.GetModuleFileNameEx(proc, 0))
            finally:
                proc.Close()
            if not self.exe.samefile(image):
                raise RuntimeError("Window uses a different U-CUDA executable")
            return pipe
        except Exception:
            pipe.Close()
            raise

    def request(self, instance, command, **fields):
        data = wire(command, fields)
        pipe = self._connect(instance)
        try:
            # One request per connection. Never replay a command after submitting it.
            err, n = win32file.WriteFile(pipe, data)
            if err or n != len(data):
                raise RuntimeError("Incomplete write")
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                _, size, _ = win32pipe.PeekNamedPipe(pipe, 0)
                if size:
                    if size > 262144:
                        raise ValueError("Response exceeds limit")
                    err, reply = win32file.ReadFile(pipe, size)
                    if err or len(reply) != size:
                        raise RuntimeError("Incomplete response")
                    result = json.loads(reply.decode())
                    if not isinstance(result, dict):
                        raise ValueError("Invalid U-CUDA response")
                    if "error" in result:
                        raise ValueError(result["error"])
                    return result
                time.sleep(.01)
            raise TimeoutError("No reply. Check state before resubmitting this action.")
        finally:
            pipe.Close()

    def launch(self, system=None, native_precision="double"):
        template = self.exe.parent / "library_template"
        if native_precision not in {"double", "quad", "octuple"}:
            raise ValueError("Unknown trajectory precision")
        if system and system not in [f.name for f in template.iterdir() if (f / "system.json").is_file()]:
            raise ValueError("Choose a system in the packaged library_template")
        profile = ROOT / "profiles" / uuid.uuid4().hex
        profile.mkdir(parents=True)
        library = profile / "library"
        shutil.copytree(template, library)
        env = os.environ.copy()
        env.update(U_CUDA_LIBRARY=str(library), U_CUDA_MCP_PROFILE=str(profile),
                   UCUDA_TRAJECTORY_PRECISION=native_precision)
        flags = subprocess.CREATE_NO_WINDOW
        proc = subprocess.Popen([str(self.exe), "--mcp"], env=env, cwd=profile,
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, creationflags=flags)
        self.children[proc.pid] = proc
        deadline = time.monotonic() + 40
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"U-CUDA exited with code {proc.returncode}")
            instance = next((i for i in instances() if i.startswith(str(proc.pid) + "-")), None)
            if instance:
                state = self.request(instance, "state")
                if not state["isolated"]:
                    raise RuntimeError("Secondary profile not isolated")
                if system:
                    self.request(instance, "select_system", system=system)
                    state = self.request(instance, "state")
                return state
            time.sleep(.1)
        raise TimeoutError(f"Check PID {proc.pid} with list_instances before retrying")

    def screenshot(self, instance):
        result = self.request(instance, "screenshot")
        if not re.fullmatch(r"window-[0-9]+\.rgba", result["name"]):
            raise ValueError("Unexpected capture filename")
        root = ROOT / instance / "exports"
        raw = root / result["name"]
        if raw.resolve().parent != root or raw.is_symlink():
            raise ValueError("Invalid capture path")
        png = raw.with_suffix(".png")
        save_png(raw, png, result["width"], result["height"])
        raw.unlink()
        return {"path": str(png), "width": result["width"], "height": result["height"]}

    def _artifacts(self, instance, id):
        # Accept only files exported by this job, never a path from tool arguments.
        export = self.request(instance, "tl_export", id=id)
        if not re.fullmatch(r"[0-9]+-[0-9]+-[0-9]+", id):
            raise ValueError("Invalid TL job ID")
        allowed = {ROOT / instance / "exports" / "Precision" / id, ROOT.parent / "Precision" / id}
        folder = Path(export["job"]).parent
        if folder not in allowed:
            raise ValueError("Unexpected research job path")
        for key, name in {"csv": "result.csv", "job": "job.txt", "meta": "meta.json"}.items():
            path = Path(export[key])
            if path.resolve(strict=True) != folder / name or not path.is_file():
                raise ValueError("Unexpected research job file")
        return folder

    def result_image(self, instance, id, method, view):
        if not INSTANCE.fullmatch(instance) or (id is None) == (method is None):
            raise ValueError("Provide a valid instance and exactly one of id or method")
        if id is not None and not id.startswith("native-"):
            if not re.fullmatch(r"[0-9]+-[0-9]+-[0-9]+", id):
                raise ValueError("Invalid job ID")
            status = self.request(instance, "tl_status", id=id)
            if status["id"] != id or status["state"] != "done":
                raise ValueError("Select a completed TL job")
            folder = self._artifacts(instance, id)
            if folder != Path(status["directory"]):
                raise ValueError("Job directory mismatch")
            return render({"result.csv": folder / "result.csv"}, status["method"],
                          mode=status["mode"], view=view, rows=status["rows"])

        root = ROOT / instance / "exports"
        if id is None:
            export = self.request(instance, "native_export_active", method=method)
        else:
            if not re.fullmatch(rf"native-{instance}-[0-9]+", id):
                raise ValueError("Invalid native job ID for this window")
            root /= id
            export = self.request(instance, "native_export", id=id)
        folder = Path(export["directory"])
        if folder.parent != root or not re.fullmatch(r"export-[0-9]+", folder.name):
            raise ValueError("Unexpected native export directory")
        files = {}
        for path in map(Path, export["files"]):
            if (path.parent != folder or path.suffix != ".csv" or not path.is_file()
                    or path.resolve(strict=True) != path):
                raise ValueError("Unexpected native export file")
            files[path.name] = path
        if id is not None and "method" not in export:
            # Windows already open before the server update only report directory/files.
            snapshot = root / "run.json"
            if snapshot.resolve(strict=True) != snapshot or snapshot.stat().st_size > 16 * 1024**2:
                raise ValueError("Unexpected native job snapshot")
            run = json.loads(snapshot.read_text(encoding="utf-8"))
            method = run["method"]
            key = {"bifurcation": "diagrams", "lle": "curves", "ls": "curves"}.get(method, "configs")
            config, = run["settings"][key]
            grid = (method in ("basins", "dft") or config.get("mode_2d", False)
                    or (method == "fastsync" and config.get("mode") == 1))
            return render(files, method, grid=grid, view=view)
        return render(files, export["method"], grid=export["grid"], view=view)

    def inspect(self, instance, id):
        status = self.request(instance, "tl_status", id=id)
        if status["state"] != "done" or status["mode"] == "compare":
            raise ValueError("Select one completed precision run, not a comparison or stock plot")
        folder = self._artifacts(instance, id)
        if folder != Path(status["directory"]) or status["id"] != id:
            raise ValueError("Job directory or ID mismatch")
        with (folder / "job.txt").open("rb") as src:
            raw = src.read(65537)
        with (folder / "meta.json").open("rb") as src:
            metadata = src.read(1048577)
        if len(raw) > 65536 or len(metadata) > 1048576:
            raise ValueError("Job description too large")
        config = {}
        for line in raw.decode("utf-8").splitlines():
            key, sep, value = line.partition("=")
            if not sep or not key or key in config:
                raise ValueError("Malformed job parameters")
            config[key] = value.strip()
        meta = json.loads(metadata)
        required = {"method", "mode", "model", "scheme", "n", "steps", "transient", "interval",
                    "h", "x0", "y0", "z0", "p", "lo", "hi", "lo2", "hi2", "eps", "coupling"}
        if (not required <= config.keys() <= required | {"rhs_x", "rhs_y", "rhs_z"}
                or config["model"] not in {"decay", "duffing", "logistic", "lorenz", "custom"}
                or config["method"] != status["method"] or config["mode"] != status["mode"]
                or (config["method"] == "basins" and config["model"] != "duffing")
                or meta.get("complete") is not True or meta.get("rows") != status["rows"]
                or meta.get("config") != config):
            raise ValueError("Incompatible job or mismatch between job, metadata and active run")
        revision = hashlib.sha256(b"\0".join((instance.encode(), id.encode(), raw, metadata))).hexdigest()
        return {"id": id, "revision": revision, "settings": config, "rows": status["rows"]}

    def repeat(self, instance, id, revision, modes):
        source = self.inspect(instance, id)
        if source["revision"] != revision:
            raise ValueError("Stale settings. Inspect the source run again.")
        config = source["settings"].copy()
        del config["mode"]
        queued = self.request(instance, "tl_run", modes=modes, **config)
        return {"source": id, "revision": revision, "ids": queued["ids"],
                "by_mode": dict(zip(modes.split(","), queued["ids"], strict=True))}

    def samples(self, instance, id, start=0, count=10):
        if not (0 <= start < 1048576 and 1 <= count <= 100):
            raise ValueError("Choose start 0..1048575 and count 1..100")
        path = self._artifacts(instance, id) / "result.csv"
        with path.open(encoding="utf-8-sig", newline="") as src:
            rows = csv.reader(src)
            header = next(rows, [])
            values = []
            for i, row in enumerate(rows):
                if i < start:
                    continue
                if len(values) == count:
                    return {"columns": header, "rows": values, "next": i}
                if len(row) != len(header) or sum(map(len, row)) > 2048:
                    raise ValueError("Invalid or oversized result row")
                values.append(row)
            return {"columns": header, "rows": values, "next": None}


def save_png(raw, dest, width, height):
    if not (0 < width <= 8192 and 0 < height <= 8192 and raw.stat().st_size == 4 * width * height):
        raise ValueError("Invalid frame")
    def block(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    with raw.open("rb") as src, dest.open("xb") as out:
        out.write(b"\x89PNG\r\n\x1a\n")
        out.write(block(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)))
        compressor = zlib.compressobj(5)
        for y in range(height - 1, -1, -1):
            src.seek(4 * width * y)
            row = bytearray(src.read(4 * width))
            if len(row) != 4 * width:
                raise ValueError("Incomplete frame")
            del row[3::4]  # GLFW framebuffer alpha is not the final window's opacity.
            data = compressor.compress(b"\0" + row)
            if data:
                out.write(block(b"IDAT", data))
        out.write(block(b"IDAT", compressor.flush()))
        out.write(block(b"IEND", b""))
