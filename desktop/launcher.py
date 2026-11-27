"""One-click Windows controller for the existing llama.cpp Web UI.

Run with ``py -3.14 -m desktop.launcher`` during development, or use the
shortcut created by ``desktop/install_shortcut.ps1``. No network services or
Python packages are required by this module.
"""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import queue
import socket
import subprocess
import sys
import threading
import time
try:
    import tkinter as tk
    from tkinter import messagebox, ttk
except ImportError:  # The packaged native Qt app excludes the legacy browser UI.
    tk = messagebox = ttk = None
import urllib.error
import urllib.request
import webbrowser


def project_root() -> Path:
    """Find editable project data beside either source or a packaged executable."""
    origins = [Path(__file__).resolve(), Path(sys.executable).resolve()]
    for origin in origins:
        for folder in (origin.parent, *origin.parents):
            if (folder / "configs" / "phase1_hybrid2b.json").is_file():
                return folder
    raise FileNotFoundError("Project configs were not found beside the application")


PROJECT = project_root()
TASK = PROJECT.parents[1]
MODELS = TASK / "work" / "models"
CONFIGS = PROJECT / "configs"
DATA = PROJECT / "data" / "desktop"
DEFAULT_PORT = 18080
DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
MODELS_BY_NAME = {
    "Qwen3.5 2B Q4 — default": ("Qwen3.5-2B-Q4_K_M.gguf", "phase1_hybrid2b.json"),
    "Qwen3 4B Q4 — quality": ("Qwen3-4B-Q4_K_M.gguf", "phase1_4b.json"),
}


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def available_models() -> dict[str, tuple[Path, Path]]:
    known = {name: (MODELS / filename, CONFIGS / config)
             for name, (filename, config) in MODELS_BY_NAME.items()}
    for file in sorted(MODELS.glob("*.gguf")):
        if file not in (item[0] for item in known.values()):
            known[file.stem] = (file, CONFIGS / "phase1_hybrid2b.json")
    return known


def remove_webui_disable(command: list[str]) -> list[str]:
    """Keep the measured server options while enabling its bundled UI."""
    return [str(arg) for arg in command if str(arg) != "--no-webui"]


def replace_option(command: list[str], option: str, value: str) -> list[str]:
    updated = list(command)
    if option in updated:
        index = updated.index(option)
        if index + 1 >= len(updated):
            raise ValueError(f"Missing value for {option}")
        updated[index + 1] = str(value)
    else:
        updated.extend((option, str(value)))
    return updated


def build_command(model_name: str, port: int, overrides: dict | None = None,
                  webui: bool = False) -> list[str]:
    """Reuse Phase 1 command construction, changing only explicit UI settings."""
    models = available_models()
    if model_name not in models:
        raise ValueError(f"Unknown model: {model_name}")
    model, config_file = models[model_name]
    if not model.is_file():
        raise FileNotFoundError(f"Model file is missing: {model}")
    if not config_file.is_file():
        raise FileNotFoundError(f"Configuration is missing: {config_file}")
    sys.path.insert(0, str(PROJECT / "src"))
    from local_runtime import server_command  # Existing Phase 1 implementation.

    config = load_config(config_file)
    command = list(server_command(config, model, "vulkan", port))
    # The native client uses the exact Phase 1 template controls per request.
    # The legacy browser launcher needs the bundled UI enabled instead.
    if webui:
        command = remove_webui_disable(command)
        if model.name.startswith(("Qwen3-", "Qwen3.5-")):
            command.extend(("--reasoning", "off"))
    overrides = overrides or {}
    for setting, flag in (("context_length", "-c"),
                          ("cpu_threads", "-t"),
                          ("gpu_offload", "-ngl")):
        if setting in overrides:
            value = int(overrides[setting])
            if value < 0 or (setting != "gpu_offload" and value == 0):
                raise ValueError(f"Invalid {setting}: {value}")
            command = replace_option(command, flag, str(value))
    command = replace_option(command, "--host", "127.0.0.1")
    command = replace_option(command, "--port", str(port))
    return command


def get_json(port: int, route: str, timeout: float = 1.0) -> dict | None:
    try:
        with DIRECT_OPENER.open(
            f"http://127.0.0.1:{port}{route}", timeout=timeout
        ) as response:
            return json.load(response)
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return None


def port_available(port: int) -> bool:
    with socket.socket() as probe:
        try:
            probe.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def matching_server(port: int, model_file: Path) -> bool:
    """Attach only when the existing local server reports the exact GGUF."""
    data = get_json(port, "/v1/models")
    if not isinstance(data, dict):
        return False
    entries = data.get("data") or data.get("models") or []
    names = [str(item.get("id") or item.get("model") or item.get("name") or "") for item in entries
             if isinstance(item, dict)]
    return any(model_file.name.casefold() in name.casefold() for name in names)


class WindowsJob:
    """Kill owned child processes if the launcher exits unexpectedly."""

    def __init__(self) -> None:
        self.handle = None
        if os.name != "nt":
            return
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateJobObjectW.restype = ctypes.c_void_p
        kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
        kernel.SetInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int,
                                                    ctypes.c_void_p, ctypes.c_uint]
        self.handle = kernel.CreateJobObjectW(None, None)
        if not self.handle:
            raise OSError("Could not create Windows process job")
        # JOBOBJECT_EXTENDED_LIMIT_INFORMATION starts with BasicLimitInformation.
        # Offset 16 is LimitFlags on both 32-bit and 64-bit Windows.
        class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong),
                        ("PerJobUserTimeLimit", ctypes.c_longlong),
                        ("LimitFlags", ctypes.c_uint32),
                        ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t),
                        ("ActiveProcessLimit", ctypes.c_uint32),
                        ("Affinity", ctypes.c_size_t),
                        ("PriorityClass", ctypes.c_uint32),
                        ("SchedulingClass", ctypes.c_uint32)]

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [(name, ctypes.c_uint64) for name in
                        ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                         "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

        class EXTENDED(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                        ("IoInfo", IO_COUNTERS),
                        ("ProcessMemoryLimit", ctypes.c_size_t),
                        ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t),
                        ("PeakJobMemoryUsed", ctypes.c_size_t)]

        info = EXTENDED()
        info.BasicLimitInformation.LimitFlags = 0x2000  # KILL_ON_JOB_CLOSE
        if not kernel.SetInformationJobObject(self.handle, 9,
                                               ctypes.byref(info), ctypes.sizeof(info)):
            self.close()
            raise OSError("Could not set Windows process cleanup policy")
        self.kernel = kernel

    def add(self, process: subprocess.Popen) -> None:
        if self.handle and not self.kernel.AssignProcessToJobObject(
                self.handle, ctypes.c_void_p(int(process._handle))):
            raise OSError("Could not attach llama-server to the owned process job")

    def close(self) -> None:
        if self.handle:
            ctypes.WinDLL("kernel32").CloseHandle(ctypes.c_void_p(self.handle))
            self.handle = None


class ServerController:
    def __init__(self, port: int = DEFAULT_PORT, data_dir: Path = DATA) -> None:
        self.port = port
        self.data_dir = data_dir
        self.process: subprocess.Popen | None = None
        self.job: WindowsJob | None = None
        self.attached = False
        self.model_name: str | None = None
        self._log = None
        self.lock = threading.RLock()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/"

    def start(self, model_name: str, overrides: dict | None = None,
              timeout: float = 150.0, webui: bool = False,
              cancel: threading.Event | None = None, log_enabled: bool = True) -> str:
        with self.lock:
            model_path = available_models()[model_name][0]
            if self.process and self.process.poll() is None and self.model_name == model_name:
                return self.url
            if self.process:
                self.stop()
            if not port_available(self.port):
                if matching_server(self.port, model_path):
                    self.attached = True
                    self.model_name = model_name
                    return self.url
                raise OSError(f"Port {self.port} is used by another process. "
                              "Choose another port; this app will not terminate it.")
            command = build_command(model_name, self.port, overrides, webui=webui)
            if not Path(command[0]).is_file():
                raise FileNotFoundError(f"llama-server.exe is missing: {command[0]}")
            if log_enabled:
                self.data_dir.mkdir(parents=True, exist_ok=True)
                self._log = (self.data_dir / "llama-server.log").open("a", encoding="utf-8")
                self._log.write(f"\nStarting {model_name} at {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                self._log.flush()
            self.job = WindowsJob()
            try:
                self.process = subprocess.Popen(
                    command, cwd=PROJECT, stdin=subprocess.DEVNULL,
                    stdout=self._log if self._log else subprocess.DEVNULL,
                    stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                self.job.add(self.process)
                deadline = time.monotonic() + timeout
                diagnostic = (f"See {self.data_dir / 'llama-server.log'}" if self._log
                              else "Enable local server diagnostics in Settings for details")
                while time.monotonic() < deadline:
                    if cancel is not None and cancel.is_set():
                        raise InterruptedError("Model loading was cancelled")
                    if self.process.poll() is not None:
                        raise RuntimeError(f"llama-server exited with code {self.process.returncode}. "
                                           + diagnostic)
                    health = get_json(self.port, "/health", timeout=1)
                    if health and health.get("status") == "ok":
                        self.model_name = model_name
                        self.attached = False
                        return self.url
                    time.sleep(0.4)
                raise TimeoutError(f"Model did not become ready within {timeout:g} seconds. "
                                   + diagnostic)
            except Exception:
                self.stop()
                raise

    def stop(self) -> None:
        with self.lock:
            # Never terminate a server that was running before this controller.
            if self.process is not None:
                if self.process.poll() is None:
                    self.process.terminate()
                    try:
                        self.process.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        self.process.kill()
                        self.process.wait(timeout=5)
                self.process = None
            if self.job:
                self.job.close()
                self.job = None
            if self._log:
                self._log.close()
                self._log = None
            self.attached = False
            self.model_name = None


class LauncherWindow:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Ultralocal AI")
        self.root.geometry("470x285")
        self.root.minsize(420, 270)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.controller = ServerController()
        self.events: queue.Queue[tuple[str, object]] = queue.Queue()
        self.busy = False
        self.current_model = None
        self.model = tk.StringVar(value=next(iter(MODELS_BY_NAME)))
        self.status = tk.StringVar(value="Ready to load your local model")
        self._build()
        self.root.after(100, self._drain_events)
        self.root.after(150, self.start)

    def _build(self) -> None:
        frame = ttk.Frame(self.root, padding=22)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="Ultralocal AI", font=("Segoe UI", 19, "bold")).pack(anchor="w")
        ttk.Label(frame, text="Private chat on this computer", font=("Segoe UI", 10)).pack(anchor="w", pady=(0, 18))
        ttk.Label(frame, text="Model").pack(anchor="w")
        self.combo = ttk.Combobox(frame, textvariable=self.model,
                                  values=list(available_models()), state="readonly")
        self.combo.pack(fill="x", pady=(4, 11))
        self.combo.bind("<<ComboboxSelected>>", lambda _event: self.start())
        ttk.Label(frame, textvariable=self.status, wraplength=420).pack(anchor="w", pady=(0, 8))
        self.progress = ttk.Progressbar(frame, mode="indeterminate")
        self.progress.pack(fill="x", pady=(0, 14))
        actions = ttk.Frame(frame)
        actions.pack(fill="x")
        self.open_button = ttk.Button(actions, text="Open chat", command=self.open_chat)
        self.open_button.pack(side="left")
        ttk.Button(actions, text="Restart model", command=self.restart).pack(side="left", padx=8)
        ttk.Button(actions, text="Quit", command=self.close).pack(side="right")

    def _work(self, force: bool = False) -> None:
        name = self.model.get()
        try:
            if force or (self.current_model and self.current_model != name):
                self.controller.stop()
            url = self.controller.start(name, webui=True)
            self.events.put(("ready", (name, url)))
        except Exception as exc:
            self.events.put(("error", str(exc)))

    def start(self) -> None:
        if self.busy:
            return
        self.busy = True
        self.status.set(f"Loading {self.model.get()}…")
        self.open_button.state(["disabled"])
        self.progress.start(12)
        threading.Thread(target=self._work, daemon=True).start()

    def restart(self) -> None:
        if self.busy:
            return
        self.busy = True
        self.status.set(f"Restarting {self.model.get()}…")
        self.open_button.state(["disabled"])
        self.progress.start(12)
        threading.Thread(target=self._work, args=(True,), daemon=True).start()

    def _drain_events(self) -> None:
        try:
            while True:
                kind, payload = self.events.get_nowait()
                self.progress.stop()
                self.busy = False
                if kind == "ready":
                    name, url = payload
                    self.current_model = name
                    self.status.set(f"{name} is ready. Chat stays on this computer.")
                    self.open_button.state(["!disabled"])
                    webbrowser.open(url)
                else:
                    self.status.set("Unable to start the model")
                    if self.current_model and get_json(self.controller.port, "/health"):
                        self.open_button.state(["!disabled"])
                    messagebox.showerror("Ultralocal AI", str(payload))
        except queue.Empty:
            pass
        self.root.after(100, self._drain_events)

    def open_chat(self) -> None:
        if not self.busy and self.current_model:
            webbrowser.open(self.controller.url)

    def close(self) -> None:
        if self.busy:
            # Loading may still be in progress. Wait in a worker so Tk stays responsive.
            self.status.set("Stopping local model…")
            self.root.after(500, self.close)
            return
        self.controller.stop()
        self.root.destroy()


def main() -> None:
    if tk is None:
        raise RuntimeError("The legacy browser launcher requires Tkinter")
    root = tk.Tk()
    LauncherWindow(root)
    root.mainloop()


if __name__ == "__main__":
    main()
