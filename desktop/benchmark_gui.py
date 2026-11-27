"""Live Windows smoke test and paired native-client latency measurement.

Run from the project root: python -m desktop.benchmark_gui
Uses temporary settings/history so research results and private chats stay intact.
"""

from __future__ import annotations

import json
import os
import socket
import statistics
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from desktop import app as desktop_app
from desktop.launcher import PROJECT
from desktop.storage import DEFAULT_SETTINGS, save_settings
from desktop.streaming import stream_chat

sys.path.insert(0, str(PROJECT / "src"))
from benchmark import peak_working_set  # noqa: E402


def until(predicate, timeout: float, description: str) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        QApplication.processEvents()
        if predicate():
            return
        QTest.qWait(50)
    raise TimeoutError(description)


def main() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    original_connect = socket.socket.connect
    def local_only_connect(sock, address):
        if isinstance(address, tuple) and address[0] not in ("127.0.0.1", "::1", "localhost"):
            raise OSError(f"Offline test blocked non-loopback address: {address[0]}")
        return original_connect(sock, address)
    socket.socket.connect = local_only_connect
    qt = QApplication([])
    qt.setQuitOnLastWindowClosed(False)
    prompt = "What is 7 plus 5? Reply with the number only."
    result = {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "prompt": prompt, "native_gui": [], "direct_http": [],
              "model_switch": {}, "history": {}, "regenerate": {},
              "stop": {}, "shutdown": {}, "long_generation": [],
              "offline_guard": "Python socket connections restricted to loopback"}
    with tempfile.TemporaryDirectory() as temporary:
        temp = Path(temporary)
        desktop_app.SETTINGS_FILE = temp / "settings.json"
        desktop_app.DB_FILE = temp / "conversations.sqlite3"
        settings = DEFAULT_SETTINGS.copy()
        settings["save_history"] = True
        save_settings(desktop_app.SETTINGS_FILE, settings)
        window = desktop_app.MainWindow()
        window.show()
        until(lambda: window.controller.model_name == settings["model"] or
              (window.model_worker and not window.model_worker.isRunning()),
              160, "2B model did not finish loading")
        if window.controller.model_name != settings["model"]:
            raise RuntimeError(window.status.text())
        owned_pid = window.controller.process.pid if window.controller.process else None
        result["initial_owned_pid"] = owned_pid
        result["initial_model"] = window.controller.model_name
        config = desktop_app.selected_config(settings["model"])
        sampling = {key: settings[key] for key in
                    ("temperature", "top_p", "top_k", "seed", "max_tokens")}
        for repeat in range(3):
            window.new_chat()
            window.composer.setPlainText(prompt)
            window.send()
            until(lambda: window.chat_worker and not window.chat_worker.isRunning()
                  and window.last_metrics is not None, 120, "GUI response did not finish")
            QApplication.processEvents()
            result["native_gui"].append({
                "repeat": repeat + 1,
                "response": window.messages[-1]["content"] if window.messages else "",
                "ui_ttft_seconds": window.last_metrics["ui_visible_ttft_seconds"],
                "transport_ttft_seconds": window.last_metrics.get("ttft_visible_seconds"),
                "wall_seconds": window.last_metrics.get("wall_seconds"),
                "gui_working_set_bytes": peak_working_set(os.getpid()),
            })
            direct = stream_chat(window.controller.port,
                [{"role": "user", "content": prompt}], config, sampling,
                lambda _piece: None, threading.Event())
            result["direct_http"].append({
                "repeat": repeat + 1, "response": direct["response"],
                "ttft_seconds": direct["ttft_visible_seconds"],
                "wall_seconds": direct["wall_seconds"],
            })
        long_prompt = "List the integers from 1 through 40, one per line, with no explanation."
        for repeat in range(2):
            window.new_chat()
            window.composer.setPlainText(long_prompt)
            window.send()
            until(lambda: window.chat_worker and not window.chat_worker.isRunning()
                  and window.last_metrics is not None, 120, "Long GUI response did not finish")
            gui_result = window.last_metrics
            direct_result = stream_chat(window.controller.port,
                [{"role": "user", "content": long_prompt}], config, sampling,
                lambda _piece: None, threading.Event())
            result["long_generation"].append({
                "repeat": repeat + 1,
                "gui_server_tokens_per_second": (gui_result.get("server_timings") or {}).get("predicted_per_second"),
                "direct_server_tokens_per_second": (direct_result.get("server_timings") or {}).get("predicted_per_second"),
                "gui_output_tokens": (gui_result.get("usage") or {}).get("completion_tokens"),
                "direct_output_tokens": (direct_result.get("usage") or {}).get("completion_tokens"),
                "same_response": gui_result.get("response") == direct_result.get("response"),
            })
        result["history"]["saved_chat_count"] = len(window.store.list())
        saved_chat = window.current_chat
        window.regenerate()
        until(lambda: window.chat_worker and not window.chat_worker.isRunning()
              and window.last_metrics is not None, 120, "Regeneration did not finish")
        result["regenerate"]["one_user_one_assistant"] = (
            [item["role"] for item in window.messages] == ["user", "assistant"])
        result["regenerate"]["stored_messages"] = len(window.store.messages(saved_chat))
        window.new_chat()
        window.settings["max_tokens"] = 256
        window.composer.setPlainText("Write a long paragraph about the history of the abacus.")
        window.send()
        until(lambda: bool(window.current_answer), 45, "Long generation did not stream")
        window.stop_generation()
        until(lambda: window.chat_worker and not window.chat_worker.isRunning()
              and window.last_metrics is not None, 30, "Stop did not finish")
        result["stop"]["stopped"] = bool(window.last_metrics.get("stopped"))
        window.settings["max_tokens"] = 128
        before_unsaved = len(window.store.list())
        window.settings["save_history"] = False
        window.new_chat()
        window.composer.setPlainText(prompt)
        window.send()
        until(lambda: window.chat_worker and not window.chat_worker.isRunning()
              and window.last_metrics is not None, 120, "Unsaved chat did not finish")
        result["history"]["saving_disabled_created_no_chat"] = (
            len(window.store.list()) == before_unsaved)
        window.settings["save_history"] = True
        window.new_chat()
        history_item = next((window.history.item(i) for i in range(window.history.count())
                             if window.history.item(i).data(256) == saved_chat), None)
        if history_item:
            window.open_history(history_item)
        result["history"]["reopened"] = window.current_chat == saved_chat and bool(window.messages)
        quality_model = "Qwen3 4B Q4 — quality"
        window.model_combo.setCurrentText(quality_model)
        until(lambda: window.controller.model_name == quality_model or
              (window.model_worker and not window.model_worker.isRunning()),
              160, "4B model did not finish loading")
        result["model_switch"]["four_b_ready"] = window.controller.model_name == quality_model
        result["model_switch"]["history_preserved"] = window.current_chat == saved_chat
        result["model_switch"]["four_b_owned_pid"] = (
            window.controller.process.pid if window.controller.process else None)
        window.close()
        until(lambda: window.shutdown_finished, 25, "App shutdown did not complete")
        if window.controller.process is not None:
            raise RuntimeError("Owned server remained after app close")
        result["shutdown"]["owned_server_stopped"] = True
        result["shutdown"]["gui_closed"] = window.closing
    if result["native_gui"] and result["direct_http"]:
        gui = [row["ui_ttft_seconds"] for row in result["native_gui"]]
        direct = [row["ttft_seconds"] for row in result["direct_http"]]
        result["paired_median_ui_ttft_seconds"] = statistics.median(gui)
        result["paired_median_direct_ttft_seconds"] = statistics.median(direct)
        result["median_observed_delta_seconds"] = statistics.median(gui) - statistics.median(direct)
    output = PROJECT / "desktop" / "results" / (
        "native-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + ".json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(output)
    print(json.dumps({key: result[key] for key in
          ("initial_model", "model_switch", "history", "regenerate", "stop", "shutdown",
           "long_generation",
           "paired_median_ui_ttft_seconds", "paired_median_direct_ttft_seconds",
           "median_observed_delta_seconds")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
