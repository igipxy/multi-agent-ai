"""Bounded, real Qt-widget smoke test for TinyLM and Qwen model switching."""

from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import time
from unittest.mock import patch

from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from desktop import app as desktop_app
from desktop.launcher import PROJECT, ServerController
from desktop.storage import DEFAULT_SETTINGS, save_settings
from desktop.tinylm_backend import TINY_NAME

sys.path.insert(0, str(PROJECT / "src"))
from benchmark import peak_working_set  # noqa: E402


def until(predicate, seconds: float, label: str) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        QApplication.processEvents()
        if predicate():
            return
        QTest.qWait(30)
    raise TimeoutError(label)


def main() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    original_connect = socket.socket.connect
    def local_only(sock, address):
        if isinstance(address, tuple) and address[0] not in ("127.0.0.1", "::1", "localhost"):
            raise OSError(f"Non-loopback socket blocked during smoke test: {address}")
        return original_connect(sock, address)
    socket.socket.connect = local_only
    qt = QApplication([])
    qt.setQuitOnLastWindowClosed(False)
    result: dict = {"offline_guard": "Parent Qt process restricted to loopback sockets"}
    with tempfile.TemporaryDirectory() as folder:
        temp = Path(folder)
        settings = DEFAULT_SETTINGS.copy()
        settings["model"] = TINY_NAME
        settings["tinylm_max_tokens"] = 24
        settings["max_tokens"] = 16
        save_settings(temp / "settings.json", settings)
        with patch.object(desktop_app, "SETTINGS_FILE", temp / "settings.json"), \
             patch.object(desktop_app, "DB_FILE", temp / "history.sqlite3"), \
             patch.object(desktop_app, "ServerController",
                          lambda: ServerController(port=18082, data_dir=temp)):
            window = desktop_app.MainWindow()
            window.show()
            try:
                until(lambda: window.tiny_backend.ready and window.settings["model"] == TINY_NAME
                      and window.experimental_note.isVisible(),
                      50, "TinyLM did not load in Qt")
                result["tiny_initial_load"] = {
                    **window.tiny_backend.load_metrics,
                    "model_switch_seconds": window.last_model_switch_seconds,
                    "warning_visible": window.experimental_note.isVisible(),
                }
                assert result["tiny_initial_load"]["warning_visible"]
                window.composer.setPlainText("Once upon a time")
                window.send_button.click()
                until(lambda: window.chat_worker and not window.chat_worker.isRunning()
                      and window.last_metrics is not None, 30, "TinyLM chat did not finish")
                QApplication.processEvents()
                result["tiny_chat"] = {"response": window.current_answer,
                                       **window.last_metrics}
                assert window.current_answer and window.current_chat
                original_chat = window.current_chat
                window.refresh_history()
                match = next(window.history.item(i) for i in range(window.history.count())
                             if window.history.item(i).data(256) == original_chat)
                window.open_history(match)
                result["history_reopened"] = window.current_chat == original_chat
                assert result["history_reopened"]

                window.settings["tinylm_max_tokens"] = 100
                window.composer.setPlainText("One morning in the forest")
                window.send_button.click()
                until(lambda: window.chat_worker and window.chat_worker.isRunning(),
                      5, "TinyLM stop test did not start")
                window.stop_button.click()
                until(lambda: window.chat_worker and not window.chat_worker.isRunning(),
                      20, "TinyLM did not stop")
                result["tiny_stop"] = window.last_metrics
                assert result["tiny_stop"]["stopped"]

                qwen = "Qwen3.5 2B Q4 — default"
                window.model_combo.setCurrentText(qwen)
                until(lambda: window.settings["model"] == qwen and
                      window.controller.model_name == qwen, 160, "Qwen switch did not load")
                result["qwen_switch_seconds"] = window.last_model_switch_seconds
                result["tiny_released_for_qwen"] = not window.tiny_backend.ready
                assert result["tiny_released_for_qwen"]
                assert window.current_chat is None
                window.composer.setPlainText("Reply with the word ready.")
                window.send_button.click()
                until(lambda: window.chat_worker and not window.chat_worker.isRunning()
                      and window.last_metrics is not None, 90, "Qwen chat did not finish")
                result["qwen_chat"] = {"response": window.current_answer,
                                       **window.last_metrics}
                result["qwen_process_peak_bytes"] = (peak_working_set(window.controller.process.pid)
                                                     if window.controller.process else None)
                assert window.current_answer

                window.model_combo.setCurrentText(TINY_NAME)
                until(lambda: window.settings["model"] == TINY_NAME and
                      window.tiny_backend.ready, 50, "TinyLM reload did not finish")
                result["tiny_reload_seconds"] = window.last_model_switch_seconds
                result["qwen_released_for_tiny"] = window.controller.model_name is None
                assert result["qwen_released_for_tiny"]
                assert window.current_chat is None
                result["gui_process_peak_bytes"] = peak_working_set(os.getpid())
                window.grab().save(str(PROJECT / "desktop" / "results" / "tinylm-native-preview.png"))
            finally:
                window.close()
                until(lambda: window.shutdown_finished, 30, "Qt shutdown did not finish")
                result["shutdown"] = {"tiny_stopped": not window.tiny_backend.ready,
                                      "qwen_stopped": window.controller.process is None}
                assert all(result["shutdown"].values())
    output = PROJECT / "desktop" / "results" / "tinylm-gui-smoke-memory-20261012.json"
    if output.exists():
        raise FileExistsError(output)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
