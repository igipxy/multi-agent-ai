"""Deterministic checks for local history, streaming, lifecycle, and Qt controls."""

from __future__ import annotations

import io
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from desktop.launcher import PROJECT, ServerController, build_command
from desktop.storage import ChatStore, load_settings, save_settings
from desktop.streaming import prepare_messages, stream_chat


class StoreTests(unittest.TestCase):
    def test_save_reopen_search_rename_export_delete(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "chats.db"
            store = ChatStore(path)
            chat = store.create("First question", "2B")
            user = store.add_message(chat, "user", "Halo Bandung")
            assistant = store.add_message(chat, "assistant", "")
            store.update_message(assistant, "Hello from Bandung")
            self.assertEqual(len(store.list("Bandung")), 1)
            store.rename(chat, "Renamed")
            markdown = Path(folder) / "export.md"
            json_file = Path(folder) / "export.json"
            store.export(chat, markdown)
            store.export(chat, json_file)
            self.assertIn("Hello from Bandung", markdown.read_text(encoding="utf-8"))
            self.assertIn("Halo Bandung", json_file.read_text(encoding="utf-8"))
            store.close()
            reopened = ChatStore(path)
            self.assertEqual([m["id"] for m in reopened.messages(chat)], [user, assistant])
            self.assertEqual(reopened.model_for_chat(chat), "2B")
            reopened.delete(chat)
            self.assertEqual(reopened.list(), [])
            reopened.close()

    def test_settings_remain_local_and_merge_defaults(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "settings.json"
            settings = load_settings(path)
            self.assertEqual(settings["persona"], "base")
            self.assertEqual(settings["system_prompt"], "")
            settings["save_history"] = False
            save_settings(path, settings)
            self.assertFalse(load_settings(path)["save_history"])


class StreamingTests(unittest.TestCase):
    def test_model_specific_prompt_preparation(self):
        original = [{"role": "user", "content": "Hello"}]
        self.assertEqual(prepare_messages(original, {"prompt_suffix": ""})[0]["content"], "Hello")
        self.assertEqual(prepare_messages(original, {})[0]["content"], "Hello /no_think")
        self.assertEqual(original[0]["content"], "Hello")

    def test_streaming_emits_pieces_and_records_ttft(self):
        events = (b'data: {"choices":[{"delta":{"content":"Hi"}}]}\n'
                  b'data: {"choices":[{"delta":{"content":" there"}}]}\n'
                  b'data: [DONE]\n')
        received = []
        with patch("desktop.streaming.DIRECT_OPENER.open", return_value=io.BytesIO(events)) as open_url:
            result = stream_chat(18080, [{"role": "user", "content": "Hi"}],
                                 {"prompt_suffix": "", "chat_template_kwargs": {"enable_thinking": False}},
                                 {"temperature": 0.7}, received.append, threading.Event())
        self.assertEqual(received, ["Hi", " there"])
        self.assertEqual(result["response"], "Hi there")
        self.assertIsNotNone(result["ttft_visible_seconds"])
        self.assertIn("127.0.0.1:18080", open_url.call_args.args[0].full_url)


class LifecycleTests(unittest.TestCase):
    def test_switch_routes_between_owned_backends(self):
        from desktop.app import ModelWorker
        from desktop.tinylm_backend import TINY_NAME
        from desktop.storage import DEFAULT_SETTINGS

        class FakeQwen:
            def __init__(self):
                self.model_name = "Qwen3.5 2B Q4 — default"
                self.stops = 0
                self.starts = 0
            def stop(self):
                self.stops += 1
                self.model_name = None
            def start(self, model, **_):
                self.starts += 1
                self.model_name = model

        class FakeTiny:
            def __init__(self):
                self.starts = 0
                self.stops = 0
            def start(self, **_):
                self.starts += 1
            def stop(self):
                self.stops += 1

        qwen, tiny = FakeQwen(), FakeTiny()
        ModelWorker(qwen, TINY_NAME, DEFAULT_SETTINGS, tiny).run()
        self.assertEqual((qwen.stops, tiny.starts), (1, 1))
        ModelWorker(qwen, "Qwen3.5 2B Q4 — default", DEFAULT_SETTINGS, tiny).run()
        self.assertEqual((tiny.stops, qwen.starts), (1, 1))

    def test_config_preserves_phase1_native_request_controls(self):
        sys.path.insert(0, str(PROJECT / "src"))
        with patch("local_runtime.server_path", return_value=Path("llama-server.exe")):
            command = build_command("Qwen3.5 2B Q4 — default", 18080)
        self.assertIn("--no-webui", command)
        self.assertNotIn("--reasoning", command)
        self.assertEqual(command[command.index("--host") + 1], "127.0.0.1")
        self.assertEqual(command[command.index("-ngl") + 1], "99")

    @patch("desktop.launcher.port_available", return_value=False)
    @patch("desktop.launcher.matching_server", return_value=False)
    def test_unrelated_port_is_left_alone(self, _matching, _port):
        controller = ServerController()
        with self.assertRaisesRegex(OSError, "another process"):
            controller.start("Qwen3.5 2B Q4 — default")
        self.assertIsNone(controller.process)

    @patch("desktop.launcher.port_available", return_value=False)
    @patch("desktop.launcher.matching_server", return_value=True)
    def test_matching_external_server_is_not_terminated(self, _matching, _port):
        controller = ServerController()
        controller.start("Qwen3.5 2B Q4 — default")
        self.assertTrue(controller.attached)
        controller.stop()
        self.assertIsNone(controller.process)


class QtTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def test_markdown_is_escaped_and_code_can_be_copied(self):
        from desktop.app import MessageCard, inline_markup
        from PySide6.QtWidgets import QPushButton
        from PySide6.QtWidgets import QApplication
        self.assertNotIn("<img", inline_markup('<img src="https://example.com/x">'))
        card = MessageCard("assistant", "```python\nprint('ok')\n```")
        self.assertEqual(card.content.startswith("```python"), True)
        self.assertGreater(card.body.count(), 0)
        copy_code = next(button for button in card.findChildren(QPushButton)
                         if button.text() == "Copy code")
        copy_code.click()
        self.assertEqual(QApplication.clipboard().text(), "print('ok')\n")
        card.deleteLater()

    def test_persona_settings_and_keyboard_shortcut(self):
        from desktop.app import Composer, SettingsDialog, effective_system
        from desktop.storage import DEFAULT_SETTINGS
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QSignalSpy, QTest
        sys.path.insert(0, str(PROJECT / "src"))
        from local_runtime import load_persona, system_message
        dialog = SettingsDialog(DEFAULT_SETTINGS.copy())
        self.assertEqual(dialog.prompt.toPlainText(), "")
        self.assertIn("maximum_freedom", dialog.persona_paths)
        dialog.persona.setCurrentText("maximum_freedom")
        freedom = load_persona(PROJECT / "personas" / "maximum_freedom.json")
        self.assertEqual(dialog.prompt.toPlainText(), freedom["system_prompt"])
        self.assertEqual(dialog.personality.toPlainText(), "")
        self.assertEqual(effective_system({"system_prompt": dialog.prompt.toPlainText(),
                                           "personality": dialog.personality.toPlainText(),
                                           "language": dialog.language.currentText()}),
                         system_message(freedom))
        dialog.persona.setCurrentText("base")
        self.assertEqual(dialog.prompt.toPlainText(), "")
        dialog.persona.setCurrentText("open_direct_v2")
        self.assertNotEqual(dialog.prompt.toPlainText(), "")
        with patch("desktop.app.QFileDialog.getOpenFileName",
                   return_value=(str(PROJECT / "personas" / "open_direct_v2.json"), "JSON files")):
            dialog.load_persona_file()
        self.assertEqual(dialog.persona.currentText(),
                         str((PROJECT / "personas" / "open_direct_v2.json").resolve()))
        dialog.temperature.setValue(0.45)
        dialog.save_history.setChecked(False)
        dialog.accept()
        self.assertEqual(dialog.values["temperature"], 0.45)
        self.assertFalse(dialog.values["save_history"])
        composer = Composer()
        composer.show()
        spy = QSignalSpy(composer.send_requested)
        QTest.keyClicks(composer, "Hi")
        QTest.keyClick(composer, Qt.Key.Key_Return)
        self.assertEqual(spy.count(), 1)
        self.assertEqual(composer.toPlainText(), "Hi")
        QTest.keyClick(composer, Qt.Key.Key_Return, Qt.KeyboardModifier.ShiftModifier)
        self.assertIn("\n", composer.toPlainText())
        composer.close()

    def test_theme_and_sidebar_search(self):
        from desktop import app as desktop_app
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(desktop_app, "DB_FILE", Path(folder) / "chats.db"), \
                 patch.object(desktop_app, "SETTINGS_FILE", Path(folder) / "settings.json"), \
                 patch.object(desktop_app.MainWindow, "load_model", lambda self, model: None):
                window = desktop_app.MainWindow()
                initial = window.settings["theme"]
                window.toggle_theme()
                self.assertNotEqual(window.settings["theme"], initial)
                chat = window.store.create("Needle title", "2B")
                window.store.create("Another title", "2B")
                window.search.setText("Needle")
                self.assertEqual(window.history.count(), 1)
                self.assertEqual(window.history.item(0).data(256), chat)
                window.store.close()
                window.deleteLater()

    def test_tinylm_switch_keeps_saved_chats_separate(self):
        from desktop import app as desktop_app
        from desktop.tinylm_backend import TINY_NAME
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(desktop_app, "DB_FILE", Path(folder) / "chats.db"), \
                 patch.object(desktop_app, "SETTINGS_FILE", Path(folder) / "settings.json"), \
                 patch.object(desktop_app.MainWindow, "load_model", lambda self, model: None):
                window = desktop_app.MainWindow()
                first = window.store.create("Qwen chat", window.settings["model"])
                window.current_chat = first
                window.messages = [{"role": "user", "content": "Qwen prompt", "id": "1"}]
                window.model_ready(TINY_NAME)
                self.assertIsNone(window.current_chat)
                self.assertEqual(window.messages, [])
                self.assertTrue(window.experimental_note.isVisible() if window.isVisible() else
                                window.experimental_note.isHidden() is False)
                tiny_chat = window.store.create("Tiny chat", TINY_NAME)
                window.current_chat = tiny_chat
                window.messages = [{"role": "user", "content": "Tiny prompt", "id": "2"}]
                window.model_ready("Qwen3.5 2B Q4 — default")
                self.assertIsNone(window.current_chat)
                self.assertEqual({item["id"] for item in window.store.list()}, {first, tiny_chat})
                window.refresh_history()
                item = next(window.history.item(i) for i in range(window.history.count())
                            if window.history.item(i).data(256) == tiny_chat)
                window.open_history(item)
                before = list(window.messages)
                window.composer.setPlainText("Continue")
                window.send()
                self.assertEqual(window.messages, before)
                self.assertIn("Switch to TinyLM", window.status.text())
                window.store.close()
                window.deleteLater()


if __name__ == "__main__":
    unittest.main()
