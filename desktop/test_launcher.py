"""Small deterministic checks; the real llama-server smoke test is separate."""

from pathlib import Path
import unittest
from unittest.mock import patch

from desktop.launcher import (
    ServerController, matching_server, remove_webui_disable, replace_option,
)


class LauncherTests(unittest.TestCase):
    def test_webui_flag_removed_without_changing_other_options(self):
        command = ["llama-server", "-m", "model.gguf", "--no-webui", "-ngl", "99"]
        self.assertEqual(remove_webui_disable(command),
                         ["llama-server", "-m", "model.gguf", "-ngl", "99"])
        self.assertEqual(command[3], "--no-webui")

    def test_replace_option_updates_one_value(self):
        self.assertEqual(replace_option(["server", "-c", "2048"], "-c", "4096"),
                         ["server", "-c", "4096"])

    @patch("desktop.launcher.get_json")
    def test_attaches_only_to_matching_model(self, get_json):
        get_json.return_value = {"data": [{"id": "Qwen3.5-2B-Q4_K_M.gguf"}]}
        self.assertTrue(matching_server(18080, Path("Qwen3.5-2B-Q4_K_M.gguf")))
        self.assertFalse(matching_server(18080, Path("Qwen3-4B-Q4_K_M.gguf")))
        get_json.return_value = {"models": [{"model": "C:\\models\\Qwen3.5-2B-Q4_K_M.gguf"}]}
        self.assertTrue(matching_server(18080, Path("Qwen3.5-2B-Q4_K_M.gguf")))

    @patch("desktop.launcher.port_available", return_value=False)
    @patch("desktop.launcher.matching_server", return_value=False)
    def test_busy_unrelated_port_is_not_terminated(self, _match, _port):
        controller = ServerController()
        with patch("desktop.launcher.available_models", return_value={
            "test": (Path("test.gguf"), Path("test.json"))
        }):
            with self.assertRaisesRegex(OSError, "another process"):
                controller.start("test")
        self.assertIsNone(controller.process)

    def test_stop_does_not_touch_attached_server(self):
        controller = ServerController()
        controller.attached = True
        controller.model_name = "test"
        controller.stop()
        self.assertIsNone(controller.process)


if __name__ == "__main__":
    unittest.main()
