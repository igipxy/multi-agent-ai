"""Ultralocal AI: native, private Windows chat for the existing llama.cpp server."""

from __future__ import annotations

import html
import json
import re
import sys
import threading
import time
import uuid
from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal, QTimer
from PySide6.QtGui import QAction, QIcon, QKeySequence
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog,
    QFormLayout, QFrame, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QListWidget,
    QListWidgetItem, QMainWindow, QMenu, QMessageBox, QPlainTextEdit, QProgressBar,
    QPushButton, QScrollArea, QSpinBox, QDoubleSpinBox, QVBoxLayout,
    QWidget,
)

from desktop.launcher import (CONFIGS, DATA, PROJECT, ServerController,
                              available_models, load_config)
from desktop.storage import ChatStore, load_settings, save_settings
from desktop.streaming import stream_chat
from desktop.tinylm_backend import (TINY_NAME, WARNING, TinyLMBackend,
                                    available_chat_models)


SETTINGS_FILE = DATA / "settings.json"
DB_FILE = DATA / "conversations.sqlite3"


def selected_config(model_name: str) -> dict:
    config = load_config(available_models()[model_name][1])
    if model_name not in ("Qwen3.5 2B Q4 — default", "Qwen3 4B Q4 — quality"):
        config.pop("chat_template_kwargs", None)
        config["prompt_suffix"] = ""
    return config


def effective_system(settings: dict) -> str:
    parts = [settings.get("system_prompt", "").strip()]
    if settings.get("personality", "").strip():
        parts.append("Personality: " + settings["personality"].strip())
    language = settings.get("language", "follow user").strip()
    if language and language != "follow user":
        parts.append("Preferred response language: " + language)
    return "\n\n".join(part for part in parts if part)


class ModelWorker(QThread):
    ready = Signal(str)
    failed = Signal(str)

    def __init__(self, controller: ServerController, model: str, settings: dict,
                 tiny_backend: TinyLMBackend | None = None):
        super().__init__()
        self.controller, self.model, self.settings = controller, model, settings.copy()
        self.tiny_backend = tiny_backend
        self.cancel = threading.Event()
        self.load_seconds: float | None = None

    def run(self) -> None:
        try:
            started = time.perf_counter()
            if self.model == TINY_NAME:
                self.controller.stop()
                if self.tiny_backend is None:
                    raise RuntimeError("TinyLM backend is unavailable")
                self.tiny_backend.start(cancel=self.cancel)
                self.load_seconds = time.perf_counter() - started
                if not self.cancel.is_set():
                    self.ready.emit(self.model)
                return
            if self.tiny_backend is not None:
                self.tiny_backend.stop()
            overrides = {key: self.settings[key] for key in
                         ("context_length", "cpu_threads", "gpu_offload")}
            self.controller.start(self.model, overrides=overrides, cancel=self.cancel,
                                  log_enabled=self.settings["save_server_log"])
            self.load_seconds = time.perf_counter() - started
            if not self.cancel.is_set():
                self.ready.emit(self.model)
        except Exception as exc:
            if not self.cancel.is_set():
                self.failed.emit(str(exc))


class ChatWorker(QThread):
    piece = Signal(str)
    finished_result = Signal(dict)
    failed = Signal(str)

    def __init__(self, port: int, messages: list[dict], config: dict, sampling: dict,
                 tiny_backend: TinyLMBackend | None = None):
        super().__init__()
        self.port, self.messages = port, messages
        self.config, self.sampling = config, sampling
        self.tiny_backend = tiny_backend
        self.cancel = threading.Event()
        self.response_slot: list = []

    def run(self) -> None:
        try:
            if self.tiny_backend is not None:
                result = self.tiny_backend.stream(self.messages, self.sampling,
                                                  self.piece.emit, self.cancel)
            else:
                result = stream_chat(self.port, self.messages, self.config,
                                     self.sampling, self.piece.emit, self.cancel,
                                     self.response_slot)
            self.finished_result.emit(result)
        except Exception as exc:
            if self.cancel.is_set():
                self.finished_result.emit({"stopped": True})
            else:
                self.failed.emit(str(exc))

    def stop(self) -> None:
        self.cancel.set()
        if self.response_slot:
            try:
                self.response_slot[0].close()
            except OSError:
                pass


class Composer(QPlainTextEdit):
    send_requested = Signal()

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not (
            event.modifiers() & Qt.KeyboardModifier.ShiftModifier
        ):
            self.send_requested.emit()
            event.accept()
            return
        super().keyPressEvent(event)


def inline_markup(text: str) -> str:
    safe = html.escape(text)
    safe = re.sub(r"`([^`]+)`", r"<code>\1</code>", safe)
    safe = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", safe)
    safe = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<i>\1</i>", safe)
    lines = []
    for line in safe.splitlines():
        if line.startswith("### "):
            lines.append(f"<h3>{line[4:]}</h3>")
        elif line.startswith("## "):
            lines.append(f"<h2>{line[3:]}</h2>")
        elif line.startswith("# "):
            lines.append(f"<h1>{line[2:]}</h1>")
        elif line.startswith("- "):
            lines.append(f"&bull; {line[2:]}<br>")
        elif line.startswith("> "):
            lines.append(f"<blockquote>{line[2:]}</blockquote>")
        else:
            lines.append(line + "<br>")
    return "".join(lines)


class MessageCard(QFrame):
    def __init__(self, role: str, content: str, parent=None):
        super().__init__(parent)
        self.role, self.content = role, content
        self.setObjectName("userCard" if role == "user" else "assistantCard")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(18, 13, 18, 13)
        outer.setSpacing(9)
        head = QHBoxLayout()
        label = QLabel("You" if role == "user" else "ULTRALOCAL")
        label.setObjectName("messageRole")
        head.addWidget(label)
        head.addStretch()
        copy = QPushButton("Copy")
        copy.setObjectName("flatButton")
        copy.clicked.connect(lambda: QApplication.clipboard().setText(self.content))
        head.addWidget(copy)
        outer.addLayout(head)
        self.body = QVBoxLayout()
        self.body.setSpacing(7)
        outer.addLayout(self.body)
        self.render(content, streaming=False)

    def render(self, content: str, streaming: bool = False) -> None:
        self.content = content
        while self.body.count():
            item = self.body.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        if streaming:
            label = QLabel(content or "Thinking…")
            label.setWordWrap(True)
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            self.body.addWidget(label)
            return
        chunks = re.split(r"(?ms)^```([^\n]*)\n(.*?)^```\s*$", content)
        for index, chunk in enumerate(chunks):
            if index % 3 == 0:
                if not chunk.strip():
                    continue
                text = QLabel(inline_markup(chunk))
                text.setTextFormat(Qt.TextFormat.RichText)
                text.setWordWrap(True)
                text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
                self.body.addWidget(text)
            elif index % 3 == 1 and index + 1 < len(chunks):
                code = chunks[index + 1]
                row = QHBoxLayout()
                language = QLabel(chunk.strip() or "code")
                row.addWidget(language)
                row.addStretch()
                copy = QPushButton("Copy code")
                copy.setObjectName("flatButton")
                copy.clicked.connect(lambda _checked=False, value=code:
                                     QApplication.clipboard().setText(value))
                row.addWidget(copy)
                self.body.addLayout(row)
                editor = QPlainTextEdit(code.rstrip("\n"))
                editor.setReadOnly(True)
                editor.setObjectName("codeBlock")
                editor.setMaximumHeight(min(360, max(65, (code.count("\n") + 1) * 20 + 24)))
                self.body.addWidget(editor)


class SettingsDialog(QDialog):
    def __init__(self, current: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Local settings")
        self.resize(560, 660)
        self.values = current.copy()
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.persona = QComboBox()
        self.persona_paths: dict[str, Path] = {}
        for path in sorted((PROJECT / "personas").glob("*.json")):
            self.persona_paths[path.stem] = path
            self.persona.addItem(path.stem)
        if current["persona"] not in self.persona_paths:
            self.persona.addItem(current["persona"])
        self.persona.setCurrentText(current["persona"])
        self.persona.currentTextChanged.connect(self.apply_persona)
        row = QHBoxLayout()
        row.addWidget(self.persona)
        browse = QPushButton("Load JSON…")
        browse.clicked.connect(self.load_persona_file)
        row.addWidget(browse)
        form.addRow("Persona", row)
        self.prompt = QPlainTextEdit(current["system_prompt"])
        self.prompt.setMinimumHeight(105)
        form.addRow("System prompt", self.prompt)
        self.personality = QPlainTextEdit(current["personality"])
        self.personality.setMaximumHeight(58)
        form.addRow("Personality", self.personality)
        self.language = QComboBox()
        self.language.addItems(["follow user", "English", "Indonesian"])
        self.language.setCurrentText(current["language"])
        form.addRow("Language", self.language)
        self.temperature = self._double(current["temperature"], 0, 2, .05)
        self.top_p = self._double(current["top_p"], .01, 1, .05)
        self.top_k = self._int(current["top_k"], 0, 200)
        self.seed = self._int(current["seed"], -1, 2147483647)
        self.max_tokens = self._int(current["max_tokens"], 1, 4096)
        self.tinylm_max_tokens = self._int(current["tinylm_max_tokens"], 1, 127)
        self.context_length = self._int(current["context_length"], 256, 32768)
        self.cpu_threads = self._int(current["cpu_threads"], 1, 32)
        self.gpu_offload = self._int(current["gpu_offload"], 0, 999)
        for name, widget in (("Temperature", self.temperature), ("Top-p", self.top_p),
                             ("Top-k", self.top_k), ("Seed", self.seed),
                             ("Maximum tokens", self.max_tokens),
                             ("TinyLM output tokens", self.tinylm_max_tokens),
                             ("Context length", self.context_length),
                             ("CPU threads", self.cpu_threads),
                             ("GPU layers", self.gpu_offload)):
            form.addRow(name, widget)
        self.save_history = QCheckBox("Save conversations on this computer")
        self.save_history.setChecked(current["save_history"])
        form.addRow("History", self.save_history)
        self.save_server_log = QCheckBox("Save llama.cpp diagnostic log locally")
        self.save_server_log.setChecked(current["save_server_log"])
        form.addRow("Diagnostics", self.save_server_log)
        layout.addLayout(form)
        note = QLabel("Context, thread count, and GPU layers restart the owned Qwen model. "
                      "Base persona leaves its system prompt empty. TinyLM is a raw text "
                      "continuation model: it uses only the latest user text, temperature, "
                      "top-k, seed, and its own output-token limit. Its context is 128 tokens; "
                      "persona and top-p do not affect TinyLM.")
        note.setWordWrap(True)
        layout.addWidget(note)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save |
                                   QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _int(self, value, minimum, maximum):
        widget = QSpinBox()
        widget.setRange(minimum, maximum)
        widget.setValue(int(value))
        return widget

    def _double(self, value, minimum, maximum, step):
        widget = QDoubleSpinBox()
        widget.setRange(minimum, maximum)
        widget.setSingleStep(step)
        widget.setDecimals(2)
        widget.setValue(float(value))
        return widget

    def load_persona_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Load persona JSON", str(PROJECT / "personas"),
                                              "JSON files (*.json)")
        if path:
            sys.path.insert(0, str(PROJECT / "src"))
            from local_runtime import load_persona
            try:
                persona = load_persona(Path(path))
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                QMessageBox.warning(self, "Invalid persona", str(exc))
                return
            key = str(Path(path).resolve())
            self.persona_paths[key] = Path(path)
            self.persona.addItem(key)
            self.persona.setCurrentText(key)

    def apply_persona(self, key: str) -> None:
        path = self.persona_paths.get(key)
        if not path:
            return
        persona = json.loads(path.read_text(encoding="utf-8"))
        self.prompt.setPlainText(persona.get("system_prompt", ""))
        self.personality.setPlainText("" if persona.get("personality") == "model default"
                                      else persona.get("personality", ""))
        language = persona.get("language", "follow user")
        self.language.setCurrentText(language if language in ("English", "Indonesian") else "follow user")
        sampling = persona.get("sampling", {})
        for key, widget in (("temperature", self.temperature), ("top_p", self.top_p),
                            ("top_k", self.top_k), ("seed", self.seed),
                            ("max_tokens", self.max_tokens)):
            if key in sampling:
                widget.setValue(sampling[key])

    def accept(self) -> None:
        self.values.update({
            "persona": self.persona.currentText(),
            "system_prompt": self.prompt.toPlainText(),
            "personality": self.personality.toPlainText(),
            "language": self.language.currentText(),
            "temperature": self.temperature.value(), "top_p": self.top_p.value(),
            "top_k": self.top_k.value(), "seed": self.seed.value(),
            "max_tokens": self.max_tokens.value(),
            "tinylm_max_tokens": self.tinylm_max_tokens.value(),
            "context_length": self.context_length.value(),
            "cpu_threads": self.cpu_threads.value(), "gpu_offload": self.gpu_offload.value(),
            "save_history": self.save_history.isChecked(),
            "save_server_log": self.save_server_log.isChecked(),
        })
        super().accept()


class MainWindow(QMainWindow):
    shutdown_complete = Signal()

    def __init__(self):
        super().__init__()
        self.settings = load_settings(SETTINGS_FILE)
        self.store = ChatStore(DB_FILE)
        self.controller = ServerController()
        self.tiny_backend = TinyLMBackend()
        self.model_worker: ModelWorker | None = None
        self.chat_worker: ChatWorker | None = None
        self.current_chat: str | None = None
        self.messages: list[dict] = []
        self.cards: list[MessageCard] = []
        self.current_assistant_id: str | None = None
        self.current_answer = ""
        self.last_save = 0.0
        self.request_start = 0.0
        self.ui_ttft: float | None = None
        self.last_metrics: dict | None = None
        self.last_model_switch_seconds: float | None = None
        self.closing = False
        self.shutdown_finished = False
        self.setWindowTitle("Ultralocal AI")
        icon = PROJECT / "desktop" / "assets" / "ultralocal.png"
        if icon.is_file():
            self.setWindowIcon(QIcon(str(icon)))
        self.resize(1080, 760)
        self.setMinimumSize(720, 520)
        self._build()
        self.shutdown_complete.connect(self._finish_close)
        self._theme()
        self.refresh_history()
        QTimer.singleShot(0, lambda: self.load_model(self.settings["model"]))

    def _build(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        horizontal = QHBoxLayout(root)
        horizontal.setContentsMargins(0, 0, 0, 0)
        horizontal.setSpacing(0)
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(265)
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(17, 20, 17, 16)
        side.setSpacing(13)
        brand = QLabel("◈  ULTRALOCAL")
        brand.setObjectName("brand")
        side.addWidget(brand)
        subtitle = QLabel("Your AI. Your computer.")
        subtitle.setObjectName("muted")
        side.addWidget(subtitle)
        new = QPushButton("＋  New chat")
        new.setObjectName("primaryButton")
        new.clicked.connect(self.new_chat)
        side.addWidget(new)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search conversations")
        self.search.setFixedHeight(38)
        self.search.textChanged.connect(self.refresh_history)
        side.addWidget(self.search)
        self.history = QListWidget()
        self.history.itemClicked.connect(self.open_history)
        self.history.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.history.customContextMenuRequested.connect(self.history_menu)
        side.addWidget(self.history, 1)
        self.storage_note = QLabel("Saved locally" if self.settings["save_history"] else "History off")
        self.storage_note.setObjectName("muted")
        side.addWidget(self.storage_note)
        horizontal.addWidget(sidebar)

        main = QWidget()
        vertical = QVBoxLayout(main)
        vertical.setContentsMargins(24, 16, 24, 18)
        vertical.setSpacing(13)
        header = QHBoxLayout()
        title = QLabel("Chat")
        title.setObjectName("pageTitle")
        header.addWidget(title)
        header.addStretch()
        self.model_combo = QComboBox()
        self.model_combo.addItems(available_chat_models())
        self.model_combo.setCurrentText(self.settings["model"])
        self.model_combo.currentTextChanged.connect(self.model_changed)
        header.addWidget(self.model_combo)
        settings = QPushButton("Settings")
        settings.clicked.connect(self.open_settings)
        header.addWidget(settings)
        self.theme_button = QPushButton("☀" if self.settings["theme"] == "dark" else "☾")
        self.theme_button.clicked.connect(self.toggle_theme)
        header.addWidget(self.theme_button)
        vertical.addLayout(header)
        status_line = QHBoxLayout()
        self.status = QLabel("Starting local model…")
        self.status.setObjectName("muted")
        status_line.addWidget(self.status)
        status_line.addStretch()
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setFixedWidth(120)
        status_line.addWidget(self.progress)
        vertical.addLayout(status_line)
        self.experimental_note = QLabel(WARNING)
        self.experimental_note.setWordWrap(True)
        self.experimental_note.setObjectName("muted")
        self.experimental_note.setVisible(False)
        vertical.addWidget(self.experimental_note)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.canvas = QWidget()
        self.message_layout = QVBoxLayout(self.canvas)
        self.message_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.message_layout.setContentsMargins(20, 20, 20, 20)
        self.message_layout.setSpacing(15)
        self.scroll.setWidget(self.canvas)
        vertical.addWidget(self.scroll, 1)
        bottom = QFrame()
        bottom.setObjectName("composerFrame")
        compose = QVBoxLayout(bottom)
        self.composer = Composer()
        self.composer.setPlaceholderText("Ask anything locally…  Enter to send · Shift+Enter for a new line")
        self.composer.setMinimumHeight(74)
        self.composer.setMaximumHeight(150)
        self.composer.send_requested.connect(self.send)
        compose.addWidget(self.composer)
        actions = QHBoxLayout()
        self.regenerate_button = QPushButton("↻  Regenerate")
        self.regenerate_button.clicked.connect(self.regenerate)
        actions.addWidget(self.regenerate_button)
        actions.addStretch()
        self.stop_button = QPushButton("■  Stop")
        self.stop_button.clicked.connect(self.stop_generation)
        actions.addWidget(self.stop_button)
        self.send_button = QPushButton("Send  ➤")
        self.send_button.setObjectName("primaryButton")
        self.send_button.clicked.connect(self.send)
        actions.addWidget(self.send_button)
        compose.addLayout(actions)
        vertical.addWidget(bottom)
        horizontal.addWidget(main, 1)
        self._busy(True)
        self._shortcut("Ctrl+N", self.new_chat)
        self._shortcut("Ctrl+,", self.open_settings)
        self._shortcut("Escape", self.stop_generation)

    def _shortcut(self, keys: str, method) -> None:
        action = QAction(self)
        action.setShortcut(QKeySequence(keys))
        action.triggered.connect(method)
        self.addAction(action)

    def _theme(self) -> None:
        dark = self.settings["theme"] == "dark"
        colors = ({"bg": "#11151b", "side": "#171d25", "card": "#1e2631",
                   "user": "#20363e", "text": "#ecf3f4", "muted": "#9caeb5",
                   "border": "#31404d", "accent": "#4ed5ae", "code": "#0e1118"}
                  if dark else
                  {"bg": "#f6f8f8", "side": "#e9efef", "card": "#ffffff",
                   "user": "#e0f2ec", "text": "#18252b", "muted": "#5f7277",
                   "border": "#ccdadb", "accent": "#087d67", "code": "#e9eeee"})
        self.setStyleSheet(f"""
            QMainWindow, QWidget {{ background: {colors['bg']}; color: {colors['text']};
                                     font-family: 'Segoe UI'; font-size: 13px; }}
            QLabel {{ background: transparent; }}
            QFrame#sidebar {{ background: {colors['side']}; border-right: 1px solid {colors['border']}; }}
            QLabel#brand {{ color: {colors['accent']}; font-size: 18px; font-weight: 800; letter-spacing: 2px; }}
            QLabel#pageTitle {{ font-size: 21px; font-weight: 700; }}
            QLabel#muted {{ color: {colors['muted']}; }}
            QLabel#messageRole {{ color: {colors['accent']}; font-weight: 700; font-size: 11px; }}
            QPushButton, QComboBox, QSpinBox, QDoubleSpinBox {{ background: {colors['card']};
                color: {colors['text']}; border: 1px solid {colors['border']};
                border-radius: 8px; padding: 7px 10px; }}
            QPushButton:hover {{ border-color: {colors['accent']}; }}
            QPushButton#primaryButton {{ background: {colors['accent']}; color: #0e1920;
                border: none; font-weight: 700; }}
            QPushButton#flatButton {{ background: transparent; border: none;
                color: {colors['muted']}; font-size: 11px; }}
            QPlainTextEdit, QLineEdit, QListWidget {{ background: {colors['card']};
                color: {colors['text']}; border: 1px solid {colors['border']};
                border-radius: 8px; padding: 6px; selection-background-color: {colors['accent']}; }}
            QPlainTextEdit#codeBlock {{ background: {colors['code']}; font-family: Consolas; }}
            QFrame#composerFrame {{ background: {colors['card']}; border: 1px solid {colors['border']};
                border-radius: 12px; }}
            QFrame#assistantCard, QFrame#userCard {{ background: {colors['card']};
                border: 1px solid {colors['border']}; border-radius: 12px; }}
            QFrame#userCard {{ background: {colors['user']}; }}
            QScrollArea {{ border: none; }}
            QProgressBar {{ border: 1px solid {colors['border']}; border-radius: 5px; height: 8px; }}
            QProgressBar::chunk {{ background: {colors['accent']}; }}
        """)

    def _busy(self, value: bool) -> None:
        self.send_button.setEnabled(not value)
        self.stop_button.setEnabled(value and self.chat_worker is not None)
        self.regenerate_button.setEnabled(not value and bool(self.messages))
        self.model_combo.setEnabled(not value)
        self.progress.setVisible(value)

    def load_model(self, model: str) -> None:
        if self.chat_worker and self.chat_worker.isRunning():
            self.stop_generation()
        if self.model_worker and self.model_worker.isRunning():
            return
        self.status.setText(f"Loading {model} on this computer…")
        self._busy(True)
        self.model_worker = ModelWorker(self.controller, model, self.settings,
                                        self.tiny_backend)
        self.model_worker.ready.connect(self.model_ready)
        self.model_worker.failed.connect(self.model_failed)
        self.model_worker.start()

    def model_ready(self, model: str) -> None:
        self.last_model_switch_seconds = self.model_worker.load_seconds if self.model_worker else None
        previous = self.settings["model"]
        if (previous == TINY_NAME) != (model == TINY_NAME):
            self.new_chat()
        self.settings["model"] = model
        save_settings(SETTINGS_FILE, self.settings)
        if self.current_chat and self.settings["save_history"]:
            self.store.set_model(self.current_chat, model)
        self.experimental_note.setVisible(model == TINY_NAME)
        if model == TINY_NAME:
            self.status.setText(f"Ready · {model} · CPU · {WARNING}")
        else:
            self.status.setText(f"Ready · {model} · 127.0.0.1" +
                                (" · attached server" if self.controller.attached else ""))
        self._busy(False)

    def model_failed(self, error: str) -> None:
        self.status.setText("Model unavailable")
        self._busy(False)
        self.send_button.setEnabled(False)
        detail = ("Check the TinyLM checkpoint, tokenizer manifest, and local CPU runtime."
                  if self.model_combo.currentText() == TINY_NAME else
                  "Check the model file, llama-server executable, and server log. "
                  "Set GPU layers to 0 to try CPU mode after a Vulkan failure.")
        QMessageBox.warning(self, "Local model could not start", error + "\n\n" + detail)

    def model_changed(self, model: str) -> None:
        if model:
            self.load_model(model)

    def refresh_history(self) -> None:
        query = self.search.text().strip() if hasattr(self, "search") else ""
        chosen = self.current_chat
        self.history.clear()
        for item in self.store.list(query):
            row = QListWidgetItem(item["title"])
            row.setData(Qt.ItemDataRole.UserRole, item["id"])
            self.history.addItem(row)
            if item["id"] == chosen:
                self.history.setCurrentItem(row)

    def new_chat(self) -> None:
        if self.chat_worker and self.chat_worker.isRunning():
            self.stop_generation()
            self.status.setText("Stopping generation; choose New chat again when ready")
            return
        self.current_chat = None
        self.messages = []
        self.current_assistant_id = None
        self._render_messages()
        self.composer.setFocus()

    def open_history(self, item: QListWidgetItem) -> None:
        if self.chat_worker and self.chat_worker.isRunning():
            self.stop_generation()
            self.status.setText("Stopping generation; reopen the conversation when ready")
            return
        self.current_chat = item.data(Qt.ItemDataRole.UserRole)
        self.messages = self.store.messages(self.current_chat)
        self._render_messages()
        saved_model = self.store.model_for_chat(self.current_chat)
        if (saved_model == TINY_NAME) != (self.settings["model"] == TINY_NAME):
            self.status.setText(f"Viewing {saved_model} chat · switch to that model before sending")

    def history_menu(self, point) -> None:
        item = self.history.itemAt(point)
        if not item:
            return
        chat_id = item.data(Qt.ItemDataRole.UserRole)
        menu = QMenu(self)
        rename = menu.addAction("Rename")
        export_md = menu.addAction("Export Markdown")
        export_json = menu.addAction("Export JSON")
        delete = menu.addAction("Delete")
        chosen = menu.exec(self.history.mapToGlobal(point))
        if chosen == rename:
            title, ok = QInputDialog.getText(self, "Rename conversation", "Title:", text=item.text())
            if ok and title.strip():
                self.store.rename(chat_id, title)
                self.refresh_history()
        elif chosen in (export_md, export_json):
            suffix = ".md" if chosen == export_md else ".json"
            path, _ = QFileDialog.getSaveFileName(self, "Export conversation",
                str(Path.home() / (item.text()[:45] + suffix)),
                "Markdown (*.md)" if suffix == ".md" else "JSON (*.json)")
            if path:
                self.store.export(chat_id, Path(path).with_suffix(suffix))
        elif chosen == delete:
            if QMessageBox.question(self, "Delete conversation", "Delete this local conversation?") == QMessageBox.StandardButton.Yes:
                self.store.delete(chat_id)
                if self.current_chat == chat_id:
                    self.new_chat()
                self.refresh_history()

    def _render_messages(self) -> None:
        while self.message_layout.count():
            item = self.message_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.cards = []
        if not self.messages:
            welcome = QLabel("Your thoughts stay on this computer.\nWhat would you like to explore?")
            welcome.setAlignment(Qt.AlignmentFlag.AlignCenter)
            welcome.setObjectName("muted")
            welcome.setMinimumHeight(190)
            self.message_layout.addWidget(welcome)
        for item in self.messages:
            card = MessageCard(item["role"], item["content"])
            self.cards.append(card)
            self.message_layout.addWidget(card)
        self._scroll_bottom()

    def _scroll_bottom(self) -> None:
        QTimer.singleShot(20, lambda: self.scroll.verticalScrollBar().setValue(
            self.scroll.verticalScrollBar().maximum()))

    def send(self) -> None:
        prompt = self.composer.toPlainText().strip()
        if self.current_chat:
            saved_model = self.store.model_for_chat(self.current_chat)
            if (saved_model == TINY_NAME) != (self.settings["model"] == TINY_NAME):
                self.status.setText(f"Switch to {saved_model} before continuing this chat")
                return
        ready = (self.tiny_backend.ready if self.settings["model"] == TINY_NAME
                 else self.controller.model_name is not None)
        if not prompt or not ready or self.chat_worker and self.chat_worker.isRunning():
            return
        if self.settings["save_history"] and not self.current_chat:
            self.current_chat = self.store.create(prompt.splitlines()[0][:55], self.settings["model"])
        message = {"role": "user", "content": prompt, "id": uuid.uuid4().hex}
        if self.current_chat and self.settings["save_history"]:
            message["id"] = self.store.add_message(self.current_chat, "user", prompt)
        self.messages.append(message)
        self.composer.clear()
        self._begin_generation()

    def regenerate(self) -> None:
        if self.chat_worker and self.chat_worker.isRunning():
            return
        if self.messages and self.messages[-1]["role"] == "assistant":
            old = self.messages.pop()
            if self.current_chat and self.settings["save_history"]:
                self.store.remove_message(old["id"])
        if self.messages and self.messages[-1]["role"] == "user":
            self._begin_generation()

    def _begin_generation(self) -> None:
        self._render_messages()
        request_messages = []
        system = effective_system(self.settings)
        if system:
            request_messages.append({"role": "system", "content": system})
        request_messages.extend({"role": item["role"], "content": item["content"]}
                                for item in self.messages[-12:])
        self.current_answer = ""
        self.current_assistant_id = None
        self.last_metrics = None
        self.request_start = time.perf_counter()
        self.ui_ttft = None
        if self.current_chat and self.settings["save_history"]:
            self.current_assistant_id = self.store.add_message(self.current_chat, "assistant", "")
        card = MessageCard("assistant", "")
        self.cards.append(card)
        self.message_layout.addWidget(card)
        sampling = {key: self.settings[key] for key in
                    ("temperature", "top_p", "top_k", "seed", "max_tokens")}
        is_tiny = self.settings["model"] == TINY_NAME
        if is_tiny:
            sampling["max_tokens"] = self.settings["tinylm_max_tokens"]
        self.chat_worker = ChatWorker(self.controller.port, request_messages,
                                      {} if is_tiny else selected_config(self.settings["model"]),
                                      sampling, self.tiny_backend if is_tiny else None)
        self.chat_worker.piece.connect(self.on_piece)
        self.chat_worker.finished_result.connect(self.generation_done)
        self.chat_worker.failed.connect(self.generation_failed)
        self.chat_worker.start()
        self.status.setText("Generating locally…")
        self._busy(True)

    def on_piece(self, piece: str) -> None:
        if self.ui_ttft is None:
            self.ui_ttft = time.perf_counter() - self.request_start
        self.current_answer += piece
        self.cards[-1].render(self.current_answer, streaming=True)
        self._scroll_bottom()
        if self.current_assistant_id and time.monotonic() - self.last_save > 1:
            self.store.update_message(self.current_assistant_id, self.current_answer)
            self.last_save = time.monotonic()

    def generation_done(self, result: dict) -> None:
        self.last_metrics = {**result, "ui_visible_ttft_seconds": self.ui_ttft}
        if self.current_answer:
            item = {"role": "assistant", "content": self.current_answer,
                    "id": self.current_assistant_id or uuid.uuid4().hex}
            self.messages.append(item)
            if self.current_assistant_id:
                self.store.update_message(self.current_assistant_id, self.current_answer)
            self.cards[-1].render(self.current_answer)
        elif self.current_assistant_id:
            self.store.remove_message(self.current_assistant_id)
        self.current_assistant_id = None
        if result.get("stopped"):
            self.status.setText("Generation stopped")
        else:
            ttft = result.get("ttft_visible_seconds")
            status = f"Ready · first visible token {ttft:.2f}s" if ttft is not None else "Ready"
            trimmed = (result.get("usage") or {}).get("truncated_prompt_tokens", 0)
            if trimmed:
                status += f" · trimmed {trimmed} older prompt tokens to fit TinyLM context"
            self.status.setText(status)
        self._busy(False)
        self.refresh_history()

    def generation_failed(self, error: str) -> None:
        self.generation_done({"stopped": True})
        QMessageBox.warning(self, "Generation failed", error)

    def stop_generation(self) -> None:
        if self.chat_worker and self.chat_worker.isRunning():
            self.chat_worker.stop()
            self.status.setText("Stopping generation…")

    def open_settings(self) -> None:
        if self.chat_worker and self.chat_worker.isRunning():
            self.status.setText("Stop generation before changing settings")
            return
        if self.model_worker and self.model_worker.isRunning():
            self.status.setText("Wait for model loading before changing settings")
            return
        dialog = SettingsDialog(self.settings, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        old = self.settings.copy()
        self.settings = dialog.values
        save_settings(SETTINGS_FILE, self.settings)
        self.storage_note.setText("Saved locally" if self.settings["save_history"] else "History off")
        if old["save_history"] != self.settings["save_history"]:
            self.new_chat()
        if any(old[key] != self.settings[key] for key in
               ("context_length", "cpu_threads", "gpu_offload", "save_server_log")):
            if self.controller.attached:
                QMessageBox.information(self, "Existing server controls runtime settings",
                    "These settings were saved, but this app will not restart a server it did not start. "
                    "Stop that server yourself, then reopen Ultralocal AI to apply them.")
            else:
                self.controller.stop()
                self.load_model(self.settings["model"])

    def toggle_theme(self) -> None:
        self.settings["theme"] = "light" if self.settings["theme"] == "dark" else "dark"
        self.theme_button.setText("☀" if self.settings["theme"] == "dark" else "☾")
        save_settings(SETTINGS_FILE, self.settings)
        self._theme()

    def closeEvent(self, event) -> None:
        if self.closing:
            event.accept()
            return
        event.ignore()
        self.closing = True
        self.hide()
        if self.chat_worker:
            self.chat_worker.stop()
        if self.model_worker:
            self.model_worker.cancel.set()
        def shutdown():
            if self.chat_worker:
                self.chat_worker.wait(5000)
            if self.model_worker:
                self.model_worker.wait(15000)
            self.controller.stop()
            self.tiny_backend.stop()
            self.shutdown_complete.emit()
        threading.Thread(target=shutdown, daemon=True).start()

    def _finish_close(self) -> None:
        self.store.close()
        self.shutdown_finished = True
        QApplication.instance().quit()


def main() -> None:
    app = QApplication(sys.argv)
    app.setApplicationName("Ultralocal AI")
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
