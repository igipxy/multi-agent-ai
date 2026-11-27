"""Local SQLite conversations and explicit local preferences."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ChatStore:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY, title TEXT NOT NULL, model TEXT NOT NULL,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS messages (
                id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                content TEXT NOT NULL, created_at TEXT NOT NULL,
                FOREIGN KEY(conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_messages_conversation
                ON messages(conversation_id, created_at);
        """)
        self.db.commit()

    def create(self, title: str, model: str) -> str:
        chat_id, now = uuid.uuid4().hex, utc_now()
        with self.db:
            self.db.execute("INSERT INTO conversations VALUES (?, ?, ?, ?, ?)",
                            (chat_id, title[:120], model, now, now))
        return chat_id

    def list(self, query: str = "") -> list[dict]:
        pattern = f"%{query.replace('%', r'\%').replace('_', r'\_')}%"
        rows = self.db.execute("""
            SELECT c.id, c.title, c.model, c.updated_at FROM conversations c
            WHERE c.title LIKE ? ESCAPE '\\' OR EXISTS (
                SELECT 1 FROM messages m WHERE m.conversation_id=c.id
                AND m.content LIKE ? ESCAPE '\\')
            ORDER BY c.updated_at DESC, c.rowid DESC
        """, (pattern, pattern)).fetchall()
        return [dict(zip(("id", "title", "model", "updated_at"), row)) for row in rows]

    def messages(self, chat_id: str) -> list[dict]:
        rows = self.db.execute("""
            SELECT id, role, content, created_at FROM messages
            WHERE conversation_id=? ORDER BY rowid
        """, (chat_id,)).fetchall()
        return [dict(zip(("id", "role", "content", "created_at"), row)) for row in rows]

    def model_for_chat(self, chat_id: str) -> str:
        row = self.db.execute("SELECT model FROM conversations WHERE id=?", (chat_id,)).fetchone()
        if row is None:
            raise KeyError(chat_id)
        return row[0]

    def add_message(self, chat_id: str, role: str, content: str) -> str:
        message_id, now = uuid.uuid4().hex, utc_now()
        with self.db:
            self.db.execute("INSERT INTO messages VALUES (?, ?, ?, ?, ?)",
                            (message_id, chat_id, role, content, now))
            self.db.execute("UPDATE conversations SET updated_at=? WHERE id=?", (now, chat_id))
        return message_id

    def update_message(self, message_id: str, content: str) -> None:
        with self.db:
            self.db.execute("UPDATE messages SET content=? WHERE id=?", (content, message_id))

    def remove_message(self, message_id: str) -> None:
        with self.db:
            self.db.execute("DELETE FROM messages WHERE id=?", (message_id,))

    def rename(self, chat_id: str, title: str) -> None:
        with self.db:
            self.db.execute("UPDATE conversations SET title=?, updated_at=? WHERE id=?",
                            (title.strip()[:120], utc_now(), chat_id))

    def set_model(self, chat_id: str, model: str) -> None:
        with self.db:
            self.db.execute("UPDATE conversations SET model=?, updated_at=? WHERE id=?",
                            (model, utc_now(), chat_id))

    def delete(self, chat_id: str) -> None:
        with self.db:
            self.db.execute("DELETE FROM conversations WHERE id=?", (chat_id,))

    def export(self, chat_id: str, destination: Path) -> None:
        row = self.db.execute("SELECT title, model, created_at FROM conversations WHERE id=?",
                              (chat_id,)).fetchone()
        if row is None:
            raise KeyError(chat_id)
        messages = self.messages(chat_id)
        if destination.suffix.lower() == ".json":
            content = json.dumps({"title": row[0], "model": row[1],
                                  "created_at": row[2], "messages": messages},
                                 ensure_ascii=False, indent=2) + "\n"
        elif destination.suffix.lower() == ".md":
            content = f"# {row[0]}\n\nModel: {row[1]}\n\n" + "\n\n".join(
                f"## {item['role'].title()}\n\n{item['content']}" for item in messages) + "\n"
        else:
            raise ValueError("Export format must be .json or .md")
        destination.write_text(content, encoding="utf-8")

    def close(self) -> None:
        self.db.close()


DEFAULT_SETTINGS = {
    "model": "Qwen3.5 2B Q4 — default",
    "persona": "base",
    "system_prompt": "",
    "personality": "",
    "language": "follow user",
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "seed": 42,
    "max_tokens": 128,
    "tinylm_max_tokens": 32,
    "context_length": 2048,
    "cpu_threads": 8,
    "gpu_offload": 99,
    "save_history": True,
    "save_server_log": True,
    "theme": "dark",
}


def load_settings(path: Path) -> dict:
    if not path.exists():
        return DEFAULT_SETTINGS.copy()
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {**DEFAULT_SETTINGS, **raw}


def save_settings(path: Path, settings: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(settings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
