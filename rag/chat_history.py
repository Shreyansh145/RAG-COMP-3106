"""Local chat storage. Each browser profile has its own database."""

from contextlib import closing, contextmanager
import json
from pathlib import Path
import sqlite3
from uuid import UUID


class ChatHistory:
    def __init__(self, directory: Path, browser_id: str):
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / f"{UUID(browser_id).hex}.sqlite3"
        with self.connection() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS chats (
                    id INTEGER PRIMARY KEY, document_id TEXT, title TEXT
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY, chat_id INTEGER NOT NULL REFERENCES chats(id),
                    message TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS messages_by_chat ON messages(chat_id, id);
            """)

    @contextmanager
    def connection(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.row_factory = sqlite3.Row
            yield db

    def chats(self):
        with self.connection() as db:
            return {row["id"]: dict(row) for row in db.execute("SELECT * FROM chats ORDER BY id DESC")}

    def create(self, document_id=None):
        with self.connection() as db:
            return db.execute("INSERT INTO chats(document_id) VALUES (?)", (document_id,)).lastrowid

    def set_document(self, chat_id, document_id):
        with self.connection() as db:
            db.execute("UPDATE chats SET document_id = ? WHERE id = ?", (document_id, chat_id))

    def messages(self, chat_id):
        with self.connection() as db:
            rows = db.execute("SELECT message FROM messages WHERE chat_id = ? ORDER BY id", (chat_id,))
            return [json.loads(row["message"]) for row in rows]

    def append(self, chat_id, messages):
        with self.connection() as db:
            db.executemany("INSERT INTO messages(chat_id, message) VALUES (?, ?)",
                           [(chat_id, json.dumps(message)) for message in messages])
            title = next((m["content"] for m in messages if m["role"] == "user"), None)
            if title:
                db.execute("UPDATE chats SET title = ? WHERE id = ? AND title IS NULL",
                           (" ".join(title.split())[:70], chat_id))

    def clear(self, chat_id):
        with self.connection() as db:
            db.execute("DELETE FROM messages WHERE chat_id = ?", (chat_id,))
            db.execute("UPDATE chats SET title = NULL WHERE id = ?", (chat_id,))
