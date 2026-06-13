#!/usr/bin/env python3
"""Слой 0 — персистентность (День 7): SQLite-хранилище диалогов.

Появился НОВЫЙ нижний слой под транспортом/агентом/вебом: он отвечает за то,
чтобы история диалога пережила перезапуск процесса. В day6 история жила только
в памяти (dict {session_id: Agent}) и терялась при рестарте. Теперь источник
правды — файл SQLite, а память процесса лишь кэширует живые объекты Agent.

Три таблицы:
  users    — пользователь по имени (простая идентификация вводом имени);
  sessions — чат (сессия) пользователя, идентифицируется UUID;
  messages — реплики диалога (role/content) в порядке добавления.

Store ничего не знает про LLM и HTTP — только читает/пишет строки. Его, как и
LLMClient, создают один на процесс и инъектируют в Agent (DI).

Потокобезопасность: FastAPI зовёт блокирующие методы в threadpool, поэтому
соединение открыто с check_same_thread=False, а каждая операция сериализуется
через единый Lock — для демо этого достаточно.
"""

from __future__ import annotations

import sqlite3
import threading
import uuid

_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT UNIQUE NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS sessions (
    id         TEXT PRIMARY KEY,
    user_id    INTEGER NOT NULL REFERENCES users(id),
    title      TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS messages (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    role       TEXT NOT NULL,
    content    TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
CREATE INDEX IF NOT EXISTS idx_sessions_user    ON sessions(user_id, id);
"""


class Store:
    """SQLite-хранилище пользователей, сессий и сообщений."""

    def __init__(self, path: str = "day7.db") -> None:
        self.path = path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    # --- пользователи ---------------------------------------------------

    def get_or_create_user(self, name: str) -> dict:
        """Находит пользователя по имени или создаёт нового. Идемпотентно."""
        name = name.strip()
        if not name:
            raise ValueError("Имя пользователя не может быть пустым.")
        with self._lock:
            cur = self._conn.execute(
                "INSERT OR IGNORE INTO users(name) VALUES (?)", (name,)
            )
            if cur.rowcount == 0:  # уже был — достаём существующего
                row = self._conn.execute(
                    "SELECT id, name FROM users WHERE name = ?", (name,)
                ).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT id, name FROM users WHERE id = ?",
                    (cur.lastrowid,),
                ).fetchone()
            self._conn.commit()
            return {"id": row["id"], "name": row["name"]}

    def get_user(self, user_id: int) -> dict | None:
        """Пользователь по id, либо None."""
        with self._lock:
            row = self._conn.execute(
                "SELECT id, name FROM users WHERE id = ?", (user_id,)
            ).fetchone()
        return {"id": row["id"], "name": row["name"]} if row else None

    # --- сессии (чаты) --------------------------------------------------

    def create_session(self, user_id: int, title: str | None = None) -> str:
        """Создаёт новый чат, возвращает его UUID."""
        session_id = str(uuid.uuid4())
        with self._lock:
            self._conn.execute(
                "INSERT INTO sessions(id, user_id, title) VALUES (?, ?, ?)",
                (session_id, user_id, title),
            )
            self._conn.commit()
        return session_id

    def list_sessions(self, user_id: int) -> list[dict]:
        """Чаты пользователя (новые сверху) с числом сообщений и превью."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT s.id, s.title, s.created_at,
                       (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id)
                           AS msg_count,
                       (SELECT m.content FROM messages m
                          WHERE m.session_id = s.id AND m.role = 'user'
                          ORDER BY m.id LIMIT 1) AS first_user_msg
                FROM sessions s
                WHERE s.user_id = ?
                ORDER BY s.created_at DESC, s.rowid DESC
                """,
                (user_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def session_owner(self, session_id: str) -> int | None:
        """user_id владельца сессии, либо None если сессии нет."""
        with self._lock:
            row = self._conn.execute(
                "SELECT user_id FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
        return row["user_id"] if row else None

    def delete_session(self, session_id: str) -> bool:
        """Удаляет чат вместе с его сообщениями."""
        with self._lock:
            self._conn.execute(
                "DELETE FROM messages WHERE session_id = ?", (session_id,)
            )
            cur = self._conn.execute(
                "DELETE FROM sessions WHERE id = ?", (session_id,)
            )
            self._conn.commit()
            return cur.rowcount > 0

    # --- сообщения ------------------------------------------------------

    def load_messages(self, session_id: str) -> list[dict]:
        """Вся история чата в порядке добавления: [{role, content}, ...].

        Системную реплику тут НЕ храним — её агент собирает сам из промпта
        и имени пользователя. В БД лежат только user/assistant реплики.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT role, content FROM messages "
                "WHERE session_id = ? ORDER BY id",
                (session_id,),
            ).fetchall()
        return [{"role": r["role"], "content": r["content"]} for r in rows]

    def append_message(self, session_id: str, role: str, content: str) -> None:
        """Дописывает одну реплику в историю чата."""
        with self._lock:
            self._conn.execute(
                "INSERT INTO messages(session_id, role, content) "
                "VALUES (?, ?, ?)",
                (session_id, role, content),
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()
