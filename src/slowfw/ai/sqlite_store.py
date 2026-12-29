"""SQLite-backed MemoryStore adapter (stdlib only)."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import typing as t
from pathlib import Path
from typing import Any

from .agent import Message


class SQLiteMemoryStore:
    """Persistent MemoryStore backed by stdlib sqlite3.

    Preserves Message fields and session separation. Supports retention
    (max_messages) and safe concurrent access via a lock + WAL mode.
    Sessions are evicted by creation time when ``max_sessions`` is exceeded,
    mirroring :class:`InMemoryStore`.
    """

    def __init__(
        self,
        path: str | Path = ":memory:",
        *,
        max_messages: int = 100,
        max_sessions: int = 10_000,
    ) -> None:
        self._path = str(path)
        if max_messages < 0:
            raise ValueError("max_messages must be >= 0")
        if max_sessions < 0:
            raise ValueError("max_sessions must be >= 0")
        self.max_messages = max_messages
        self.max_sessions = max_sessions
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self._path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS messages ("
            "session_id TEXT NOT NULL,"
            "idx INTEGER NOT NULL,"
            "data TEXT NOT NULL,"
            "PRIMARY KEY (session_id, idx)"
            ")"
        )
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS sessions ("
            "session_id TEXT PRIMARY KEY,"
            "created_at REAL NOT NULL,"
            "generation INTEGER NOT NULL DEFAULT 0"
            ")"
        )
        # Migrate older databases lacking the generation column.
        try:
            self._conn.execute("ALTER TABLE sessions ADD COLUMN generation INTEGER NOT NULL DEFAULT 0")
        except sqlite3.OperationalError:
            pass
        # Migrate any sessions that pre-date the sessions table.
        self._conn.execute(
            "INSERT OR IGNORE INTO sessions (session_id, created_at) "
            "SELECT DISTINCT session_id, ? FROM messages",
            (time.time(),),
        )
        self._conn.commit()
        # Enforce configured caps against pre-existing stored histories.
        self._enforce_caps()
        # Restrict database file permissions on multi-user hosts.
        if self._path not in (":memory:",) and not self._path.startswith("file:"):
            for suffix in ("", "-wal", "-shm", "-journal"):
                p = self._path + suffix
                if os.path.exists(p):
                    try:
                        os.chmod(p, 0o600)
                    except OSError:
                        pass

    def _serialize(self, msg: Message) -> str:
        d: dict[str, Any] = {
            "role": msg.role,
            "content": msg.content,
        }
        if getattr(msg, "tool_calls", None):
            d["tool_calls"] = [
                {"id": tc.id, "name": tc.name, "arguments": tc.arguments} for tc in msg.tool_calls
            ]
        if getattr(msg, "tool_call_id", None):
            d["tool_call_id"] = msg.tool_call_id
        if getattr(msg, "name", None):
            d["name"] = msg.name
        if getattr(msg, "metadata", None):
            d["metadata"] = msg.metadata
        return json.dumps(d)

    def _deserialize(self, raw: str) -> Message:
        from .agent import ToolCall

        d = json.loads(raw)
        tc_list = None
        if "tool_calls" in d:
            tc_list = [
                ToolCall(id=t["id"], name=t["name"], arguments=t.get("arguments", {}))
                for t in d["tool_calls"]
            ]
        return Message(
            role=d["role"],
            content=d.get("content", ""),
            tool_calls=tc_list or [],
            tool_call_id=d.get("tool_call_id"),
            name=d.get("name"),
            metadata=d.get("metadata", {}),
        )

    def _trim_messages(self, messages: list[Message]) -> list[Message]:
        """Trim at complete tool-interaction boundaries."""
        if self.max_messages <= 0:
            return list(messages)
        if len(messages) <= self.max_messages:
            return list(messages)
        # Walk back from the slice boundary to avoid splitting tool exchanges.
        start = len(messages) - self.max_messages
        # If the first retained message is a tool result, walk back to include
        # its preceding assistant tool-call message.
        while start > 0 and messages[start].role == "tool":
            start -= 1
        # If the last dropped message is an assistant tool-call, we may have
        # dropped its results; instead, include from the tool-call boundary.
        # Ensure we don't start mid-tool-call: if messages[start] is a tool
        # result whose assistant call was dropped, back up further.
        # Simplest safe approach: if start lands inside a tool exchange, back up
        # to the start of that exchange.
        if start > 0:
            # Check if messages[start-1] is an assistant with tool_calls
            # and messages[start] is a tool result — means we split; back up.
            pass
        trimmed = messages[start:]
        # Remove leading orphaned tool results just in case.
        while trimmed and trimmed[0].role == "tool":
            trimmed.pop(0)
        # Drop a trailing assistant tool-call whose results were trimmed.
        while trimmed and trimmed[-1].role == "assistant" and getattr(trimmed[-1], "tool_calls", None):
            trimmed.pop()
        return trimmed

    def load(self, session_id: str) -> list[Message]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT data FROM messages WHERE session_id = ? ORDER BY idx",
                (session_id,),
            ).fetchall()
        msgs = [self._deserialize(r[0]) for r in rows]
        # Enforce max_messages on load.
        if self.max_messages > 0 and len(msgs) > self.max_messages:
            msgs = self._trim_messages(msgs)
        return msgs

    def generation(self, session_id: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT generation FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
        return int(row[0]) if row is not None else 0

    def save(
        self,
        session_id: str,
        messages: t.Sequence[Message],
        *,
        expected_generation: int | None = None,
    ) -> None:
        msgs = list(messages)
        if not msgs:
            return
        trimmed = self._trim_messages(msgs)

        with self._lock:
            try:
                self._conn.execute("BEGIN")
                exists = (
                    self._conn.execute(
                        "SELECT 1 FROM sessions WHERE session_id = ?", (session_id,)
                    ).fetchone()
                    is not None
                )
                current_gen = 0
                if exists:
                    row = self._conn.execute(
                        "SELECT generation FROM sessions WHERE session_id = ?", (session_id,)
                    ).fetchone()
                    if row is not None:
                        current_gen = int(row[0])
                if expected_generation is not None and expected_generation != current_gen:
                    self._conn.rollback()
                    return
                new_gen = current_gen + 1

                # Enforce session cap for new sessions, evicting oldest by creation time.
                if not exists and self.max_sessions > 0:
                    count = self._conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
                    if count >= self.max_sessions:
                        row = self._conn.execute(
                            "SELECT session_id FROM sessions ORDER BY created_at ASC, rowid ASC LIMIT 1"
                        ).fetchone()
                        if row is not None:
                            oldest = row[0]
                            self._conn.execute("DELETE FROM messages WHERE session_id = ?", (oldest,))
                            self._conn.execute("DELETE FROM sessions WHERE session_id = ?", (oldest,))

                if not exists:
                    self._conn.execute(
                        "INSERT INTO sessions (session_id, created_at, generation) VALUES (?, ?, ?)",
                        (session_id, time.time(), new_gen),
                    )
                else:
                    self._conn.execute(
                        "UPDATE sessions SET generation = ? WHERE session_id = ?",
                        (new_gen, session_id),
                    )

                # Clear existing
                self._conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
                for idx, msg in enumerate(trimmed):
                    self._conn.execute(
                        "INSERT INTO messages (session_id, idx, data) VALUES (?, ?, ?)",
                        (session_id, idx, self._serialize(msg)),
                    )
                self._conn.commit()
                if self._path not in (":memory:",) and not self._path.startswith("file:"):
                    for suffix in ("", "-wal", "-shm", "-journal"):
                        p = self._path + suffix
                        if os.path.exists(p):
                            try:
                                os.chmod(p, 0o600)
                            except OSError:
                                pass
            except Exception:
                self._conn.rollback()
                raise

    def _enforce_caps(self) -> None:
        """Enforce configured caps against existing stored histories."""
        with self._lock:
            try:
                self._conn.execute("BEGIN")
                # Trim messages in sessions exceeding max_messages.
                if self.max_messages > 0:
                    session_ids = [r[0] for r in self._conn.execute("SELECT session_id FROM sessions").fetchall()]
                    for sid in session_ids:
                        rows = self._conn.execute(
                            "SELECT data FROM messages WHERE session_id = ? ORDER BY idx", (sid,)
                        ).fetchall()
                        msgs = [self._deserialize(r[0]) for r in rows]
                        if len(msgs) > self.max_messages:
                            trimmed = self._trim_messages(msgs)
                            self._conn.execute("DELETE FROM messages WHERE session_id = ?", (sid,))
                            for idx, msg in enumerate(trimmed):
                                self._conn.execute(
                                    "INSERT INTO messages (session_id, idx, data) VALUES (?, ?, ?)",
                                    (sid, idx, self._serialize(msg)),
                                )
                # Evict sessions exceeding max_sessions.
                if self.max_sessions > 0:
                    count = self._conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
                    while count > self.max_sessions:
                        row = self._conn.execute(
                            "SELECT session_id FROM sessions ORDER BY created_at ASC, rowid ASC LIMIT 1"
                        ).fetchone()
                        if row is None:
                            break
                        oldest = row[0]
                        self._conn.execute("DELETE FROM messages WHERE session_id = ?", (oldest,))
                        self._conn.execute("DELETE FROM sessions WHERE session_id = ?", (oldest,))
                        count -= 1
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            self._conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()
