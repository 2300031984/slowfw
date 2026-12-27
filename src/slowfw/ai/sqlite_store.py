"""SQLite-backed MemoryStore adapter (stdlib only)."""

from __future__ import annotations

import json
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
            "created_at REAL NOT NULL"
            ")"
        )
        # Migrate any sessions that pre-date the sessions table.
        self._conn.execute(
            "INSERT OR IGNORE INTO sessions (session_id, created_at) "
            "SELECT DISTINCT session_id, ? FROM messages",
            (time.time(),),
        )
        self._conn.commit()
        # Enforce configured caps against pre-existing stored histories.
        self._enforce_caps()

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

    def save(self, session_id: str, messages: t.Sequence[Message]) -> None:
        msgs = list(messages)
        # Avoid evicting an existing session for an empty save.
        if not msgs:
            # Still record the session if it's new? Per review, avoid erasing.
            # Just do nothing for empty saves to prevent data loss.
            return

        trimmed = self._trim_messages(msgs)

        with self._lock:
            try:
                self._conn.execute("BEGIN")
                # Determine whether this is a new session.
                exists = (
                    self._conn.execute(
                        "SELECT 1 FROM sessions WHERE session_id = ?", (session_id,)
                    ).fetchone()
                    is not None
                )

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
                        "INSERT INTO sessions (session_id, created_at) VALUES (?, ?)",
                        (session_id, time.time()),
                    )

                # Clear existing
                self._conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
                for idx, msg in enumerate(trimmed):
                    self._conn.execute(
                        "INSERT INTO messages (session_id, idx, data) VALUES (?, ?, ?)",
                        (session_id, idx, self._serialize(msg)),
                    )
                self._conn.commit()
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
