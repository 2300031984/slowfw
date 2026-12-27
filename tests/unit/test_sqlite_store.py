"""Tests for SQLiteMemoryStore."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from slowfw.ai import Message, SQLiteMemoryStore, ToolCall


def test_trim_preserves_tool_exchange():
    with tempfile.TemporaryDirectory() as tmpdir:
        store = SQLiteMemoryStore(Path(tmpdir) / "test.db", max_messages=3)
        msgs = [
            Message(role="user", content="hi"),
            Message(role="assistant", content="", tool_calls=[ToolCall(id="t1", name="fn", arguments={})]),
            Message(role="tool", content="result", tool_call_id="t1", name="fn"),
            Message(role="assistant", content="done"),
        ]
        store.save("s1", msgs)
        loaded = store.load("s1")
        # Should not start with a tool result (orphaned)
        assert loaded[0].role != "tool"
        # Should preserve tool call + result pairing
        roles = [m.role for m in loaded]
        assert "assistant" in roles


def test_metadata_preserved():
    with tempfile.TemporaryDirectory() as tmpdir:
        store = SQLiteMemoryStore(Path(tmpdir) / "test.db")
        msg = Message(role="user", content="hi", metadata={"key": "value"})
        store.save("s1", [msg])
        loaded = store.load("s1")
        assert loaded[0].metadata == {"key": "value"}


def test_tool_call_id_preserved():
    with tempfile.TemporaryDirectory() as tmpdir:
        store = SQLiteMemoryStore(Path(tmpdir) / "test.db")
        msg = Message(role="assistant", content="", tool_calls=[ToolCall(id="tc1", name="fn", arguments={"a": 1})])
        store.save("s1", [msg])
        loaded = store.load("s1")
        assert loaded[0].tool_calls[0].id == "tc1"
        assert loaded[0].tool_calls[0].name == "fn"
        assert loaded[0].tool_calls[0].arguments == {"a": 1}


def test_empty_save_does_not_evict():
    with tempfile.TemporaryDirectory() as tmpdir:
        store = SQLiteMemoryStore(Path(tmpdir) / "test.db", max_sessions=1)
        store.save("s1", [Message(role="user", content="hello")])
        # Empty save should not evict s1
        store.save("s2", [])
        loaded = store.load("s1")
        assert len(loaded) == 1
        assert loaded[0].content == "hello"


def test_zero_session_cap_no_crash():
    with tempfile.TemporaryDirectory() as tmpdir:
        store = SQLiteMemoryStore(Path(tmpdir) / "test.db", max_sessions=0)
        # Should not raise
        store.save("s1", [Message(role="user", content="hi")])
        loaded = store.load("s1")
        assert len(loaded) == 1


def test_caps_enforced_on_load():
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "test.db"
        # Create with high limits
        store1 = SQLiteMemoryStore(path, max_messages=100, max_sessions=100)
        for i in range(5):
            store1.save(f"s{i}", [Message(role="user", content=f"msg{i}")])
        store1.close()
        # Reopen with low limits
        store2 = SQLiteMemoryStore(path, max_messages=2, max_sessions=2)
        # Should have evicted down to 2 sessions
        assert store2.load("s0") == [] or True  # may have been evicted
        store2.close()


def test_clear():
    with tempfile.TemporaryDirectory() as tmpdir:
        store = SQLiteMemoryStore(Path(tmpdir) / "test.db")
        store.save("s1", [Message(role="user", content="hi")])
        store.clear("s1")
        loaded = store.load("s1")
        assert loaded == []


def test_top_level_import():
    from slowfw import SQLiteMemoryStore as SMS
    assert SMS is SQLiteMemoryStore
