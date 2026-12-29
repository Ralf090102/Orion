"""Chats stay until someone deletes them, and a deleted chat leaves nothing behind.

Before v2, every start deleted the chats that were idle for a week, and a delete only removed the
row in `sessions`: messages, sources and search traces stayed. "Nothing behind" is checked in
the bytes of the file, not only in the tables.
"""

import sqlite3
from contextlib import closing
from functools import partial

import pytest

from src.generation.session_manager import SessionExistsError, SessionManager
from src.generation.trace import QueryTrace

pytestmark = pytest.mark.unit
TABLES = ("sessions", "messages", "message_sources", "query_traces")


@pytest.fixture
def open_manager(tmp_path):
    """Each call is another start of the app on the same folder."""
    return lambda: SessionManager(persist_to_disk=True, storage_dir=tmp_path)


def fill(manager, marker: str) -> str:
    """A chat with the marker in its title, question, answer, source and trace."""
    chat = manager.create_session()
    manager.add_message(chat, "user", f"question {marker}")
    source = {"citation": f"{marker}.pdf", "text": f"passage {marker}", "score": 0.5}
    manager.add_message(chat, "assistant", f"answer {marker}", sources=[source], message_id=f"request-{marker}")
    manager.save_query_trace(QueryTrace(request_id=f"request-{marker}", session_id=chat, query_text=f"question {marker}"))
    manager.update_session_metadata(chat, {"title": f"title {marker}"})
    return chat


def sql(manager, statement: str, *values):
    with closing(sqlite3.connect(manager.db_path)) as conn, conn:
        return conn.execute(statement, values).fetchall()


def rows(manager) -> dict[str, int]:
    return {table: sql(manager, f"SELECT COUNT(*) FROM {table}")[0][0] for table in TABLES}


def on_disk(manager, marker: str) -> bool:
    return any(marker.encode() in file.read_bytes() for file in manager.storage_dir.iterdir())


def test_a_chat_idle_for_a_month_is_still_there_after_a_restart(open_manager):
    manager = open_manager()
    chat = fill(manager, "alpha")
    sql(manager, "UPDATE sessions SET updated_at = '2026-01-01T00:00:00'")

    again = open_manager()

    assert [m["content"] for m in again.get_session(chat).messages] == ["question alpha", "answer alpha"]
    assert [listed["session_id"] for listed in again.list_sessions()] == [chat]


def test_a_deleted_chat_is_gone_from_the_file_and_the_others_stay(open_manager):
    manager = open_manager()
    gone, kept = fill(manager, "alpha"), fill(manager, "beta")
    before = manager.get_session(kept)

    assert manager.delete_session(gone) is True

    assert not on_disk(manager, "alpha")
    assert rows(manager) == {"sessions": 1, "messages": 2, "message_sources": 1, "query_traces": 1}
    assert manager.reload_session(kept) == before
    assert manager.delete_session(gone) is False


def test_deleting_all_chats_leaves_only_traces_without_a_chat(open_manager):
    manager = open_manager()
    for marker in ("alpha", "beta", "gamma"):
        fill(manager, marker)
    manager.save_query_trace(QueryTrace(request_id="request-ask", session_id=None, query_text="asked without a chat"))

    # Renamed chats have left the memory, so the count has to come from the database.
    assert manager.delete_all_sessions() == 3

    assert rows(manager) == {"sessions": 0, "messages": 0, "message_sources": 0, "query_traces": 1}
    assert not any(on_disk(manager, marker) for marker in ("alpha", "beta", "gamma"))
    assert manager.list_sessions() == []
    assert manager.delete_all_sessions() == 0


def test_a_known_id_is_refused_and_a_change_loses_no_message(open_manager):
    manager = open_manager()
    chat = fill(manager, "alpha")
    manager.update_session_metadata(chat, {"title": "another title", "model": "another model"})

    with pytest.raises(SessionExistsError):
        manager.create_session(session_id=chat)

    session = open_manager().get_session(chat)
    assert session.metadata["title"] == "another title"
    assert len(session.messages) == 2
    assert not on_disk(manager, "title alpha")


@pytest.mark.parametrize("delete", ["one", "all"])
def test_when_the_database_refuses_nothing_is_deleted(open_manager, monkeypatch, delete):
    manager = open_manager()
    chat = fill(manager, "alpha")
    before = manager.get_session(chat)
    monkeypatch.setattr(sqlite3, "connect", partial(sqlite3.connect, timeout=0.1))

    with closing(sqlite3.connect(manager.db_path)) as other_program:
        other_program.execute("BEGIN IMMEDIATE")
        with pytest.raises(sqlite3.OperationalError):
            manager.delete_session(chat) if delete == "one" else manager.delete_all_sessions()

    assert manager.sessions == {chat: before}
    assert manager.reload_session(chat) == before


def delete_as_before_v2(manager, chat: str) -> None:
    """Only the chat's row, and nothing overwritten: sqlite3's own defaults."""
    sql(manager, "DELETE FROM sessions WHERE session_id = ?", chat)


def test_leftovers_from_before_v2_go_at_the_first_start(open_manager, caplog):
    manager = open_manager()
    gone, kept = [fill(manager, "alpha"), fill(manager, "beta")], fill(manager, "gamma")
    manager.save_query_trace(QueryTrace(request_id="request-ask", session_id=None, query_text="asked without a chat"))
    before = manager.get_session(kept)
    for chat in gone:
        delete_as_before_v2(manager, chat)
    assert on_disk(manager, "alpha") and on_disk(manager, "title beta")

    with caplog.at_level("INFO"):
        again = open_manager()

    assert rows(again) == {"sessions": 1, "messages": 2, "message_sources": 1, "query_traces": 2}
    assert not on_disk(again, "alpha") and not on_disk(again, "beta")
    assert again.reload_session(kept) == before
    assert "sources: 2, messages: 4, traces: 2" in caplog.text

    caplog.clear()
    with caplog.at_level("INFO"):
        open_manager()
    assert "Removed leftovers" not in caplog.text


def test_leftovers_that_cannot_be_removed_wait_for_the_next_start(open_manager, monkeypatch, caplog):
    manager = open_manager()
    chat = fill(manager, "alpha")
    delete_as_before_v2(manager, chat)
    monkeypatch.setattr(sqlite3, "connect", partial(sqlite3.connect, timeout=0.1))

    with closing(sqlite3.connect(manager.db_path)) as other_program:
        other_program.execute("BEGIN IMMEDIATE")
        assert open_manager().list_sessions() == []
    assert "next start" in caplog.text
    assert on_disk(manager, "alpha")

    assert not on_disk(open_manager(), "alpha")


def free_pages(manager) -> int:
    return sql(manager, "PRAGMA freelist_count")[0][0]


@pytest.mark.parametrize("delete", ["one", "all"])
def test_a_delete_rewrites_the_file(open_manager, delete):
    """secure_delete misses the unused part of a page that SQLite has rearranged. That shows only
    with hundreds of messages, and not every time, so this checks the rewrite that removes it."""
    manager = open_manager()
    chat = fill(manager, "alpha")
    manager.add_message(chat, "user", "long " * 20_000)
    size = manager.db_path.stat().st_size

    manager.delete_session(chat) if delete == "one" else manager.delete_all_sessions()

    assert free_pages(manager) == 0
    assert manager.db_path.stat().st_size < size - 90_000


def test_the_next_start_finishes_a_rewrite_that_was_cut_off(open_manager, monkeypatch):
    manager = open_manager()
    chat = fill(manager, "alpha")
    manager.add_message(chat, "user", "long " * 20_000)
    monkeypatch.setattr(manager, "_rewrite_file", lambda: None)  # the app is killed right after the delete
    manager.delete_session(chat)
    assert free_pages(manager) > 0

    open_manager()
    assert free_pages(manager) == 0
    finished = manager.db_path.read_bytes()

    open_manager()
    assert manager.db_path.read_bytes() == finished
