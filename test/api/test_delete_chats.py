"""Creating and deleting chats over the API, with the real SessionManager on a temporary database."""

import sqlite3
from contextlib import closing
from functools import partial

import pytest

from backend.dependencies import get_session_manager_dependency
from src.generation.session_manager import SessionManager

pytestmark = pytest.mark.unit
CHATS = "/api/chat/sessions"


@pytest.fixture
def manager(client, tmp_path):
    manager = SessionManager(persist_to_disk=True, storage_dir=tmp_path)
    client.app.dependency_overrides[get_session_manager_dependency] = lambda: manager
    return manager


def titled_chat(client, manager) -> str:
    chat = client.post(CHATS, json={}).json()["session"]["session_id"]
    manager.add_message(chat, "user", "question")
    manager.update_session_metadata(chat, {"title": "a title"})  # as after the first answer: out of the memory
    return chat


def listed(client) -> list[str]:
    return [chat["session_id"] for chat in client.get(CHATS).json()["sessions"]]


def test_an_id_that_exists_is_refused_and_the_chat_stays(client, manager):
    chat = titled_chat(client, manager)

    assert client.post(CHATS, json={"session_id": chat}).status_code == 409
    assert client.get(f"{CHATS}/{chat}").json()["total_messages"] == 1


def test_one_chat_and_then_all(client, manager):
    chats = [titled_chat(client, manager) for _ in range(3)]

    assert client.delete(f"{CHATS}/{chats[0]}").status_code == 200
    assert client.delete(f"{CHATS}/{chats[0]}").status_code == 404
    assert sorted(listed(client)) == sorted(chats[1:])

    response = client.delete(CHATS)
    assert (response.status_code, response.json()["deleted_count"]) == (200, 2)
    assert listed(client) == []


@pytest.mark.parametrize("lock", ["IMMEDIATE", "EXCLUSIVE"])  # others may still read, or not even that
@pytest.mark.parametrize("which", ["one", "all"])
def test_a_locked_database_is_an_error_and_the_chat_stays(client, manager, monkeypatch, lock, which):
    chat = titled_chat(client, manager)
    monkeypatch.setattr(sqlite3, "connect", partial(sqlite3.connect, timeout=0.1))

    with closing(sqlite3.connect(manager.db_path)) as other_program:
        other_program.execute(f"BEGIN {lock}")
        response = client.delete(f"{CHATS}/{chat}" if which == "one" else CHATS)

    assert response.status_code == 500
    assert "locked" in response.json()["detail"]
    assert listed(client) == [chat]
    assert client.get(f"{CHATS}/{chat}").json()["total_messages"] == 1
