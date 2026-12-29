"""An answer belongs to its chat, not to the socket that asked: over the real app, socket and session manager.

The model is faked: it says its words one by one, and waits before each until the test lets it go on.
"""

import threading
import time

import pytest
from chat_app import ask, new_chat, socket, state, until

pytestmark = pytest.mark.unit


def wait_until_saved(client, chat, seconds=5):
    end = time.monotonic() + seconds
    while state(client, chat)[0] and time.monotonic() < end:
        time.sleep(0.01)


def test_everything_of_an_answer_carries_its_id(client, chats, model):
    chat = new_chat(chats)
    model.let_go()
    with socket(client, chat) as ws:
        ask(ws, "one")
        first = until(ws, "done")
        ask(ws, "two")  # right after "done": the chat is free
        second = until(ws, "done")

    assert [e["type"] for e in first] == ["started", *["token"] * 4, "metadata", "done"]
    assert len({e["request_id"] for e in first}) == 1
    assert len({e["request_id"] for e in second}) == 1
    assert first[0]["request_id"] != second[0]["request_id"]


def test_the_answer_goes_on_when_its_socket_closes(client, chats, model):
    chat = new_chat(chats)
    with socket(client, chat) as ws:
        ask(ws, "why")
        model.let_go(2)
        until(ws, "token"), until(ws, "token")
        assert state(client, chat) == (True, ["why"])

    assert state(client, chat) == (True, ["why"])
    model.let_go()
    wait_until_saved(client, chat)
    assert state(client, chat) == (False, ["why", "why 1 2 3"])


def test_one_answer_per_chat_but_several_chats_at_once(client, chats, model):
    chat, other = new_chat(chats), new_chat(chats)
    with socket(client, chat) as ws, socket(client, chat) as same_chat, socket(client, other) as other_ws:
        ask(ws, "one")
        until(ws, "started")
        ask(ws, "two")
        ask(same_chat, "three")
        for refused in (until(ws, "error")[-1], until(same_chat, "error")[-1]):
            assert refused["data"]["code"] == 409
        assert client.post(f"/api/chat/sessions/{chat}/message", json={"message": "four"}).status_code == 409

        ask(other_ws, "five")
        assert until(other_ws, "started")
        model.let_go()
        until(ws, "done"), until(other_ws, "done")

    assert state(client, chat) == (False, ["one", "one 1 2 3"])
    assert state(client, other) == (False, ["five", "five 1 2 3"])


def test_the_socket_listens_while_the_chat_answers(client, chats, model):
    with socket(client, new_chat(chats)) as ws:
        ask(ws, "one")
        until(ws, "started")
        ws.send_json({"type": "ping"})
        assert ws.receive_json()["type"] == "pong"


def test_a_slow_title_holds_up_nothing_and_a_name_given_meanwhile_stays(client, chats, model, monkeypatch):
    asked_for_title, title_ready = threading.Event(), threading.Event()

    def slow_title(self, **_):
        asked_for_title.set()
        assert title_ready.wait(10)
        return {"message": {"content": "A made title"}}

    monkeypatch.setattr("src.core.llm.OllamaClient.generate", slow_title)
    model.let_go()
    named, unnamed = new_chat(chats, "New Chat"), new_chat(chats, "New Chat")
    with socket(client, unnamed) as ws, socket(client, named) as named_ws:
        ask(ws, "one"), until(ws, "done")
        assert asked_for_title.wait(5)
        assert state(client, unnamed)[0] is False
        ask(ws, "two"), until(ws, "done")

        ask(named_ws, "one"), until(named_ws, "done")
        client.patch(f"/api/chat/sessions/{named}", json={"title": "My own name"})
        title_ready.set()
        assert until(ws, "title")[-1]["content"] == "A made title"
        ask(named_ws, "two"), until(named_ws, "done")

    assert len(state(client, unnamed)[1]) == 4
    titles = {c["session_id"]: c["metadata"]["title"] for c in chats.list_sessions()}
    assert titles == {unnamed: "A made title", named: "My own name"}


def test_message_answers_by_the_same_rules(client, chats, model):
    chat = new_chat(chats)
    model.let_go()

    answer = client.post(f"/api/chat/sessions/{chat}/message", json={"message": "one"})

    assert answer.json()["message"] == "one 1 2 3"
    assert state(client, chat) == (False, ["one", "one 1 2 3"])
    assert client.post(f"/api/chat/sessions/{chat}/stream", json={"message": "one"}).status_code == 404
