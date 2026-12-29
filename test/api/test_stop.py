"""Stop ends the answer of a chat, and keeps what was written: over the real app, socket and session manager.

The model is faked, see chat_app.py. That a stop ends the request to Ollama is in test_stop_ends_the_request.py.
"""

import asyncio
import json
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from chat_app import ask, messages, new_chat, socket, state, until
from fastapi import WebSocketDisconnect

from backend.websockets.chat import ChatWebSocketHandler, _running
from src.generation.generate import AnswerGenerator

pytestmark = pytest.mark.unit


def stop(ws):
    ws.send_json({"type": "stop"})


def nothing_waits(ws) -> bool:
    """Whether the server has nothing more to say to this socket."""
    ws.send_json({"type": "ping"})
    return ws.receive_json()["type"] == "pong"


def ask_for_words(ws, model, question, words):
    ask(ws, question)
    model.let_go(words)
    return [until(ws, "token")[-1]["content"] for _ in range(words)]


def test_what_was_written_stays(client, chats, model):
    chat = new_chat(chats)
    with socket(client, chat) as ws:
        words = ask_for_words(ws, model, "why", 3)
        stop(ws)
        rest = until(ws, "done")
        assert rest[-1]["data"]["stopped"] is True
        assert "token" not in [e["type"] for e in rest]

        question, answer = messages(client, chat)
        assert answer["content"] == "".join(words) == "why 1 2"
        assert (question["stopped"], answer["stopped"]) == (False, True)

        model.let_go()
        ask(ws, "and then")
        assert until(ws, "done")[-1]["data"]["stopped"] is False
    assert model.histories["and then"] == ["why", "why 1 2"]
    assert messages(client, chat)[-1]["stopped"] is False


def test_without_a_word_only_the_question_stays(client, chats, model):
    chat = new_chat(chats)
    with socket(client, chat) as ws:
        ask(ws, "why")
        until(ws, "started")
        stop(ws)
        assert until(ws, "done")[-1]["data"]["stopped"] is True
        assert state(client, chat) == (False, ["why"])

        ask(ws, "right behind it")
        stop(ws)
        assert until(ws, "done")[-1]["data"]["stopped"] is True
    assert state(client, chat) == (False, ["why", "right behind it"])


def test_a_stop_that_arrives_together_with_its_question_ends_it(chats, model, test_config):
    """Without the test client, which leaves the server time between two messages."""
    chat = new_chat(chats)
    generator = AnswerGenerator(test_config)
    generator.llm_client = model
    model.let_go()

    class Socket:
        waiting = [{"type": "message", "content": "why"}, {"type": "stop"}]

        async def receive_text(self):
            if not self.waiting:
                raise WebSocketDisconnect()
            return json.dumps(self.waiting.pop(0))

        async def send_text(self, _):
            pass

        async def close(self):
            pass

    async def listen():
        handler = ChatWebSocketHandler(Socket(), chat, chats, generator, test_config)
        handler.connected = True
        await handler.listen()
        await asyncio.gather(*_running)

    asyncio.run(listen())
    assert [m["content"] for m in chats.get_session(chat).messages] == ["why"]


def test_the_chat_is_free_at_once_and_no_late_word_gets_into_the_next_answer(client, chats, model):
    chat = new_chat(chats)
    model.may_end.clear()
    with socket(client, chat) as ws:
        ask_for_words(ws, model, "one", 2)
        stop(ws)
        assert nothing_waits(ws)
        assert state(client, chat)[0] is False, "the chat still counts as answering"

        ask(ws, "two")
        assert nothing_waits(ws), "refused, or answered before the stopped answer ended"
        assert state(client, chat)[0] is True
        model.may_end.set()
        first = until(ws, "done")
        model.let_go()
        second = until(ws, "done")

    assert first[-1]["data"]["stopped"] is True
    assert "token" not in [e["type"] for e in first]
    assert {e["request_id"] for e in second} == {second[0]["request_id"]} != {first[-1]["request_id"]}
    assert "".join(e["content"] for e in second if e["type"] == "token") == "two 1 2 3"
    assert state(client, chat) == (False, ["one", "one 1", "two", "two 1 2 3"])


def test_a_question_that_waits_for_a_stopped_answer_can_be_stopped_too(client, chats, model):
    chat = new_chat(chats)
    model.may_end.clear()
    with socket(client, chat) as ws:
        ask_for_words(ws, model, "one", 1)
        stop(ws)
        ask(ws, "two")
        stop(ws)
        ask(ws, "three")
        assert nothing_waits(ws)
        model.may_end.set()
        assert [until(ws, "done")[-1]["data"]["stopped"] for _ in range(2)] == [True, True]
        model.let_go()
        assert until(ws, "done")[-1]["data"]["stopped"] is False
    assert state(client, chat) == (False, ["one", "one", "two", "three", "three 1 2 3"])
    assert "two" not in model.histories, "a question that was stopped before its turn reached the model"


def test_another_socket_of_the_chat_can_stop_it(client, chats, model):
    chat = new_chat(chats)
    with socket(client, chat) as asked, socket(client, chat) as other:
        ask_for_words(asked, model, "why", 2)
        stop(other)
        done = [until(ws, "done")[-1] for ws in (asked, other)]
        assert messages(client, chat)[-1]["content"] == "why 1"
        assert nothing_waits(asked) and nothing_waits(other)
    assert done[0] == done[1]
    assert done[0]["data"]["stopped"] is True


def test_stop_does_nothing_when_nothing_is_answered(client, chats, model):
    chat = new_chat(chats)
    with socket(client, chat) as ws:
        stop(ws)
        assert nothing_waits(ws)
        ask_for_words(ws, model, "why", 1)
        stop(ws), stop(ws)
        until(ws, "done")
        stop(ws)
        assert nothing_waits(ws)
    assert state(client, chat) == (False, ["why", "why"])


def test_a_stopped_first_answer_makes_no_title(client, chats, model, monkeypatch):
    titles = []

    def title(self, messages, **_):
        titles.append(messages[-1]["content"])
        return {"message": {"content": "A made title"}}

    monkeypatch.setattr("src.core.llm.OllamaClient.generate", title)
    with socket(client, new_chat(chats, "New Chat")) as ws:
        ask_for_words(ws, model, "one", 1)
        stop(ws)
        until(ws, "done")
        time.sleep(0.05)
        assert titles == []
        model.let_go()
        ask(ws, "two")
        until(ws, "title")
    assert len(titles) == 1


@pytest.mark.parametrize("words", [["why", " 1", " 2"], []])
def test_a_failed_answer_keeps_its_words_and_its_error_apart(client, chats, model, words):
    chat = new_chat(chats)
    model.fails_after = len(words)
    model.let_go()
    with socket(client, chat) as ws:
        ask(ws, "why")
        events = until(ws, "error")
        assert [e["content"] for e in events if e["type"] == "token"] == words
        assert "Ollama is gone" in events[-1]["content"]
        assert events[-1]["request_id"] == events[0]["request_id"]
        assert nothing_waits(ws), "something follows the error"

        answer = messages(client, chat)[-1]
        assert answer["content"] == "".join(words)
        assert "Ollama is gone" in answer["error"]

        model.fails_after = None
        ask(ws, "again")
        until(ws, "done")
    assert model.histories["again"] == ["why", *(["why 1 2"] if words else [])]
    assert messages(client, chat)[-1]["error"] is None


def test_message_can_be_stopped_and_can_fail(client, chats, model):
    chat = new_chat(chats)

    def message():
        return client.post(f"/api/chat/sessions/{chat}/message", json={"message": "why"})

    with ThreadPoolExecutor(1) as pool, socket(client, chat) as ws:
        answer = pool.submit(message)
        while not model.histories:
            time.sleep(0.005)
        stop(ws)
        assert answer.result(5).json()["metadata"]["stopped"] is True

    model.fails_after = 0
    failed = message()
    assert failed.status_code == 500
    assert "Ollama is gone" in failed.json()["detail"]


class TestDeletingTheLastQuestion:
    """For Retry and Edit."""

    def delete(self, client, chat) -> int:
        return client.delete(f"/api/chat/sessions/{chat}/messages/last").status_code

    def test_it_takes_everything_after_the_question_and_nothing_before(self, client, chats, model):
        chat = new_chat(chats)
        with socket(client, chat) as ws:
            for question in ("one", "two"):
                model.let_go(4)
                ask(ws, question), until(ws, "done")
            before = messages(client, chat)
            ask(ws, "three"), until(ws, "started"), stop(ws), until(ws, "done")
        assert len(messages(client, chat)) == 5

        assert self.delete(client, chat) == 200
        assert messages(client, chat) == before
        assert self.delete(client, chat) == 200
        assert messages(client, chat) == before[:2]
        assert chats.list_sessions()[0]["message_count"] == 2
        assert self.delete(client, chat) == 200
        assert self.delete(client, chat) == 400, "there is no question left"
        assert self.delete(client, "no-such-chat") == 404

    def test_not_while_the_chat_answers(self, client, chats, model):
        chat = new_chat(chats)
        with socket(client, chat) as ws:
            ask_for_words(ws, model, "why", 1)
            assert self.delete(client, chat) == 409
            stop(ws)
            until(ws, "done")
        assert state(client, chat) == (False, ["why", "why"])

    def test_after_a_stop_it_waits_until_the_answer_has_ended(self, client, chats, model):
        chat = new_chat(chats)
        model.may_end.clear()
        with socket(client, chat) as ws, ThreadPoolExecutor(1) as pool:
            ask_for_words(ws, model, "why", 1)
            stop(ws)
            assert nothing_waits(ws)
            deleted = pool.submit(self.delete, client, chat)
            time.sleep(0.05)
            assert not deleted.done()
            model.may_end.set()
            assert deleted.result(5) == 200
        assert state(client, chat) == (False, [])


@pytest.mark.parametrize("which", ["/{chat}", ""])
def test_deleting_a_chat_stops_its_answer_and_nothing_of_it_is_saved(client, chats, model, tmp_path, which):
    chat = new_chat(chats)
    model.may_end.clear()
    ended = threading.Event()
    generate = model.generate

    def generate_and_tell(*args, **kwargs):
        try:
            return generate(*args, **kwargs)
        finally:
            ended.set()

    model.generate = generate_and_tell
    with socket(client, chat) as ws:
        ask_for_words(ws, model, "why", 2)
        assert client.delete("/api/chat/sessions" + which.format(chat=chat)).status_code == 200
        model.may_end.set()
        assert ended.wait(5), "the answer goes on"
        assert until(ws, "done")[-1]["data"]["stopped"] is True

    with sqlite3.connect(next(tmp_path.rglob("sessions.db"))) as db:
        rows = [db.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in ("sessions", "messages", "query_traces")]
    db.close()
    assert rows == [0, 0, 0]
