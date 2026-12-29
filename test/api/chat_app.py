"""The chat over the real app, socket and session manager, with a model that the test holds back word by word."""

import threading
import time
from contextlib import contextmanager

from backend.dependencies import get_session_manager_dependency
from src.core.llm import AnswerStoppedError


class HeldModel:
    """
    Each answer is "<the question> 1 2 3", word by word.

    It stands in for OllamaClient, and stops as test_stop_ends_the_request.py says the real one does.
    """

    def __init__(self):
        self.go_on = threading.Semaphore(0)
        self.may_end = threading.Event()  # after a stop. Clear it for a model that ends late.
        self.may_end.set()
        self.fails_after = None  # this many words
        self.histories = {}

    def generate(self, messages, on_token=None, stop=None, **_):
        if stop and stop.requested:
            raise AnswerStoppedError()
        question = messages[-1]["content"]
        self.histories[question] = [m["content"] for m in messages[1:-1]]
        said = ""
        for i, word in enumerate([question, " 1", " 2", " 3"]):
            if self.fails_after == i:
                raise RuntimeError("Ollama is gone")
            self._wait_for_the_next_word(stop)
            said += word
            if on_token:
                on_token(word)
        return {"message": {"content": said}}

    def _wait_for_the_next_word(self, stop):
        end = time.monotonic() + 10
        while not self.go_on.acquire(timeout=0.005):
            if stop and stop.requested:
                assert self.may_end.wait(10)
                raise AnswerStoppedError()
            assert time.monotonic() < end, "the test never let the model go on"

    def let_go(self, words=1000):
        self.go_on.release(words)


def new_chat(chats, title="a title") -> str:
    return chats.create_session(metadata={"title": title})


@contextmanager
def socket(client, chat):
    with client.websocket_connect(f"ws://localhost:8000/ws/chat/{chat}") as ws:
        assert ws.receive_json()["type"] == "connected"
        yield ws


def ask(ws, question, **options):
    ws.send_json({"type": "message", "content": question, "data": options})


def until(ws, last: str) -> list[dict]:
    events = []
    while not events or events[-1]["type"] != last:
        events.append(ws.receive_json())
    return events


def _chat(client, chat) -> dict:
    """From the file, as after a restart."""
    client.app.dependency_overrides[get_session_manager_dependency]().invalidate_cache(chat)
    return client.get(f"/api/chat/sessions/{chat}").json()


def messages(client, chat) -> list[dict]:
    return _chat(client, chat)["messages"]


def state(client, chat) -> tuple[bool, list[str]]:
    body = _chat(client, chat)
    return body["answering"], [m["content"] for m in body["messages"]]
