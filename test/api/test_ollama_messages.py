"""Ollama off or without the model: each question is refused with a code, and nothing of it is saved.

The real app, socket and session manager. What Ollama says is faked at the library's `show`: see
test/unit/test_ollama_is_asked_first.py for the library itself.
"""

import threading
import time

import ollama
import pytest
from chat_app import ask, new_chat, socket, state, until

from backend import dependencies

pytestmark = pytest.mark.unit


def off(self, model):
    raise ConnectionError("Failed to connect to Ollama")


def without_the_model(self, model):
    raise ollama.ResponseError(f"model '{model}' not found", 404)


PROBLEMS = pytest.mark.parametrize("says, code", [(off, "ollama_off"), (without_the_model, "model_missing")])


@PROBLEMS
def test_the_socket_refuses_and_takes_the_next_question(client, chats, model, monkeypatch, says, code):
    chat = new_chat(chats)
    model.let_go()
    with socket(client, chat) as ws:
        with monkeypatch.context() as patched:
            patched.setattr("ollama.Client.show", says)
            ask(ws, "why")
            refusal = ws.receive_json()
        # Without "started" and an id, so the page knows that the question wasn't taken
        assert (refusal["type"], refusal["request_id"], refusal["data"].get("code")) == ("error", None, code)
        assert refusal["content"]
        assert state(client, chat) == (False, []) and not model.histories

        ask(ws, "and now")
        until(ws, "done")
    assert state(client, chat) == (False, ["and now", "and now 1 2 3"])


@PROBLEMS
def test_each_other_way_answers_503(client, chats, model, monkeypatch, says, code):
    chat = new_chat(chats)
    model.let_go()
    monkeypatch.setattr("ollama.Client.show", says)
    for path, body in [
        (f"/api/chat/sessions/{chat}/message", {"message": "why"}),
        ("/api/ask", {"query": "why"}),
        ("/api/ask/stream", {"query": "why"}),
    ]:
        response = client.post(path, json=body)
        assert (response.status_code, response.json()["detail"]["code"]) == (503, code), path
        assert response.json()["detail"]["message"]
    assert state(client, chat) == (False, []) and not model.histories


class TestReady:
    @pytest.mark.parametrize(
        "says, ollama_is, model_is",
        [(None, "running", "installed"), (off, "off", None), (without_the_model, "running", "missing")],
    )
    def test_ollama_is_asked_each_time(self, client, test_config, monkeypatch, says, ollama_is, model_is):
        client.get("/api/ready")
        if says:
            monkeypatch.setattr("ollama.Client.show", says)
        ready = client.get("/api/ready").json()
        assert (ready["ollama"], ready["model"], ready["model_name"]) == (ollama_is, model_is, test_config.rag.llm.model)

    def test_without_the_reranker_the_documents_are_searched_all_the_same(self, client, make_retriever, monkeypatch):
        def no_internet(*_, **__):
            raise RuntimeError("no internet")

        retriever = make_retriever({"the question": (0.9, 6.0)})
        retriever._reranker.model = None
        monkeypatch.setattr("src.retrieval.reranker.shared_model", no_internet)
        monkeypatch.setattr(dependencies, "_retriever", retriever)
        monkeypatch.setattr(dependencies, "WARM_UP_AGAIN_SECONDS", 0.01)
        dependencies.warm_up_retriever_background()
        deadline = time.monotonic() + 5
        while (ready := client.get("/api/ready").json())["models"] == "loading" and time.monotonic() < deadline:
            time.sleep(0.01)
        dependencies._retriever = None  # ends the warm-up

        assert (ready["models"], "no internet" in ready["models_error"]) == ("no_reranker", True)
        assert len(retriever.query("question")[0]) == 1

    def test_the_search_models(self, client, monkeypatch):
        """Loading, failed with the reason, and ready by itself soon after the cause is gone."""
        may_try, tried = threading.Semaphore(0), threading.Semaphore(0)
        broken = [True]

        class Retriever:
            def warm_up(self):
                tried.release()
                assert may_try.acquire(timeout=5)
                if broken[0]:
                    raise RuntimeError("no internet")

        def models():
            ready = client.get("/api/ready").json()
            return ready["models"], ready["models_error"]

        monkeypatch.setattr(dependencies, "_retriever", Retriever())
        monkeypatch.setattr(dependencies, "WARM_UP_AGAIN_SECONDS", 0.01)
        dependencies.warm_up_retriever_background()
        assert tried.acquire(timeout=5)
        assert models() == ("loading", None)
        may_try.release()
        assert tried.acquire(timeout=5)  # it tries again
        assert models() == ("failed", "no internet")

        broken[0] = False
        may_try.release()
        for thread in threading.enumerate():
            if thread.name == "orion-retriever-warmup":
                thread.join(5)
        assert models() == ("ready", None)
