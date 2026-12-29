"""While one request waits for the model, the search or the documents, the others are answered.

The fakes hold the request until the test lets it go, or for 3 seconds. On the event loop itself,
/health would come back only after that.
"""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from backend.dependencies import (
    get_generator_dependency,
    get_retriever_dependency,
    get_session_manager_dependency,
)
from src.core.ingest import IngestionStats
from src.generation.generate import GenerationResult
from src.generation.session_manager import SessionManager
from src.utilities.config import TimingBreakdown

pytestmark = pytest.mark.unit


class Held:
    def __init__(self):
        self.at_work, self.let_go = threading.Event(), threading.Event()

    def _hold(self):
        self.at_work.set()
        self.let_go.wait(3)

    def query(self, **_):
        self._hold()
        return [], TimingBreakdown()

    def generate_rag_response(self, **_):
        self._hold()
        return GenerationResult("answer", [], "factual", "rag", {}, True, TimingBreakdown())

    def generate_chat_response(self, **_):
        self._hold()
        return GenerationResult("answer", [], "factual", "chat", {}, False, TimingBreakdown())

    def ingest_documents(self, **_):
        self._hold()
        return IngestionStats(added=1)

    def models(self):
        self._hold()
        return SimpleNamespace(models=[SimpleNamespace(model="one", digest="1", size=1, modified_at="2026-12-29", details={})])


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("POST", "/api/chat/sessions/s1/message", {"message": "one"}),
        ("POST", "/api/ask", {"query": "one"}),
        ("POST", "/api/ask/stream", {"query": "one"}),
        ("POST", "/api/query", {"query": "one"}),
        ("POST", "/api/ingest", {"path": "."}),
        ("GET", "/api/models", None),
        ("PATCH", "/api/models/config", {"model": "one"}),
    ],
)
def test_health_answers_meanwhile(client, monkeypatch, method, path, body):
    held, chats = Held(), SessionManager()
    monkeypatch.setattr("backend.api.ingestion.ingest_documents", held.ingest_documents)
    monkeypatch.setattr("backend.api.models.check_ollama_connection", lambda: True)
    monkeypatch.setattr("backend.api.models.ollama.list", held.models)
    chats.create_session(session_id="s1")
    client.app.dependency_overrides[get_generator_dependency] = lambda: held
    client.app.dependency_overrides[get_retriever_dependency] = lambda: held
    client.app.dependency_overrides[get_session_manager_dependency] = lambda: chats

    with ThreadPoolExecutor(1) as thread:
        slow = thread.submit(client.request, method, path, json=body)
        assert held.at_work.wait(5)
        start = time.monotonic()
        assert client.get("/health").status_code == 200
        waited = time.monotonic() - start
        still_at_work = not slow.done()
        held.let_go.set()
        assert slow.result().status_code == 200

    assert still_at_work
    assert waited < 0.2
