"""Before an answer, Ollama is asked if it is there and has the model: over real HTTP, with a small server in its place.

What the real one answers, and how fast, is in specs/board.md, 12-ollama-messages.
"""

import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from src.core.llm import OllamaNotReadyError, check_ollama_connection, require_model

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _ollama_has_every_model():
    """In place of the one in conftest.py: here the server says which models there are."""


class FakeOllama(BaseHTTPRequestHandler):
    def do_GET(self):
        self.answer(200, {"models": []})

    def do_POST(self):
        model = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["model"]
        if self.server.busy:
            time.sleep(3)
            return
        status = self.server.status if model in self.server.models else 404
        self.answer(status, self.server.reply if status == 200 else {"error": f"model '{model}' not found"})

    def answer(self, status, reply):
        body = json.dumps(reply).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        pass


def start(port, models=("mistral:latest",), status=200, reply={"model_info": {}}, busy=False):
    server = ThreadingHTTPServer(("127.0.0.1", port), FakeOllama)
    server.models, server.status, server.reply, server.busy = models, status, reply, busy
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    return server


@pytest.fixture
def ollama(monkeypatch):
    """Starts it with these properties, in place of the one before."""
    with socket.create_server(("127.0.0.1", 0)) as free:
        port = free.getsockname()[1]
    monkeypatch.setenv("OLLAMA_HOST", f"127.0.0.1:{port}")
    running = []

    def stop():
        while running:
            server = running.pop()
            server.shutdown()
            server.server_close()

    def restart(**properties):
        stop()
        running.append(start(port, **properties))

    restart.stop = stop
    yield restart
    stop()


def problem() -> tuple[str, str] | None:
    try:
        require_model("mistral:latest")
    except OllamaNotReadyError as e:
        return e.code, str(e)
    return None


def test_each_time_anew(ollama):
    """An answer kept for a while would refuse questions after Ollama is started, or let them through after it ended."""
    off = ("ollama_off", "Ollama isn't running. Start it and try again.")
    missing = ("model_missing", "The model mistral:latest isn't installed. Run: ollama pull mistral:latest")
    assert problem() == off
    ollama()
    assert problem() is None
    ollama(models=("another:latest",))
    assert problem() == missing
    ollama()
    assert problem() is None
    ollama.stop()
    assert problem() == off


def test_the_models_page_asks_each_time_anew_too(ollama):
    assert not check_ollama_connection()
    ollama()
    assert check_ollama_connection()
    ollama.stop()
    assert not check_ollama_connection()


def test_off_is_known_within_two_seconds(ollama):
    start = time.monotonic()
    assert problem()[0] == "ollama_off"
    assert time.monotonic() - start < 2


@pytest.mark.parametrize("trouble", [{"busy": True}, {"status": 500}, {"reply": {}}])
def test_other_trouble_is_left_to_the_answer(ollama, trouble):
    """Ollama runs, so it isn't said to be off, and the question isn't refused."""
    ollama(**trouble)
    start = time.monotonic()
    assert problem() is None
    assert time.monotonic() - start < 2
