"""Stop ends the request to Ollama itself, from another thread: over real HTTP, with a small server in Ollama's place.

The server says when its client is gone. What Ollama does then is in specs/v2/evidence/stop-spike.md.
"""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from src.core.llm import AnswerStoppedError, OllamaClient, Stop

pytestmark = pytest.mark.unit


class FakeOllama(BaseHTTPRequestHandler):
    """Writes the words it is told to, and then nothing until its client goes."""

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.server.asked.set()
        self.send_response(200)
        if self.server.ends_early:
            self.send_header("Content-Length", "100000")
        self.end_headers()
        try:
            for word in self.server.words:
                self.wfile.write(json.dumps({"message": {"role": "assistant", "content": word}}).encode() + b"\n")
            if self.server.ends_early:
                self.close_connection = True
                return
            self.connection.settimeout(3)
            self.connection.recv(1)  # returns when the client closes the connection
            self.server.client_gone.set()
        except TimeoutError:
            pass  # the client is still there
        except OSError:
            self.server.client_gone.set()
        self.close_connection = True

    def log_message(self, *_):
        pass


@pytest.fixture
def ollama(monkeypatch):
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
    server.words, server.asked, server.client_gone = [], threading.Event(), threading.Event()
    server.ends_early = False
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    monkeypatch.setenv("OLLAMA_HOST", f"127.0.0.1:{server.server_port}")
    yield server
    server.shutdown()
    server.server_close()


def ask(stop, on_token, stream=True):
    return OllamaClient().generate(
        [{"role": "user", "content": "why"}], model="any", stream=stream, on_token=on_token, stop=stop
    )


@pytest.mark.parametrize(("words", "stream"), [(["Be", "cause"], True), ([], True), ([], False)])
def test_stop_ends_a_running_request(ollama, words, stream):
    ollama.words = words
    stop, heard = Stop(), []

    def stop_after_the_words():
        assert ollama.asked.wait(5)
        while heard != words:
            time.sleep(0.005)
        stop.request()

    threading.Thread(target=stop_after_the_words, daemon=True).start()
    with pytest.raises(AnswerStoppedError):
        ask(stop, heard.append, stream)

    assert ollama.client_gone.wait(1), "Ollama goes on"
    assert heard == words


def test_nothing_is_asked_after_a_stop(ollama):
    stop = Stop()
    stop.request()
    stop.request()  # twice is once

    with pytest.raises(AnswerStoppedError):
        ask(stop, lambda _: None)

    assert not ollama.asked.is_set()


def test_no_word_is_passed_on_after_a_stop(ollama):
    ollama.words = ["Be", "cause", "of"]
    stop, heard = Stop(), []

    def hear(word):
        heard.append(word)
        stop.request()

    with pytest.raises(AnswerStoppedError):
        ask(stop, hear)

    assert heard == ["Be"]


def test_the_error_says_that_ollama_ended_or_is_off(ollama):
    """And not "[WinError 10054] An existing connection was forcibly closed by the remote host"."""
    ollama.words, ollama.ends_early = ["Be", "cause"], True
    heard = []
    with pytest.raises(Exception, match="^Ollama stopped before the answer was complete$"):
        ask(None, heard.append)
    assert heard == ["Be", "cause"]

    ollama.shutdown()
    ollama.server_close()
    for stream in (True, False):
        with pytest.raises(Exception, match="^Ollama isn't running. Start it and try again.$"):
            ask(None, heard.append, stream)
