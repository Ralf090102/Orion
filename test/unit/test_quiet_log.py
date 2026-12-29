"""The page asks for the state every 5 seconds. That must not fill the log files."""

import http.server
import logging
import threading

import httpx
import pytest

from backend.logging_setup import configure_logging


@pytest.fixture
def ollama():
    """An address that answers every request, over a real connection."""

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()

        def log_message(self, *_):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def test_a_request_to_ollama_leaves_no_line_in_the_log(ollama, tmp_path, monkeypatch):
    monkeypatch.setenv("ORION_DATA_DIR", str(tmp_path))
    root = logging.getLogger()
    before, level = root.handlers[:], root.level
    try:
        configure_logging()
        logging.getLogger("backend.app").info("a line of Orion's own")

        assert httpx.get(ollama).status_code == 200

        assert "Orion's own" in (log := (tmp_path / "logs/orion-backend.log").read_text("utf-8"))
        assert "HTTP Request" not in log
    finally:
        for handler in [h for h in root.handlers if h not in before]:
            root.removeHandler(handler)
            handler.close()
        root.setLevel(level)
