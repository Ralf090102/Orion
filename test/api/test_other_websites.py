"""Other websites can't use Orion's API, which has no login (ticket 02 of v2).

A browser puts the page's address in `Origin`; programs such as Lyra send none. `Host` is checked
because a website can point its own name at 127.0.0.1, and its requests then count as same-site.
"""

import pytest
from starlette.testclient import WebSocketDenialResponse

from backend.dependencies import get_session_manager_dependency

ORION_PAGES = [
    "http://tauri.localhost",
    "https://tauri.localhost",
    "tauri://localhost",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]
OTHER_PAGES = ["https://evil.example.com", "http://localhost:3000", "http://tauri.localhost.evil.example.com", "null"]
SOCKET = "ws://localhost:8000/ws/chat/abc"


class RecordingSessionManager:
    def __init__(self):
        self.deleted = []

    def get_session(self, session_id):
        return object()

    def delete_session(self, session_id):
        self.deleted.append(session_id)
        return True


@pytest.fixture
def sessions(client):
    manager = RecordingSessionManager()
    client.app.dependency_overrides[get_session_manager_dependency] = lambda: manager
    return manager


@pytest.fixture
def chat_socket(client, monkeypatch):
    """The socket's route without the database and the model behind it."""

    async def accept_and_close(websocket, **_):
        await websocket.accept()
        await websocket.close()

    for name in ("get_session_manager_dependency", "get_config_dependency"):
        monkeypatch.setattr(f"backend.app.{name}", lambda: None)
    monkeypatch.setattr("backend.app.get_generator_dependency", lambda config: None)
    monkeypatch.setattr("backend.app.chat_websocket_endpoint", accept_and_close)
    return client


@pytest.mark.parametrize("origin", OTHER_PAGES)
def test_a_change_from_another_website_is_refused(client, sessions, origin):
    response = client.delete("/api/chat/sessions/abc", headers={"Origin": origin})

    assert response.status_code == 403
    assert sessions.deleted == []


@pytest.mark.parametrize("origin", [*ORION_PAGES, None])
def test_a_change_from_orion_or_a_program_works(client, sessions, origin):
    response = client.delete("/api/chat/sessions/abc", headers={"Origin": origin} if origin else {})

    assert response.is_success
    assert sessions.deleted == ["abc"]


@pytest.mark.parametrize("origin", OTHER_PAGES)
def test_a_socket_from_another_website_is_refused(chat_socket, origin):
    with pytest.raises(WebSocketDenialResponse) as refused, chat_socket.websocket_connect(SOCKET, headers={"Origin": origin}):
        pass

    assert refused.value.status_code == 403


@pytest.mark.parametrize("origin", [*ORION_PAGES, None])
def test_a_socket_from_orion_or_a_program_opens(chat_socket, origin):
    with chat_socket.websocket_connect(SOCKET, headers={"Origin": origin} if origin else {}):
        pass


@pytest.mark.parametrize(
    "host", ["evil.example.com", "evil.example.com:8000", "localhost.evil.example.com", "192.168.1.5:8000", ""]
)
def test_another_name_for_this_pc_is_refused(client, host):
    assert client.get("/health", headers={"Host": host}).status_code == 400
    assert client.get("/health", headers={"Host": host, "Origin": "http://tauri.localhost"}).status_code == 400


def test_a_socket_to_another_name_is_refused(chat_socket):
    with pytest.raises(WebSocketDenialResponse) as refused, chat_socket.websocket_connect("ws://evil.example.com/ws/chat/abc"):
        pass

    assert refused.value.status_code == 400


@pytest.mark.parametrize(
    "host", ["localhost", "localhost:8000", "LOCALHOST:8000", "127.0.0.1", "127.0.0.1:8100", "192.168.1.5:8100"]
)
def test_orions_own_names_work_with_any_port(client, monkeypatch, host):
    monkeypatch.setenv("ORION_HOST", "192.168.1.5")

    assert client.get("/health", headers={"Host": host}).status_code == 200
