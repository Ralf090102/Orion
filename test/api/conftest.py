import pytest
from chat_app import HeldModel

from backend.dependencies import get_generator_dependency, get_session_manager_dependency
from src.generation.generate import AnswerGenerator
from src.generation.session_manager import SessionManager


@pytest.fixture
def model():
    return HeldModel()


@pytest.fixture
def chats(client, model, test_config, tmp_path, monkeypatch):
    """The real session manager behind the app, with the held model."""
    test_config.rag.generation.rag_trigger_mode = "never"
    chats = SessionManager(persist_to_disk=True, storage_dir=tmp_path)
    generator = AnswerGenerator(test_config)
    generator.llm_client = model
    client.app.dependency_overrides[get_session_manager_dependency] = lambda: chats
    client.app.dependency_overrides[get_generator_dependency] = lambda: generator
    # The socket's route fetches these itself
    monkeypatch.setattr("backend.app.get_session_manager_dependency", lambda: chats)
    monkeypatch.setattr("backend.app.get_generator_dependency", lambda _config: generator)
    monkeypatch.setattr("backend.app.get_config_dependency", lambda: test_config)
    yield chats
    model.may_end.set()
    model.let_go()
