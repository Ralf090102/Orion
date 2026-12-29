"""Two chats that answer at the same time: each prompt has its own history and its own search mode.

The model, the search and the classifier are faked, and the classifier holds both answers together
right after each has read its history. The generator and the session manager are the real ones.
"""

import threading
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from src.generation.generate import AnswerGenerator
from src.generation.session_manager import SessionManager
from src.utilities.config import OrionConfig, TimingBreakdown

pytestmark = pytest.mark.unit


class FakeModel:
    def __init__(self):
        self.prompts = {}

    def generate(self, messages, **_):
        self.prompts[messages[-1]["content"]] = messages[:-1]
        return {"message": {"content": "answer"}}


class FakeSearch:
    def __init__(self):
        self.asked = []

    def query(self, query_text, **_):
        self.asked.append(query_text)
        return [], TimingBreakdown()


@pytest.fixture
def generator():
    generator = AnswerGenerator(OrionConfig())
    generator.llm_client = FakeModel()
    generator.retriever = FakeSearch()
    return generator


def test_two_answers_at_once_keep_their_history_and_their_search_mode(generator, tmp_path):
    chats = SessionManager(persist_to_disk=True, storage_dir=tmp_path)
    both = threading.Barrier(2, timeout=10)

    def classify(_):
        both.wait()
        return SimpleNamespace(query_type="factual", confidence=1.0)

    generator.query_classifier = SimpleNamespace(classify=classify)
    settings = asdict(generator.config)

    def ask(chat, mode, question):
        return generator.generate_chat_response(question, session_id=chat, session_manager=chats, rag_mode=mode)

    with ThreadPoolExecutor(2) as threads:
        for turn in range(20):
            chat = {marker: chats.create_session() for marker in ("alpha", "beta")}
            for marker, session_id in chat.items():
                chats.add_message(session_id, "user", f"my word is {marker}")
            asked = [
                threads.submit(ask, chat["alpha"], "never", f"alpha {turn}"),
                threads.submit(ask, chat["beta"], "always", f"beta {turn}"),
            ]
            for answer in asked:
                answer.result(timeout=20)

            for marker in chat:
                history = [m["content"] for m in generator.llm_client.prompts[f"{marker} {turn}"][1:]]
                assert history == [f"my word is {marker}"]

    assert generator.retriever.asked == [f"beta {turn}" for turn in range(20)]
    assert asdict(generator.config) == settings


def test_the_question_is_saved_when_the_answer_starts_and_only_once(generator, tmp_path):
    chats = SessionManager(persist_to_disk=True, storage_dir=tmp_path)
    chat = chats.create_session()
    chats.add_message(chat, "user", "first")
    chats.add_message(chat, "assistant", "answer")
    model, during = generator.llm_client.generate, []

    def generate(messages, **kwargs):
        during.extend(m["content"] for m in chats.reload_session(chat).messages)
        return model(messages, **kwargs)

    generator.llm_client.generate = generate
    generator.generate_chat_response("second", session_id=chat, session_manager=chats, rag_mode="never")

    assert during == ["first", "answer", "second"]
    assert [m["content"] for m in chats.reload_session(chat).messages] == ["first", "answer", "second", "answer"]
    assert [m["content"] for m in generator.llm_client.prompts["second"][1:]] == ["first", "answer"]


def test_a_chat_that_gets_its_title_during_an_answer_keeps_every_message(tmp_path, monkeypatch):
    """The title is made beside the next answer, and takes the chat out of the memory when it is saved.

    Here it is saved between the two steps of adding a message, first the memory, then the database."""
    chats = SessionManager(persist_to_disk=True, storage_dir=tmp_path)
    chat = chats.create_session()
    save = chats._add_message_to_db

    def give_title():
        chats.update_session_metadata(chat, {"title": "a title"})
        chats.get_session(chat)

    with ThreadPoolExecutor(1) as beside:

        def save_with_a_title_between(*message):
            wait([beside.submit(give_title)], timeout=0.3)  # with the lock, it has to wait
            save(*message)

        monkeypatch.setattr(chats, "_add_message_to_db", save_with_a_title_between)
        chats.add_message(chat, "user", "question")

    assert [m.content for m in chats.get_messages(chat)] == ["question"]
    assert chats.list_sessions()[0]["metadata"]["title"] == "a title"
