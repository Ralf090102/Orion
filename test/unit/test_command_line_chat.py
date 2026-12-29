"""`run.py chat` with a fake model: the second prompt holds the first exchange, "clear" empties it."""

import pytest
from typer.testing import CliRunner

import run
from src.generation.generate import AnswerGenerator
from src.generation.session_manager import reset_session_manager

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def own_session_manager():
    reset_session_manager()
    yield
    reset_session_manager()


def test_each_prompt_holds_the_conversation_so_far(monkeypatch):
    prompts = []

    class FakeModel:
        def generate(self, messages, **_):
            prompts.append([m["content"] for m in messages[1:]])
            return {"message": {"content": f"answer {len(prompts)}"}}

    def generator(config):
        real = AnswerGenerator(config)
        real.llm_client = FakeModel()
        return real

    monkeypatch.setattr(run, "AnswerGenerator", generator)

    result = CliRunner().invoke(run.app, ["chat", "--rag-mode", "never"], input="one\ntwo\nhistory\nclear\nthree\nexit\n")

    assert result.exit_code == 0, result.output
    assert prompts == [["one"], ["one", "answer 1", "two"], ["three"]]
    assert "Total messages: 4" in result.output


def test_a_failed_answer_shows_its_error_and_stays_out_of_the_next_prompt(monkeypatch):
    prompts = []

    class FailsOnce:
        def generate(self, messages, **_):
            prompts.append([m["content"] for m in messages[1:]])
            if len(prompts) == 1:
                raise RuntimeError("Ollama is gone")
            return {"message": {"content": "answer"}}

    def generator(config):
        real = AnswerGenerator(config)
        real.llm_client = FailsOnce()
        return real

    monkeypatch.setattr(run, "AnswerGenerator", generator)

    result = CliRunner().invoke(run.app, ["chat", "--rag-mode", "never"], input="one\ntwo\nexit\n")

    assert "Ollama is gone" in result.output
    assert prompts == [["one"], ["one", "two"]]
