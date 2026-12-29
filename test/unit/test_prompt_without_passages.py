"""What the model is told when no passage is in its prompt.

The search and the model are faked. Whether a real model does what it is told was measured on
2026-12-29 with Mistral: specs/v2/evidence/nothing-found.md.
"""

import pytest

from src.generation.generate import AnswerGenerator
from src.retrieval.retriever import EmptyKnowledgeBaseError
from src.retrieval.search import SearchResult
from src.utilities.config import OrionConfig, TimingBreakdown

pytestmark = pytest.mark.unit

PASSAGE = SearchResult("1", "It opens at seven.", {"source_file": "hours.txt"}, 5.0, "hybrid_reranked")
SEARCHES = {
    "none": lambda: [],
    "empty": lambda: (_ for _ in ()).throw(EmptyKnowledgeBaseError("nothing added")),
    "failed": lambda: (_ for _ in ()).throw(RuntimeError("broken")),
}
NOTHING_FOUND = pytest.mark.parametrize("ending", SEARCHES)
VOICE = pytest.mark.parametrize("voice", [False, True], ids=["chat", "voice"])


@pytest.fixture
def prompt():
    """Returns the whole prompt of a question, and what its answer rests on."""

    def prompt(results=lambda: [], config=None, **options):
        generator = AnswerGenerator(config or OrionConfig())
        generator.retriever.query = lambda **_: (results(), TimingBreakdown())
        prompts = []

        def generate(messages, **_):
            prompts.append("\n".join(message["content"] for message in messages))
            return {"message": {"content": "answer"}}

        generator.llm_client.generate = generate
        answer = generator.generate_chat_response("When does it open?", **{"rag_mode": "always", **options})
        return prompts[0], answer.metadata["grounding"]

    return prompt


@VOICE
@NOTHING_FOUND
def test_it_is_told_to_say_that_nothing_was_found(prompt, ending, voice):
    text, grounding = prompt(SEARCHES[ending], voice_mode=voice)

    assert grounding == ending
    assert "in your first sentence" in text
    assert "general knowledge" in text
    assert "cite nothing" in text


def test_it_is_told_why_there_is_nothing(prompt):
    why = {ending: prompt(search)[0] for ending, search in SEARCHES.items()}

    assert "nothing in them matched" in why["none"]
    assert "hasn't added any documents" in why["empty"]
    assert "search of the user's documents failed" in why["failed"]


@VOICE
@pytest.mark.parametrize("options", [{"attachment": True}, {"rag_mode": "never"}], ids=["attachment", "off"])
def test_with_a_file_or_without_a_search_it_is_told_nothing_about_documents(prompt, options, voice):
    text, _ = prompt(voice_mode=voice, **options)

    assert "documents" not in text


@VOICE
@pytest.mark.parametrize("options", [{}, {"attachment": True}, {"rag_mode": "never"}], ids=["none", "attachment", "off"])
def test_it_is_not_asked_to_use_or_cite_what_is_not_there(prompt, options, voice):
    text = prompt(voice_mode=voice, **options)[0].lower()

    assert "provided context" not in text
    assert "cite sources" not in text


@VOICE
def test_with_passages_the_default_prompt_stays(prompt, voice):
    text, grounding = prompt(lambda: [PASSAGE], voice_mode=voice)

    assert grounding == "documents"
    assert "Use the provided context" in text
    assert "It opens at seven." in text
    assert "in your first sentence" not in text


@VOICE
@pytest.mark.parametrize("options", [{}, {"attachment": True}, {"rag_mode": "never"}], ids=["none", "attachment", "off"])
def test_a_prompt_the_user_wrote_is_kept(prompt, options, voice):
    config = OrionConfig()
    config.rag.llm.system_prompt = "Answer in rhymes."

    text, grounding = prompt(config=config, voice_mode=voice, **options)

    assert text.startswith("Answer in rhymes.")
    assert ("in your first sentence" in text) is (grounding == "none")


@pytest.mark.parametrize("options", [{}, {"rag_mode": "never"}], ids=["none", "off"])
def test_it_is_not_given_a_phrase_about_earlier_messages(prompt, options):
    assert "As I mentioned" not in prompt(**options)[0]
