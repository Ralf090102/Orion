"""What an answer rests on: `grounding` in the API, for every way a search can end.

The generator, the retriever and Chroma are the real ones, over a note in a temporary folder. The
embedding model, the reranker's model and the language model are faked, so this says nothing about
which questions find something.
"""

import base64
import json
import logging
from types import SimpleNamespace

import pytest
from chat_app import ask, messages, new_chat, socket, until

from backend.dependencies import get_generator_dependency, get_retriever_dependency
from src.core import ingest
from src.retrieval.reranker import RerankerManager
from src.retrieval.search import MMRSearcher
from src.retrieval.vector_store import ChromaVectorStore

GOOD, BAD = 5.0, -9.0  # the reranker's score of every passage


def broken(*_args, **_kwargs):
    raise RuntimeError("it is broken")


class Orion:
    """The app with one note in its index, and the parts of its search to break."""

    def __init__(self, client, config, folder, monkeypatch):
        self.client, self.config, self.patch = client, config, monkeypatch
        self.note = folder / "note.txt"
        self.note.write_text("The bakery opens at seven.")
        self.retriever = client.app.dependency_overrides[get_generator_dependency]().retriever
        client.app.dependency_overrides[get_retriever_dependency] = lambda: self.retriever
        self.retriever._vector_store = self.store = ChromaVectorStore(config)
        self.retriever._embedding_manager = self.embeddings = ingest.EmbeddingManager()  # library's fake
        self.retriever._mmr_searcher = MMRSearcher(self.embeddings, config)
        self.retriever._reranker = self.reranker = RerankerManager(config)
        self.retriever._initialized = True
        self.reranker.model = SimpleNamespace(predict=lambda pairs: [GOOD] * len(pairs))

    def add_the_note(self):
        assert ingest.ingest_documents(str(self.note), config=self.config).added == 1

    # ===== What a search can meet =====

    def finds_the_note(self):
        self.add_the_note()

    def finds_a_note_without_words(self):
        """Such an index can't be searched by keyword."""
        self.note.write_text("7 + 5 = ?")
        self.add_the_note()

    def nothing_matches(self):
        self.add_the_note()
        self.reranker.model.predict = lambda pairs: [BAD] * len(pairs)

    def nothing_added(self):
        pass

    def index_gone(self):
        """It can't even be counted."""
        self.add_the_note()
        self.store.client.delete_collection(self.config.rag.vectorstore.collection_name)

    def index_damaged(self):
        self.add_the_note()
        self.patch.setattr("chromadb.api.models.Collection.Collection.query", broken)

    def vector_of_another_size(self):
        self.add_the_note()
        self.embeddings.encode_single = lambda text: [1.0, 0.0]

    def embedding_model_fails(self):
        self.add_the_note()
        self.embeddings.encode_single = lambda text: []  # what EmbeddingManager returns then

    def keyword_search_fails(self):
        self.add_the_note()
        self.patch.setattr("src.retrieval.search.BM25Okapi", broken)

    def reranker_fails(self):
        self.add_the_note()
        self.reranker.model.predict = broken

    def reranker_missing(self):
        """As without the model on the disk and without the Internet."""
        self.add_the_note()
        self.reranker.model = None
        self.patch.setattr("sentence_transformers.CrossEncoder", broken)


FOUND = ["finds_the_note", "finds_a_note_without_words", "reranker_fails", "reranker_missing"]
FAILED = ["index_gone", "index_damaged", "vector_of_another_size", "embedding_model_fails", "keyword_search_fails"]
NOT_FOUND = {"nothing_matches": "none", "nothing_added": "empty", **{case: "failed" for case in FAILED}}
EXPECTED = {**{case: "documents" for case in FOUND}, **NOT_FOUND}
NO_SEARCH = {
    "switched off": {"rag_mode": "never"},
    "auto decides against it": {"rag_mode": "auto"},
    "manual, without the keyword": {"rag_mode": "manual"},
    "voice's own switch": {"rag_mode": "always", "voice_mode": True, "disable_rag": True},
}
A_FILE = {"type": "base64", "name": "hours.txt", "mime": "text/plain", "value": base64.b64encode(b"Open from 7").decode()}
AN_EMPTY_FILE = {**A_FILE, "value": ""}


@pytest.fixture
def orion(client, chats, library, tmp_path, monkeypatch):
    return Orion(client, library, tmp_path, monkeypatch)


@pytest.fixture
def answer(client, chats, model):
    """Asks in a new chat. Returns the socket's metadata message and the saved answer."""

    def answer(question="When does the bakery open?", **options):
        chat = new_chat(chats)
        model.let_go()
        with socket(client, chat) as ws:
            ask(ws, question, **options)
            sent = next(event["data"] for event in until(ws, "done") if event["type"] == "metadata")
        return sent, messages(client, chat)[-1]

    return answer


def grounding(answer) -> tuple:
    return answer["grounding"], answer["grounded"]


@pytest.mark.parametrize("case", EXPECTED)
def test_the_answer_and_the_saved_answer_say_what_it_rests_on(orion, answer, case):
    getattr(orion, case)()

    sent, saved = answer(rag_mode="always")

    assert grounding(sent) == grounding(saved) == (EXPECTED[case], case in FOUND)


@pytest.mark.parametrize("options", NO_SEARCH.values(), ids=NO_SEARCH)
def test_without_a_search_it_is_off(orion, answer, options):
    orion.finds_the_note()

    sent, saved = answer("Thanks", **options)

    assert grounding(sent) == grounding(saved) == ("off", False)


@pytest.mark.parametrize("case", ["nothing_matches", "nothing_added", "index_damaged", "switched off"])
def test_the_text_of_a_file_counts_before_a_search_without_a_result(orion, answer, case):
    if case in NO_SEARCH:
        options = NO_SEARCH[case]
    else:
        getattr(orion, case)()
        options = {"rag_mode": "always"}

    sent, saved = answer(files=[A_FILE], **options)

    assert grounding(sent) == grounding(saved) == ("attachment", False)


def test_passages_count_before_a_file(orion, answer):
    orion.finds_the_note()

    assert grounding(answer(files=[A_FILE], rag_mode="always")[0]) == ("documents", True)


def test_a_file_without_text_does_not_count(orion, answer):
    orion.nothing_matches()

    assert grounding(answer(files=[AN_EMPTY_FILE], rag_mode="always")[0]) == ("none", False)


@pytest.mark.parametrize("case", ["reranker_fails", "reranker_missing"])
def test_without_the_reranker_the_first_passages_of_the_search_are_used(orion, answer, caplog, case):
    getattr(orion, case)()
    orion.config.rag.retrieval.default_k = 2
    for number, text in enumerate(["Bread costs two euros", "The oven is from 1950", "Closed on Sundays"]):
        (orion.note.parent / f"{number}.txt").write_text(text)
    ingest.ingest_documents(str(orion.note.parent), config=orion.config)

    with caplog.at_level(logging.ERROR):
        sent, saved = answer(rag_mode="always", include_sources=True)

    assert sent["reranked"] is False
    assert len(saved["sources"]) == 2
    assert "Reranking failed" in caplog.text


def test_with_the_reranker_the_metadata_says_so(orion, answer):
    orion.finds_the_note()

    assert answer(rag_mode="always")[0]["reranked"] is True


def test_a_stopped_and_a_failed_answer_have_it_too(orion, client, chats, model):
    orion.nothing_matches()
    chat = new_chat(chats)
    with socket(client, chat) as ws:
        ask(ws, "Stop this", rag_mode="always")
        model.let_go(2)
        until(ws, "token")
        ws.send_json({"type": "stop"})
        stopped = until(ws, "done")
        model.go_on.acquire(blocking=False)
        model.fails_after = 0
        ask(ws, "Fail here", rag_mode="always")
        failed = until(ws, "error")

    assert [event["data"]["grounding"] for event in stopped + failed if event["type"] == "metadata"] == ["none", "none"]
    assert [message["grounding"] for message in messages(client, chat)] == [None, "none", None, "none"]


def test_an_answer_from_before_has_none(client, chats):
    chat = new_chat(chats)
    chats.add_message(session_id=chat, role="assistant", content="Old", metadata={"rag_retrieval_triggered": True})

    assert grounding(messages(client, chat)[0]) == (None, None)


@pytest.fixture(params=["whole", "stream"])
def one_question(client, model, request):
    """Asks outside of a chat. Returns the answer, and what the API says about it."""

    def whole(question):
        answer = client.post("/api/ask", json={"query": question}).json()
        return answer["answer"], {**answer["metadata"], **{key: answer[key] for key in ("grounding", "grounded")}}

    def stream(question):
        lines = client.post("/api/ask/stream", json={"query": question}).text.splitlines()
        chunks = [json.loads(line.removeprefix("data: ")) for line in lines if line]
        said = "".join(chunk["content"] for chunk in chunks if chunk["type"] == "token")
        return said, next(chunk["data"] for chunk in chunks if chunk["type"] == "metadata")

    model.let_go()
    return {"whole": whole, "stream": stream}[request.param]


@pytest.mark.parametrize("case", ["finds_the_note", "reranker_fails", "nothing_matches", "nothing_added", "index_damaged"])
def test_a_single_question_says_it_too(orion, one_question, case):
    getattr(orion, case)()

    said, about = one_question("When does the bakery open?")

    assert grounding(about) == (EXPECTED[case], case in FOUND)
    assert about["reranked"] is {"finds_the_note": True, "reranker_fails": False}.get(case)
    if case == "nothing_matches":
        assert said == "I couldn't find any relevant information in the knowledge base to answer your question."


@pytest.mark.parametrize("case", FAILED)
def test_a_search_that_fails_is_no_search_without_results(orion, client, case):
    getattr(orion, case)()

    assert client.post("/api/query", json={"query": "bakery"}).status_code == 500
