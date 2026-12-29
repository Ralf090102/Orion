"""
Each search model is loaded once per process, from the disk if it is there.

`library` stands in for sentence_transformers and huggingface.co. What it does was seen on the real ones
(specs/board.md, 11-models-once): two loads at the same time fail, a model that isn't on the disk raises
OSError, and an embedding model without one of two small files loads all the same, with other vectors.
"""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import httpx
import huggingface_hub
import numpy as np
import pytest
import requests
import sentence_transformers

from backend import dependencies
from src.generation.generate import AnswerGenerator
from src.retrieval import loaded_models
from src.retrieval.embeddings import EmbeddingManager
from src.retrieval.reranker import Document, RerankerManager

EMBEDDING, RERANKER = "all-MiniLM-L12-v2", "cross-encoder/ms-marco-MiniLM-L-6-v2"

NO_INTERNET = [
    requests.exceptions.ConnectionError("Failed to resolve 'huggingface.co'"),  # huggingface_hub 0.x
    httpx.ConnectError("[Errno 11001] getaddrinfo failed"),  # 1.x, which the installer has
    httpx.ConnectTimeout("timed out"),
    httpx.RemoteProtocolError("Server disconnected without sending a response."),
]


class Library:
    def __init__(self, cache):
        self.cache = cache
        self.online = True
        self.no_internet = NO_INTERNET[0]
        self.on_disk = set()
        self.loads = []  # (where from, name)
        self._one_at_a_time = threading.Lock()

    def put_on_disk(self, name, without=None, known_not_to_exist=None):
        self.on_disk.add(name)
        model = self.cache / ("models--" + (name if "/" in name else f"sentence-transformers/{name}").replace("/", "--"))
        for folder in ("refs", "snapshots/1", ".no_exist/1"):
            (model / folder).mkdir(parents=True, exist_ok=True)
        (model / "refs/main").write_text("1")
        for file in {"modules.json", "sentence_bert_config.json"} - {without, known_not_to_exist}:
            (model / "snapshots/1" / file).write_text("{}")
        if known_not_to_exist:
            (model / ".no_exist/1" / known_not_to_exist).touch()

    def model_info(self, name, **_):
        if not self.online:
            raise self.no_internet
        if "/" not in name:  # sentence_transformers adds the first half itself
            raise requests.exceptions.HTTPError("401 Client Error. Repository Not Found")

    def load(self, name, local_files_only):
        assert self._one_at_a_time.acquire(blocking=False), "Cannot copy out of meta tensor; no data!"
        try:
            time.sleep(0.02)
            if local_files_only and name not in self.on_disk:
                raise OSError("We couldn't connect to 'https://huggingface.co' to load the files")
            assert local_files_only or self.online, "tried to download without the internet, which takes a minute"
            self.loads.append(("disk" if local_files_only else "internet", name))
            self.on_disk.add(name)
        finally:
            self._one_at_a_time.release()


@pytest.fixture
def library(monkeypatch, tmp_path):
    fake = Library(tmp_path / "hub")

    class Model:
        max_seq_length = 128

        def __init__(self, name, device=None, max_length=None, local_files_only=False):
            fake.load(name, local_files_only)

        def eval(self):
            return self

        def encode(self, texts, **_):
            return np.array([1.0, 0.0] if isinstance(texts, str) else [[1.0, 0.0]] * len(texts))

        def predict(self, pairs):
            return np.array([1.0] * len(pairs))

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", type("SentenceTransformer", (Model,), {}))
    monkeypatch.setattr(sentence_transformers, "CrossEncoder", type("CrossEncoder", (Model,), {}))
    monkeypatch.setattr(huggingface_hub, "model_info", fake.model_info)
    monkeypatch.setenv("SENTENCE_TRANSFORMERS_HOME", str(fake.cache))
    monkeypatch.setattr(loaded_models, "_models", {})
    return fake


@pytest.fixture
def config(test_config, tmp_path):
    test_config.system.storage.temp_directory = str(tmp_path)
    test_config.rag.embedding.model, test_config.rag.reranker.model = EMBEDDING, RERANKER
    return test_config


def embed(config):
    return EmbeddingManager(config).encode_batch(["a passage"])


def rerank(config):
    return RerankerManager(config).rerank_documents("a question", [Document("a passage")])


@pytest.mark.unit
class TestOneCopy:
    def test_everyone_gets_the_same_one_also_at_the_same_time(self, library, config):
        """Search, chat, ingestion and the watcher each make managers of their own."""
        library.put_on_disk(EMBEDDING)
        library.put_on_disk(RERANKER)
        with ThreadPoolExecutor(8) as threads:
            results = list(threads.map(lambda use: use(config), [embed, rerank] * 8))
        assert results[0] == [[1.0, 0.0]] and results[1][0].score == 1.0
        assert sorted(library.loads) == [("disk", EMBEDDING), ("disk", RERANKER)]

    def test_another_name_or_device_is_loaded(self, library):
        for name, device in [("a/one", "cpu"), ("a/one", "cuda"), ("a/two", "cuda"), ("a/two", "cuda")]:
            loaded_models.shared_model("CrossEncoder", name, device)
        assert [name for _, name in library.loads] == ["a/one", "a/one", "a/two"]


@pytest.mark.unit
class TestFromTheDisk:
    def test_a_missing_model_is_downloaded(self, library, config):
        embed(config)
        rerank(config)
        assert library.loads == [("internet", EMBEDDING), ("internet", RERANKER)]

    @pytest.mark.parametrize("use, name", [(embed, EMBEDDING), (rerank, RERANKER)])
    @pytest.mark.parametrize("error", NO_INTERNET, ids=lambda e: f"{type(e).__module__}.{type(e).__name__}")
    def test_without_the_internet_the_error_says_so_and_the_next_try_counts(self, library, config, use, name, error):
        library.online, library.no_internet = False, error
        with pytest.raises(RuntimeError, match=f"(?s){name}.*first start.*internet"):
            use(config)
        library.online = True
        use(config)
        assert library.loads == [("internet", name)]

    @pytest.mark.parametrize("file", ["modules.json", "sentence_bert_config.json"])
    def test_an_incomplete_embedding_model_is_completed(self, library, config, file):
        library.put_on_disk(EMBEDDING, without=file)
        embed(config)
        assert library.loads == [("internet", EMBEDDING)]

    def test_a_file_that_the_model_never_had_is_not_missed(self, library, config):
        library.put_on_disk(EMBEDDING, known_not_to_exist="sentence_bert_config.json")
        embed(config)
        assert library.loads == [("disk", EMBEDDING)]

    def test_a_model_in_a_folder_of_its_own(self, library, config, tmp_path):
        config.rag.embedding.model = str(tmp_path)
        library.on_disk.add(str(tmp_path))
        embed(config)
        assert library.loads == [("disk", str(tmp_path))]


@pytest.fixture
def app(library, config, monkeypatch):
    """What the start of the API makes, without an index and without chats."""
    library.put_on_disk(EMBEDDING)
    library.put_on_disk(RERANKER)
    monkeypatch.setattr("src.retrieval.retriever.ChromaVectorStore", lambda _: SimpleNamespace(get_collection_stats=dict))
    monkeypatch.setattr(dependencies, "_build_config", lambda: config)
    monkeypatch.setattr(dependencies, "get_session_manager", lambda **_: None)
    for shared in ("_config", "_session_manager", "_retriever", "_generator"):
        monkeypatch.setattr(dependencies, shared, None)
    dependencies.initialize_resources()
    return dependencies


def warm_up(app):
    app.warm_up_retriever_background()
    return next((t for t in threading.enumerate() if t.name == "orion-retriever-warmup"), None)


@pytest.mark.unit
class TestTheApp:
    def test_the_warm_up_loads_both_and_a_question_waits_for_it(self, app, library, config):
        warming = warm_up(app)
        app.get_generator_dependency(config).retriever.get_status()
        rerank(config)
        if warming:
            warming.join()
        assert sorted(library.loads) == [("disk", EMBEDDING), ("disk", RERANKER)]

    @pytest.mark.parametrize("reranking, loaded", [(True, [EMBEDDING, RERANKER]), (False, [EMBEDDING])])
    def test_the_warm_up_loads_what_a_question_needs(self, app, library, config, reranking, loaded):
        config.rag.retrieval.enable_reranking = reranking
        if warming := warm_up(app):
            warming.join()
        assert [name for _, name in library.loads] == loaded

    def test_chat_and_search_share_a_retriever_also_after_a_reset(self, app, library, config):
        open_chat = app.get_generator_dependency(config)
        before = app.get_retriever_dependency(config)
        assert open_chat.retriever is before
        before.get_status()
        app.reset_retriever()  # after an ingest, a clear and a removed document
        after = app.get_retriever_dependency(config)
        assert open_chat.retriever is after is not before
        after.get_status()
        assert library.loads == [("disk", EMBEDDING)]

    def test_an_answer_generator_of_its_own_has_a_retriever_of_its_own(self, app, config):
        """As in run.py."""
        assert AnswerGenerator(config).retriever is not app.get_retriever_dependency(config)
