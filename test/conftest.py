"""Shared pytest fixtures for the Orion backend test suite.

The FastAPI app's lifespan (`initialize_resources`) loads real ML models
(embeddings, reranker, LLM client) and expects Ollama/ChromaDB to be
reachable. Unit/integration tests here never want that -- they exercise
routing, request/response shape, and error handling, not the ML stack.
So `client` patches the lifespan to a no-op and swaps the heavy
Depends() singletons for lightweight fakes via `app.dependency_overrides`.
"""

import math
import os
import tempfile
from types import SimpleNamespace

# Before anything of Orion is imported: some routes build the real services in spite of the fakes
# below, and those would open, and clean up, the chats and the index in this checkout's data/.
_DATA_FOLDER = tempfile.TemporaryDirectory(prefix="orion-tests-", ignore_cleanup_errors=True)
os.environ["ORION_DATA_DIR"] = _DATA_FOLDER.name

import pytest
from fastapi.testclient import TestClient

from backend.dependencies import (
    get_config_dependency,
    get_generator_dependency,
    get_retriever_dependency,
    get_session_manager_dependency,
)
from src.retrieval.reranker import RerankerManager
from src.retrieval.retriever import OrionRetriever
from src.retrieval.search import MMRSearcher
from src.utilities.config import OrionConfig


class FakeVectorStore:
    def get_collection_stats(self):
        return {
            "total_chunks": 0,
            "unique_files": 0,
            "collection_name": "test-collection",
            "persist_directory": "test",
            "file_type_distribution": {},
        }


class FakeRetriever:
    """Stand-in for OrionRetriever with no ChromaDB/embedding-model dependency."""

    def __init__(self):
        self.vector_store = FakeVectorStore()


class FakeSessionManager:
    """Stand-in for SessionManager with no SQLite dependency."""

    def get_database_stats(self):
        return {"total_sessions": 0, "total_messages": 0, "total_tokens": 0, "db_size_bytes": 0}


class FakeGenerator:
    """Stand-in for AnswerGenerator; individual tests can monkeypatch its methods."""

    def generate_chat_response(self, *args, **kwargs):
        raise NotImplementedError("override generate_chat_response in the test that needs it")


@pytest.fixture
def test_config() -> OrionConfig:
    """Default configuration, built from dataclass defaults (no env/file I/O)."""
    return OrionConfig()


@pytest.fixture(autouse=True)
def _reset_metrics():
    """metrics_collector is a process-wide singleton; reset it around every
    test so request counts from one test don't leak into the next."""
    from backend.metrics import metrics_collector

    metrics_collector.reset()
    yield
    metrics_collector.reset()


@pytest.fixture
def client(monkeypatch, test_config):
    """TestClient with the ML lifespan disabled and heavy deps faked out."""
    monkeypatch.setattr("backend.app.initialize_resources", lambda: None)
    monkeypatch.setattr("backend.app.cleanup_resources", lambda: None)
    monkeypatch.setattr("backend.app.warm_up_retriever_background", lambda: None)

    from backend.app import app

    app.dependency_overrides[get_config_dependency] = lambda: test_config
    app.dependency_overrides[get_retriever_dependency] = lambda: FakeRetriever()
    app.dependency_overrides[get_session_manager_dependency] = lambda: FakeSessionManager()
    app.dependency_overrides[get_generator_dependency] = lambda: FakeGenerator()

    with TestClient(app, base_url="http://localhost:8000") as test_client:
        yield test_client

    app.dependency_overrides.clear()


def _vector(cosine: float) -> list[float]:
    """A unit vector with this cosine similarity to the query, [1, 0]."""
    return [cosine, math.sqrt(1 - cosine**2)]


class FakeEmbeddings:
    def __init__(self, passages):
        self.passages = passages

    def encode_single(self, text):
        return [1.0, 0.0]

    def encode_batch(self, texts):
        return [_vector(self.passages[text][0]) for text in texts]


class FakeStore:
    """Chroma's response shapes. The name of a passage is its id and its text."""

    def __init__(self, passages):
        self.passages = passages
        self.collection = SimpleNamespace(get=self._get)

    def _get(self, include):
        names = list(self.passages)
        return {"ids": names, "documents": names, "metadatas": [{} for _ in names]}

    def get_collection_stats(self):
        return {"document_count": len(self.passages)}

    def query(self, query_embeddings, n_results, where, include):
        names = sorted(self.passages, key=lambda name: -self.passages[name][0])[:n_results]
        cosines = [self.passages[name][0] for name in names]
        return {
            "ids": [names],
            "documents": [names],
            "metadatas": [[{} for _ in names]],
            "distances": [[1 - cosine for cosine in cosines]],
            "embeddings": [[_vector(cosine) for cosine in cosines]],
        }


class FakeEmbeddingManager:
    """In place of the embedding model when documents are ingested. The vectors mean nothing."""

    def __init__(self, config=None):
        pass

    def encode_batch(self, texts):
        return [[float(len(text)), float(sum(map(ord, text)) % 997), 1.0] for text in texts]

    def encode_single(self, text):
        return self.encode_batch([text])[0]


@pytest.fixture
def library(test_config, tmp_path, monkeypatch):
    """The configuration of an empty index: Chroma is the real one, in a temporary folder."""
    monkeypatch.setattr("src.core.ingest.EmbeddingManager", FakeEmbeddingManager)
    test_config.rag.vectorstore.persist_directory = str(tmp_path / "chroma")
    return test_config


class FakeCrossEncoder:
    def __init__(self, passages):
        self.passages = passages

    def predict(self, pairs):
        return [self.passages[text][1] for _query, text in pairs]


@pytest.fixture
def make_retriever():
    """An OrionRetriever over {name: (cosine similarity to the query, logit)}.

    The search, fusion, reranking and MMR code is the real one. The embedding
    model, the cross-encoder and Chroma are faked, with these fixed scores.
    """

    def make(passages, config=None):
        retriever = OrionRetriever(config=config or OrionConfig())
        retriever._vector_store = FakeStore(passages)
        retriever._embedding_manager = FakeEmbeddings(passages)
        retriever._reranker = RerankerManager(retriever.config)
        retriever._reranker.model = FakeCrossEncoder(passages)
        retriever._mmr_searcher = MMRSearcher(retriever._embedding_manager, retriever.config)
        retriever._initialized = True
        return retriever

    return make
