"""What OrionRetriever.query() finds with the default settings.

query() used one number, k, for the candidates the search hands to the
reranker and for the passages it returns, so a right passage that the search
ranked below k was never scored. It also ignored retrieval.enable_mmr.

The search, fusion, reranking and MMR code is the real one. Faked are the
embedding model (each passage has a fixed cosine similarity to the query), the
cross-encoder (each passage has a fixed logit) and Chroma. So these tests say
nothing about how well the real models score: that was measured on 2026-12-28
with 108 questions.
"""

import math
from types import SimpleNamespace

import pytest

from src.retrieval.reranker import RerankerManager
from src.retrieval.retriever import OrionRetriever
from src.retrieval.search import MMRSearcher
from src.utilities.config import OrionConfig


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


class FakeCrossEncoder:
    def __init__(self, passages):
        self.passages = passages

    def predict(self, pairs):
        return [self.passages[text][1] for _query, text in pairs]


@pytest.fixture
def make_retriever():
    """A retriever over {name: (cosine similarity to the query, logit)}."""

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


def _found(retriever, **kwargs):
    results, _timing = retriever.query("question", **kwargs)
    return [result.document_id for result in results]


@pytest.mark.unit
class TestDefaultSettings:
    def test_a_right_passage_that_the_search_ranks_twelfth_is_found(self, make_retriever):
        passages = {f"p{rank}": (0.95 - rank / 100, -9.0) for rank in range(1, 31)}
        passages["p12"] = (passages["p12"][0], 6.0)

        assert _found(make_retriever(passages), k=3) == ["p12"]

    def test_no_more_than_k_passages_come_back(self, make_retriever):
        passages = {f"p{rank}": (0.95 - rank / 100, 5.0 + rank / 10) for rank in range(1, 31)}

        assert _found(make_retriever(passages), k=3) == ["p20", "p19", "p18"]

    def test_a_right_passage_with_other_words_than_the_question_is_not_dropped(self, make_retriever):
        """MMR drops what is below a cosine similarity of 0.475, whatever the reranker says."""
        passages = {"other words": (0.3, 6.0), "same words": (0.9, 2.0)}

        assert _found(make_retriever(passages), k=3) == ["other words", "same words"]

    def test_a_right_passage_with_a_logit_a_little_below_zero_is_found(self, make_retriever):
        """The scores are logits: 0 is no boundary. Measured cutoff: -3."""
        passages = {"weak": (0.9, -2.9), "wrong": (0.8, -3.1)}

        assert _found(make_retriever(passages), k=3) == ["weak"]


@pytest.mark.unit
class TestChangedSettings:
    def test_mmr_is_applied_when_the_config_turns_it_on(self, make_retriever):
        config = OrionConfig()
        config.rag.retrieval.enable_mmr = True
        passages = {"other words": (0.3, 6.0), "same words": (0.9, 2.0)}

        assert _found(make_retriever(passages, config), k=3) == ["same words"]

    def test_without_reranking_the_first_k_search_hits_come_back(self, make_retriever):
        passages = {f"p{rank}": (0.95 - rank / 100, 5.0) for rank in range(1, 31)}

        found = _found(make_retriever(passages), k=3, enable_reranking=False)

        assert found == ["p1", "p2", "p3"]
