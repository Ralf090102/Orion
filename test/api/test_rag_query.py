"""Tests for POST /api/query. The retriever is a fake that gives fixed results, so nothing is searched or scored here."""

import pytest

from backend.app import app
from backend.dependencies import get_retriever_dependency
from src.retrieval.search import SearchResult
from src.utilities.config import TimingBreakdown


class FixedRetriever:
    """Reranked results with logits as scores, as the real one gives them with its default cutoff of -3."""

    def query(self, query_text, k, enable_reranking):
        scores = {"strong": 5.0, "weak": -2.0}
        return [SearchResult(name, name, {}, score) for name, score in scores.items()], TimingBreakdown()


def _found(client, **options):
    app.dependency_overrides[get_retriever_dependency] = FixedRetriever
    response = client.post("/api/query", json={"query": "question", **options})
    assert response.status_code == 200, response.json()
    return [result["content"] for result in response.json()["results"]]


@pytest.mark.unit
def test_a_passage_the_reranker_kept_is_returned_with_a_logit_below_zero(client):
    """The default similarity threshold (0.2) is for cosine similarities, and logits aren't that."""
    assert _found(client) == ["strong", "weak"]


@pytest.mark.unit
def test_a_threshold_in_the_request_still_filters(client):
    assert _found(client, similarity_threshold=0.5) == ["strong"]
