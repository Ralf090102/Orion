"""Tests for POST /api/query. The models and Chroma are faked, the search code is the real one (make_retriever)."""

import pytest

from backend.app import app
from backend.dependencies import get_retriever_dependency


@pytest.fixture
def ask(client, make_retriever, test_config):
    """The passages found by /api/query, over {name: (cosine similarity to the query, logit)}."""
    retriever = make_retriever({"strong": (0.9, 5.0), "weak": (0.5, -2.0)}, test_config)
    app.dependency_overrides[get_retriever_dependency] = lambda: retriever

    def ask(**options):
        response = client.post("/api/query", json={"query": "question", **options})
        assert response.status_code == 200, response.json()
        return [result["content"] for result in response.json()["results"]]

    return ask


@pytest.mark.unit
class TestWithoutAThresholdInTheRequest:
    """The config's similarity threshold (0.2) is for cosine similarities. Only MMR turns the scores into those."""

    def test_a_passage_the_reranker_kept_is_returned_with_a_logit_below_zero(self, ask):
        assert ask() == ["strong", "weak"]

    def test_without_reranking_the_search_hits_are_returned(self, ask):
        """Their fusion scores are never above 0.017."""
        assert ask(enable_reranking=False) == ["strong", "weak"]

    def test_with_mmr_the_config_threshold_applies(self, ask, test_config):
        test_config.rag.retrieval.enable_mmr = True
        test_config.rag.retrieval.similarity_threshold = 0.6
        test_config.rag.retrieval.mmr_threshold = 0.1

        assert ask() == ["strong"]


@pytest.mark.unit
@pytest.mark.parametrize("threshold, found", [(0.5, ["strong"]), (-2.5, ["strong", "weak"]), (6, [])])
def test_a_threshold_in_the_request_is_on_the_scale_of_the_scores(ask, threshold, found):
    assert ask(similarity_threshold=threshold) == found
