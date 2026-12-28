"""What OrionRetriever.query() finds with the default settings.

query() used one number, k, for the candidates the search hands to the
reranker and for the passages it returns, so a right passage that the search
ranked below k was never scored. It also ignored retrieval.enable_mmr.

make_retriever (conftest.py) fakes the models and Chroma, so these tests say
nothing about how well the real models score: that was measured on 2026-12-28
with 108 questions.
"""

import pytest

from src.utilities.config import OrionConfig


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

    @pytest.mark.parametrize("candidates", [1, 20])
    def test_the_reranker_gets_at_least_k_passages(self, make_retriever, candidates):
        config = OrionConfig()
        config.rag.retrieval.mmr_fetch_k = candidates
        passages = {f"p{rank}": (0.95 - rank / 100, 5.0) for rank in range(1, 61)}

        assert len(_found(make_retriever(passages, config), k=30)) == 30
