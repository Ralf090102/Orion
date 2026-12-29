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

    @pytest.mark.parametrize("reranking, found", [(True, ["right"]), (False, ["wrong", "right"])])
    def test_the_reranker_is_used_when_the_config_says_so(self, make_retriever, reranking, found):
        config = OrionConfig()
        config.rag.retrieval.enable_reranking = reranking
        passages = {"wrong": (0.9, -9.0), "right": (0.8, 6.0)}

        assert _found(make_retriever(passages, config), k=3) == found

    @pytest.mark.parametrize("hybrid, found", [(True, ["the question", "near"]), (False, ["near"])])
    def test_the_keyword_search_is_used_when_the_config_says_so(self, make_retriever, hybrid, found):
        """Its cosine similarity is below the minimum of 0.2, so only its word can find "the question"."""
        config = OrionConfig()
        config.rag.retrieval.enable_hybrid_search = hybrid
        passages = {"the question": (0.1, 6.0), "near": (0.9, 5.0), "far": (0.1, -9.0)}

        assert _found(make_retriever(passages, config), k=3) == found

    @pytest.mark.parametrize(
        "passages, found",
        [
            ({"other": (0.1, 9.0), "words": (0.1, 9.0), "only": (0.1, 9.0)}, []),
            ({"the question": (0.1, 9.0)}, ["the question"]),
            ({"the question": (0.1, 9.0), "a question": (0.1, 9.0), "far": (0.1, 9.0)}, ["the question", "a question"]),
        ],
    )
    def test_the_keyword_search_finds_what_has_a_word_of_the_question(self, make_retriever, passages, found):
        """However many passages have it. Without the reranker, nothing else sorts out the others."""
        assert sorted(_found(make_retriever(passages), k=3, enable_reranking=False)) == sorted(found)

    def test_mmr_leaves_it_known_that_the_reranker_worked(self, make_retriever):
        config = OrionConfig()
        config.rag.retrieval.enable_mmr = True
        passages = {"first": (0.9, 6.0), "second": (0.8, 2.0)}

        results, _timing = make_retriever(passages, config).query("question")

        assert [result.reranked for result in results] == [True, True]

    def test_an_argument_wins_over_the_config(self, make_retriever):
        config = OrionConfig()
        config.rag.retrieval.enable_reranking = config.rag.retrieval.enable_hybrid_search = False
        passages = {"the question": (0.1, 6.0), "wrong": (0.9, -9.0), "far": (0.1, -9.0)}

        found = _found(make_retriever(passages, config), k=3, search_type="hybrid", enable_reranking=True)

        assert found == ["the question"]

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
