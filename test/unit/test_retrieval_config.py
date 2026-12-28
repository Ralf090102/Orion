"""The retrieval and reranker settings: which values are allowed, and that both copies of the defaults agree."""

import pytest

from src.utilities.config import OrionConfig, RerankerConfig, RetrievalConfig, get_config


@pytest.fixture
def no_orion_env(monkeypatch):
    import os

    for name in list(os.environ):
        if name.startswith("ORION_"):
            monkeypatch.delenv(name)


@pytest.mark.unit
class TestDefaults:
    @pytest.mark.parametrize("section", [RetrievalConfig, RerankerConfig])
    def test_an_empty_environment_gives_the_same_settings_as_no_environment(self, section, no_orion_env):
        """from_env() repeats each default, and the CLI, the API and scripts don't all load the config the same way."""
        assert section.from_env() == section()


@pytest.mark.unit
class TestRerankerCutoff:
    """The cross-encoder gives logits, about -11 to 11 for the default model, so a cutoff can be any number."""

    @pytest.mark.parametrize("cutoff", ["-8", "2.5"])
    def test_a_cutoff_outside_0_to_1_is_accepted(self, cutoff, no_orion_env, monkeypatch):
        monkeypatch.setenv("ORION_RERANKER_SCORE_THRESHOLD", cutoff)

        assert get_config(from_env=True).rag.reranker.score_threshold == float(cutoff)

    def test_a_cutoff_that_is_no_number_is_refused(self):
        """Every comparison with NaN is false, so the reranker would drop every passage."""
        config = OrionConfig()
        config.rag.reranker.score_threshold = float("nan")

        with pytest.raises(ValueError, match="score_threshold"):
            config.validate()


@pytest.mark.unit
def test_fewer_candidates_than_passages_are_refused_with_mmr_off():
    config = OrionConfig()
    config.rag.retrieval.mmr_fetch_k = config.rag.retrieval.default_k - 1

    with pytest.raises(ValueError, match="mmr_fetch_k"):
        config.validate()
