"""The cache of question embeddings. The models are faked: each gives a vector of its own."""

import numpy as np
import pytest

from src.retrieval.embeddings import EmbeddingManager


@pytest.mark.unit
def test_each_model_has_its_own_embedding_of_a_question(test_config, tmp_path, monkeypatch):
    """After a change of the model, the vector of the old one, of another length, broke or misled the search."""
    vectors = {"small": [1.0, 0.0], "large": [0.0, 0.0, 1.0]}
    asked = []

    class Model:
        def __init__(self, name):
            self.name = name

        def encode(self, text, **_):
            asked.append(self.name)
            return np.array(vectors[self.name])

    def load(manager):
        manager.model = Model(manager.config.rag.embedding.model)

    monkeypatch.setattr(EmbeddingManager, "_load_model", load)
    test_config.system.storage.temp_directory = str(tmp_path)

    def embedding(model):
        test_config.rag.embedding.model = model
        return EmbeddingManager(test_config).encode_single("How high is it?")

    assert embedding("small") == vectors["small"]
    assert embedding("large") == vectors["large"]
    assert embedding("small") == vectors["small"]
    assert asked == ["small", "large"]  # the third came from the cache
