"""The search by meaning on the real Chroma, with vectors whose cosine similarity to the question is known."""

import math

import pytest

from src.core.ingest import clear_knowledge_base, ingest_documents
from src.retrieval.search import SemanticSearcher
from src.retrieval.vector_store import create_vector_store

pytestmark = pytest.mark.unit


class Question:
    """In place of the embedding model."""

    def encode_single(self, text):
        return [1.0, 0.0]


@pytest.fixture
def add(library, tmp_path):
    """Writes a document with one passage for each cosine similarity."""
    file = tmp_path / "book.txt"
    file.touch()

    def add(*cosines):
        store = create_vector_store(library)
        metadatas = store.create_passage_metadata(file, "a hash", from_loader=[{}] * len(cosines))
        vectors = [[cosine, math.sqrt(1 - cosine**2)] for cosine in cosines]
        store.replace_document(file, [f"{cosine:g}" for cosine in cosines], vectors, metadatas)

    return add


def search(config, k=5):
    results = SemanticSearcher(Question(), create_vector_store(config), config).search("a question", k=k)
    return {result.content: round(result.score, 3) for result in results}


def test_another_metric_does_not_change_the_scores_of_the_index_that_is_there(library, add):
    """An index keeps the metric that it was made with."""
    add(0.9, 0.0)
    library.rag.vectorstore.distance_metric = "l2"

    assert search(library) == {"0.9": 0.9}


@pytest.mark.parametrize("cleared_first", [True, False])
def test_another_metric_counts_after_clearing(library, tmp_path, cleared_first):
    (tmp_path / "book.txt").write_text("The harbour")
    ingest_documents(tmp_path / "book.txt", library)
    if cleared_first:
        assert clear_knowledge_base(library)
    library.rag.vectorstore.distance_metric = "l2"
    if not cleared_first:
        assert clear_knowledge_base(library)
    ingest_documents(tmp_path / "book.txt", library)

    assert create_vector_store(library).distance_metric == "l2"


def test_another_metric_takes_no_document_away(library, tmp_path):
    for name in ("one.txt", "two.txt"):
        (tmp_path / name).write_text("The harbour")
    ingest_documents(tmp_path / "one.txt", library)
    library.rag.vectorstore.distance_metric = "l2"
    ingest_documents(tmp_path / "two.txt", library)

    store = create_vector_store(library)
    assert (len(store.documents()), store.distance_metric) == (2, "cosine")


def test_opening_an_empty_index_leaves_it_to_the_ingest_that_is_about_to_write_into_it(library, add, tmp_path):
    ingesting = create_vector_store(library)
    library.rag.vectorstore.distance_metric = "l2"
    create_vector_store(library)  # as each page and each question does

    metadatas = ingesting.create_passage_metadata(tmp_path, "a hash", from_loader=[{}])
    ingesting.replace_document(tmp_path, ["The harbour"], [[1.0, 0.0]], metadatas)

    assert search(library) == {"The harbour": 1.0}


def test_a_smaller_l2_distance_is_a_higher_score(library, add):
    library.rag.vectorstore.distance_metric = "l2"
    add(1.0, 0.9, 0.0)

    assert search(library) == {"1": 1.0, "0.9": round(math.exp(-0.2), 3)}


def test_an_unrelated_passage_is_not_found_by_the_inner_product(library, add):
    library.rag.vectorstore.distance_metric = "ip"
    add(0.9, 0.0)

    assert search(library) == {"0.9": 0.9}


def test_the_reranker_gets_as_many_candidates_as_are_configured(library, add):
    library.rag.retrieval.mmr_fetch_k = 30
    add(*[0.9 - rank / 100 for rank in range(40)])

    assert len(search(library, k=30)) == 30
