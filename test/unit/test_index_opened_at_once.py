"""At a start, the warm-up and the page open the index at the same moment. With the real Chroma."""

import threading
from concurrent.futures import ThreadPoolExecutor

from src.retrieval.vector_store import create_vector_store
from src.utilities.config import OrionConfig


def test_threads_that_open_a_new_index_at_once_all_get_it(tmp_path):
    together = 8
    start = threading.Barrier(together)

    def open_(folder):
        config = OrionConfig()
        config.rag.vectorstore.persist_directory = str(folder)
        start.wait()
        try:
            return len(create_vector_store(config=config).documents())
        except Exception as e:
            return f"{type(e).__name__}: {e}"

    with ThreadPoolExecutor(together) as pool:
        for round_ in range(5):
            assert list(pool.map(open_, [tmp_path / str(round_)] * together)) == [0] * together
