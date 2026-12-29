"""A document in Orion is one file: ingesting it again replaces it.

Chroma is the real one, in a temporary folder. Only the embedding model is faked: its vectors mean
nothing, so these tests say which passages are stored, not how well a search finds them.
"""

import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import chromadb
import pytest
from chromadb.api.models.Collection import Collection
from chromadb.config import Settings

from src.core.ingest import (
    ChangeRunningError,
    clear_knowledge_base,
    ingest_documents,
    ingest_with_watchdog,
    one_change,
)
from src.retrieval.vector_store import ChromaVectorStore, create_vector_store


@pytest.fixture
def config(library):
    return library


@pytest.fixture
def folder(tmp_path):
    folder = tmp_path / "Papers"
    folder.mkdir()
    return folder


def price_list(price, articles=8):
    return "\n\n".join(
        f"Article {number} of the price list for the workshop costs {price} euros per piece. It is kept on shelf "
        f"{number}, comes in a box of twelve, and is ordered again as soon as fewer than three boxes are left there."
        for number in range(articles)
    )


def index(config):
    """The index, opened past Orion."""
    folder = config.rag.vectorstore.persist_directory
    settings = Settings(
        persist_directory=folder,
        anonymized_telemetry=False,
        chroma_product_telemetry_impl="src.retrieval.chroma_events.NoEvents",
    )
    client = chromadb.PersistentClient(folder, settings)
    return client.get_collection(config.rag.vectorstore.collection_name)


def passages(config):
    """Everything the index holds: {id: (text, metadata, vector)}."""
    stored = index(config).get(include=["documents", "metadatas", "embeddings"])
    # Chroma scales a vector on its way in and back, which changes the last digits
    vectors = [vector.round(3).tolist() for vector in stored["embeddings"]]
    return dict(zip(stored["ids"], zip(stored["documents"], stored["metadatas"], vectors)))


def texts(config):
    return [text for text, _, _ in passages(config).values()]


def files(config):
    return sorted({metadata["source_file"] for _, metadata, _ in passages(config).values()})


def as_before_v2(config):
    """Turn the index into one that the version before v2 wrote."""
    stored = passages(config)
    index(config).delete(ids=list(stored))
    for text, metadata, vector in stored.values():
        old_id = f"{metadata['file_hash']}_chunk_{metadata['chunk_index']}"
        old_metadata = {key: value for key, value in metadata.items() if key != "document_id"}
        index(config).add(ids=[old_id], documents=[text], metadatas=[old_metadata], embeddings=[vector])


def test_an_edited_file_replaces_its_old_version(config, folder):
    file = folder / "prices.txt"
    file.write_text(price_list(price=10))
    ingest_documents(file, config)
    file.write_text(price_list(price=25))
    ingest_documents(file, config)

    assert not [text for text in texts(config) if "costs 10 euros" in text]
    assert all("costs 25 euros" in text for text in texts(config))


def test_a_file_that_got_shorter_leaves_nothing_behind(config, folder):
    file = folder / "prices.txt"
    file.write_text(price_list(price=10, articles=12))
    ingest_documents(file, config)
    file.write_text(price_list(price=10, articles=3))
    ingest_documents(file, config)

    assert not [text for text in texts(config) if "Article 11" in text]
    assert {metadata["total_chunks"] for _, metadata, _ in passages(config).values()} == {len(passages(config))}


def test_passages_from_before_v2_are_replaced_too(config, folder):
    file = folder / "prices.txt"
    file.write_text(price_list(price=10))
    ingest_documents(file, config)
    as_before_v2(config)
    file.write_text(price_list(price=25))
    ingest_documents(file, config)

    assert all("costs 25 euros" in text for text in texts(config))


def test_an_unchanged_file_gets_the_present_way_of_cutting(config, folder):
    file = folder / "prices.txt"
    file.write_text(price_list(price=10))
    ingest_documents(file, config)
    in_large_pieces = texts(config)
    config.rag.chunking.chunk_size, config.rag.chunking.min_chunk_size = 300, 100
    config.rag.chunking.chunk_overlap = 0
    ingest_documents(file, config)

    assert max(map(len, in_large_pieces)) > 300
    assert max(map(len, texts(config))) <= 300


def test_a_copy_in_another_folder_is_a_document_of_its_own(config, folder):
    for name in ("first", "second"):
        (folder / name).mkdir()
        (folder / name / "prices.txt").write_text(price_list(price=10))
    ingest_documents(folder, config)

    assert files(config) == [str(folder / "first" / "prices.txt"), str(folder / "second" / "prices.txt")]


@pytest.mark.skipif(sys.platform != "win32", reason="Only Windows ignores the case of a path")
def test_a_path_written_in_another_case_is_the_same_document(config, folder):
    file = folder / "prices.txt"
    file.write_text(price_list(price=10))
    ingest_documents(file, config)
    as_before_v2(config)
    file.rename(folder / "PRICES.txt")
    ingest_documents(str(folder).lower() + "\\prices.TXT", config)

    assert files(config) == [str(folder / "PRICES.txt")]


def test_a_file_that_cannot_be_read_keeps_its_old_version(config, folder):
    file = folder / "prices.docx"
    file.with_suffix(".txt").write_text(price_list(price=10))
    ingest_documents(file.with_suffix(".txt"), config)
    before = passages(config)
    file.with_suffix(".txt").write_bytes(b"")
    stats = ingest_documents(file.with_suffix(".txt"), config)

    assert (stats.added, stats.replaced, stats.failed) == (0, 0, 1)
    assert passages(config) == before


@pytest.mark.parametrize("version", ["v2", "before v2"])
@pytest.mark.parametrize("step", ["upsert", "delete"])
def test_a_write_that_fails_halfway_puts_the_old_version_back(config, folder, monkeypatch, version, step):
    file = folder / "prices.txt"
    file.write_text(price_list(price=10, articles=12))
    ingest_documents(file, config)
    if version == "before v2":
        as_before_v2(config)
    before = passages(config)
    file.write_text(price_list(price=25))

    # Written in parts of two, so that the second part finds the first one in the index
    monkeypatch.setattr("src.retrieval.vector_store.PASSAGES_AT_ONCE", 2)
    real, calls = getattr(Collection, step), []

    def fail_once(self, *args, **kwargs):
        calls.append(step)
        if len(calls) == (2 if step == "upsert" else 1):
            raise OSError("the disk is full")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Collection, step, fail_once)
    stats = ingest_documents(file, config)

    assert (stats.added, stats.replaced, stats.failed) == (0, 0, 1)
    assert "the disk is full" in stats.failures[0].reason
    assert passages(config) == before


def test_skip_existing_skips_a_file_only_with_the_content_the_index_has(config, folder):
    first, second, third = folder / "a.txt", folder / "b.txt", folder / "c.txt"
    first.write_text(price_list(price=10))
    second.write_text(price_list(price=25))
    third.write_text(price_list(price=30))
    ingest_documents(folder, config)

    first.write_text(price_list(price=25))  # its path and the content of b.txt are both known, together they are new
    stats = ingest_documents(folder, config, skip_existing=True)

    assert (stats.replaced, stats.unchanged) == (1, 2)
    assert not [text for text in texts(config) if "costs 10 euros" in text]


def test_clear_existing_removes_what_is_not_in_the_new_folder(config, folder, tmp_path):
    (tmp_path / "old.txt").write_text(price_list(price=10))
    ingest_documents(tmp_path / "old.txt", config)
    (folder / "new.txt").write_text(price_list(price=25))
    ingest_documents(folder, config, clear_existing=True)

    assert files(config) == [str(folder / "new.txt")]


def test_clear_existing_removes_nothing_if_no_file_could_be_read(config, folder, tmp_path):
    (tmp_path / "old.txt").write_text(price_list(price=10))
    ingest_documents(tmp_path / "old.txt", config)
    before = passages(config)
    (folder / "damaged.docx").write_bytes(b"not a Word file")
    ingest_documents(folder, config, clear_existing=True)

    assert passages(config) == before


def test_clear_existing_keeps_the_old_version_of_a_file_that_fails(config, folder):
    (folder / "good.txt").write_text(price_list(price=10))
    (folder / "bad.txt").write_text(price_list(price=25))
    ingest_documents(folder, config)
    (folder / "bad.txt").write_bytes(b"")
    ingest_documents(folder, config, clear_existing=True)

    assert files(config) == [str(folder / "bad.txt"), str(folder / "good.txt")]


@pytest.mark.parametrize("first_is", ["empty", "damaged", "good"])
def test_clear_existing_with_several_folders(config, folder, first_is):
    """Each folder is an ingest of its own. The first that brings something in clears, and leaves the others alone."""
    first, second = folder / "first", folder / "second"
    for path in (folder / "first old" / "old.txt", first / "gone.txt", second / "gone.txt", second / "good.txt"):
        path.parent.mkdir(exist_ok=True)
        path.write_text(price_list(price=25))
    ingest_documents(folder, config)
    for path in (first / "gone.txt", second / "gone.txt"):
        path.unlink()
    if first_is != "empty":
        (first / "new.txt").write_text(price_list(price=30) if first_is == "good" else "")

    ingest_documents(first, config, clear_existing=True, together_with=[second])
    ingest_documents(second, config, clear_existing=True, together_with=[first])

    of_the_first = {"empty": first / "gone.txt", "damaged": first / "gone.txt", "good": first / "new.txt"}[first_is]
    assert files(config) == [str(of_the_first), str(second / "good.txt")]


@pytest.mark.parametrize("recursive", [True, False])
@pytest.mark.parametrize("inner_first", [True, False])
def test_clear_existing_with_a_folder_and_one_inside_it(config, folder, tmp_path, recursive, inner_first):
    kept = [folder / "above.txt", folder / "sub" / "below.txt"]
    gone = [folder / "gone.txt", folder / "sub" / "gone.txt", tmp_path / "Old" / "old.txt"]
    for path in kept + gone:
        path.parent.mkdir(exist_ok=True)
        path.write_text(price_list(price=10))
    ingest_documents(tmp_path, config)
    for path in gone[:2]:
        path.unlink()

    paths = [folder / "sub", folder] if inner_first else [folder, folder / "sub"]
    for path, other in zip(paths, reversed(paths)):
        ingest_documents(path, config, clear_existing=True, recursive=recursive, together_with=[other])

    assert files(config) == sorted(map(str, kept))


def test_clear_existing_reads_every_file_again(config, folder):
    (folder / "prices.txt").write_text(price_list(price=10))
    ingest_documents(folder, config)
    stats = ingest_documents(folder, config, clear_existing=True, skip_existing=True)

    assert (stats.replaced, stats.unchanged) == (1, 0)


def test_one_change_at_a_time(config, folder):
    (folder / "prices.txt").write_text(price_list(price=10))
    with one_change():
        with pytest.raises(ChangeRunningError):
            ingest_documents(folder, config)
        with pytest.raises(ChangeRunningError):
            clear_knowledge_base(config)
    ingest_documents(folder, config)
    assert files(config) == [str(folder / "prices.txt")]


def test_many_files_are_one_change(config, folder):
    for number in range(20):
        (folder / f"{number}.txt").write_text(price_list(price=number))
    stats = ingest_documents(folder, config)

    assert stats.added == 20
    assert len(files(config)) == 20


class Watched:
    """A folder with a running watcher, and a file from outside to tell when it is done.

    The events are the real ones of the system, which is why these tests take a moment each.
    """

    def __init__(self, config, folder):
        config.watchdog.debounce_seconds = 0.3
        self.config, self.folder = config, folder
        _, self.watcher = ingest_with_watchdog([str(folder)], config)

    def until_done(self):
        """Files are taken in one after the other, so a last one that arrived says that the rest did too."""
        time.sleep(0.5)  # so that it doesn't count as one that came right after a deletion
        last = self.folder / "last.txt"
        last.write_text(price_list(price=99))
        deadline = time.monotonic() + 15
        while str(last) not in files(self.config):
            assert time.monotonic() < deadline, "The watcher took nothing in"
            time.sleep(0.05)
        return {Path(path).relative_to(self.folder).as_posix() for path in files(self.config)} - {"last.txt"}


@pytest.fixture
def watched(config, folder):
    (folder / "prices.txt").write_text(price_list(price=10))
    ingest_documents(folder, config)
    watched = Watched(config, folder)
    yield watched
    watched.watcher.stop()


def test_the_watcher_replaces_an_edited_file(watched, config, folder):
    (folder / "prices.txt").write_text(price_list(price=25))

    assert watched.until_done() == {"prices.txt"}
    assert not [text for text in texts(config) if "costs 10 euros" in text]


def test_the_watcher_leaves_other_files_alone_without_waiting(watched, folder, monkeypatch):
    """A change would keep the user from adding or removing documents meanwhile."""
    changes = []

    @contextmanager
    def counted(wait):
        changes.append(wait)
        with one_change(wait=wait):
            yield

    monkeypatch.setattr("src.core.ingest.one_change", counted)
    for name in ("server.log", "~$letter.docx", "download.tmp"):
        (folder / name).write_text("Something else")

    assert watched.until_done() == {"prices.txt"}
    assert len(changes) == 1  # for the last one, by which until_done() can tell


def test_the_watcher_follows_to_another_collection(watched, config, folder):
    config.rag.vectorstore.collection_name = "another"
    create_vector_store(config)
    (folder / "new.txt").write_text(price_list(price=25))

    assert watched.until_done() == {"new.txt"}


def test_the_watcher_uses_another_metric_in_an_index_that_was_cleared(watched, config, folder):
    clear_knowledge_base(config)
    config.rag.vectorstore.distance_metric = "l2"
    (folder / "new.txt").write_text(price_list(price=25))

    assert watched.until_done() == {"new.txt"}
    assert create_vector_store(config).distance_metric == "l2"


def test_the_watcher_sees_a_file_that_is_saved_by_replacing_it(watched, config, folder):
    beside = folder / "prices.txt.tmp"
    beside.write_text(price_list(price=25))
    beside.replace(folder / "prices.txt")

    assert watched.until_done() == {"prices.txt"}
    assert [text for text in texts(config) if "costs 25 euros" in text]


def test_a_file_deleted_on_the_disk_stays_a_document(watched, folder):
    (folder / "prices.txt").unlink()

    assert watched.until_done() == {"prices.txt"}


def test_a_renamed_file_stays_one_document(watched, folder):
    (folder / "prices.txt").rename(folder / "costs.txt")

    assert watched.until_done() == {"costs.txt"}


def test_a_file_renamed_twice_in_a_row_stays_one_document(watched, folder):
    (folder / "prices.txt").rename(folder / "cots.txt")
    (folder / "cots.txt").rename(folder / "costs.txt")

    assert watched.until_done() == {"costs.txt"}


def test_a_file_moved_to_another_watched_folder_stays_one_document(watched, folder):
    (folder / "2026").mkdir()
    (folder / "prices.txt").rename(folder / "2026" / "prices.txt")

    assert watched.until_done() == {"2026/prices.txt"}


def test_a_folder_moved_into_another_one_takes_its_documents_along(watched, config, folder):
    (folder / "old").mkdir()
    (folder / "new").mkdir()
    (folder / "old" / "a.txt").write_text(price_list(price=30))
    ingest_documents(folder / "old", config)
    time.sleep(0.5)
    (folder / "old").rename(folder / "new" / "old")

    assert watched.until_done() == {"prices.txt", "new/old/a.txt"}


def test_two_files_that_swap_names_stay_two_documents(watched, config, folder):
    (folder / "other.txt").write_text(price_list(price=30))
    ingest_documents(folder, config)
    (folder / "prices.txt").rename(folder / "between.txt")
    (folder / "other.txt").rename(folder / "prices.txt")
    (folder / "between.txt").rename(folder / "other.txt")

    assert watched.until_done() == {"prices.txt", "other.txt"}
    prices = [text for text, metadata, _ in passages(config).values() if metadata["file_name"] == "prices.txt"]
    assert all("costs 30 euros" in text for text in prices)


def test_a_copy_that_appears_later_does_not_take_the_place_of_a_file_that_is_gone(watched, folder):
    (folder / "prices.txt").unlink()
    time.sleep(2.2)
    (folder / "copy.txt").write_text(price_list(price=10))

    assert watched.until_done() == {"prices.txt", "copy.txt"}


def test_a_document_stays_if_its_renamed_file_cannot_be_read(watched, folder):
    (folder / "prices.txt").rename(folder / "prices.docx")

    assert watched.until_done() == {"prices.txt"}


def test_the_watcher_waits_for_another_change(watched, config, folder):
    with one_change():
        (folder / "prices.txt").write_text(price_list(price=25))
        time.sleep(0.8)
        assert [text for text in texts(config) if "costs 10 euros" in text]

    assert watched.until_done() == {"prices.txt"}
    assert not [text for text in texts(config) if "costs 10 euros" in text]


def test_the_app_goes_on_while_a_book_is_written_or_removed(config, folder):
    """Chroma holds Python's lock while it writes or deletes, so that nobody else gets on: 3 answers during
    a write of everything at once, 22 if it is in parts without a pause. It also refuses to write more than
    5461 passages at once."""
    (folder / "book.txt").write_text("the text itself does not matter here")
    store = ChromaVectorStore(config)
    count = 2000
    metadata = store.create_passage_metadata(folder / "book.txt", "hash", from_loader=[{}] * count)
    book = (folder / "book.txt", [f"Passage {n}" for n in range(count)], [[1.0, 0.0]] * count, metadata)

    assert answers_during(lambda: store.replace_document(*book)) > 40
    assert index(config).count() == count
    assert answers_during(lambda: store.keep_only(lambda _: False)) > 40
    assert index(config).count() == 0


def answers_during(work):
    """How many answers another thread gives meanwhile. For each, it needs Python's lock five times."""
    answers, done = 0, threading.Event()

    def answer():
        nonlocal answers
        while not done.is_set():
            for _ in range(5):
                time.sleep(0.0005)
            answers += 1

    other = threading.Thread(target=answer)
    other.start()
    start = time.perf_counter()
    try:
        work()
    finally:
        done.set()
        other.join()
    print(f"{answers} answers in {time.perf_counter() - start:.2f} s")
    return answers


def test_the_index_can_be_used_by_several_threads_at_once(library):
    """Files are ingested four at a time, and searches run meanwhile. Chroma's own counting of such calls
    failed at random then: "KeyError: ...CollectionGetEvent0"."""
    store = create_vector_store(config=library)
    switch_interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        with ThreadPoolExecutor(8) as threads:
            answers = list(threads.map(lambda number: store.holds(f"{number}.txt", "a hash"), range(800)))
    finally:
        sys.setswitchinterval(switch_interval)

    assert answers == [False] * 800
