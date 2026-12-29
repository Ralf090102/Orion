"""The documents over the API: listing them, removing one, and one change at a time.

Chroma is the real one, in a temporary folder. The embedding model is faked.
"""

import os
import threading
import time
from datetime import datetime

import pytest

from src.core.ingest import one_change
from src.retrieval.vector_store import ChromaVectorStore

TEXT = "The workshop opens at nine and closes at five. Bring the order number and a printed copy of the invoice. " * 5


@pytest.fixture
def folder(library, tmp_path):
    folder = tmp_path / "Papers"
    folder.mkdir()
    return folder


@pytest.fixture
def with_three(client, folder):
    for name in ("b.txt", "A.md", "c.yaml"):
        (folder / name).write_text(TEXT)
    assert client.post("/api/ingest", json={"path": str(folder)}).json()["status"] == "success"
    return folder


def documents(client):
    return client.get("/api/documents").json()["documents"]


def names(client):
    return [document["name"] for document in documents(client)]


def test_the_list_is_empty_at_first(client, library):
    assert client.get("/api/documents").json() == {"documents": []}


def test_the_list_says_what_and_where_each_document_is(client, with_three):
    listed = documents(client)

    assert [(document["name"], document["type"]) for document in listed] == [
        ("A.md", "md"),
        ("b.txt", "txt"),
        ("c.yaml", "yaml"),
    ]
    assert {document["folder"] for document in listed} == {str(with_three)}
    assert all(document["passages"] >= 1 and document["on_disk"] is True for document in listed)
    assert len({document["id"] for document in listed}) == 3
    assert abs((datetime.now() - datetime.fromisoformat(listed[0]["ingested_at"])).total_seconds()) < 60


def test_a_removed_document_is_gone_and_its_file_is_not(client, with_three):
    first = documents(client)[0]
    answer = client.delete(f"/api/documents/{first['id']}")

    assert (answer.status_code, answer.json()["passages"]) == (200, first["passages"])
    assert names(client) == ["b.txt", "c.yaml"]
    assert (with_three / "A.md").read_text() == TEXT
    assert client.delete(f"/api/documents/{first['id']}").status_code == 404


def test_a_file_that_is_gone_is_marked(client, with_three):
    (with_three / "b.txt").unlink()

    assert {document["name"]: document["on_disk"] for document in documents(client)} == {
        "A.md": True,
        "b.txt": False,
        "c.yaml": True,
    }


def test_a_drive_that_does_not_answer_holds_up_nobody(client, with_three, monkeypatch):
    awake, real = threading.Event(), os.path.exists

    def asleep(path):  # the patch reaches the whole process, so all other paths get the real answer
        return awake.wait(3) if str(path).startswith(str(with_three)) else real(path)

    monkeypatch.setattr("os.path.exists", asleep)
    start = time.monotonic()
    listed = documents(client)
    awake.set()

    assert time.monotonic() - start < 2
    assert [document["on_disk"] for document in listed] == [None, None, None]


def test_the_index_that_cannot_be_read_is_an_error_not_an_empty_list(client, with_three, monkeypatch):
    def broken(self):
        raise OSError("the index is damaged")

    monkeypatch.setattr(ChromaVectorStore, "documents", broken)
    answer = client.get("/api/documents")

    assert (answer.status_code, answer.json()["detail"]) == (500, "The documents could not be read: the index is damaged")


@pytest.mark.parametrize("other", ["ingest", "delete", "clear"])
def test_whoever_comes_second_is_told_so(client, with_three, other):
    document = documents(client)[0]["id"]

    def ask():
        if other == "ingest":
            return client.post("/api/ingest", json={"path": str(with_three)})
        if other == "delete":
            return client.delete(f"/api/documents/{document}")
        return client.post("/api/ingest/clear", json={"confirm": True})

    with one_change():
        answer = ask()
        assert (answer.status_code, answer.json()["detail"]) == (409, "Another change is running")
        assert names(client) == ["A.md", "b.txt", "c.yaml"]
    assert ask().status_code == 200


def test_ingests_in_the_background_go_one_after_the_other(client, folder):
    """The page sends one request per folder, and only the first one clears."""

    def states():
        tasks = [task for task in client.get("/api/ingest/tasks").json()["tasks"] if str(folder) in task["path"]]
        return [task["status"] for task in tasks]

    def wait_for(expected):
        deadline = time.monotonic() + 15
        while states() != expected:
            assert time.monotonic() < deadline, states()
            time.sleep(0.05)

    for name in ("first", "second", "third"):
        (folder / name).mkdir()
        (folder / name / f"{name}.txt").write_text(TEXT)
    with one_change():
        for name in ("first", "second", "third"):
            request = {"path": str(folder / name), "clear_existing": name == "first"}
            assert client.post("/api/ingest/async", json=request).status_code == 200
        time.sleep(0.2)  # for a second one that would start as well
        wait_for(["running", "pending", "pending"])

    wait_for(["completed"] * 3)
    assert names(client) == ["first.txt", "second.txt", "third.txt"]
