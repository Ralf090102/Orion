"""The report of an ingest over the API, the normal way and in the background.

Chroma is the real one, in a temporary folder. The embedding model is faked.
"""

import time

import pytest


@pytest.fixture
def folder(library, tmp_path):
    folder = tmp_path / "Papers"
    folder.mkdir()
    return folder


@pytest.fixture(params=["normal", "background"])
def ingest(client, request):
    """Ingests a path in one of the two ways. Returns the status and the report."""

    def normal(path, **options):
        answer = client.post("/api/ingest", json={"path": str(path), **options})
        assert answer.status_code == 200, answer.text
        return answer.json()

    def background(path, **options):
        task = client.post("/api/ingest/async", json={"path": str(path), **options}).json()
        deadline = time.monotonic() + 15
        while (state := client.get(task["check_status_url"]).json())["status"] in ("pending", "running"):
            assert time.monotonic() < deadline
            time.sleep(0.02)
        assert state["error"] is None
        return state

    return {"normal": normal, "background": background}[request.param]


def numbers(report):
    return {name: report["stats"][name] for name in ("added", "replaced", "failed", "unsupported")}


def test_the_report_has_every_file_and_every_reason(client, folder, ingest):
    (folder / "old.txt").write_text("The first version")
    ingest(folder)
    (folder / "old.txt").write_text("The second version")
    (folder / "new.md").write_text("A new note")
    (folder / "tool.exe").write_bytes(b"MZ")
    for number in range(12):
        (folder / f"empty {number:02}.txt").touch()

    report = ingest(folder)

    assert report["status"] in ("partial", "completed")
    assert report["message"] == "1 added, 1 replaced, 12 failed, 1 not supported"
    assert numbers(report) == {"added": 1, "replaced": 1, "failed": 12, "unsupported": 1}
    assert report["stats"]["total_chunks"] == 2
    assert report["stats"]["failures"] == [
        {"file": str(folder / f"empty {number:02}.txt"), "reason": "The file is empty"} for number in range(12)
    ]


def test_an_ingest_that_brings_nothing_in_has_failed(folder, ingest):
    (folder / "empty.txt").touch()

    report = ingest(folder)

    assert (report["status"], report["message"]) == ("failed", "1 failed")
    assert numbers(report) == {"added": 0, "replaced": 0, "failed": 1, "unsupported": 0}


def test_a_folder_without_a_supported_file_is_no_failure(folder, ingest):
    (folder / "tool.exe").write_bytes(b"MZ")

    report = ingest(folder)

    assert report["status"] in ("empty", "completed")
    assert report["message"] == "No supported files in this folder"
    assert numbers(report) == {"added": 0, "replaced": 0, "failed": 0, "unsupported": 1}


@pytest.mark.parametrize("recursive", [True, False])
def test_subfolders_are_searched_only_if_wanted(client, folder, ingest, recursive):
    (folder / "above.txt").write_text("Above")
    (folder / "sub").mkdir()
    (folder / "sub" / "below.txt").write_text("Below")

    ingest(folder, recursive=recursive)

    names = [document["name"] for document in client.get("/api/documents").json()["documents"]]
    assert names == (["above.txt", "below.txt"] if recursive else ["above.txt"])


def test_the_old_documents_go_whichever_of_several_folders_brings_something_in(client, folder, ingest):
    """As the page asks for them: one request each, all with the same options."""
    for name in ("old", "nothing", "first", "second"):
        (folder / name).mkdir()
        (folder / name / f"{name}.txt").write_text("" if name == "nothing" else f"The {name} one")
    ingest(folder / "old")

    paths = [str(folder / name) for name in ("nothing", "first", "second")]
    for path in paths:
        ingest(path, clear_existing=True, together_with=[other for other in paths if other != path])

    names = [document["name"] for document in client.get("/api/documents").json()["documents"]]
    assert names == ["first.txt", "second.txt"]
