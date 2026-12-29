"""Which files get into the index, with all of their text, and what is said about the others.

The files are real ones, written by the libraries for their kind. Chroma is the real one, in a
temporary folder. Only the embedding model is faked.
"""

import base64
import ctypes
import sys
import time

import chromadb
import docx
import fitz
import openpyxl
import pptx
import pytest
from chromadb.config import Settings

from src.core.ingest import SUPPORTED_EXTENSIONS, ingest_documents
from src.utilities.file_parser import parse_multiple_files

DAMAGED = "The file is damaged or protected"


@pytest.fixture
def folder(library, tmp_path):
    folder = tmp_path / "Papers"
    folder.mkdir()
    return folder


@pytest.fixture
def ingest(library):
    return lambda path, **options: ingest_documents(path, library, **options)


@pytest.fixture
def texts(library):
    """All passages in the index, by the name of their file."""

    def read():
        folder = library.rag.vectorstore.persist_directory
        settings = Settings(
            persist_directory=folder,
            anonymized_telemetry=False,
            chroma_product_telemetry_impl="src.retrieval.chroma_events.NoEvents",
        )
        client = chromadb.PersistentClient(folder, settings)
        stored = client.get_collection(library.rag.vectorstore.collection_name).get()
        found = {}
        for text, metadata in zip(stored["documents"], stored["metadatas"]):
            found.setdefault(metadata["file_name"], []).append(text)
        return found

    return read


def write_pdf(path, *pages, **options):
    pdf = fitz.open()
    for text in pages:
        pdf.new_page().insert_textbox(fitz.Rect(50, 50, 550, 800), text)
    pdf.save(path, **options)


def write_docx(path, text):
    document = docx.Document()
    document.add_paragraph(text)
    document.save(path)


def write_pptx(path, text):
    slides = pptx.Presentation()
    slides.slides.add_slide(slides.slide_layouts[5]).shapes.title.text = text
    slides.save(path)


def write_xlsx(path, text):
    book = openpyxl.Workbook()
    book.active["B2"] = text
    book.save(path)


WRITERS = {
    ".pdf": write_pdf,
    ".docx": write_docx,
    ".pptx": write_pptx,
    ".xlsx": write_xlsx,
    ".rtf": lambda path, text: path.write_text(r"{\rtf1\ansi " + text + "}"),
    ".json": lambda path, text: path.write_text('{"note": "' + text + '"}'),
}


def test_every_kind_of_file_on_the_list_can_be_read(folder, ingest, texts):
    for extension in SUPPORTED_EXTENSIONS:
        write = WRITERS.get(extension, lambda path, text: path.write_text(text))
        write(folder / f"note{extension}", f"The lantern stands beside the {extension[1:].upper()} harbour")
    stats = ingest(folder)

    assert stats.failures == []
    assert {name for name, parts in texts().items() if "lantern stands beside" in " ".join(parts)} == {
        f"note{extension}" for extension in SUPPORTED_EXTENSIONS
    }
    assert {".h", ".hpp", ".cs", ".scss", ".conf"} <= set(SUPPORTED_EXTENSIONS)
    assert ".doc" not in SUPPORTED_EXTENSIONS


@pytest.mark.parametrize("extension", [".txt", ".md", ".csv", ".json", ".py"])
@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "utf-16-le", "utf-16-be", "cp1252"], ids=str)
def test_a_text_is_read_in_the_way_it_was_written(folder, ingest, texts, extension, encoding):
    text = "The café costs 5 € per table"
    (folder / f"note{extension}").write_bytes((f'"{text}"' if extension == ".json" else text).encode(encoding))
    ingest(folder)

    assert text.replace(" ", "") in "".join(texts()[f"note{extension}"]).replace(" ", "")


def test_a_byte_that_windows_1252_does_not_know_is_no_reason_to_fail(folder, ingest, texts):
    (folder / "note.txt").write_bytes(b"The caf\xe9 is open \x81 until ten")
    ingest(folder)

    assert "caf\xe9 is open" in texts()["note.txt"][0]


def test_json_with_mistakes_is_read_as_text(folder, ingest, texts):
    (folder / "note.json").write_text('// written by hand\n{"lantern": "green",}')
    ingest(folder)

    assert "lantern" in texts()["note.json"][0]


def test_the_tables_of_a_word_file_are_read_in_their_place(folder, ingest, texts):
    document = docx.Document()
    document.add_paragraph("Prices of the harbour:")
    table = document.add_table(rows=2, cols=3)
    for row, cells in zip(table.rows, [("Boat", "Size", "Euros"), ("Rowing boat", "small", "forty")]):
        for cell, text in zip(row.cells, cells):
            cell.text = text
    table.add_row().cells[0].merge(table.rows[2].cells[2]).text = "All with taxes"
    inner = table.rows[1].cells[1].add_table(rows=1, cols=2)
    inner.rows[0].cells[0].text, inner.rows[0].cells[1].text = "length", "three metres"
    document.add_paragraph("Ask the harbour master.")
    document.save(folder / "prices.docx")
    ingest(folder)

    text = "\n".join(texts()["prices.docx"])
    assert "Prices of the harbour:\nBoat | Size | Euros\nRowing boat | small" in text
    assert "length | three metres" in text
    assert text.count("All with taxes") == 1
    assert text.index("All with taxes") < text.index("Ask the harbour master.")


def test_a_note_of_three_words_gets_in(folder, ingest, texts):
    (folder / "note.txt").write_text("Call the plumber")
    stats = ingest(folder)

    assert (stats.added, stats.failures) == (1, [])
    assert texts()["note.txt"] == ["Call the plumber"]


PRICES = "\n".join(f"Article {n} costs {{price}} euros and is kept on shelf {n}." for n in range(9))


def test_no_page_is_left_out_for_being_short_or_like_another(folder, ingest, texts):
    pages = ["Harbour rules", PRICES.format(price=1), PRICES.format(price=2), PRICES.format(price=2)]
    write_pdf(folder / "prices.pdf", *pages)
    ingest(folder)

    parts = texts()["prices.pdf"]
    assert "Harbour rules" in parts
    assert [text for text in parts if "costs 1 euros" in text]
    assert len([text for text in parts if "Article 0 costs 2 euros" in text]) == 1  # the same page twice is once


def test_no_part_in_the_middle_is_left_out_for_being_short(folder, ingest, texts):
    long = "The harbour is " + "very " * 85 + "large"
    (folder / "note.txt").write_text(f"{long}. The lantern is green. {long}. {long}.")
    ingest(folder)

    assert "The lantern is green" in " ".join(texts()["note.txt"])


# ---- What is said about the others


def reason(stats, name):
    return next(failure.reason for failure in stats.failures if failure.file.endswith(name))


def test_the_report_counts_every_file_once(folder, ingest, texts):
    for name in ("old.txt", "new.txt", "photo.exe", "no extension", "empty.txt"):
        (folder / name).write_text("The harbour opens at nine" if name != "empty.txt" else "")
        if name == "old.txt":
            ingest(folder)
    (folder / "~$open.docx").write_bytes(b"what Word keeps beside an open file")
    stats = ingest(folder)

    assert (stats.added, stats.replaced, stats.failed, stats.unsupported) == (1, 1, 1, 2)
    assert [(failure.file, failure.reason) for failure in stats.failures] == [(str(folder / "empty.txt"), "The file is empty")]
    assert stats.message == "1 added, 1 replaced, 1 failed, 2 not supported"


def test_files_that_cannot_be_read_say_why(folder, ingest):
    write_pdf(folder / "scan.pdf", "")
    write_pdf(folder / "locked.pdf", "words", encryption=fitz.PDF_ENCRYPT_AES_256, user_pw="user", owner_pw="owner")
    write_pdf(folder / "fine.pdf", "The harbour opens at nine. " * 40)
    whole = (folder / "fine.pdf").read_bytes()
    (folder / "half.pdf").write_bytes(whole[: len(whole) // 2])
    for extension in ("pdf", "docx", "pptx", "xlsx"):
        (folder / f"damaged.{extension}").write_bytes(b"this is something else " * 50)
        (folder / f"empty.{extension}").write_bytes(b"")
    (folder / "signs.txt").write_text(" \n--- ... ---\n")
    stats = ingest(folder)

    assert stats.added == 1
    assert reason(stats, "scan.pdf") == "No text found. Is it a scan?"
    assert reason(stats, "signs.txt") == "No text found"
    assert reason(stats, "locked.pdf") == reason(stats, "half.pdf") == DAMAGED
    for extension in ("pdf", "docx", "pptx", "xlsx"):
        assert reason(stats, f"damaged.{extension}") == DAMAGED
        assert reason(stats, f"empty.{extension}") == "The file is empty"


@pytest.mark.skipif(sys.platform != "win32", reason="Only Windows lets a program keep a file to itself")
@pytest.mark.parametrize("extension", [".docx", ".txt", ".pdf"])
def test_a_file_that_is_in_use_says_so(folder, ingest, extension):
    WRITERS.get(extension, lambda path, text: path.write_text(text))(folder / f"open{extension}", "The harbour")
    kernel = ctypes.windll.kernel32
    kernel.CreateFileW.restype = ctypes.c_void_p
    handle = ctypes.c_void_p(kernel.CreateFileW(str(folder / f"open{extension}"), 0x80000000, 0, None, 3, 0, None))
    try:
        stats = ingest(folder)
    finally:
        kernel.CloseHandle(handle)

    assert [failure.reason for failure in stats.failures] == ["The file is in use or can't be opened"]


def test_an_unknown_error_says_what_it_is(folder, ingest, monkeypatch):
    (folder / "note.txt").write_text("The harbour opens at nine")

    def full(*args, **kwargs):
        raise OSError("the disk is full")

    monkeypatch.setattr("chromadb.api.models.Collection.Collection.upsert", full)
    stats = ingest(folder)

    assert reason(stats, "note.txt") == "the disk is full"


def test_a_single_file_that_is_not_supported_is_a_failure(folder, ingest):
    (folder / "photo.exe").write_bytes(b"MZ")
    stats = ingest(folder / "photo.exe")

    assert (stats.failed, stats.unsupported) == (1, 0)
    assert reason(stats, "photo.exe") == "Files of the kind .exe are not supported"


def test_a_folder_without_a_supported_file_says_so(folder, ingest):
    (folder / "photo.exe").write_bytes(b"MZ")
    stats = ingest(folder)

    assert (stats.failed, stats.unsupported) == (0, 1)
    assert stats.message == "No supported files in this folder"


@pytest.mark.parametrize("recursive", [True, False])
def test_subfolders_are_searched_only_if_wanted(folder, ingest, texts, recursive):
    (folder / "2026").mkdir()
    (folder / "above.txt").write_text("The harbour opens at nine")
    (folder / "2026" / "below.txt").write_text("The harbour closes at five")
    stats = ingest(folder, recursive=recursive)

    assert set(texts()) == ({"above.txt", "below.txt"} if recursive else {"above.txt"})
    assert stats.added == len(texts())


def test_a_file_attached_to_a_chat_is_read_in_the_same_way(folder):
    write_docx(folder / "letter.docx", "The letter in Word")
    (folder / "note.txt").write_bytes("Café".encode("cp1252"))
    (folder / "tool.exe").write_bytes(b"MZ")
    files = [
        {"type": "base64", "name": path.name, "value": base64.b64encode(path.read_bytes()).decode()}
        for path in sorted(folder.iterdir())
    ]

    context, attached = parse_multiple_files(files)

    assert "The letter in Word" in context
    assert "Café" in context
    assert [file.get("error") for file in attached] == [
        None,
        None,
        "Failed to parse file: Files of the kind .exe are not supported",
    ]


def test_one_pdf_is_read_at_a_time(folder, ingest, monkeypatch):
    """PyMuPDF doesn't support several threads: "doing so may cause incorrect behaviour or even crash Python itself"."""
    for number in range(4):
        with fitz.open() as pdf:
            pdf.new_page().insert_text((50, 50), f"Page of the book number {number}, long enough to be a passage.")
            pdf.save(folder / f"{number}.pdf")
            half = pdf.tobytes()[:400]
    (folder / "half.pdf").write_bytes(half)
    opened, most = [], 0

    class Opened(fitz.Document):
        def __init__(self, *args):
            nonlocal most
            super().__init__(*args)
            opened.append(self)
            most = max(most, len(opened))
            time.sleep(0.05)

        def close(self):
            opened.remove(self)
            super().close()

    monkeypatch.setattr(fitz, "open", Opened)

    stats = ingest(folder)

    assert (stats.added, reason(stats, "half.pdf")) == (4, DAMAGED)
    assert (most, opened) == (1, [])  # a damaged one is closed too, or its memory is freed at any time
