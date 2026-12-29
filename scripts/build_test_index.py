"""
Build the index that searches are measured on, from the test documents in Git's history.

    .venv\\Scripts\\python.exe scripts/build_test_index.py

Run it again after a change to the reading, cleaning or splitting of documents. It replaces
data/chroma-data. The first time, the index found there is kept as data/chroma-data-pre-v2.
"""

import argparse
import io
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PYTHONUTF8", "1")

from src.core.ingest import IngestionStats, ingest_documents  # noqa: E402
from src.utilities.config import OrionConfig  # noqa: E402

TEST_DOCUMENTS = "ba0d7d5^"  # the last commit with Test_Ingest/
README = "4cdb135"  # the version the questions were written about


def _from_git(*command: str) -> bytes:
    # Without autocrlf, which would write the files differently on another PC
    return subprocess.run(["git", "-c", "core.autocrlf=false", *command], cwd=ROOT, check=True, capture_output=True).stdout


def fetch_documents(folder: Path) -> None:
    """Write the test documents into a folder, in place of what is in it."""
    archive = _from_git("archive", "--format=tar", TEST_DOCUMENTS, "Test_Ingest")
    readme = _from_git("show", f"{README}:README.md")
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(folder, filter="data")
    (folder / "README.md").write_bytes(readme)


def build(data: Path) -> IngestionStats:
    """Build the index in a data folder."""
    index, documents = data / "chroma-data", data / "test-docs"
    if index.exists() and not documents.exists():  # the first time
        index.rename(data / "chroma-data-pre-v2")
    fetch_documents(documents)

    config = OrionConfig()
    config.rag.vectorstore.persist_directory = str(index)
    return ingest_documents(documents, config=config, clear_existing=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "data", help="the data folder (default: this checkout's)")
    stats = build(parser.parse_args().data.resolve())
    for failure in stats.failures:
        print(f"{failure.file}: {failure.reason}")
    print(f"{stats.message}, {stats.total_chunks} passages")
