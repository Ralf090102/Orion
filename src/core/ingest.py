"""
Orion Ingestion Module

Main interface for all document ingestion operations:
- Document loading and preprocessing
- Text chunking strategies
- Embedding generation
- Vector store management
- Batch processing with progress tracking
- Support for 30+ file formats (PDF, DOCX, TXT, MD, code files, etc.)

The ingestion pipeline orchestrates the entire process from raw documents
to searchable vector embeddings stored in ChromaDB.
"""

# `from __future__ import annotations` makes every annotation in this file a
# lazy string, so `fitz`, `Document` (langchain_core), and
# `RecursiveCharacterTextSplitter` can be imported lazily inside the specific
# loader/chunker methods that actually use them instead of at module level.
# This module is on backend/app.py's unconditional startup import chain (via
# backend/api/ingestion.py and backend/api/health.py), and importing PyMuPDF
# and the langchain stack there blocks Uvicorn from binding the port until
# they've all loaded. See src/retrieval/embeddings.py, reranker.py, and
# vector_store.py for the same pattern applied to torch/chromadb.
from __future__ import annotations

import codecs
import csv
import hashlib
import io
import json
import os
import re
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from tqdm import tqdm

# Local imports
from src.retrieval.embeddings import EmbeddingManager
from src.retrieval.vector_store import ChromaVectorStore, create_vector_store, document_id
from src.retrieval.watchdog import ChangedFile, FileWatcher
from src.utilities.config import ChunkerType
from src.utilities.utils import ensure_config, log_debug, log_error, log_info, log_warning

if TYPE_CHECKING:
    from langchain_core.documents import Document

    from src.utilities.config import OrionConfig


# ========== ONE CHANGE AT A TIME ==========
class ChangeRunningError(RuntimeError):
    """The documents are being changed already."""

    def __init__(self) -> None:
        super().__init__("Another change is running")


_changing = threading.Lock()


@contextmanager
def one_change(wait: bool = False) -> Iterator[None]:
    """
    Ingesting, deleting and clearing take turns, a whole folder counting as one change.

    Args:
        wait: Whether to wait for the change that is running

    Raises:
        ChangeRunningError: If another change is running and this one doesn't wait
    """
    if not _changing.acquire(blocking=wait):
        raise ChangeRunningError()
    try:
        yield
    finally:
        _changing.release()


# ========== CUSTOM DOCUMENT LOADERS ==========
class PyMuPDFLoader:
    """Custom PyMuPDF loader for better PDF text extraction"""

    def __init__(self, file_path: str):
        self.file_path = file_path

    def load(self) -> list[Document]:
        """Load PDF using PyMuPDF with better text extraction"""
        import fitz  # PyMuPDF
        from langchain_core.documents import Document

        documents = []

        try:
            pdf_document = fitz.open(self.file_path)

            for page_num in range(len(pdf_document)):
                page = pdf_document.load_page(page_num)

                # Extract text with better spacing preservation
                text = page.get_text("text")

                # If text is empty or very short, try alternative extraction
                if not text or len(text.strip()) < 50:
                    blocks = page.get_text("blocks")
                    text_blocks = []
                    for block in blocks:
                        if len(block) >= 5 and block[4]:
                            text_blocks.append(block[4])
                    text = "\n".join(text_blocks)

                if text.strip():
                    doc = Document(
                        page_content=text,
                        metadata={
                            "page": page_num + 1,
                            "source": self.file_path,
                            "extraction_method": "pymupdf",
                        },
                    )
                    documents.append(doc)

            if not documents and pdf_document.is_repaired:
                raise ValueError("Nothing was left after repairing it")

            pdf_document.close()

        except Exception as e:
            raise Exception(f"Failed to extract text with PyMuPDF: {e}")

        return documents


class DOCXLoader:
    """Custom DOCX loader using python-docx"""

    def __init__(self, file_path: str):
        self.file_path = file_path

    def load(self) -> list[Document]:
        """Load DOCX file"""
        try:
            import docx
            from langchain_core.documents import Document

            text = "\n".join(self._lines(docx.Document(self.file_path)))

            return [
                Document(
                    page_content=text,
                    metadata={"source": self.file_path, "extraction_method": "python-docx"},
                )
            ]
        except ImportError:
            log_warning(
                "python-docx not installed. Install with: pip install python-docx",
                config=None,
            )
            raise Exception("python-docx not available for DOCX loading")
        except Exception as e:
            raise Exception(f"Failed to load DOCX file: {e}")

    def _lines(self, container: Any) -> Iterator[str]:
        """The text of a document or a table cell in its order, a table with a line per row."""
        for block in container.iter_inner_content():
            if hasattr(block, "rows"):
                for row in block.rows:
                    # A merged cell comes once for each column it covers
                    cells = {id(cell._tc): cell for cell in row.cells}.values()
                    yield " | ".join(" ".join(self._lines(cell)) for cell in cells)
            elif block.text.strip():
                yield block.text


def decode_text(data: bytes) -> str:
    """The text of a file, in whatever encoding a Windows program may have saved it."""
    for mark, encoding in (
        (codecs.BOM_UTF8, "utf-8-sig"),
        (codecs.BOM_UTF16_LE, "utf-16"),
        (codecs.BOM_UTF16_BE, "utf-16"),
    ):
        if data.startswith(mark):
            return data.decode(encoding, errors="replace")

    # UTF-16 without a mark: every other byte of Latin letters is zero. This comes before UTF-8,
    # which reads such a file without complaint, as letters with zeros in between.
    if data and data.count(0) >= len(data) / 4:
        little = data[1::2].count(0) >= data[::2].count(0)
        return data.decode("utf-16-le" if little else "utf-16-be", errors="replace")

    for encoding in ("utf-8", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1")


class TextFileLoader:
    """Loader for every file that is plain text, such as source code. The base of those that need a little more."""

    method: ClassVar[str] = "text"

    def __init__(self, file_path: str):
        self.file_path = file_path

    def load(self) -> list[Document]:
        """Load the file"""
        from langchain_core.documents import Document

        text = decode_text(Path(self.file_path).read_bytes()).replace("\r\n", "\n").replace("\r", "\n")
        return [
            Document(
                page_content=self.convert(text),
                metadata={"source": self.file_path, "extraction_method": self.method},
            )
        ]

    def convert(self, text: str) -> str:
        """Turn the content of the file into the text to search."""
        return text


class JSONLoader(TextFileLoader):
    """Custom JSON loader"""

    method = "json"

    def convert(self, text: str) -> str:
        try:
            data = json.loads(text)
        except ValueError:
            return text  # with comments, or one object per line: still readable
        parts = data if isinstance(data, list) else [data]
        return "\n\n".join(
            json.dumps(part, indent=2, ensure_ascii=False) if isinstance(part, (dict, list)) else str(part) for part in parts
        )


class CSVLoader(TextFileLoader):
    """Custom CSV loader"""

    method = "csv"

    def convert(self, text: str) -> str:
        try:
            return "\n".join(", ".join(row) for row in csv.reader(io.StringIO(text)))
        except csv.Error:
            return text


class RTFLoader(TextFileLoader):
    """Custom RTF loader using striprtf"""

    method = "striprtf"

    def convert(self, text: str) -> str:
        from striprtf.striprtf import rtf_to_text

        return rtf_to_text(text)


class PPTXLoader:
    """Custom PowerPoint loader using python-pptx"""

    def __init__(self, file_path: str):
        self.file_path = file_path

    def load(self) -> list[Document]:
        """Load PPTX file and extract text from slides"""
        try:
            from langchain_core.documents import Document
            from pptx import Presentation

            prs = Presentation(self.file_path)
            all_text = []

            for slide_num, slide in enumerate(prs.slides, 1):
                slide_text = []
                for shape in slide.shapes:
                    if hasattr(shape, "text") and shape.text:
                        slide_text.append(shape.text)

                if slide_text:
                    all_text.append(f"=== Slide {slide_num} ===\n" + "\n".join(slide_text))

            text = "\n\n".join(all_text)

            return [
                Document(
                    page_content=text,
                    metadata={"source": self.file_path, "extraction_method": "python-pptx", "slide_count": len(prs.slides)},
                )
            ]
        except ImportError:
            log_warning("python-pptx not installed. Install with: pip install python-pptx", config=None)
            raise Exception("python-pptx not available for PPTX loading")
        except Exception as e:
            raise Exception(f"Failed to load PPTX file: {e}")


class XLSXLoader:
    """Custom Excel loader using openpyxl"""

    def __init__(self, file_path: str):
        self.file_path = file_path

    def load(self) -> list[Document]:
        """Load XLSX file and extract data from sheets"""
        try:
            from langchain_core.documents import Document
            from openpyxl import load_workbook

            wb = load_workbook(self.file_path, data_only=True)
            all_text = []

            for sheet_name in wb.sheetnames:
                sheet = wb[sheet_name]
                sheet_text = [f"=== Sheet: {sheet_name} ==="]

                for row in sheet.iter_rows(values_only=True):
                    # Filter out None values and convert to strings
                    row_data = [str(cell) for cell in row if cell is not None]
                    if row_data:
                        sheet_text.append(", ".join(row_data))

                if len(sheet_text) > 1:  # More than just the header
                    all_text.append("\n".join(sheet_text))

            text = "\n\n".join(all_text)

            return [
                Document(
                    page_content=text,
                    metadata={"source": self.file_path, "extraction_method": "openpyxl", "sheet_count": len(wb.sheetnames)},
                )
            ]
        except ImportError:
            log_warning("openpyxl not installed. Install with: pip install openpyxl", config=None)
            raise Exception("openpyxl not available for XLSX loading")
        except Exception as e:
            raise Exception(f"Failed to load XLSX file: {e}")


# ========== SUPPORTED FILE TYPES ==========
# Expanded to match FileType enum from vector_store.py
SUPPORTED_EXTENSIONS = {
    # Documents
    ".pdf": "PDF Document",
    ".docx": "Word Document",
    ".pptx": "PowerPoint Presentation",
    ".xlsx": "Excel Spreadsheet",
    ".txt": "Text File",
    ".md": "Markdown File",
    ".csv": "CSV File",
    ".json": "JSON File",
    ".xml": "XML File",
    ".yaml": "YAML File",
    ".yml": "YAML File",
    ".rtf": "Rich Text Format",
    # Code files
    ".py": "Python Source",
    ".js": "JavaScript Source",
    ".ts": "TypeScript Source",
    ".java": "Java Source",
    ".cpp": "C++ Source",
    ".c": "C Source",
    ".h": "C Header",
    ".hpp": "C++ Header",
    ".cs": "C# Source",
    ".go": "Go Source",
    ".rs": "Rust Source",
    ".rb": "Ruby Source",
    ".php": "PHP Source",
    ".swift": "Swift Source",
    ".kt": "Kotlin Source",
    # Web files
    ".html": "HTML File",
    ".css": "CSS File",
    ".scss": "SCSS File",
    ".jsx": "JSX File",
    ".tsx": "TSX File",
    ".vue": "Vue Component",
    # Config files
    ".ini": "INI Config",
    ".conf": "Config File",
    ".toml": "TOML Config",
}


# Kinds that need a loader of their own. All others are read as text.
_LOADERS = {
    ".pdf": PyMuPDFLoader,
    ".docx": DOCXLoader,
    ".pptx": PPTXLoader,
    ".xlsx": XLSXLoader,
    ".rtf": RTFLoader,
    ".json": JSONLoader,
    ".csv": CSVLoader,
}
_NOT_TEXT = {".pdf", ".docx", ".pptx", ".xlsx"}


def _is_office_lock(path: str | Path) -> bool:
    """Whether this is the hidden file that Word, Excel and PowerPoint keep beside an open one."""
    return Path(path).name.startswith("~$")


# ========== DATA STRUCTURES ==========
class UnreadableFileError(Exception):
    """A file that can't be ingested. The message says why, in plain words."""


@dataclass
class Failure:
    """A file that didn't get in, and why."""

    file: str
    reason: str


@dataclass
class IngestionStats:
    """The report of an ingest. Every file is counted once."""

    added: int = 0
    replaced: int = 0
    unchanged: int = 0
    unsupported: int = 0
    failures: list[Failure] = field(default_factory=list)
    total_chunks: int = 0
    processing_time: float = 0.0

    @property
    def failed(self) -> int:
        return len(self.failures)

    @property
    def status(self) -> str:
        """success, partial, failed, or empty if there was nothing to ingest"""
        if self.added or self.replaced or self.unchanged:
            return "partial" if self.failed else "success"
        return "failed" if self.failed else "empty"

    @property
    def message(self) -> str:
        """The report in a line"""
        if self.status == "empty":
            return "No supported files in this folder"
        counts = [
            (self.added, "added"),
            (self.replaced, "replaced"),
            (self.unchanged, "unchanged"),
            (self.failed, "failed"),
            (self.unsupported, "not supported"),
        ]
        return ", ".join(f"{count} {what}" for count, what in counts if count)


# ========== DOCUMENT PROCESSING ==========
class DocumentProcessor:
    """Handles document loading and preprocessing"""

    def __init__(self, config: OrionConfig | None = None):
        self.config = ensure_config(config)

    def load_document(self, file_path: str | Path) -> list[Document]:
        """
        Load a document from file path.

        Args:
            file_path: Path to the document file

        Returns:
            A Document for each page, or one for the whole file

        Raises:
            UnreadableFileError: If the file can't be read
        """
        return self.load_with_hash(file_path)[1]

    def load_with_hash(self, file_path: str | Path) -> tuple[str, list[Document]]:
        """The same, with the hash of the file."""
        file_path = Path(file_path)
        extension = file_path.suffix.lower()

        if extension not in SUPPORTED_EXTENSIONS:
            kind = f"of the kind {extension}" if extension else "without an extension"
            raise UnreadableFileError(f"Files {kind} are not supported")

        try:
            # Before the text is read: a file that changes in between counts as changed next time.
            # And the libraries below can't tell a file that is in use from a damaged one.
            file_hash = self.get_file_hash(file_path)
        except OSError as e:
            raise UnreadableFileError("The file is in use or can't be opened") from e
        if not file_path.stat().st_size:
            raise UnreadableFileError("The file is empty")

        try:
            documents = _LOADERS.get(extension, TextFileLoader)(str(file_path)).load()

            # Enrich metadata
            for doc in documents:
                if "file_name" not in doc.metadata:
                    doc.metadata["file_name"] = file_path.name
                if "file_type" not in doc.metadata:
                    doc.metadata["file_type"] = SUPPORTED_EXTENSIONS[extension]
                if "file_path" not in doc.metadata:
                    doc.metadata["file_path"] = str(file_path)
                if "source" not in doc.metadata:
                    doc.metadata["source"] = str(file_path)

            log_debug(f"Loaded {len(documents)} documents from {file_path}", self.config)
            return file_hash, documents

        except Exception as e:
            log_error(f"Failed to load document {file_path}: {e}", self.config)
            if extension in _NOT_TEXT:
                raise UnreadableFileError("The file is damaged or protected") from e
            raise

    def get_file_hash(self, file_path: str | Path) -> str:
        """Generate SHA-256 hash of file content"""
        hash_sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                hash_sha256.update(chunk)
        return hash_sha256.hexdigest()


# ========== TEXT PREPROCESSING ==========
class TextPreprocessor:
    """Handles text normalization and deduplication"""

    def __init__(self, config: OrionConfig | None = None):
        self.config = ensure_config(config)
        self.preprocessing_config = self.config.rag.preprocessing

    def normalize_text(self, text: str) -> str:
        """
        Normalize text by cleaning and standardizing format.

        Args:
            text: Raw text to normalize

        Returns:
            Normalized text
        """
        if not text or not text.strip():
            return ""

        # Fix missing spaces
        text = self._fix_missing_spaces(text)

        # Remove excessive whitespace and normalize line endings
        text = re.sub(r"\s+", " ", text.strip())

        # Remove control characters but keep most printable characters
        text = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]", "", text)

        # Normalize common text patterns
        text = re.sub(r"\.{2,}", "...", text)
        text = re.sub(r"\?{2,}", "?", text)
        text = re.sub(r"\!{2,}", "!", text)

        # Remove redundant spaces around punctuation
        text = re.sub(r"\s+([\.,:;!?])", r"\1", text)
        text = re.sub(r"([\.,:;!?])\s+", r"\1 ", text)

        # Normalize quotes
        text = re.sub(r'[""]', '"', text)
        text = re.sub(r"[''']", "'", text)

        return text.strip()

    def _fix_missing_spaces(self, text: str) -> str:
        """Fix missing spaces in PDF-extracted text using pattern recognition"""
        # Basic camelCase detection
        text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)

        # Numbers and letters
        text = re.sub(r"([a-zA-Z])(\d)", r"\1 \2", text)
        text = re.sub(r"(\d)([a-zA-Z])", r"\1 \2", text)

        # Common word boundaries
        text = re.sub(r"\bof([a-z]{3,})", r"of \1", text)
        text = re.sub(r"\bin([a-z]{3,})", r"in \1", text)
        text = re.sub(r"\bthe([a-z]{3,})", r"the \1", text)
        text = re.sub(r"\band([a-z]{3,})", r"and \1", text)

        # Clean up double spaces
        text = re.sub(r"\s+", " ", text)

        return text

    def deduplicate_documents(self, documents: list[Document]) -> list[Document]:
        """Leave out a page that is the same as one before it"""
        if not self.preprocessing_config.enable_deduplication:
            return documents
        different: dict[str, Document] = {}
        for document in documents:
            different.setdefault(document.page_content, document)
        return list(different.values())

    def preprocess_documents(self, documents: list[Document]) -> list[Document]:
        """Preprocess documents with normalization and deduplication"""
        if not documents:
            return documents

        # Normalize text if enabled
        if self.preprocessing_config.enable_normalization:
            for doc in documents:
                doc.page_content = self.normalize_text(doc.page_content)

        with_words = [doc for doc in documents if re.search(r"[^\W_]", doc.page_content)]
        unique_documents = self.deduplicate_documents(with_words)
        log_info(f"{len(documents)} pages, {len(with_words)} with words, {len(unique_documents)} different", self.config)
        return unique_documents


# ========== TEXT CHUNKING ==========
class TextChunker:
    """Handles different text chunking strategies"""

    def __init__(self, config: OrionConfig | None = None):
        self.config = ensure_config(config)
        self.chunking_config = self.config.rag.chunking

    def chunk_documents(self, documents: list[Document]) -> list[Document]:
        """
        Chunk documents using configured strategy.

        Args:
            documents: List of documents to chunk

        Returns:
            List of chunked documents
        """
        if not documents:
            return documents

        strategy = self.chunking_config.strategy

        log_info(
            f"Chunking {len(documents)} documents (strategy: {strategy.value}, "
            f"size: {self.chunking_config.chunk_size}, overlap: {self.chunking_config.chunk_overlap})",
            self.config,
        )

        if strategy == ChunkerType.RECURSIVE:
            return self._chunk_recursive(documents)
        elif strategy == ChunkerType.SEMANTIC:
            return self._chunk_semantic(documents)
        elif strategy == ChunkerType.SMART:
            return self._chunk_smart(documents)
        else:
            log_warning(f"Unknown chunking strategy: {strategy}, using recursive", self.config)
            return self._chunk_recursive(documents)

    def _chunk_recursive(self, documents: list[Document]) -> list[Document]:
        """Chunk using recursive character splitter"""
        from langchain_core.documents import Document
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunking_config.chunk_size,
            chunk_overlap=self.chunking_config.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        chunked_docs = []
        for doc in documents:
            chunks = splitter.split_text(doc.page_content)

            for i, chunk in enumerate(chunks):
                # Clean chunk boundaries
                chunk = self._clean_chunk_boundaries(chunk)

                # Of a text in several parts, a short last one is left out
                is_last = 0 < i == len(chunks) - 1
                if not chunk or (is_last and len(chunk) < self.chunking_config.min_chunk_size):
                    continue

                # Create new document with chunk
                chunk_metadata = doc.metadata.copy()
                chunk_metadata["chunk_index"] = i
                chunk_metadata["chunk_count"] = len(chunks)

                chunked_docs.append(Document(page_content=chunk, metadata=chunk_metadata))

        log_info(f"Recursive chunking: {len(documents)} docs -> {len(chunked_docs)} chunks", self.config)
        return chunked_docs

    def _clean_chunk_boundaries(self, text: str) -> str:
        """Clean chunk boundaries to avoid mid-word splits"""
        text = text.strip()

        # Remove leading punctuation
        text = re.sub(r"^[^\w\s]+", "", text)

        # Remove trailing incomplete sentences
        if not text.endswith((".", "!", "?", ":", ";")):
            last_punct = max(
                text.rfind("."),
                text.rfind("!"),
                text.rfind("?"),
                text.rfind(":"),
                text.rfind(";"),
            )
            if last_punct > len(text) * 0.7:  # Keep if punctuation is in last 30%
                text = text[: last_punct + 1]

        return text.strip()

    def _chunk_semantic(self, documents: list[Document]) -> list[Document]:
        """Semantic chunking (placeholder for future implementation)"""
        log_warning("Semantic chunking not yet implemented, using recursive", self.config)
        return self._chunk_recursive(documents)

    def _chunk_smart(self, documents: list[Document]) -> list[Document]:
        """Smart chunking (placeholder for future implementation)"""
        log_warning("Smart chunking not yet implemented, using recursive", self.config)
        return self._chunk_recursive(documents)


# ========== MAIN INGESTION ORCHESTRATOR ==========
class DocumentIngestor:
    """Main orchestrator for document ingestion pipeline"""

    def __init__(
        self,
        vector_store: ChromaVectorStore | None = None,
        config: OrionConfig | None = None,
    ):
        """
        Initialize document ingestor.

        Args:
            vector_store: Optional ChromaVectorStore instance. If None, creates new one.
            config: Orion configuration
        """
        self.config = ensure_config(config)
        self.processor = DocumentProcessor(config)
        self.preprocessor = TextPreprocessor(config)
        self.chunker = TextChunker(config)
        self.embedding_manager = EmbeddingManager(config=config)
        self.vector_store = vector_store or create_vector_store(config=config)

    def ingest_file(self, file_path: str | Path) -> tuple[int, bool]:
        """
        Ingest a single file, in place of what the index had of it. If it fails, that stays.

        Args:
            file_path: Path to file to ingest

        Returns:
            The number of its passages, and whether the index had the file before

        Raises:
            UnreadableFileError: If the file can't be read
        """
        file_path = Path(file_path)

        file_hash, documents = self.processor.load_with_hash(file_path)
        pages = self.preprocessor.preprocess_documents(documents)
        chunks = self.chunker.chunk_documents(pages)
        if not chunks:
            raise UnreadableFileError("No text found" + (". Is it a scan?" if file_path.suffix.lower() == ".pdf" else ""))

        texts = [chunk.page_content for chunk in chunks]
        embeddings = self.embedding_manager.encode_batch(texts)
        metadatas = self.vector_store.create_passage_metadata(
            file_path, file_hash, from_loader=[chunk.metadata for chunk in chunks]
        )
        replaced = self.vector_store.replace_document(file_path, texts, embeddings, metadatas)

        log_info(f"Successfully ingested {file_path}: {len(chunks)} passages", self.config)
        return len(chunks), replaced

    def _find_files(self, folder: Path, recursive: bool) -> tuple[list[Path], int]:
        """The supported files in a folder, and the number of the others."""
        supported, others = [], 0
        for path in sorted(folder.rglob("*") if recursive else folder.glob("*")):
            if _is_office_lock(path) or not path.is_file():
                continue
            if path.suffix.lower() in SUPPORTED_EXTENSIONS:
                supported.append(path)
            else:
                others += 1
        return supported, others

    def _is_unchanged(self, file: Path) -> bool:
        try:
            return self.vector_store.holds(file, self.processor.get_file_hash(file))
        except OSError:
            return False  # ingesting it will say why

    def ingest_knowledge_base(
        self,
        source_path: str | Path,
        clear_existing: bool = False,
        skip_existing: bool = False,
        recursive: bool = True,
        max_workers: int = 4,
    ) -> IngestionStats:
        """
        Ingest a file, or all supported files of a folder.

        Args:
            source_path: Path to file or directory
            clear_existing: Whether to remove all other documents once the new ones are in
            skip_existing: Whether to skip files whose present content is in the vector store
            recursive: Whether to search subdirectories
            max_workers: Number of parallel workers

        Returns:
            IngestionStats with results
        """
        start_time = time.time()
        source_path = Path(source_path)
        stats = IngestionStats()

        if source_path.is_dir():
            files, stats.unsupported = self._find_files(source_path, recursive)
        else:
            files = [source_path]
        log_info(f"{len(files)} files to ingest from {source_path}", self.config)

        new_files = files
        if skip_existing and not clear_existing:
            new_files = [file for file in files if not self._is_unchanged(file)]
            stats.unchanged = len(files) - len(new_files)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(self.ingest_file, file): file for file in new_files}
            for future in tqdm(as_completed(futures), total=len(futures), desc="Ingesting files"):
                try:
                    passages, replaced = future.result()
                except Exception as e:
                    log_error(f"Failed to ingest {futures[future]}: {e}", self.config)
                    stats.failures.append(Failure(str(futures[future]), str(e) or type(e).__name__))
                    continue
                stats.total_chunks += passages
                if replaced:
                    stats.replaced += 1
                else:
                    stats.added += 1
        stats.failures.sort(key=lambda failure: failure.file)

        # Only now, so that an ingest that brings nothing in doesn't leave the index empty. A file of
        # this ingest that failed keeps its old version, as without clearing.
        if clear_existing and (stats.added or stats.replaced):
            self.vector_store.keep_only(document_id(file) for file in files)

        stats.processing_time = time.time() - start_time
        log_info(f"Ingestion complete: {stats.message}, in {stats.processing_time:.2f}s", self.config)
        return stats

    def follow(self, file: ChangedFile) -> bool:
        """
        Bring the index up to date with a changed file from the watcher.

        Args:
            file: The file, and the paths it may have had before

        Returns:
            Whether the index changed
        """
        if _is_office_lock(file.path) or Path(file.path).suffix.lower() not in SUPPORTED_EXTENSIONS:
            return False

        file_hash = self.processor.get_file_hash(file.path)
        changed = not self.vector_store.holds(file.path, file_hash)
        if changed:
            self.ingest_file(file.path)

        # A moved file takes the place of its old self. Another one may have the old path by now.
        moved_from = file.renamed_from | {
            path
            for path in self.vector_store.paths_with_content(file_hash)
            if any(Path(deleted) in (Path(path), *Path(path).parents) for deleted in file.just_deleted)
        }
        for path in moved_from:
            if not os.path.exists(path) and document_id(path) != document_id(file.path):
                changed = bool(self.vector_store.delete_document(document_id(path))) or changed
        return changed

    def get_ingestion_summary(self) -> dict[str, Any]:
        """Get summary of current vector store state"""
        return self.vector_store.get_collection_stats()


# ========== CONVENIENCE FUNCTIONS ==========
def ingest_documents(
    source_path: str | Path,
    config: OrionConfig | None = None,
    clear_existing: bool = False,
    skip_existing: bool = False,
    recursive: bool = True,
    wait: bool = False,
) -> IngestionStats:
    """
    Convenience function to ingest documents.

    Args:
        source_path: Path to file or directory to ingest
        config: Optional Orion configuration
        clear_existing: Whether to remove all other documents once the new ones are in
        wait: Whether to wait for another change that is running

    Returns:
        IngestionStats with processing results

    Raises:
        ChangeRunningError: If another change is running and this one doesn't wait

    Example:
        # Ingest a single file
        stats = ingest_documents("path/to/document.pdf")

        # Ingest entire directory
        stats = ingest_documents("path/to/knowledge_base")

        # Clear and re-ingest
        stats = ingest_documents("path/to/kb", clear_existing=True)
    """
    with one_change(wait=wait):
        ingestor = DocumentIngestor(config=config)
        return ingestor.ingest_knowledge_base(
            source_path, clear_existing=clear_existing, skip_existing=skip_existing, recursive=recursive
        )


def get_supported_formats() -> dict[str, str]:
    """
    Get dictionary of supported file formats.

    Returns:
        Dictionary mapping file extensions to descriptions
    """
    return SUPPORTED_EXTENSIONS.copy()


def clear_knowledge_base(config: OrionConfig | None = None) -> bool:
    """
    Clear all data from the knowledge base.

    Args:
        config: Optional Orion configuration

    Returns:
        True if successful, False otherwise

    Raises:
        ChangeRunningError: If another change is running
    """
    with one_change():
        try:
            vector_store = create_vector_store(config=config)
            return vector_store.clear_collection()
        except Exception as e:
            log_error(f"Failed to clear knowledge base: {e}", config)
            return False


def delete_document(document: str, config: OrionConfig | None = None) -> int:
    """
    Remove one document from the knowledge base. Its file is not touched.

    Args:
        document: The id of the document
        config: Optional Orion configuration

    Returns:
        The number of its passages, 0 if there is no such document

    Raises:
        ChangeRunningError: If another change is running
    """
    with one_change():
        return create_vector_store(config=config).delete_document(document)


def ingest_with_watchdog(
    watch_paths: list[str] | None = None,
    config: OrionConfig | None = None,
    after_change: Callable[[], None] | None = None,
) -> tuple[DocumentIngestor, FileWatcher]:
    """
    Create ingestor and file watcher for incremental ingestion.

    Args:
        watch_paths: List of paths to watch. If None, uses config.watchdog.paths
        config: Optional Orion configuration
        after_change: Called whenever the watcher changed the index

    Returns:
        Tuple of (DocumentIngestor, FileWatcher)

    Example:
        # Start watching and auto-ingesting
        ingestor, watcher = ingest_with_watchdog(["/path/to/kb"])

        # Watcher automatically ingests new/modified files
        # Stop watching
        watcher.stop()
    """
    config = ensure_config(config)
    ingestor = DocumentIngestor(config=config)

    def follow(file: ChangedFile) -> None:
        with one_change(wait=True):
            changed = ingestor.follow(file)
        if changed and after_change:
            after_change()

    watcher = FileWatcher(on_change=follow, config=config)
    watcher.start(paths=watch_paths)

    return ingestor, watcher
