"""
Chroma vector database operations for Orion.
Handles document storage, retrieval, and index management.
"""

import hashlib
import os
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

# chromadb is imported lazily inside _initialize_client(), its sole use site,
# rather than here -- this module is on backend/app.py's unconditional
# startup import chain, and importing chromadb there (it pulls in
# onnxruntime, opentelemetry, etc.) blocks Uvicorn from binding the port
# until the whole ML stack has loaded. See src/retrieval/embeddings.py and
# src/retrieval/reranker.py for the same pattern.
from src.utilities.utils import (
    ensure_config,
    log_debug,
    log_error,
    log_info,
    log_success,
    log_warning,
)

if TYPE_CHECKING:
    from src.utilities.config import OrionConfig

# One at a time: Chroma hands a second thread the connection before it is ready, and two can't create the collection
_opening = threading.Lock()


class FileType(str, Enum):
    """Supported file types for ingestion."""

    # Text documents
    TXT = "txt"
    MD = "md"
    CSV = "csv"
    JSON = "json"
    XML = "xml"

    # Office documents
    PDF = "pdf"
    DOCX = "docx"
    PPTX = "pptx"
    XLSX = "xlsx"

    # Code files
    PY = "py"
    JS = "js"
    TS = "ts"
    JAVA = "java"
    CPP = "cpp"
    C = "c"
    HTML = "html"
    CSS = "css"

    # Multimedia (for future support)
    MP4 = "mp4"
    MP3 = "mp3"
    WAV = "wav"
    WEBM = "webm"
    JPG = "jpg"
    PNG = "png"
    GIF = "gif"

    # Other
    UNKNOWN = "unknown"


# Currently supported file types (text-based)
SUPPORTED_TEXT_TYPES = {
    FileType.TXT,
    FileType.MD,
    FileType.CSV,
    FileType.JSON,
    FileType.XML,
    FileType.PDF,
    FileType.DOCX,
    FileType.PPTX,
    FileType.XLSX,
    FileType.PY,
    FileType.JS,
    FileType.TS,
    FileType.JAVA,
    FileType.CPP,
    FileType.C,
    FileType.HTML,
    FileType.CSS,
}

# Future multimedia types (not yet implemented)
FUTURE_MULTIMEDIA_TYPES = {
    FileType.MP4,
    FileType.MP3,
    FileType.WAV,
    FileType.WEBM,
    FileType.JPG,
    FileType.PNG,
    FileType.GIF,
}


def document_id(file_path: str | Path) -> str:
    """A document is its full path, however it is written: on Windows C:\\X\\a.txt and c:\\x\\A.TXT are one."""
    return _id_of_stored_path(str(Path(file_path).resolve()))


def _id_of_stored_path(source_file: str) -> str:
    # No resolve() here: a stored path is resolved already, and its drive may be asleep or gone
    return hashlib.sha256(os.fsencode(os.path.normcase(source_file))).hexdigest()[:16]


PASSAGES_AT_ONCE = 50

_changing = threading.Lock()


def _in_parts(count: int, change: Callable[[slice], None]) -> None:
    """
    Write or delete many passages, a part at a time.

    Chroma holds Python's lock while it does so, for a whole second with 1,500 passages. The rest of the
    app needs the lock several times for a single answer, hence the pause, in which nobody else writes.
    """
    for start in range(0, count, PASSAGES_AT_ONCE):
        end = start + PASSAGES_AT_ONCE
        with _changing:
            change(slice(start, end))
            if end < count:
                time.sleep(0.01)


@dataclass
class StoredDocument:
    """What the index knows about one file."""

    id: str
    path: str
    ingested_at: str = ""
    passage_ids: list[str] = field(default_factory=list)


class ChromaVectorStore:
    """
    Manages Chroma vector database operations for Orion.

    Handles document storage, retrieval, and persistence
    """

    def __init__(self, config: Optional["OrionConfig"] = None, knowledge_base_paths: list[str] | None = None):
        """
        Initialize Chroma vector store.

        Args:
            config: Orion configuration object
            knowledge_base_paths: List of directory paths to monitor for documents.
                                 If None, uses config.system.storage.knowledge_base_directory
        """
        self.config = ensure_config(config)
        self.vectorstore_config = self.config.rag.vectorstore
        self.client = None
        self.collection = None
        self._collection_name = self.vectorstore_config.collection_name

        # Set up knowledge base paths
        if knowledge_base_paths is None:
            kb_dir = self.config.system.storage.knowledge_base_directory
            self.knowledge_base_paths = [kb_dir] if kb_dir else []
        else:
            self.knowledge_base_paths = knowledge_base_paths

        # Normalize paths
        self.knowledge_base_paths = [str(Path(p).resolve()) for p in self.knowledge_base_paths]

        with _opening:
            self._initialize_client()
            self._get_or_create_collection()

    def _initialize_client(self) -> None:
        """Initialize Chroma client and ensure persistence directory exists."""
        try:
            import chromadb
            from chromadb.config import Settings

            # Create persistence directory if it doesn't exist
            persist_dir = Path(self.vectorstore_config.persist_directory)
            persist_dir.mkdir(parents=True, exist_ok=True)

            log_debug(f"Initializing Chroma client at: {persist_dir}", self.config)

            # Configure Chroma settings
            settings = Settings(
                persist_directory=str(persist_dir),
                anonymized_telemetry=False,
                chroma_product_telemetry_impl="src.retrieval.chroma_events.NoEvents",
            )

            # Create persistent client
            self.client = chromadb.PersistentClient(path=str(persist_dir), settings=settings)

            log_success("Chroma client initialized successfully", config=self.config)

        except Exception as e:
            log_error(f"Failed to initialize Chroma client: {e}", config=self.config)
            raise

    @property
    def distance_metric(self) -> str:
        """The one that this index was made with. A changed setting counts for the next one."""
        return (self.collection.metadata or {}).get("hnsw:space", "l2")  # Chroma's own default

    def _get_or_create_collection(self) -> None:
        """Get existing collection or create a new one, also in place of an empty one with another metric."""
        if self.client is None:
            raise RuntimeError("Chroma client not initialized")

        try:
            self.collection = self.client.get_collection(name=self._collection_name)
            log_info(f"Retrieved existing collection: {self._collection_name}", config=self.config)
        except Exception:
            self.collection = None

        if self.collection is not None and self.distance_metric != self.vectorstore_config.distance_metric:
            if self.collection.count() == 0:
                self.client.delete_collection(name=self._collection_name)
                self.collection = None

        if self.collection is None:
            try:
                self.collection = self.client.create_collection(
                    name=self._collection_name,
                    metadata={
                        "description": "Orion local knowledge base",
                        "created_by": "Orion",
                        "hnsw:space": self.vectorstore_config.distance_metric,
                        "supports_multimedia": True,  # Future-ready flag
                    },
                )
                log_success(f"Created new collection: {self._collection_name}", config=self.config)

            except Exception as e:
                log_error(f"Failed to create collection: {e}", config=self.config)
                raise

    def scan_directories(self, file_types: set[FileType] | None = None) -> list[Path]:
        """
        Recursively scan all knowledge base directories for supported files.

        Args:
            file_types: Set of FileType enums to filter. If None, uses SUPPORTED_TEXT_TYPES.

        Returns:
            List of Path objects for discovered files
        """
        if file_types is None:
            file_types = SUPPORTED_TEXT_TYPES

        discovered_files = []
        extensions = {f".{ft.value}" for ft in file_types}

        for base_path in self.knowledge_base_paths:
            base = Path(base_path)
            if not base.exists():
                log_warning(f"Knowledge base path does not exist: {base}", config=self.config)
                continue

            if not base.is_dir():
                log_warning(f"Knowledge base path is not a directory: {base}", config=self.config)
                continue

            log_info(f"Scanning directory: {base}", config=self.config)

            # Recursively find all files with matching extensions
            for ext in extensions:
                discovered_files.extend(base.rglob(f"*{ext}"))

        # Remove duplicates and sort
        discovered_files = sorted(set(discovered_files))
        log_info(
            f"Discovered {len(discovered_files)} files across {len(self.knowledge_base_paths)} directories", config=self.config
        )

        return discovered_files

    @staticmethod
    def get_file_type(file_path: Path) -> FileType:
        """
        Determine file type from path extension.

        Args:
            file_path: Path to the file

        Returns:
            FileType enum value
        """
        ext = file_path.suffix.lower().lstrip(".")
        try:
            return FileType(ext)
        except ValueError:
            return FileType.UNKNOWN

    def create_passage_metadata(
        self, file_path: str | Path, file_hash: str, from_loader: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """
        Create the metadata of a file's passages.

        Args:
            file_path: Path to the source file
            file_hash: Hash of the content the passages were made from
            from_loader: For each passage what the loader knows about it, such as the page

        Returns:
            One metadata dictionary per passage, compatible with Chroma
        """
        file_path = Path(file_path).resolve()
        file_type = self.get_file_type(file_path)
        stats = file_path.stat()

        of_the_file = {
            "document_id": document_id(file_path),
            "source_file": str(file_path),
            "file_name": file_path.name,
            "file_type": file_type.value,
            "file_hash": file_hash,
            "file_size_bytes": stats.st_size,
            "total_chunks": len(from_loader),
            "ingested_at": datetime.now().isoformat(),
            "modified_at": datetime.fromtimestamp(stats.st_mtime).isoformat(),
            "parent_directory": str(file_path.parent),
            "relative_path": self._get_relative_path(file_path),
            "is_multimedia": file_type in FUTURE_MULTIMEDIA_TYPES,
            "is_text_based": file_type in SUPPORTED_TEXT_TYPES,
        }
        return [{**extra, **of_the_file, "chunk_index": index} for index, extra in enumerate(from_loader)]

    def _get_relative_path(self, file_path: Path) -> str:
        """
        Get file path relative to its knowledge base root.

        Args:
            file_path: Absolute path to the file

        Returns:
            Relative path as string, or absolute path if not in any KB directory
        """
        file_path = file_path.resolve()
        for kb_path in self.knowledge_base_paths:
            kb_path = Path(kb_path).resolve()
            try:
                return str(file_path.relative_to(kb_path))
            except ValueError:
                continue
        # Not in any KB path, return full path
        return str(file_path)

    @cached_property
    def _passages_before_v2(self) -> dict[str, list[str]]:
        """Passages without a document_id in their metadata, by the document they belong to. No new ones appear."""
        stored = self.collection.get(include=["metadatas"])
        found: dict[str, list[str]] = {}
        for passage_id, metadata in zip(stored["ids"], stored["metadatas"]):
            if metadata and "document_id" not in metadata and metadata.get("source_file"):
                found.setdefault(_id_of_stored_path(metadata["source_file"]), []).append(passage_id)
        return found

    def _passages_of(self, document: str, include: list[str]) -> dict[str, Any]:
        """Chroma's answer for all passages of a document."""
        ids = self.collection.get(where={"document_id": document}, include=[])["ids"]
        ids += self._passages_before_v2.get(document, [])
        return self.collection.get(ids=ids, include=include) if ids else {"ids": []}

    def _write(self, ids: list[str], texts: list[str], embeddings: list[list[float]], metadatas: list[dict[str, Any]]) -> None:
        def write(part: slice) -> None:
            self.collection.upsert(ids=ids[part], documents=texts[part], embeddings=embeddings[part], metadatas=metadatas[part])

        _in_parts(len(ids), write)

    def _delete(self, ids: list[str]) -> None:
        _in_parts(len(ids), lambda part: self.collection.delete(ids=ids[part]))

    def replace_document(
        self, file_path: str | Path, texts: list[str], embeddings: list[list[float]], metadatas: list[dict[str, Any]]
    ) -> bool:
        """
        Write a file's passages in place of the ones it had. If that fails, the old ones are put back.

        Args:
            file_path: Path to the source file
            texts: The passages
            embeddings: One vector per passage
            metadatas: From create_passage_metadata

        Returns:
            Whether the file had passages before

        Raises:
            Exception: If the passages could not be written
        """
        if not texts or not all(embeddings) or not len(texts) == len(embeddings) == len(metadatas):
            raise ValueError(f"Not every passage of {file_path} has an embedding")

        document = document_id(file_path)
        ids = [f"{document}_{index}" for index in range(len(texts))]
        old = self._passages_of(document, include=["documents", "embeddings", "metadatas"])
        try:
            self._write(ids, texts, embeddings, metadatas)
            self._delete(sorted(set(old["ids"]) - set(ids)))
        except BaseException:
            log_warning(f"Writing {file_path} failed, its old passages are put back", config=self.config)
            self._delete(sorted(set(ids) - set(old["ids"])))
            if old["ids"]:
                self._write(old["ids"], old["documents"], old["embeddings"], old["metadatas"])
            raise

        log_success(f"{file_path}: {len(ids)} passages in place of {len(old['ids'])}", config=self.config)
        return bool(old["ids"])

    def holds(self, file_path: str | Path, file_hash: str) -> bool:
        """Whether the index has this file, under this very path, with this content and no other."""
        stored = self._passages_of(document_id(file_path), include=["metadatas"])
        versions = {(metadata["source_file"], metadata.get("file_hash")) for metadata in stored.get("metadatas", [])}
        return versions == {(str(Path(file_path).resolve()), file_hash)}

    def paths_with_content(self, file_hash: str) -> set[str]:
        """The paths of all documents with this content."""
        stored = self.collection.get(where={"file_hash": file_hash}, include=["metadatas"])
        return {metadata["source_file"] for metadata in stored["metadatas"]}

    def documents(self) -> dict[str, StoredDocument]:
        """Every document in the index, by its id."""
        stored = self.collection.get(include=["metadatas"])
        documents: dict[str, StoredDocument] = {}
        for passage_id, metadata in zip(stored["ids"], stored["metadatas"]):
            if not metadata or not metadata.get("source_file"):
                continue
            path = metadata["source_file"]
            document = documents.setdefault(_id_of_stored_path(path), StoredDocument(_id_of_stored_path(path), path))
            document.passage_ids.append(passage_id)
            document.ingested_at = max(document.ingested_at, metadata.get("ingested_at", ""))
        return documents

    def delete_document(self, document: str) -> int:
        """Remove a document by its id. Returns the number of its passages, 0 if there is none."""
        ids = self._passages_of(document, include=[])["ids"]
        self._delete(ids)
        log_info(f"Removed {len(ids)} passages of document {document}", config=self.config)
        return len(ids)

    def keep_only(self, documents: Iterable[str], below: Iterable[str | Path] = ()) -> None:
        """Remove every passage that doesn't belong to one of these documents, or to one at or below these paths."""
        stored = self.collection.get(include=["metadatas"])
        kept = set(documents)
        folders = tuple(os.path.join(os.path.normcase(Path(path).resolve()), "") for path in below)

        def is_kept(source_file: str) -> bool:
            is_below = os.path.join(os.path.normcase(source_file), "").startswith(folders)
            return is_below or _id_of_stored_path(source_file) in kept

        self._delete(
            [
                passage_id
                for passage_id, metadata in zip(stored["ids"], stored["metadatas"])
                if not is_kept((metadata or {}).get("source_file", ""))
            ]
        )

    def query(
        self,
        query_embeddings: list[list[float]],
        n_results: int = 5,
        where: dict[str, Any] | None = None,
        include: list[str] | None = None,
    ) -> dict[str, Any]:
        """
        Query the vector store for similar documents.

        Args:
            query_embeddings: List of query embedding vectors
            n_results: Number of results to return
            where: Optional metadata filter
            include: Fields to include in results

        Returns:
            Query results dictionary
        """
        if self.collection is None:
            self._get_or_create_collection()

        if include is None:
            include = ["documents", "metadatas", "distances"]

        results = self.collection.query(
            query_embeddings=query_embeddings,
            n_results=n_results,
            where=where,
            include=include,
        )

        log_debug(f"Query returned {len(results.get('ids', [[]])[0])} results", self.config)
        return results

    def get_document_by_id(self, doc_id: str) -> dict[str, Any] | None:
        """
        Retrieve a specific document by ID.

        Args:
            doc_id: Document ID to retrieve

        Returns:
            Document data or None if not found
        """
        if self.collection is None:
            self._get_or_create_collection()

        try:
            results = self.collection.get(ids=[doc_id], include=["documents", "metadatas", "embeddings"])

            if results["ids"] and len(results["ids"]) > 0:
                return {
                    "id": results["ids"][0],
                    "document": results["documents"][0] if results["documents"] else None,
                    "metadata": results["metadatas"][0] if results["metadatas"] else None,
                    "embedding": results["embeddings"][0] if results["embeddings"] else None,
                }

            log_debug(f"Document not found: {doc_id}", self.config)
            return None

        except Exception as e:
            log_error(f"Failed to get document {doc_id}: {e}", config=self.config)
            return None

    def get_collection_stats(self) -> dict[str, Any]:
        """
        Get statistics about the collection.

        Returns:
            Dictionary with collection statistics including file type breakdown
        """
        if self.collection is None:
            self._get_or_create_collection()

        count = self.collection.count()

        # Get file type distribution
        all_data = self.collection.get(include=["metadatas"])
        file_type_counts = {}
        unique_files = set()
        knowledge_base_coverage = {kb: 0 for kb in self.knowledge_base_paths}

        if all_data.get("metadatas"):
            for metadata in all_data["metadatas"]:
                if metadata:
                    # Count by file type
                    file_type = metadata.get("file_type", "unknown")
                    file_type_counts[file_type] = file_type_counts.get(file_type, 0) + 1

                    # Track unique files
                    source = metadata.get("source_file")
                    if source:
                        unique_files.add(source)

                        # Count files per KB path
                        for kb_path in self.knowledge_base_paths:
                            if source.startswith(kb_path):
                                knowledge_base_coverage[kb_path] += 1
                                break

        return {
            "document_count": count,
            "unique_files": len(unique_files),
            "collection_name": self._collection_name,
            "persist_directory": self.vectorstore_config.persist_directory,
            "distance_metric": self.distance_metric,
            "file_type_distribution": file_type_counts,
            "knowledge_base_paths": self.knowledge_base_paths,
            "knowledge_base_coverage": knowledge_base_coverage,
        }

    def get_chunks_by_source(self, source_file: str) -> list[dict[str, Any]]:
        """
        Get all chunks from a specific source file.

        Args:
            source_file: Path to the source file

        Returns:
            List of chunks with their content and metadata
        """
        if self.collection is None:
            self._get_or_create_collection()

        try:
            results = self._passages_of(document_id(source_file), include=["documents", "metadatas"])

            chunks = []
            if results.get("ids"):
                for i in range(len(results["ids"])):
                    chunk = {
                        "id": results["ids"][i],
                        "content": results["documents"][i] if i < len(results["documents"]) else "",
                        "metadata": results["metadatas"][i] if i < len(results["metadatas"]) else {},
                    }
                    chunks.append(chunk)

            # Sort by chunk_index if available
            chunks.sort(key=lambda x: x["metadata"].get("chunk_index", 0))

            log_info(f"Found {len(chunks)} chunks for source: {source_file}", config=self.config)
            return chunks

        except Exception as e:
            log_error(f"Failed to get chunks for source {source_file}: {e}", config=self.config)
            return []

    def persist(self) -> bool:
        """
        Manually persist the collection to disk.

        Returns:
            True if successful, False otherwise
        """
        try:
            if self.client:
                # Chroma automatically persists with PersistentClient
                log_debug("Vector store persisted successfully", self.config)
                return True
            else:
                log_warning("No client available for persistence", config=self.config)
                return False

        except Exception as e:
            log_error(f"Failed to persist vector store: {e}", config=self.config)
            return False

    def clear_collection(self) -> bool:
        """
        Clear all documents from the collection.

        Returns:
            True if successful, False otherwise
        """
        if self.collection is None:
            log_info("No collection to clear", config=self.config)
            return True

        try:
            all_data = self.collection.get()
            if all_data["ids"]:
                self._delete(all_data["ids"])
                log_info(f"Cleared {len(all_data['ids'])} documents from collection", config=self.config)
            else:
                log_info("Collection already empty", config=self.config)

            return True

        except Exception as e:
            log_error(f"Failed to clear collection: {e}", config=self.config)
            return False

    def __del__(self):
        """Cleanup when object is destroyed."""
        if hasattr(self, "vectorstore_config") and self.vectorstore_config.persist_immediately:
            try:
                self.persist()
            except Exception:
                pass  # Ignore errors during cleanup


def create_vector_store(
    config: Optional["OrionConfig"] = None,
    knowledge_base_paths: list[str] | None = None,
) -> ChromaVectorStore:
    """
    Factory function to create a ChromaVectorStore instance.

    Args:
        config: Orion configuration object
        knowledge_base_paths: List of directory paths to monitor.
                             If None, uses config.system.storage.knowledge_base_directory

    Returns:
        Initialized ChromaVectorStore instance

    Example:
        # Single directory
        store = create_vector_store(config, ["D:/Documents"])

        # Multiple directories
        store = create_vector_store(config, ["D:/Documents", "D:/Projects", "C:/Data"])

        # Use config default
        store = create_vector_store(config)
    """
    return ChromaVectorStore(config, knowledge_base_paths)
