"""
Pydantic models for ingestion-related API endpoints.

Request/response models for document ingestion, knowledge base management,
and file format information.
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator


# ========== INGESTION REQUEST/RESPONSE MODELS ==========
class IngestRequest(BaseModel):
    """Request model for document ingestion."""

    path: str = Field(
        ...,
        description="Path to file or directory to ingest",
        examples=["D:/Documents/Books", "./data/knowledge_base"],
    )
    clear_existing: bool = Field(
        default=False,
        description="Remove all other documents once the new ones are in",
    )
    together_with: list[str] = Field(
        default=[],
        description="The other paths, if several are ingested by one request each. Clearing leaves their documents alone",
    )
    recursive: bool = Field(
        default=True,
        description="Recursively scan subdirectories",
    )

    @field_validator("path")
    @classmethod
    def validate_path(cls, v: str) -> str:
        """Validate path is not empty."""
        if not v or not v.strip():
            raise ValueError("path cannot be empty")
        return v.strip()

    class Config:
        json_schema_extra = {
            "example": {
                "path": "D:/Documents/Books",
                "clear_existing": False,
                "recursive": True,
            }
        }


class IngestionFailure(BaseModel):
    """A file that didn't get in."""

    file: str = Field(..., description="Full path of the file")
    reason: str = Field(..., description="Why, in plain words", examples=["The file is empty"])


class IngestionStats(BaseModel):
    """The report of an ingest. The four numbers count every file once."""

    added: int = Field(default=0, description="Files that are new")
    replaced: int = Field(default=0, description="Files that took the place of their old version")
    failed: int = Field(default=0, description="Files that could not be ingested")
    unsupported: int = Field(default=0, description="Files of a kind that is not supported")
    failures: list[IngestionFailure] = Field(default_factory=list, description="Each failed file, and why")
    total_chunks: int = Field(default=0, description="Number of passages written")
    processing_time: float = Field(default=0.0, description="Processing time in seconds")

    class Config:
        json_schema_extra = {
            "example": {
                "added": 18,
                "replaced": 2,
                "failed": 1,
                "unsupported": 0,
                "failures": [{"file": "D:\\Books\\scan.pdf", "reason": "No text found. Is it a scan?"}],
                "total_chunks": 1523,
                "processing_time": 12.45,
            }
        }


class IngestResponse(BaseModel):
    """Response model for ingestion operation."""

    status: str = Field(
        ...,
        description="Status of ingestion operation",
        examples=["success", "partial", "failed", "empty"],
    )
    message: str = Field(
        ...,
        description="Human-readable status message",
        examples=["18 added, 2 replaced, 1 failed"],
    )
    stats: IngestionStats = Field(..., description="Detailed ingestion statistics")
    timestamp: datetime = Field(
        default_factory=datetime.now,
        description="Timestamp of operation completion",
    )

    class Config:
        json_schema_extra = {
            "example": {
                "status": "partial",
                "message": "18 added, 2 replaced, 1 failed",
                "stats": {
                    "added": 18,
                    "replaced": 2,
                    "failed": 1,
                    "unsupported": 0,
                    "failures": [{"file": "D:\\Books\\scan.pdf", "reason": "No text found. Is it a scan?"}],
                    "total_chunks": 1523,
                    "processing_time": 12.45,
                },
                "timestamp": "2026-01-25T14:30:00",
            }
        }


# ========== DOCUMENT MODELS ==========
class Document(BaseModel):
    """One file in the knowledge base."""

    id: str = Field(..., description="Identifies the document by its full path")
    name: str = Field(..., description="File name")
    folder: str = Field(..., description="The folder the file is in")
    type: str = Field(..., description="File extension without the dot", examples=["pdf"])
    passages: int = Field(..., description="Number of passages the document was cut into")
    ingested_at: datetime | None = Field(default=None, description="When it was last ingested")
    on_disk: bool | None = Field(
        default=None, description="Whether the file still exists. Empty if its drive didn't answer in time"
    )


class DocumentList(BaseModel):
    """Every document in the knowledge base."""

    documents: list[Document]


class DocumentDeleted(BaseModel):
    """A document that was removed."""

    id: str
    passages: int = Field(..., description="Number of passages that were removed")


# ========== BACKGROUND TASK MODELS ==========
class IngestionTask(BaseModel):
    """Model for tracking background ingestion tasks."""

    task_id: str = Field(..., description="Unique task identifier")
    status: str = Field(
        ...,
        description="Current task status",
        examples=["pending", "running", "completed", "failed"],
    )
    path: str = Field(..., description="Path being ingested")
    progress: float = Field(
        default=0.0,
        ge=0.0,
        le=100.0,
        description="Progress percentage (0-100)",
    )
    started_at: datetime | None = Field(
        default=None,
        description="Task start timestamp",
    )
    completed_at: datetime | None = Field(
        default=None,
        description="Task completion timestamp",
    )
    message: str | None = Field(
        default=None,
        description="The report in a line, once every file was tried",
    )
    stats: IngestionStats | None = Field(
        default=None,
        description="The report, once every file was tried. If no file got in, the task counts as failed",
    )
    error: str | None = Field(
        default=None,
        description="Why the task ended without a report",
    )

    class Config:
        json_schema_extra = {
            "example": {
                "task_id": "abc123-def456-789",
                "status": "running",
                "path": "D:/Documents/Books",
                "progress": 67.5,
                "started_at": "2026-01-25T14:28:00",
                "completed_at": None,
                "message": None,
                "stats": None,
                "error": None,
            }
        }


class IngestTaskResponse(BaseModel):
    """Response when starting a background ingestion task."""

    task_id: str = Field(..., description="Unique task identifier")
    status: str = Field(..., description="Initial task status (usually 'pending')")
    message: str = Field(..., description="Status message")
    check_status_url: str = Field(
        ...,
        description="URL to check task status",
    )

    class Config:
        json_schema_extra = {
            "example": {
                "task_id": "abc123-def456-789",
                "status": "pending",
                "message": "Ingestion task started",
                "check_status_url": "/api/ingest/status/abc123-def456-789",
            }
        }


# ========== CLEAR/DELETE MODELS ==========
class ClearRequest(BaseModel):
    """Request model for clearing knowledge base."""

    confirm: bool = Field(
        default=False,
        description="Confirmation flag (must be true to proceed)",
    )

    @field_validator("confirm")
    @classmethod
    def validate_confirm(cls, v: bool) -> bool:
        """Require explicit confirmation."""
        if not v:
            raise ValueError("confirm must be true to clear knowledge base")
        return v

    class Config:
        json_schema_extra = {
            "example": {
                "confirm": True,
            }
        }


class ClearResponse(BaseModel):
    """Response model for clear operation."""

    status: str = Field(..., description="Operation status")
    message: str = Field(..., description="Status message")
    timestamp: datetime = Field(default_factory=datetime.now)

    class Config:
        json_schema_extra = {
            "example": {
                "status": "success",
                "message": "Knowledge base cleared successfully",
                "timestamp": "2026-01-25T14:35:00",
            }
        }


# ========== STATUS/INFO MODELS ==========
class KnowledgeBaseStats(BaseModel):
    """Statistics about the knowledge base."""

    total_chunks: int = Field(default=0, description="Total document chunks")
    unique_files: int = Field(default=0, description="Number of unique source files")
    collection_name: str = Field(default="", description="Vector store collection name")
    persist_directory: str = Field(default="", description="Storage directory path")
    file_type_distribution: dict[str, int] = Field(
        default_factory=dict,
        description="Distribution of file types (extension: count)",
    )
    last_updated: datetime | None = Field(
        default=None,
        description="Last update timestamp",
    )

    class Config:
        json_schema_extra = {
            "example": {
                "total_chunks": 1523,
                "unique_files": 42,
                "collection_name": "orion_knowledge_base",
                "persist_directory": "./data/chroma-data",
                "file_type_distribution": {
                    "pdf": 25,
                    "md": 10,
                    "txt": 5,
                    "py": 2,
                },
                "last_updated": "2026-01-25T14:30:00",
            }
        }


class ReadyResponse(BaseModel):
    """What an answer needs, and whether it is there."""

    models: Literal["loading", "ready", "no_reranker", "failed"] = Field(
        ..., description="The models that search the documents. Without the reranker, the search works, but less well"
    )
    models_error: str | None = Field(default=None, description="Why they failed. They are tried again by themselves")
    ollama: Literal["running", "off"] = Field(..., description="Asked just now")
    model: Literal["installed", "missing"] | None = Field(..., description="The language model. Unknown if Ollama is off")
    model_name: str = Field(..., description="Name of the language model")


class StatusResponse(BaseModel):
    """Response model for system status endpoint."""

    status: str = Field(..., description="Overall system status")
    version: str = Field(..., description="Orion version")
    knowledge_base: KnowledgeBaseStats = Field(..., description="KB statistics")
    gpu_available: bool = Field(default=False, description="GPU availability")
    gpu_name: str | None = Field(default=None, description="GPU device name")
    ollama_available: bool = Field(default=False, description="Ollama service status")
    embedding_model: str = Field(default="", description="Current embedding model")
    llm_model: str = Field(default="", description="Current LLM model")
    tts_engine: str | None = Field(default=None, description="Active TTS engine (piper/qwen3)")
    qwen3_available: bool = Field(default=False, description="Qwen3-TTS voice cloning availability")

    class Config:
        json_schema_extra = {
            "example": {
                "status": "healthy",
                "version": "0.2.0",
                "knowledge_base": {
                    "total_chunks": 1523,
                    "unique_files": 42,
                    "collection_name": "orion_knowledge_base",
                    "persist_directory": "./data/chroma-data",
                    "file_type_distribution": {"pdf": 25, "md": 10},
                    "last_updated": "2026-01-25T14:30:00",
                },
                "gpu_available": True,
                "gpu_name": "NVIDIA GeForce RTX 4090",
                "ollama_available": True,
                "embedding_model": "all-MiniLM-L12-v2",
                "llm_model": "mistral:latest",
                "tts_engine": "qwen3",
                "qwen3_available": True,
            }
        }


# ========== FILE FORMATS MODELS ==========
class FileFormat(BaseModel):
    """Model for a supported file format."""

    extension: str = Field(..., description="File extension (e.g., '.pdf')")
    category: str = Field(
        ...,
        description="Category (Documents, Code, Data, Web, Config)",
    )
    description: str | None = Field(
        default=None,
        description="Optional description of the format",
    )

    class Config:
        json_schema_extra = {
            "example": {
                "extension": ".pdf",
                "category": "Documents",
                "description": "Portable Document Format",
            }
        }


class FormatsResponse(BaseModel):
    """Response model for supported formats endpoint."""

    total_formats: int = Field(..., description="Total number of supported formats")
    formats_by_category: dict[str, list[str]] = Field(
        ...,
        description="Formats grouped by category",
    )
    all_formats: list[str] = Field(..., description="Flat list of all extensions")

    class Config:
        json_schema_extra = {
            "example": {
                "total_formats": 35,
                "formats_by_category": {
                    "Documents": [".pdf", ".docx", ".txt", ".md"],
                    "Code": [".py", ".js", ".java", ".cpp"],
                    "Data": [".csv", ".json", ".xml"],
                },
                "all_formats": [".pdf", ".docx", ".txt", ".md", ".py", ".js"],
            }
        }


# ========== ERROR MODELS ==========
class ErrorResponse(BaseModel):
    """Standard error response model."""

    error: str = Field(..., description="Error type or category")
    detail: str = Field(..., description="Detailed error message")
    status_code: int = Field(..., description="HTTP status code")
    timestamp: datetime = Field(default_factory=datetime.now)

    class Config:
        json_schema_extra = {
            "example": {
                "error": "ValidationError",
                "detail": "path cannot be empty",
                "status_code": 422,
                "timestamp": "2026-01-25T14:40:00",
            }
        }


# ========== WATCHDOG MODELS ==========
class WatchdogStartRequest(BaseModel):
    """Request model for starting file watcher."""

    paths: list[str] = Field(
        ...,
        min_length=1,
        description="List of directory paths to watch",
        examples=[["D:/Documents/Books", "./data/knowledge_base"]],
    )
    recursive: bool = Field(
        default=True,
        description="Watch subdirectories recursively",
    )
    debounce_seconds: float = Field(
        default=1.0,
        ge=0.1,
        le=60.0,
        description="Delay before processing file events (seconds)",
    )

    @field_validator("paths")
    @classmethod
    def validate_paths(cls, v: list[str]) -> list[str]:
        """Validate paths are not empty."""
        if not v:
            raise ValueError("paths cannot be empty")
        cleaned = [p.strip() for p in v if p.strip()]
        if not cleaned:
            raise ValueError("paths cannot contain only whitespace")
        return cleaned

    class Config:
        json_schema_extra = {
            "example": {
                "paths": ["D:/Documents/Books", "./data/knowledge_base"],
                "recursive": True,
                "debounce_seconds": 1.0,
            }
        }


class WatchdogStopRequest(BaseModel):
    """Request model for stopping file watcher."""

    path: str | None = Field(
        default=None,
        description="Specific path to stop watching (use 'all' or omit to stop all)",
    )

    class Config:
        json_schema_extra = {
            "examples": [
                {"description": "Stop watching all paths explicitly", "value": {"path": "all"}},
                {"description": "Stop watching specific path", "value": {"path": "D:/Documents/Books"}},
            ]
        }


class WatchdogStatusResponse(BaseModel):
    """Response model for watchdog status."""

    is_watching: bool = Field(..., description="Whether watcher is currently active")
    watched_paths: list[str] = Field(
        default_factory=list,
        description="List of currently watched paths",
    )
    path_count: int = Field(default=0, description="Number of watched paths")
    debounce_seconds: float = Field(default=1.0, description="Debounce delay in seconds")
    recursive: bool = Field(default=True, description="Watching recursively")
    ignore_patterns: list[str] = Field(
        default_factory=list,
        description="File patterns to ignore",
    )
    max_workers: int = Field(default=2, description="Max concurrent file processors")

    class Config:
        json_schema_extra = {
            "example": {
                "is_watching": True,
                "watched_paths": ["D:/Documents/Books"],
                "path_count": 1,
                "debounce_seconds": 1.0,
                "recursive": True,
                "ignore_patterns": ["*.tmp", "*.swp"],
                "max_workers": 2,
            }
        }


class WatchdogResponse(BaseModel):
    """Response model for watchdog start/stop operations."""

    status: str = Field(..., description="Operation status")
    message: str = Field(..., description="Status message")
    watcher_status: WatchdogStatusResponse | None = Field(
        default=None,
        description="Current watcher status (if applicable)",
    )

    class Config:
        json_schema_extra = {
            "example": {
                "status": "success",
                "message": "File watcher started successfully",
                "watcher_status": {
                    "is_watching": True,
                    "watched_paths": ["D:/Documents/Books"],
                    "path_count": 1,
                    "debounce_seconds": 1.0,
                    "recursive": True,
                    "ignore_patterns": ["*.tmp"],
                    "max_workers": 2,
                },
            }
        }
