"""
Documents API Endpoints

What is in the knowledge base, one entry per file, and removing one of them.
"""

import logging
import os
import threading
import time
from collections.abc import Iterable
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, status

from backend.dependencies import get_config_dependency, reset_retriever
from backend.models.ingestion import Document, DocumentDeleted, DocumentList
from src.core.ingest import ChangeRunningError, delete_document
from src.retrieval.vector_store import create_vector_store
from src.utilities.config import OrionConfig

logger = logging.getLogger(__name__)

router = APIRouter()

DRIVE_SECONDS = 1.0


def _on_disk(paths: Iterable[str]) -> dict[str, bool]:
    """
    Which of these files exist.

    Each drive is asked in a thread of its own. One that doesn't answer in time, such as a network
    drive that is asleep, leaves its files out of the result.
    """
    by_drive: dict[str, list[str]] = {}
    for path in paths:
        by_drive.setdefault(os.path.splitdrive(path)[0], []).append(path)

    found: dict[str, bool] = {}

    def look(on_this_drive: list[str]) -> None:
        for path in on_this_drive:
            found[path] = os.path.exists(path)

    threads = [threading.Thread(target=look, args=(files,), daemon=True) for files in by_drive.values()]
    deadline = time.monotonic() + DRIVE_SECONDS
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(max(0.0, deadline - time.monotonic()))
    return found


@router.get(
    "/api/documents",
    response_model=DocumentList,
    summary="List documents",
    description="Every document in the knowledge base, sorted by name",
    tags=["Documents"],
)
def list_documents(config: OrionConfig = Depends(get_config_dependency)):
    """
    List the documents.

    Returns:
        DocumentList, sorted by name

    Raises:
        HTTPException: 500 if the index can't be read
    """
    try:
        stored = create_vector_store(config=config).documents().values()
    except Exception as e:
        logger.error(f"Failed to list documents: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"The documents could not be read: {e}",
        )

    on_disk = _on_disk(document.path for document in stored)
    documents = [
        Document(
            id=document.id,
            name=Path(document.path).name,
            folder=str(Path(document.path).parent),
            type=Path(document.path).suffix.lower().lstrip("."),
            passages=len(document.passage_ids),
            ingested_at=document.ingested_at or None,
            on_disk=on_disk.get(document.path),
        )
        for document in stored
    ]
    return DocumentList(documents=sorted(documents, key=lambda d: (d.name.casefold(), d.folder.casefold())))


@router.delete(
    "/api/documents/{document_id}",
    response_model=DocumentDeleted,
    summary="Remove a document",
    description="Remove one document from the knowledge base. The file on the disk stays.",
    tags=["Documents"],
)
def remove_document(document_id: str, config: OrionConfig = Depends(get_config_dependency)):
    """
    Remove a document.

    Args:
        document_id: The id from GET /api/documents
        config: Configuration instance (injected)

    Returns:
        DocumentDeleted with the number of its passages

    Raises:
        HTTPException: 404 if there is no such document, 409 if another change is running
    """
    try:
        passages = delete_document(document_id, config=config)
    except ChangeRunningError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e))
    except Exception as e:
        logger.error(f"Failed to remove document {document_id}: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"The document could not be removed: {e}",
        )

    if not passages:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Document not found: {document_id}")

    reset_retriever()
    return DocumentDeleted(id=document_id, passages=passages)
