"""
Health and Status API Endpoints

Endpoints for system health checks, configuration, and status monitoring.
"""

import logging

from fastapi import APIRouter, Depends, HTTPException, status

from backend import dependencies
from backend.dependencies import get_config_dependency, get_database_stats
from backend.metrics import metrics_collector
from backend.models.ingestion import (
    FormatsResponse,
    KnowledgeBaseStats,
    ReadyResponse,
    StatusResponse,
)
from src.core.ingest import get_supported_formats
from src.core.llm import OllamaNotReadyError, check_ollama_connection, require_model
from src.retrieval.vector_store import create_vector_store
from src.utilities.config import VERSION, OrionConfig

logger = logging.getLogger(__name__)

router = APIRouter()


# ========== BASIC HEALTH CHECK ==========
@router.get(
    "/health",
    summary="Basic health check",
    description="Quick health check endpoint to verify API is running",
    tags=["Health"],
)
async def health_check():
    """
    Basic health check endpoint.

    Returns:
        Simple status message
    """
    return {
        "status": "healthy",
        "service": "orion-backend-api",
        "version": VERSION,
    }


# ========== DETAILED STATUS ==========
@router.get(
    "/api/status",
    response_model=StatusResponse,
    summary="System status",
    description="Comprehensive system status including KB stats, GPU, and Ollama",
    tags=["Health"],
)
def get_status(config: OrionConfig = Depends(get_config_dependency)):
    """
    Get comprehensive system status.

    Returns system information including:
    - Knowledge base statistics
    - GPU availability and details
    - Ollama service status
    - Current model configuration

    Args:
        config: Configuration instance (injected)

    Returns:
        StatusResponse with complete system information
    """
    try:
        # Get knowledge base stats from vector store
        kb_stats_raw = create_vector_store(config=config).get_collection_stats()

        kb_stats = KnowledgeBaseStats(
            total_chunks=kb_stats_raw.get("document_count", 0),
            unique_files=kb_stats_raw.get("unique_files", 0),
            collection_name=kb_stats_raw.get("collection_name", ""),
            persist_directory=kb_stats_raw.get("persist_directory", ""),
            file_type_distribution=kb_stats_raw.get("file_type_distribution", {}),
        )

    except Exception as e:
        logger.error(f"Failed to get knowledge base stats: {e}")
        kb_stats = KnowledgeBaseStats()

    # Check GPU availability — always probe hardware regardless of config.gpu.enabled
    gpu_available = False
    gpu_name = None
    try:
        import torch

        if torch.cuda.is_available():
            gpu_available = True
            gpu_name = torch.cuda.get_device_name(0)
    except ImportError:
        logger.warning("PyTorch not installed, GPU unavailable")

    # Check Ollama connection
    ollama_available = False
    if config.system.ollama_health_check:
        try:
            ollama_available = check_ollama_connection()
        except Exception as e:
            logger.warning(f"Failed to check Ollama connection: {e}")

    # Check TTS status
    tts_engine = config.tts.default_engine if config.tts.enabled else None
    qwen3_available = config.qwen3.enabled and gpu_available

    return StatusResponse(
        status="healthy" if ollama_available else "degraded",
        version=config.version,
        knowledge_base=kb_stats,
        gpu_available=gpu_available,
        gpu_name=gpu_name,
        ollama_available=ollama_available,
        embedding_model=config.rag.embedding.model,
        llm_model=config.rag.llm.model,
        tts_engine=tts_engine,
        qwen3_available=qwen3_available,
    )


# ========== CONFIGURATION ==========
@router.get(
    "/api/config",
    summary="Get configuration",
    description="Retrieve current system configuration",
    tags=["Health"],
)
async def get_config(
    config: OrionConfig = Depends(get_config_dependency),
    detailed: bool = False,
):
    """
    Get current system configuration.

    Args:
        config: Configuration instance (injected)
        detailed: If True, return full config. If False, return summary

    Returns:
        Configuration dictionary
    """
    if detailed:
        # Return full configuration
        return {
            "status": "success",
            "config": config.model_dump(),
        }

    # Return configuration summary
    return {
        "status": "success",
        "config": {
            "version": config.version,
            "embedding": {
                "model": config.rag.embedding.model,
                "batch_size": config.rag.embedding.batch_size,
            },
            "chunking": {
                "strategy": config.rag.chunking.strategy.value,
                "chunk_size": config.rag.chunking.chunk_size,
                "chunk_overlap": config.rag.chunking.chunk_overlap,
            },
            "retrieval": {
                "default_k": config.rag.retrieval.default_k,
                "enable_reranking": config.rag.retrieval.enable_reranking,
                "enable_hybrid_search": config.rag.retrieval.enable_hybrid_search,
                "enable_mmr": config.rag.retrieval.enable_mmr,
            },
            "llm": {
                "model": config.rag.llm.model,
                "base_url": config.rag.llm.base_url,
                "temperature": config.rag.llm.temperature,
            },
            "gpu": {
                "enabled": config.gpu.enabled,
                "preferred_device": config.gpu.preferred_device,
            },
            "generation": {
                "mode": config.rag.generation.mode,
                "rag_trigger_mode": config.rag.generation.rag_trigger_mode,
                "max_context_chunks": config.rag.generation.max_context_chunks,
            },
        },
    }


# ========== SUPPORTED FORMATS ==========
@router.get(
    "/api/formats",
    response_model=FormatsResponse,
    summary="Supported file formats",
    description="Get list of all supported file formats for ingestion",
    tags=["Health"],
)
async def get_formats():
    """
    Get supported file formats.

    Returns list of file extensions that can be ingested,
    grouped by category (Documents, Code, Data, Web, Config).

    Returns:
        FormatsResponse with all supported formats
    """
    try:
        # Get all supported formats from ingestion module
        supported = get_supported_formats()

        # Group by category
        categories = {
            "Documents": [".pdf", ".docx", ".pptx", ".xlsx", ".txt", ".md", ".rtf"],
            "Data": [".csv", ".json", ".xml", ".yaml", ".yml"],
            "Code": [
                ".py",
                ".js",
                ".ts",
                ".java",
                ".cpp",
                ".c",
                ".h",
                ".hpp",
                ".cs",
                ".go",
                ".rs",
                ".rb",
                ".php",
                ".swift",
                ".kt",
            ],
            "Web": [".html", ".css", ".scss", ".jsx", ".tsx", ".vue"],
            "Config": [".ini", ".conf", ".toml"],
        }

        formats_by_category = {}
        for category, extensions in categories.items():
            category_formats = [ext for ext in extensions if ext in supported]
            if category_formats:
                formats_by_category[category] = category_formats

        return FormatsResponse(
            total_formats=len(supported),
            formats_by_category=formats_by_category,
            all_formats=sorted(supported),
        )

    except Exception as e:
        logger.error(f"Failed to get supported formats: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to retrieve supported formats: {str(e)}",
        )


# ========== DATABASE STATS ==========
@router.get(
    "/api/db/stats",
    summary="Database statistics",
    description="Get SQLite session database statistics",
    tags=["Health"],
)
async def get_db_stats():
    """
    Get session database statistics.

    Returns information about the SQLite session database,
    including total sessions, messages, tokens, and file size.

    Returns:
        Database statistics dictionary
    """
    try:
        stats = get_database_stats()
        return {
            "status": "success",
            "stats": stats,
        }
    except Exception as e:
        logger.error(f"Failed to get database stats: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to retrieve database stats: {str(e)}",
        )


# ========== READINESS CHECK ==========
@router.get(
    "/api/ready",
    response_model=ReadyResponse,
    summary="Readiness check",
    description="What an answer needs, and whether it is there: the search models, Ollama and its model",
    tags=["Health"],
)
def readiness_check(config: OrionConfig = Depends(get_config_dependency)):
    """
    Tell whether a question can be answered now.

    Ollama is asked each time, which takes 0.01 seconds, or 0.8 if it is off.

    Returns:
        ReadyResponse. While the search models are loading, a question can be sent, and waits. Without
        them, it is answered without the documents.
    """
    models, models_error = dependencies.search_models
    problem = None
    try:
        require_model(config.rag.llm.model)
    except OllamaNotReadyError as e:
        problem = e.code
    return ReadyResponse(
        models=models,
        models_error=models_error,
        ollama="off" if problem == "ollama_off" else "running",
        model={"ollama_off": None, "model_missing": "missing"}.get(problem, "installed"),
        model_name=config.rag.llm.model,
    )


# ========== METRICS ==========
@router.get(
    "/api/metrics",
    summary="System metrics",
    description="Get system metrics (requests, latency, errors per route)",
    tags=["Health"],
)
async def get_metrics():
    """
    Get system metrics collected by the request-tracking middleware.

    Reflects every request handled so far *except this one* -- metrics are
    recorded by middleware after the response is built, so a request can't
    observe itself in its own snapshot.

    Returns:
        Metrics dictionary with uptime, request counts, latency, and
        per-endpoint breakdown
    """
    return {
        "status": "success",
        "metrics": metrics_collector.snapshot(),
    }
