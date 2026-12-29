"""
Orion Backend Dependencies

Shared dependency instances for FastAPI routes.
Uses singleton pattern for heavy components (retriever, generator).
"""

import logging
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Optional, TypeVar

from fastapi import Depends, HTTPException, status

from backend import saved_settings
from src.core.llm import OllamaNotReadyError, require_model
from src.generation.generate import AnswerGenerator
from src.generation.session_manager import SessionManager, get_session_manager
from src.retrieval.retriever import NoRerankerError, OrionRetriever
from src.utilities.config import OrionConfig, get_config

logger = logging.getLogger(__name__)

T = TypeVar("T")


def _get_or_init(current: T | None, factory: Callable[[], T], error_message: str) -> T:
    """
    Return `current` if it's already been constructed, otherwise build it via
    `factory` -- the "lazy singleton, 503 on init failure" skeleton shared by
    several of the dependency getters below. `factory` errors are wrapped as
    an HTTPException rather than left to propagate as a raw 500, so a failed
    construction reads to API callers the same way an already-known-down
    dependency does.

    Doesn't hold the singleton itself -- callers still own and reassign their
    own module-level `global` variable, so initialize_resources()/
    cleanup_resources()/warm_up_retriever_background() (which read/write
    those globals directly, outside any getter) need no changes.
    """
    if current is not None:
        return current
    try:
        return factory()
    except Exception as e:
        logger.error(f"{error_message}: {e}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"{error_message}: {e}",
        )


def _session_storage_dir() -> Path | None:
    """
    Where to persist chat sessions.

    Tauri sets ORION_DATA_DIR to a stable per-user app-data directory that
    survives reinstalls/updates (unlike the NSIS resource dir, which gets
    wiped and re-extracted every time). Falls back to SessionManager's own
    "./data/chat-data" default when unset, e.g. running the backend directly
    for API dev or tests outside of Tauri.

    On Windows this resolves to Tauri's app-data dir keyed by the app's
    *identifier* -- %APPDATA%\\Roaming\\<identifier> (e.g.
    C:\\Users\\<user>\\AppData\\Roaming\\com.orion.app\\), NOT the NSIS
    install directory (C:\\Users\\<user>\\AppData\\Local\\Orion\\, where
    app.exe/src/backend actually live). These two are easy to conflate --
    confirmed live 2026-09-11, after an entire debugging session assumed the
    install directory and manually ingested/inspected data there, while the
    real running app had been reading/writing AppData\\Roaming\\com.orion.app\\
    the whole time. When in doubt, don't assume either path -- read
    os.environ["ORION_DATA_DIR"] from the actual running process.
    """
    data_dir = os.environ.get("ORION_DATA_DIR")
    return Path(data_dir) / "chat-data" if data_dir else None


def _build_config() -> OrionConfig:
    """
    Build the app configuration.

    get_config() ignores the environment, so the folders are set here, below
    ORION_DATA_DIR. Same "survive reinstalls" motivation as
    _session_storage_dir() above. The values of the settings page and of the
    language model come from saved_settings.

    The TTS audio cache (config.tts.cache_dir) had the identical CWD-relative
    default ("./data/tts/cache") and was missed in the original sweep -- it's
    lower stakes than the vector store (a regenerable cache, not primary
    data), but still gets wiped on every reinstall/update without this. The
    embedding cache lies in config.system.storage.temp_directory, "./temp".
    """
    config = get_config()
    data_dir = os.environ.get("ORION_DATA_DIR")
    if data_dir:
        config.rag.vectorstore.persist_directory = str(Path(data_dir) / "chroma-data")
        config.tts.cache_dir = Path(data_dir) / "tts-cache"
        config.system.storage.temp_directory = str(Path(data_dir) / "temp")
    saved_settings.load(config)
    return config


# ========== GLOBAL INSTANCES (SINGLETONS) ==========
_config: OrionConfig | None = None
_session_manager: SessionManager | None = None
_retriever: OrionRetriever | None = None
_generator: AnswerGenerator | None = None
_tts_manager: Optional["UnifiedTTSManager"] = None  # Forward reference for lazy import

# For /api/ready: "loading", "ready", "no_reranker" or "failed", and the reason of the last two
search_models: tuple[str, str | None] = ("loading", None)
WARM_UP_AGAIN_SECONDS = 3

if TYPE_CHECKING:
    # Import for type checkers only (avoids runtime import side-effects)
    from src.utilities.tts.tts_manager import UnifiedTTSManager


# ========== INITIALIZATION & CLEANUP ==========
def initialize_resources():
    """
    Initialize shared resources on application startup.

    Called by FastAPI lifespan event.
    """
    global _config, _session_manager, _retriever, _generator

    logger.info("Initializing shared resources...")

    # 1. Load configuration
    _config = _build_config()
    logger.info(f"✓ Configuration loaded (version: {_config.version})")

    # 2. Initialize session manager with persistence
    _session_manager = get_session_manager(persist_to_disk=True, storage_dir=_session_storage_dir())
    logger.info("✓ Session manager initialized")

    # 3. Pre-warm retriever (optional - can be lazy loaded)
    try:
        _retriever = OrionRetriever(config=_config)
        logger.info("✓ Retriever initialized")
    except Exception as e:
        logger.warning(f"⚠ Retriever initialization failed (will lazy-load): {e}")
        _retriever = None

    # 4. Pre-warm generator (optional - can be lazy loaded)
    try:
        _generator = AnswerGenerator(config=_config, retriever=_retriever)
        logger.info("✓ Answer generator initialized")
    except Exception as e:
        logger.warning(f"⚠ Generator initialization failed (will lazy-load): {e}")
        _generator = None

    logger.info("✅ All resources initialized")


def warm_up_retriever_background() -> None:
    """
    Pre-load the retriever's heavy ML components (embedding model, reranker,
    Chroma client) on a background thread, right after startup.

    initialize_resources() already constructs the `_retriever` singleton
    itself, but cheaply -- OrionRetriever.__init__ just sets fields to None
    (see src/retrieval/retriever.py); the rest is normally loaded by the first
    real query. Doing it here, on a daemon thread, means it usually finishes
    before the user's first query arrives, without blocking Uvicorn from
    binding the port or answering /health in the meantime. A query or an
    ingest that comes earlier waits for the same load rather than starting a
    second one: see src/retrieval/loaded_models.py.

    If it fails, search_models has the reason, for the page to show, and it is
    tried again every few seconds: the first start may be without the internet,
    or a setting names a model that doesn't exist. A query doesn't wait for
    that. It tries by itself, and says what is wrong.
    """

    def _warm() -> None:
        global search_models
        while _retriever is not None:  # another one after a changed setting, and none at the end
            try:
                logger.info("Warming up retriever in background (embedding model, reranker, vector store)...")
                _retriever.warm_up()
                logger.info("✅ Retriever warm-up complete")
                search_models = ("ready", None)
                return
            except Exception as e:
                logger.warning(f"Retriever warm-up failed, trying again in {WARM_UP_AGAIN_SECONDS} s: {e}")
                search_models = ("no_reranker" if isinstance(e, NoRerankerError) else "failed", str(e))
            time.sleep(WARM_UP_AGAIN_SECONDS)

    global search_models
    search_models = ("loading", None)
    threading.Thread(target=_warm, name="orion-retriever-warmup", daemon=True).start()


def cleanup_resources():
    """
    Cleanup resources on application shutdown.

    Called by FastAPI lifespan event.
    """
    global _config, _session_manager, _retriever, _generator

    logger.info("Cleaning up resources...")

    # Reset all singletons
    _config = None
    _session_manager = None
    _retriever = None
    _generator = None

    logger.info("✅ Resources cleaned up")


# ========== DEPENDENCY FUNCTIONS ==========
def get_config_dependency() -> OrionConfig:
    """
    Dependency: Get configuration instance.

    Returns:
        OrionConfig instance

    Raises:
        HTTPException: If config not initialized
    """
    global _config
    _config = _get_or_init(_config, _build_config, "Config service unavailable")
    return _config


def get_session_manager_dependency() -> SessionManager:
    """
    Dependency: Get session manager instance.

    Returns:
        SessionManager instance

    Raises:
        HTTPException: If session manager not initialized
    """
    global _session_manager
    _session_manager = _get_or_init(
        _session_manager,
        lambda: get_session_manager(persist_to_disk=True, storage_dir=_session_storage_dir()),
        "Session manager service unavailable",
    )
    return _session_manager


def get_retriever_dependency(config: OrionConfig = Depends(get_config_dependency)) -> OrionRetriever:
    """
    Dependency: Get retriever instance.

    Args:
        config: Configuration instance (injected)

    Returns:
        OrionRetriever instance

    Raises:
        HTTPException: If retriever initialization fails
    """
    global _retriever
    _retriever = _get_or_init(_retriever, lambda: OrionRetriever(config=config), "Retriever service unavailable")
    return _retriever


def get_generator_dependency(config: OrionConfig = Depends(get_config_dependency)) -> AnswerGenerator:
    """
    Dependency: Get answer generator instance.

    Args:
        config: Configuration instance (injected)

    Returns:
        AnswerGenerator instance

    Raises:
        HTTPException: If generator initialization fails
    """
    global _generator
    retriever = get_retriever_dependency(config)
    _generator = _get_or_init(
        _generator, lambda: AnswerGenerator(config=config, retriever=retriever), "Generator service unavailable"
    )
    return _generator


def require_ollama(config: OrionConfig = Depends(get_config_dependency)) -> None:
    """
    Dependency: gate a route that needs an answer from the language model.

    Raises:
        HTTPException: 503 with a code if Ollama is off or doesn't have the model
    """
    try:
        require_model(config.rag.llm.model)
    except OllamaNotReadyError as e:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail={"code": e.code, "message": str(e)})


# ========== OPTIONAL: API KEY AUTHENTICATION ==========
# Uncomment to enable API key authentication

# from fastapi.security import APIKeyHeader
# import os
#
# API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)
#
# async def verify_api_key(api_key: str = Depends(API_KEY_HEADER)):
#     """
#     Dependency: Verify API key for protected endpoints.
#
#     Set environment variable ORION_API_KEY to enable authentication.
#
#     Args:
#         api_key: API key from request header
#
#     Raises:
#         HTTPException: If API key invalid or missing
#     """
#     expected_key = os.getenv("ORION_API_KEY")
#
#     # If no key configured, skip authentication
#     if not expected_key:
#         return
#
#     if not api_key or api_key != expected_key:
#         raise HTTPException(
#             status_code=status.HTTP_401_UNAUTHORIZED,
#             detail="Invalid or missing API key",
#             headers={"WWW-Authenticate": "ApiKey"},
#         )
#
#     return api_key


# ========== UTILITY FUNCTIONS ==========
def reset_retriever():
    """
    Give search and chat a new retriever, after a change of the index or of a setting that it reads only once.

    The generator itself stays, because an open chat holds on to it. The models stay loaded, unless another
    one is configured now (see src/retrieval/loaded_models.py).
    """
    global _retriever
    _retriever = OrionRetriever(config=get_config_dependency())
    if _generator is not None:
        _generator.retriever = _retriever
    logger.info("Retriever instance reset")


def get_database_stats() -> dict:
    """
    Get database statistics from session manager.

    Returns:
        Dictionary with database stats
    """
    session_manager = get_session_manager_dependency()
    return session_manager.get_database_stats()


def get_tts_manager() -> "UnifiedTTSManager":
    """
    Dependency: Get UnifiedTTSManager instance.

    Returns:
        UnifiedTTSManager instance

    Raises:
        HTTPException: If TTS not enabled or initialization fails
    """
    global _tts_manager

    if _tts_manager is None:
        config = get_config_dependency()

        if not config.tts.enabled:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="TTS service is disabled in configuration",
            )

        try:
            # Lazy import to avoid dependency issues
            from src.utilities.tts.tts_manager import UnifiedTTSManager

            _tts_manager = UnifiedTTSManager(config)
            logger.info("✓ TTS manager lazy-loaded successfully")
        except ImportError as e:
            logger.error(f"Failed to import UnifiedTTSManager: {e}")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="TTS service unavailable. Piper TTS may not be installed.",
            )
        except Exception as e:
            logger.error(f"Failed to initialize TTS manager: {e}")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"TTS service unavailable: {str(e)}",
            )

    return _tts_manager


def reset_tts_manager():
    """
    Reset TTS manager instance (useful for config changes).

    Call this after updating TTS configuration to force re-initialization.
    """
    global _tts_manager
    if _tts_manager is not None:
        _tts_manager.unload()  # Unload current voice
    _tts_manager = None
    logger.info("TTS manager instance reset")


def require_qwen3(
    config: OrionConfig = Depends(get_config_dependency),
    tts_manager: "UnifiedTTSManager" = Depends(get_tts_manager),
) -> "UnifiedTTSManager":
    """
    Dependency: gate a Qwen3-only route.

    Replaces the same three-step precondition (engine selected, Qwen3
    enabled, Qwen3 manager actually available) that used to be re-derived by
    hand in every Qwen3 route in backend/api/speech.py -- the re-derivations
    had already drifted (some skipped the enabled check, two returned a soft
    200 instead of a 503 when unavailable). Standardized here to always
    raise, consistently, across all eight routes.

    Returns the validated tts_manager so callers don't need a second
    get_tts_manager() call -- accessing tts_manager.qwen3_manager is
    guaranteed safe (non-None) after this dependency resolves.

    Raises:
        HTTPException: 400 if a different TTS engine is active, 503 if
            Qwen3 is disabled in config or its manager isn't available.
    """
    if config.tts.default_engine != "qwen3":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"This endpoint requires Qwen3-TTS. Current engine: "
                f"{config.tts.default_engine}. Switch engine with PATCH /api/speech/engine"
            ),
        )
    if not config.qwen3.enabled:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Qwen3-TTS is not enabled. Enable in configuration.",
        )
    if not hasattr(tts_manager, "qwen3_manager") or tts_manager.qwen3_manager is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Qwen3-TTS manager not available. Check configuration and logs.",
        )
    return tts_manager
