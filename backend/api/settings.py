"""
Settings API Endpoints

- Get and change the settings, all or by category
- Reset them to the defaults

Where the values come from and how they are kept is in backend/saved_settings.py.
"""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, status

from backend import saved_settings
from backend.dependencies import get_config_dependency, reset_retriever
from backend.models.settings import (
    SettingsResetResponse,
    SettingsResponse,
    SettingsUpdateRequest,
    SettingsUpdateResponse,
)
from src.utilities.config import OrionConfig

logger = logging.getLogger(__name__)

router = APIRouter()

Category = Literal["embedding", "chunking", "retrieval", "reranker", "generation", "vectorstore", "gpu"]

# What the search loads or opens once, and not for each question
_LOADED_ONCE = {"reranker.model", "gpu.enabled", "vectorstore.collection_name", "vectorstore.distance_metric"}


# ========== HELPER FUNCTIONS ==========
@contextmanager
def refusals() -> Iterator[None]:
    """Answers with what saved_settings can't do. Also for the language model in models.py."""
    try:
        yield
    except saved_settings.SettingIsFixedError as e:
        raise HTTPException(status.HTTP_409_CONFLICT, detail=str(e))
    except ValueError as e:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail=str(e))
    except OSError as e:
        logger.error(f"The settings couldn't be saved: {e}")
        detail = f"The settings couldn't be saved: {e.strerror or e} ({saved_settings.file()})"
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, detail=detail)


def _settings(config: OrionConfig) -> SettingsResponse:
    sections = {
        category: {
            field: getattr(config.gpu if category == "gpu" else getattr(config.rag, category), field)
            for field in SettingsResponse.model_fields[category].annotation.model_fields
        }
        for category in saved_settings.ON_THE_PAGE
    }
    return SettingsResponse(**sections, last_updated=None, locked=saved_settings.locked(config))


def _change(config: OrionConfig, updates: SettingsUpdateRequest) -> SettingsUpdateResponse:
    """A value that is None wasn't given."""
    with refusals():
        changed = saved_settings.change(config, updates.model_dump(exclude_none=True))
    if changed & _LOADED_ONCE:
        reset_retriever()

    categories = [c for c in saved_settings.ON_THE_PAGE if any(name.startswith(f"{c}.") for name in changed)]
    warnings = []
    if "chunking" in categories:
        warnings.append("Changed chunking applies to documents that are ingested from now on.")
    if "vectorstore.collection_name" in changed:
        warnings.append("The documents have to be ingested again into the other collection.")
    if "vectorstore.distance_metric" in changed:
        warnings.append('The distance metric counts after "Clear Knowledge Base", when the documents are ingested again.')
    logger.info(f"Settings changed: {', '.join(sorted(changed)) or 'none'}")

    settings = _settings(config)
    settings.last_updated = datetime.now()
    return SettingsUpdateResponse(
        status="success",
        message=f"Updated {len(categories)} categories successfully",
        updated_categories=categories,
        warnings=warnings,
        settings=settings,
    )


# ========== GET SETTINGS ==========
@router.get("/api/settings", response_model=SettingsResponse, summary="Get all settings", tags=["Settings"])
async def get_all_settings(config: OrionConfig = Depends(get_config_dependency)):
    """All settings by category. `locked` names those that an environment variable sets."""
    if saved_settings.load_if_unread(config) & _LOADED_ONCE:
        reset_retriever()
    settings = _settings(config)
    settings.notice = saved_settings.take_notice()
    return settings


@router.get("/api/settings/{category}", summary="Get settings by category", tags=["Settings"])
async def get_settings_by_category(category: Category, config: OrionConfig = Depends(get_config_dependency)):
    return getattr(_settings(config), category)


# ========== UPDATE SETTINGS ==========
@router.put("/api/settings", response_model=SettingsUpdateResponse, summary="Update settings", tags=["Settings"])
async def update_settings(updates: SettingsUpdateRequest, config: OrionConfig = Depends(get_config_dependency)):
    """
    Change several categories at once, and keep the values for the next start.

    If one value can't be used, nothing is changed: 400 if they don't go together, 409 for one that can't be
    changed, 500 if they can't be saved.
    """
    return _change(config, updates)


@router.patch(
    "/api/settings/{category}",
    response_model=SettingsUpdateResponse,
    summary="Update category settings",
    tags=["Settings"],
)
async def update_category_settings(
    category: Category, updates: dict[str, Any], config: OrionConfig = Depends(get_config_dependency)
):
    """The same for one category."""
    with refusals():
        request = SettingsUpdateRequest(**{category: updates})
    return _change(config, request)


# ========== RESET SETTINGS ==========
@router.post(
    "/api/settings/reset",
    response_model=SettingsResetResponse,
    summary="Reset settings to defaults",
    tags=["Settings"],
)
async def reset_settings(
    category: Literal["all", "llm"] | Category = "all", config: OrionConfig = Depends(get_config_dependency)
):
    """
    Forget the saved values of a category, or of all on the settings page.

    "all" leaves the language model alone, since that is chosen on another page. The embedding model and the
    folders are never reset: with others, the documents would seem gone.
    """
    with refusals():
        changed = saved_settings.reset(config, saved_settings.ON_THE_PAGE if category == "all" else [category])
    if changed & _LOADED_ONCE:
        reset_retriever()
    logger.info(f"Settings reset: {category}")

    return SettingsResetResponse(
        status="success",
        message=f"Settings reset to defaults: {category}",
        reset_categories=[category],
        settings=_settings(config),
    )
