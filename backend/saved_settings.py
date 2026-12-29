"""
The values of the settings page and of the language model: where they come from, and the file that keeps them.

An environment variable wins over a saved value, which wins over the default. settings.json in the data folder
holds only what differs from the defaults, so that a better default in a later version arrives.
"""

import dataclasses
import json
import logging
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from backend.models.models import UpdateLLMConfigRequest
from backend.models.settings import (
    ChunkingSettingsUpdate,
    EmbeddingSettingsUpdate,
    GenerationSettingsUpdate,
    GPUSettingsUpdate,
    RerankerSettingsUpdate,
    RetrievalSettingsUpdate,
    VectorStoreSettingsUpdate,
)
from src.utilities.config import BaseConfig, ChunkerType, OrionConfig

logger = logging.getLogger(__name__)

Values = dict[str, Any]


class LanguageModelUpdate(UpdateLLMConfigRequest):
    """What /api/models can change."""

    model: str | None = Field(None, min_length=1)


# Each category with its values, and what each value may be on its own. Whether they go together is up to the
# validate() of the config. Paths aren't among them, so they are never saved and never reset.
_CATEGORIES: dict[str, type[BaseModel]] = {
    "embedding": EmbeddingSettingsUpdate,
    "chunking": ChunkingSettingsUpdate,
    "retrieval": RetrievalSettingsUpdate,
    "reranker": RerankerSettingsUpdate,
    "generation": GenerationSettingsUpdate,
    "vectorstore": VectorStoreSettingsUpdate,
    "gpu": GPUSettingsUpdate,
    "llm": LanguageModelUpdate,
}
ON_THE_PAGE = tuple(category for category in _CATEGORIES if category != "llm")

# With another one, nothing in the index can be found any more. Only its variable sets it, for a fresh folder.
_EMBEDDING_MODEL = "embedding.model"

# The other variables are named ORION_<CATEGORY>_<VALUE>
_VARIABLES = {
    "embedding.cache_embeddings": "ORION_EMBEDDING_CACHE",
    "chunking.chunk_size": "ORION_CHUNK_SIZE",
    "chunking.chunk_overlap": "ORION_CHUNK_OVERLAP",
    "chunking.max_chunk_size": "ORION_MAX_CHUNK_SIZE",
    "chunking.min_chunk_size": "ORION_MIN_CHUNK_SIZE",
    "generation.enable_citations": "ORION_GENERATION_CITATIONS",
    "generation.max_history_messages": "ORION_GENERATION_MAX_HISTORY",
    "generation.enable_rag_augmentation": "ORION_GENERATION_RAG_AUGMENTATION",
    "generation.rag_trigger_mode": "ORION_GENERATION_RAG_TRIGGER",
    "generation.max_total_tokens": "ORION_GENERATION_MAX_TOKENS",
    "generation.reserve_tokens_for_response": "ORION_GENERATION_RESERVE_TOKENS",
}


class SettingIsFixedError(Exception):
    """This value can't be changed here."""


_notice: str | None = None  # for the settings page, about the last start
_unread = False  # the file is there, but couldn't be opened at the last start


def load(config: OrionConfig) -> None:
    """Set every value at the start. What can't be used is left out with a line in the log; this never fails."""
    global _notice, _unread
    saved, _notice, _unread = _read_at_the_start()
    for category in saved.keys() - _CATEGORIES.keys():
        logger.warning(f"The saved settings have an unknown part, {category}, which is left out")
    for category in _CATEGORIES:
        from_file, problems = _usable(category, saved.get(category, {}))
        if category == "embedding" and from_file.pop("model", None):
            problems.append(f"{_EMBEDDING_MODEL}: only its environment variable can set it")
        from_variables, more_problems = _usable(category, _variables(category))
        for problem in problems + more_problems:
            logger.warning(f"A setting is left out: {problem}")
        _use(config, category, _resolved(category, from_file, from_variables))


def load_if_unread(config: OrionConfig) -> set[str]:
    """
    Try again if the file couldn't be opened at the start. For the page, before it shows the values.

    Returns:
        The names of those that are different now, such as "retrieval.default_k"
    """
    if not _unread:
        return set()
    before = {category: dataclasses.replace(_section(config, category)) for category in _CATEGORIES}
    load(config)
    return _different(config, before)


def change(config: OrionConfig, changes: dict[str, Values]) -> set[str]:
    """
    Check these values, save them, and only then use them.

    Returns:
        The names of those that are different now, such as "retrieval.default_k"

    Raises:
        SettingIsFixedError: If one of them can't be changed. As after the other errors, nothing has changed.
        ValueError: If they don't go together with the values they have now
        OSError: If they can't be saved
    """
    fixed = locked(config)
    sections = {}
    for category, values in changes.items():
        section = _section(config, category)
        for field, value in values.items():
            if value == getattr(section, field):
                continue
            name = f"{category}.{field}"
            if name in fixed:
                raise SettingIsFixedError(f"{name} is set by the environment variable {variable(name)}.")
            if name == _EMBEDDING_MODEL:
                raise SettingIsFixedError("Changing the embedding model needs a new index.")
        sections[category] = _with(section, values)
    return _save_and_use(config, sections)


def reset(config: OrionConfig, categories: Iterable[str]) -> set[str]:
    """
    Forget the saved values of these categories. Returns and raises as change() does.

    Those that a variable sets keep it.
    """
    sections = {category: _resolved(category, {}, _usable(category, _variables(category))[0]) for category in categories}
    return _save_and_use(config, sections, forget=True)


def locked(config: OrionConfig) -> list[str]:
    """The names of the values that a variable sets, such as "retrieval.default_k"."""
    return [
        f"{category}.{field}"
        for category in _CATEGORIES
        for field, value in _usable(category, _variables(category))[0].items()
        if value == getattr(_section(config, category), field)  # not if it was left out by _resolved()
    ]


def take_notice() -> str | None:
    """What went wrong with the file at the start. Only the first call gets it, so that the page says it once."""
    global _notice
    notice, _notice = _notice, None
    return notice


# ========== THE VALUES ==========
def _section(config: OrionConfig, category: str) -> BaseConfig:
    return config.gpu if category == "gpu" else getattr(config.rag, category)


def _with(section: BaseConfig, values: Values) -> BaseConfig:
    """A copy with these values. Raises ValueError if they don't go together."""
    if "strategy" in values:
        values = {**values, "strategy": ChunkerType(values["strategy"])}
    copy = dataclasses.replace(section, **values)
    copy.validate()
    return copy


def _different(config: OrionConfig, sections: dict[str, BaseConfig]) -> set[str]:
    """The names of the values that aren't as in these sections."""
    return {
        f"{category}.{field}"
        for category, section in sections.items()
        for field in _CATEGORIES[category].model_fields
        if getattr(section, field) != getattr(_section(config, category), field)
    }


def _use(config: OrionConfig, category: str, section: BaseConfig) -> None:
    """In place, because the parts of a running search and of an open chat hold on to these objects."""
    for field in _CATEGORIES[category].model_fields:
        setattr(_section(config, category), field, getattr(section, field))


def _resolved(category: str, saved: Values, variables: Values) -> BaseConfig:
    """The defaults with these values, or without those that don't go together."""
    defaults = type(_section(OrionConfig(), category))()
    for values in ({**saved, **variables}, variables, saved):
        try:
            return _with(defaults, values)
        except ValueError as e:
            logger.warning(f"The settings for {category} don't go together, so some are left out: {e}")
    return defaults


def _usable(category: str, given: Any) -> tuple[Values, list[str]]:
    """Those that can be used, each looked at on its own, and what is wrong with the others."""
    if not isinstance(given, dict):
        return {}, [f"{category} holds no values"]
    model, values, problems = _CATEGORIES[category], {}, []
    for field, value in given.items():
        if field not in model.model_fields or value is None:
            problems.append(f"{category}.{field}: " + ("it has no value" if value is None else "it is unknown"))
            continue
        try:
            values[field] = getattr(model.model_validate({field: value}), field)
        except ValidationError as e:
            problems.append(f"{category}.{field}: {e.errors()[0]['msg']}")
    return values, problems


def variable(name: str) -> str:
    """The environment variable for a value such as "retrieval.default_k"."""
    return _VARIABLES.get(name, "ORION_" + name.replace(".", "_").upper())


def _variables(category: str) -> Values:
    names = {field: variable(f"{category}.{field}") for field in _CATEGORIES[category].model_fields}
    return {field: os.environ[name] for field, name in names.items() if os.environ.get(name)}


# ========== THE FILE ==========
def file() -> Path:
    """Beside the chats and the index. ORION_DATA_DIR is set by the app; without it, this is a checkout."""
    return Path(os.environ.get("ORION_DATA_DIR") or "./data") / "settings.json"


def _read() -> dict[str, Any]:
    """Raises OSError if there is no file, or it can't be opened, and ValueError if it is damaged."""
    content = json.loads(file().read_text(encoding="utf-8-sig"))
    if not isinstance(content, dict):
        raise ValueError("It isn't an object")
    return content


def _read_at_the_start() -> tuple[dict[str, Any], str | None, bool]:
    """The file's content, what the page says if there is something wrong with it, and if it couldn't be opened."""
    path, aside = file(), file().with_name("settings.damaged.json")
    try:
        return _read(), None, False
    except FileNotFoundError:
        return {}, None, False
    except OSError as e:
        logger.error(f"The saved settings can't be opened, so the defaults are used: {e}")
        return {}, f"The saved settings couldn't be opened, so Orion uses the defaults. The file is {path}.", True
    except ValueError as e:
        logger.error(f"The saved settings are damaged, so the defaults are used: {e}")
    try:
        os.replace(path, aside)
    except OSError as e:
        logger.error(f"The damaged settings couldn't be renamed: {e}")
        aside = path
    return {}, f"The saved settings were damaged, so Orion uses the defaults. The old file is {aside}.", False


def _save_and_use(config: OrionConfig, sections: dict[str, BaseConfig], forget: bool = False) -> set[str]:
    """A value that a variable sets keeps what was saved for it, for the day the variable is gone."""
    if _unread:
        raise OSError(
            "they couldn't be opened at the start, and saving now would replace them. "
            "Open the RAG settings again, or restart Orion"
        )
    try:
        before = _read()
    except (FileNotFoundError, ValueError):
        before = {}
    fixed, content = locked(config), {}
    for category, model in _CATEGORIES.items():
        section = sections.get(category, _section(config, category))
        defaults = type(section)()
        values = {} if forget and category in sections else _usable(category, before.get(category, {}))[0]
        values = {field: value for field, value in values.items() if f"{category}.{field}" in fixed}
        for field in model.model_fields:
            value = getattr(section, field)
            if f"{category}.{field}" not in fixed and value != getattr(defaults, field):
                values[field] = value
        if category == "embedding":
            values.pop("model", None)
        if values:
            content[category] = values
    _write(content)

    changed = _different(config, sections)
    for category, section in sections.items():
        _use(config, category, section)
    return changed


def _write(content: dict[str, Values]) -> None:
    """To a second file first, so that a full disk or a crash leaves the old one as it was."""
    path = file()
    new = path.with_name("settings.json.new")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(new, "w", encoding="utf-8") as f:
            json.dump(content, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(new, path)
    except OSError:
        new.unlink(missing_ok=True)
        raise
