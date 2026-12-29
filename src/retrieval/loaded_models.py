"""
The search models of this process. Whoever needs one gets the same copy: search, chat, ingestion, the watcher.
"""

import os
import threading
import time
from pathlib import Path
from typing import Any

from src.utilities.utils import log_info

# One lock for both kinds: two models that load at the same time fail with "Cannot copy out of meta tensor".
# Several threads can use a loaded one.
_lock = threading.Lock()
_models: dict[str, tuple[tuple[str, str], Any]] = {}  # kind: ((name, device), model)


def shared_model(kind: str, name: str, device: str, needs: tuple[str, ...] = (), **options) -> Any:
    """
    Get a model, and load it if it isn't loaded yet. One of each kind is kept.

    Args:
        kind: A class of sentence_transformers, which is imported here because that takes seconds
        name: Its name on huggingface.co, or a folder
        device: "cpu" or "cuda"
        needs: Files without which it would load all the same, and give wrong results
        options: More arguments for the class

    Raises:
        RuntimeError: If the model isn't on this computer and huggingface.co can't be reached
    """
    with _lock:
        if kind not in _models or _models[kind][0] != (name, device):
            start = time.time()
            log_info(f"Loading {name} on {device}...")
            _models[kind] = ((name, device), _load(kind, name, needs, {"device": device, **options}))
            log_info(f"Loaded {name} in {time.time() - start:.1f} s")
        return _models[kind][1]


def _load(kind: str, name: str, needs: tuple[str, ...], options: dict[str, Any]) -> Any:
    """From the disk, without a request to huggingface.co. A model that isn't there, or not all of it, is downloaded."""
    import sentence_transformers

    model = getattr(sentence_transformers, kind)
    if _is_complete(name, needs):
        try:
            return model(name, local_files_only=True, **options)
        except Exception as e:  # what is raised depends on the file that is missing
            log_info(f"{name} can't be loaded from the disk: {e}")
    _check_connection(name)
    return model(name, **options)


def _is_complete(name: str, needs: tuple[str, ...]) -> bool:
    from huggingface_hub import try_to_load_from_cache

    if Path(name).exists():
        return True
    repo, cache = name if "/" in name else f"sentence-transformers/{name}", os.getenv("SENTENCE_TRANSFORMERS_HOME")
    # None: neither there nor known not to exist
    return all(try_to_load_from_cache(repo, file, cache_dir=cache) is not None for file in needs)


def _check_connection(name: str) -> None:
    """Without the internet, the download itself fails only after a minute of retries."""
    import httpx
    import huggingface_hub
    import requests

    # Version 0 of huggingface_hub asks with requests, version 1 with httpx
    no_connection = (ConnectionError, requests.exceptions.ConnectionError, requests.exceptions.Timeout, httpx.TransportError)
    try:
        huggingface_hub.model_info(name, timeout=10)
    except no_connection as e:
        raise RuntimeError(
            f"The model {name} isn't on this computer yet, and huggingface.co can't be reached. "
            "The first start of Orion needs the internet to download it."
        ) from e
    except Exception:  # there is a connection, so the download tells what is wrong
        pass
