"""
Handles interaction with Ollama LLM models.
"""

import ssl
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import cache
from threading import Lock
from typing import TYPE_CHECKING, Optional

import httpx
import ollama

from src.utilities.utils import ensure_config, log_debug, log_error, log_info, log_warning

if TYPE_CHECKING:
    from src.utilities.config import OrionConfig

# Thread-safe cache management
_cache_lock = Lock()
_connection_cache = {"last_check_time": 0, "last_check_result": False, "cache_duration": 90}
_model_existence_cache = {}


def clear_caches():
    """Clear all internal caches."""
    with _cache_lock:
        # Update the existing dictionary instead of creating a new one
        _connection_cache.clear()
        _connection_cache.update({"last_check_time": 0, "last_check_result": False, "cache_duration": 90})
        _model_existence_cache.clear()


def model_exists(model: str, config: Optional["OrionConfig"] = None) -> bool:
    """
    Check if the specified model exists in Ollama.

    Args:
        model: The name of the model to check
        config: Configuration object for logging

    Returns:
        True if the model exists, False otherwise
    """
    config = ensure_config(config)

    with _cache_lock:
        if model in _model_existence_cache:
            result = _model_existence_cache[model]
            log_debug(f"Model '{model}' existence from cache: {result}", config)
            return result

    try:
        ollama.show(model)
        with _cache_lock:
            _model_existence_cache[model] = True
        log_debug(f"Model '{model}' exists in Ollama", config)
        return True
    except Exception as e:
        with _cache_lock:
            _model_existence_cache[model] = False
        log_debug(f"Model '{model}' not found: {e}", config)
        return False


def check_ollama_connection(config: Optional["OrionConfig"] = None) -> bool:
    """
    Check if Ollama service is running and accessible (with caching).

    Args:
        config: Configuration object for logging and caching settings

    Returns:
        True if Ollama is accessible, False otherwise
    """
    config = ensure_config(config)

    now = time.time()

    # Use cached result if recent
    with _cache_lock:
        if now - _connection_cache["last_check_time"] < _connection_cache["cache_duration"]:
            log_debug(f"Using cached connection result: {_connection_cache['last_check_result']}", config)
            return _connection_cache["last_check_result"]

    try:
        ollama.list()
        with _cache_lock:
            _connection_cache["last_check_result"] = True
            _connection_cache["last_check_time"] = now
        log_debug("Ollama connection successful", config)
    except Exception as e:
        with _cache_lock:
            _connection_cache["last_check_result"] = False
            _connection_cache["last_check_time"] = now
        log_error(f"Cannot connect to Ollama: {e}", config=config)
        log_info("Make sure Ollama is running (ollama serve)", config=config)

    return _connection_cache["last_check_result"]


def get_available_models(config: Optional["OrionConfig"] = None) -> list:
    """
    Get list of available Ollama models.

    Args:
        config: Configuration object for logging

    Returns:
        List of available model names
    """
    config = ensure_config(config)

    try:
        models_response = ollama.list()
        log_debug(f"Ollama models response type: {type(models_response)}", config)

        model_names = []

        # Handle ListResponse object
        if hasattr(models_response, "models"):
            models = models_response.models
            log_debug(f"Found {len(models)} models in response", config)

            for model in models:
                name = None
                if hasattr(model, "model"):
                    name = model.model
                elif hasattr(model, "name"):
                    name = model.name
                elif isinstance(model, dict):
                    name = model.get("name") or model.get("model") or model.get("id")

                if name:
                    model_names.append(name)
                    log_debug(f"Found model: {name}", config)
                else:
                    log_debug(f"Unknown model format: {model}", config)

        return model_names
    except Exception as e:
        log_error(f"Failed to get available models: {e}", config=config)
        return []


def check_model_availability(model: str, config: Optional["OrionConfig"] = None) -> bool:
    """
    Check if the specified model is available in Ollama.

    Args:
        model: Model name to check
        config: Configuration object for logging

    Returns:
        True if model is available, False otherwise
    """
    config = ensure_config(config)

    # Check Ollama connection
    if not check_ollama_connection(config):
        return False

    # Check model exists
    if model_exists(model, config):
        return True

    # Model not found
    try:
        available_models = get_available_models(config)
        log_warning(f"Model '{model}' not found. Available: {available_models}", config=config)
        log_info(f"To install: ollama pull {model}", config=config)
    except Exception as e:
        log_error(f"Failed to list available models: {e}", config=config)

    return False


def _validate_response(response: str, config: Optional["OrionConfig"] = None) -> str:
    """Validate and clean response content."""
    config = ensure_config(config)

    if not response or not response.strip():
        log_warning("Empty response generated", config=config)
        return "[Warning: Empty response generated]"

    cleaned = response.strip()

    if len(cleaned) < 3:
        log_warning(f"Very short response: '{cleaned}'", config=config)

    log_debug(f"Response generated: {len(cleaned)} chars, {len(cleaned.split())} words", config)

    return cleaned


def generate_response(
    prompt: str,
    config: Optional["OrionConfig"] = None,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    system_message: str | None = None,
    stream: bool = False,
    on_token=None,
) -> str:
    """
    Generate a response using Ollama LLM.

    Args:
        prompt: The input prompt for the model
        config: Configuration object with LLM settings (uses default if None)
        model: Override model (uses config default if None)
        temperature: Override temperature (uses config default if None)
        max_tokens: Maximum tokens to generate
        system_message: Optional system message
        stream: Whether to stream the response
        on_token: Callback for streaming tokens

    Returns:
        Generated response text or error message
    """
    config = ensure_config(config)

    if not prompt or not prompt.strip():
        log_error("Empty prompt provided", config=config)
        return "[Error: Empty prompt]"

    # Use config defaults
    model = model or config.rag.llm.model
    temperature = temperature if temperature is not None else config.rag.llm.temperature
    system_message = system_message or config.rag.llm.system_prompt

    # Validate model availability
    if not check_model_availability(model, config):
        return f"[Error: Model '{model}' not available]"

    log_debug(f"Generating response with model '{model}' (temp={temperature})", config)

    try:
        # Prepare messages
        messages = []
        if system_message:
            messages.append({"role": "system", "content": system_message})
        messages.append({"role": "user", "content": prompt})

        # Prepare options
        options = {"temperature": temperature}
        if max_tokens:
            options["num_predict"] = max_tokens
        if config.rag.llm.timeout:
            options["timeout"] = config.rag.llm.timeout

        # Generate response
        if stream:
            content = ""
            for chunk in ollama.chat(model=model, messages=messages, options=options, stream=True):
                part = chunk.get("message", {}).get("content", "")
                if part:
                    if on_token:
                        on_token(part)
                    content += part
            result = _validate_response(content, config)
        else:
            response = ollama.chat(model=model, messages=messages, options=options)
            content = response.get("message", {}).get("content", "")
            result = _validate_response(content, config)

        return result

    except ollama.ResponseError as e:
        log_error(f"Ollama API error: {e}", config=config)
        return f"[Error: Ollama API error - {e}]"
    except Exception as e:
        log_error(f"LLM generation failed: {e}", config=config)
        return "[Error: Failed to generate response]"


OLLAMA_IS_OFF = "Ollama isn't running. Start it and try again."


class OllamaNotReadyError(Exception):
    """No answer is possible, since Ollama is off ("ollama_off") or doesn't have the model ("model_missing")."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def require_model(model: str) -> None:
    """
    Ask Ollama if it is there and has this model. Each time anew: 0.01 seconds, or 0.8 if it is off.

    Raises:
        OllamaNotReadyError: If not. Any other trouble is left to the answer, which then says what it is.
    """
    client = ollama.Client(verify=_tls_context(), timeout=httpx.Timeout(1.1, connect=0.8))
    try:
        client.show(model)
    except (httpx.ReadTimeout, ValueError):
        pass  # it is there, but busy, or says something that the library can't read
    except (ConnectionError, httpx.TransportError) as e:
        raise OllamaNotReadyError("ollama_off", OLLAMA_IS_OFF) from e
    except ollama.ResponseError as e:
        if e.status_code == 404:
            message = f"The model {model} isn't installed. Run: ollama pull {model}"
            raise OllamaNotReadyError("model_missing", message) from e
    finally:
        client._client.close()


class AnswerStoppedError(Exception):
    """The answer was stopped before it was complete."""


class Stop:
    """Lets one thread end the answer that another thread is waiting for."""

    def __init__(self) -> None:
        self.requested = False
        self._client: ollama.Client | None = None
        self._lock = Lock()

    def request(self) -> None:
        """End the answer, now or as soon as it asks Ollama. Calling this twice is fine."""
        with self._lock:
            self.requested = True
            if self._client:
                # The only way that works from another thread, also before the first word: see
                # specs/v2/evidence/stop-spike.md. The library has no public close().
                self._client._client.close()

    @contextmanager
    def client(self) -> Iterator[ollama.Client]:
        """A client for one request, which request() closes."""
        client = ollama.Client(verify=_tls_context())
        with self._lock:
            if self.requested:
                raise AnswerStoppedError()
            self._client = client
        try:
            yield client
        finally:
            with self._lock:
                self._client = None
                client._client.close()


@cache
def _tls_context() -> ssl.SSLContext:
    """Every new client would spend 0.2 seconds on one of its own."""
    return httpx.create_ssl_context()


class OllamaClient:
    """
    Client wrapper for Ollama LLM interactions.

    Provides a consistent interface for generating responses using Ollama models.
    """

    def __init__(self, base_url: str | None = None, timeout: int | None = None):
        """
        Initialize the Ollama client.

        Args:
            base_url: Base URL for Ollama service (currently unused, kept for compatibility)
            timeout: Request timeout in seconds
        """
        self.base_url = base_url
        self.timeout = timeout

    def generate(
        self,
        messages: list[dict[str, str]],
        model: str,
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_tokens: int | None = None,
        stream: bool = False,
        on_token: Callable[[str], None] | None = None,
        stop: Stop | None = None,
    ) -> dict:
        """
        Generate a response using the Ollama API.

        Args:
            messages: List of message dicts with 'role' and 'content' keys
            model: Model name to use
            temperature: Sampling temperature (0.0 to 1.0)
            top_p: Nucleus sampling parameter
            max_tokens: Maximum tokens to generate
            stream: Whether to stream the response
            on_token: Optional callback function for streaming tokens
            stop: Ends the request from another thread

        Returns:
            Dict with 'message' key containing response with 'content' key

        Raises:
            AnswerStoppedError: If it was stopped. No word is passed on after that.
            Exception: If generation fails
        """
        stop = stop or Stop()
        try:
            # Prepare options
            options = {
                "temperature": temperature,
                "top_p": top_p,
            }

            if max_tokens:
                options["num_predict"] = max_tokens

            if self.timeout:
                options["timeout"] = self.timeout

            with stop.client() as client:
                response = client.chat(model=model, messages=messages, options=options, stream=stream)
                if stream:
                    full_content = ""
                    for chunk in response:
                        if stop.requested:
                            break
                        token = chunk["message"]["content"]
                        full_content += token
                        if on_token:
                            on_token(token)
                    # Same format as without streaming
                    response = {"message": {"content": full_content}}

            if stop.requested:
                raise AnswerStoppedError()
            return response

        except AnswerStoppedError:
            raise
        except Exception as e:
            if stop.requested:  # the closed connection
                raise AnswerStoppedError() from e
            if isinstance(e, ollama.ResponseError):
                raise Exception(f"Ollama API error: {e}")
            if isinstance(e, (ConnectionError, httpx.ConnectError)):  # the second while streaming
                raise Exception(OLLAMA_IS_OFF) from e
            if isinstance(e, httpx.TransportError):
                raise Exception("Ollama stopped before the answer was complete") from e
            raise Exception(f"LLM generation failed: {e}")
