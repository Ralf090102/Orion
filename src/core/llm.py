"""
Handles interaction with Ollama LLM models.
"""

import ssl
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import cache
from threading import Lock
from typing import TYPE_CHECKING

import httpx
import ollama

if TYPE_CHECKING:
    pass

OLLAMA_IS_OFF = "Ollama isn't running. Start it and try again."


class OllamaNotReadyError(Exception):
    """No answer is possible, since Ollama is off ("ollama_off") or doesn't have the model ("model_missing")."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _ask_quickly(question: Callable[[ollama.Client], object]) -> None:
    """
    Ask Ollama something small. That takes 0.01 seconds, or 0.8 if it is off.

    Raises:
        OllamaNotReadyError: If it is off
        ollama.ResponseError: If it answers with an error
    """
    client = ollama.Client(verify=_tls_context(), timeout=httpx.Timeout(1.1, connect=0.8))
    try:
        question(client)
    except (httpx.ReadTimeout, ValueError):
        pass  # it is there, but busy, or says something that the library can't read
    except (ConnectionError, httpx.TransportError) as e:
        raise OllamaNotReadyError("ollama_off", OLLAMA_IS_OFF) from e
    finally:
        client._client.close()


def require_model(model: str) -> None:
    """
    Ask Ollama if it is there and has this model. Each time anew.

    Raises:
        OllamaNotReadyError: If not. Any other trouble is left to the answer, which then says what it is.
    """
    try:
        _ask_quickly(lambda client: client.show(model))
    except ollama.ResponseError as e:
        if e.status_code == 404:
            message = f"The model {model} isn't installed. Run: ollama pull {model}"
            raise OllamaNotReadyError("model_missing", message) from e


def check_ollama_connection() -> bool:
    """Ask Ollama if it is there. Each time anew."""
    try:
        _ask_quickly(lambda client: client.list())
    except OllamaNotReadyError:
        return False
    except ollama.ResponseError:
        pass
    return True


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
