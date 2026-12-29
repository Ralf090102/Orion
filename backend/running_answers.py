"""
Which chats are being answered right now.

An answer belongs to its chat, not to the socket or request that asked for it: it goes on when they
are gone. Used on the event loop only, so it needs no lock. After a restart no chat is answering.
"""

from collections.abc import Iterator
from contextlib import contextmanager

_answering: set[str] = set()


class ChatIsAnsweringError(Exception):
    """A chat takes one question at a time."""

    def __init__(self) -> None:
        super().__init__("This chat is still answering")


def is_answering(session_id: str) -> bool:
    return session_id in _answering


@contextmanager
def answering(session_id: str) -> Iterator[None]:
    """The time from taking a question until its answer is saved."""
    if session_id in _answering:
        raise ChatIsAnsweringError()
    _answering.add(session_id)
    try:
        yield
    finally:
        _answering.discard(session_id)
