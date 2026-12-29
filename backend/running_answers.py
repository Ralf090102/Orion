"""
Which chats are being answered right now.

An answer belongs to its chat, not to the socket or request that asked for it: it goes on when they
are gone, and any socket of the chat can stop it. Used on the event loop only, so it needs no lock.
After a restart no chat is answering.
"""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from src.core.llm import Stop


@dataclass(eq=False)
class RunningAnswer:
    """The time from taking a question until its answer is saved."""

    stop: Stop = field(default_factory=Stop)
    stopped_by: Any = None
    ended: asyncio.Event = field(default_factory=asyncio.Event)


_answers: dict[str, RunningAnswer] = {}  # the latest of each chat


class ChatIsAnsweringError(Exception):
    """A chat takes one question at a time."""

    def __init__(self) -> None:
        super().__init__("This chat is still answering")


def is_answering(session_id: str) -> bool:
    """A stopped answer doesn't count, although it may need a moment to end."""
    answer = _answers.get(session_id)
    return answer is not None and not answer.stop.requested


@asynccontextmanager
async def answering(session_id: str) -> AsyncIterator[RunningAnswer]:
    """Take the next question of this chat, after the stopped answer before it has ended."""
    if is_answering(session_id):
        raise ChatIsAnsweringError()
    before = _answers.get(session_id)
    answer = _answers[session_id] = RunningAnswer()
    try:
        if before:
            await before.ended.wait()
        yield answer
    finally:
        answer.ended.set()
        if _answers.get(session_id) is answer:
            del _answers[session_id]


def stop_answer(session_id: str, stopped_by: Any = None) -> None:
    """End the answer of this chat, if there is one. What was written is saved by the answer itself."""
    if is_answering(session_id):
        _answers[session_id].stopped_by = stopped_by
        _answers[session_id].stop.request()


def stop_all_answers() -> None:
    for session_id in list(_answers):
        stop_answer(session_id)


async def until_free(session_id: str) -> None:
    """Wait for a stopped answer to end. Raises ChatIsAnsweringError if the chat is answering."""
    while answer := _answers.get(session_id):
        if not answer.stop.requested:
            raise ChatIsAnsweringError()
        await answer.ended.wait()
