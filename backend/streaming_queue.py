"""
Thread-safe event relay for the worker-thread -> asyncio-event-loop handoff.

backend/websockets/chat.py and backend/api/rag.py both offload a blocking LLM
call to a worker thread via asyncio.to_thread, and marshal its tokens (in
rag.py's case, sources too) back to the event loop that owns the request, via
loop.call_soon_threadsafe + asyncio.Queue + a None sentinel meaning "done".
ThreadSafeEventQueue is the shared seam, one queue per answer.
"""

import asyncio
import logging

logger = logging.getLogger(__name__)


class ThreadSafeEventQueue[T]:
    """Relays events pushed from a worker thread to the asyncio event loop
    that owns this queue, via loop.call_soon_threadsafe. A None item is the
    sentinel meaning "no more events"."""

    def __init__(self) -> None:
        self._queue: asyncio.Queue[T | None] = asyncio.Queue()
        self._loop: asyncio.AbstractEventLoop | None = None

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """Call once, from the event-loop thread, before any worker thread
        pushes to this queue (typically right after
        asyncio.get_running_loop())."""
        self._loop = loop

    def put_threadsafe(self, item: T) -> None:
        """Push an item from a worker thread. Safe to call from any thread
        once bind_loop() has registered the owning loop."""
        if self._loop is None:
            logger.error("ThreadSafeEventQueue.put_threadsafe: no event loop registered, dropping item")
            return
        self._loop.call_soon_threadsafe(self._queue.put_nowait, item)

    def close(self) -> None:
        """Push the completion sentinel directly. Call from the event-loop
        thread -- no thread hop needed when the caller is already there."""
        self._queue.put_nowait(None)

    def close_threadsafe(self) -> None:
        """Push the completion sentinel from a worker thread."""
        self.put_threadsafe(None)  # type: ignore[arg-type]

    def empty(self) -> bool:
        return self._queue.empty()

    async def get(self, timeout: float | None = None) -> T | None:
        """Await the next item (None = the completion sentinel).

        Pass `timeout` to poll a liveness condition between waits (raises
        asyncio.TimeoutError on expiry, same as asyncio.wait_for).
        Omit it for a plain blocking wait.
        """
        if timeout is None:
            return await self._queue.get()
        return await asyncio.wait_for(self._queue.get(), timeout=timeout)
