"""
WebSocket Chat Handler

Real-time bidirectional chat via WebSocket with robust token streaming.
Compatible with HuggingFace chat-ui and other WebSocket clients.
"""

import asyncio
import json
import logging
import time
from collections.abc import Coroutine
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect

from backend.models.chat import WebSocketMessage
from backend.running_answers import ChatIsAnsweringError, answering, stop_answer
from backend.streaming_queue import ThreadSafeEventQueue
from src.core.llm import OllamaNotReadyError, require_model
from src.generation.generate import AnswerGenerator, GenerationResult
from src.generation.session_manager import SessionManager
from src.utilities.config import OrionConfig
from src.utilities.request_context import new_request_id

logger = logging.getLogger(__name__)

_running: set[asyncio.Task] = set()  # asyncio itself doesn't keep a task alive
_making_title: set[str] = set()


class ChatWebSocketHandler:
    """Handler for WebSocket chat connections."""

    def __init__(
        self,
        websocket: WebSocket,
        session_id: str,
        session_manager: SessionManager,
        generator: AnswerGenerator,
        config: OrionConfig,
    ):
        """
        Initialize WebSocket handler.

        Args:
            websocket: WebSocket connection
            session_id: Chat session identifier
            session_manager: Session manager instance
            generator: Answer generator instance
            config: Configuration instance
        """
        self.websocket = websocket
        self.session_id = session_id
        self.session_manager = session_manager
        self.generator = generator
        self.config = config
        self.connected = False

    def _start(self, work: Coroutine[Any, Any, None]) -> None:
        """Run this beside the message loop. It goes on when the socket closes."""
        task = asyncio.create_task(work)
        _running.add(task)
        task.add_done_callback(_running.discard)

    async def connect(self) -> bool:
        """
        Accept WebSocket connection and verify session.

        Returns:
            True if connection successful, False otherwise
        """
        try:
            await self.websocket.accept()
            self.connected = True

            # Verify session exists
            session = self.session_manager.get_session(self.session_id)
            if not session:
                logger.warning(f"Session not found: {self.session_id}")
                await self.send_error(
                    f"Session not found: {self.session_id}",
                    code=404,
                )
                return False

            logger.info(f"WebSocket connected for session: {self.session_id}")

            # Send connection success
            await self.send_message(
                message_type="connected",
                data={
                    "session_id": self.session_id,
                    "message": "WebSocket connection established",
                },
            )

            return True

        except Exception as e:
            logger.error(f"WebSocket connection failed: {e}", exc_info=True)
            self.connected = False
            return False

    async def disconnect(self):
        """Close WebSocket connection and cleanup resources."""
        if self.connected:
            try:
                await self.websocket.close()
                logger.info(f"WebSocket disconnected for session: {self.session_id}")
            except Exception as e:
                logger.error(f"Error closing WebSocket: {e}")
            finally:
                self.connected = False

    async def send_message(
        self,
        message_type: str,
        content: str | None = None,
        data: dict[str, Any] | None = None,
        request_id: str | None = None,
    ):
        """
        Send a message to the client, if it is still there.

        Args:
            message_type: Message type (started, token, sources, metadata, done, error)
            content: Message content (optional)
            data: Additional data payload (optional)
            request_id: The answer this belongs to (optional)
        """
        if not self.connected:
            return
        try:
            message = WebSocketMessage(
                type=message_type,
                content=content,
                data=data or {},
                request_id=request_id,
            )
            await self.websocket.send_text(message.model_dump_json())
        except Exception as e:
            self.connected = False
            logger.info(f"Client of session {self.session_id} is gone: {e!r}")

    async def send_error(self, error_message: str, code: int | str = 500, request_id: str | None = None):
        """
        Send an error message to the client.

        Args:
            error_message: Error description
            code: Error code
            request_id: The answer this belongs to (optional)
        """
        await self.send_message(
            message_type="error",
            content=error_message,
            data={"code": code},
            request_id=request_id,
        )

    async def _maybe_generate_title(self, first_message: str):
        """
        Generate a session title if this is the first user message.

        Args:
            first_message: The user's first message
        """
        if self.session_id in _making_title:
            return
        _making_title.add(self.session_id)
        try:
            # Reload session from database to get latest messages
            session = self.session_manager.get_session(self.session_id, reload_from_db=True)
            if not session:
                return

            # Only generate if no title or title is default "New Chat" -- this
            # is the sole idempotency guard now (see below for why).
            if self._has_title():
                logger.debug(f"Session {self.session_id} already has a title")
                return

            # Used to also require message_count == 2 exactly (the first
            # exchange). That broke as soon as *any* earlier attempt in the
            # session had already added messages -- e.g. a failed generation
            # (generate_chat_response()'s except block now persists the
            # user's message and an error response too, so a real memory-
            # pressure failure followed by a successful retry leaves 4
            # messages, never 2 again) -- so the session stayed "New Chat"
            # forever even after a later reply succeeded. The existing_title
            # check above is already sufficient idempotency (generate once,
            # whenever no real title exists yet); message_count added
            # nothing but fragility.
            first_user_message = next(
                (m.get("content") for m in session.messages if m.get("role") == "user"),
                first_message,
            )

            logger.info(f"Auto-generating title for session {self.session_id}")

            # Use LLM to generate a concise title
            title_prompt = f"""Generate a very short, concise title (maximum 6 words) for a conversation that starts with this message:

"{first_user_message}"

Reply with ONLY the title, nothing else. No quotes, no explanations."""

            messages = [{"role": "user", "content": title_prompt}]

            # Generate title using LLM (non-streaming). Same blocking-call
            # concern as the main response generation above — offload it.
            from src.core.llm import OllamaClient

            llm = OllamaClient(timeout=10)

            response = await asyncio.to_thread(
                llm.generate,
                messages=messages,
                model=self.config.rag.llm.model,
                temperature=0.7,
                top_p=0.9,
                max_tokens=20,  # Keep it short
                stream=False,
            )

            generated_title = response.get("message", {}).get("content", "").strip()

            # Clean up the title (remove quotes if present)
            generated_title = generated_title.strip("\"'").strip()

            # Limit length
            if len(generated_title) > 60:
                generated_title = generated_title[:57] + "..."

            # The chat went on meanwhile, and the user may have named it
            if generated_title and generated_title != first_user_message and not self._has_title():
                # Update session metadata with generated title
                self.session_manager.update_session_metadata(self.session_id, {"title": generated_title})

                logger.info(f"Generated title for session {self.session_id}: '{generated_title}'")

                # Optionally send title update to client
                await self.send_message(message_type="title", content=generated_title, data={"session_id": self.session_id})

        except Exception as e:
            logger.warning(f"Failed to generate title for session {self.session_id}: {e}")
            # Don't fail the entire request if title generation fails
        finally:
            _making_title.discard(self.session_id)

    def _has_title(self) -> bool:
        session = self.session_manager.get_session(self.session_id)
        return session is None or session.metadata.get("title", "New Chat") not in ("", "New Chat")

    async def handle_user_message(self, message: str, options: dict[str, Any] | None = None):
        """
        Answer a user message, and send the answer word by word while the socket is open.

        Args:
            message: User message content
            options: Optional settings (rag_mode, include_sources, temperature, files, voice_mode, disable_rag, etc.)
        """
        # Minted here (event-loop context), not inside generate_chat_response():
        # asyncio.to_thread() copies the current contextvars.Context into the
        # worker thread, so the log lines of the answer are tagged with it too.
        # See src/utilities/request_context.py.
        request_id = new_request_id()
        try:
            async with answering(self.session_id) as answer:
                await asyncio.to_thread(require_model, self.config.rag.llm.model)
                await self.send_message("started", request_id=request_id)
                start_time = time.time()
                rag_mode, question = await self._read_question(message, options or {})
                result = await self._generate(request_id, rag_mode=rag_mode, stop=answer.stop, **question)

            # The answer is saved, and the chat takes the next question, from here on.

            # Send sources if available
            if question["include_sources"] and result.rag_triggered and result.sources:
                sources = [
                    {
                        "index": i + 1,
                        "citation": src.get("citation", ""),
                        "content": src.get("text", ""),
                        "score": src.get("score", 0.0),
                        "title": src.get("title"),
                        "source_file": src.get("source_file"),
                        "page": src.get("page"),
                    }
                    for i, src in enumerate(result.sources)
                ]
                await self.send_message("sources", data={"sources": sources}, request_id=request_id)

            processing_time = time.time() - start_time
            await self.send_message(
                "metadata",
                data={
                    "request_id": request_id,
                    "rag_triggered": result.rag_triggered,
                    "query_type": getattr(result, "query_type", "conversational"),
                    "model": self.config.rag.llm.model,
                    "rag_mode": rag_mode,
                    "processing_time": processing_time,
                    **{key: result.metadata.get(key) for key in ("grounding", "grounded", "reranked")},
                },
                request_id=request_id,
            )
            if result.metadata.get("error"):
                # Failures of the model are saved with the answer instead of raised
                await self.send_error(result.metadata["error"], request_id=request_id)
                return

            stopped = result.metadata.get("stopped", False)
            done = {"session_id": self.session_id, "processing_time": processing_time, "stopped": stopped}
            await self.send_message("done", data=done, request_id=request_id)
            if answer.stopped_by not in (None, self):
                await answer.stopped_by.send_message("done", data=done, request_id=request_id)
            logger.info(
                f"WebSocket message processed: {len(result.answer)} chars, "
                f"RAG={result.rag_triggered}, {processing_time:.3f}s"
            )

            # Beside the loop: a slow title doesn't hold up the next question
            if not stopped:
                self._start(self._maybe_generate_title(message))

        except ChatIsAnsweringError as e:
            await self.send_error(str(e), code=409)
        except OllamaNotReadyError as e:
            await self.send_error(str(e), code=e.code)
        except Exception as e:
            logger.error(f"Failed to process message: {e}", exc_info=True)
            await self.send_error(f"Failed to process message: {str(e)}", request_id=request_id)

    async def _read_question(self, message: str, options: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        """The search mode, and the arguments of generate_chat_response() that come from the client."""
        voice_mode = options.get("voice_mode", False)
        # Voice mode can skip the search, for faster responses
        if voice_mode and options.get("disable_rag", False):
            rag_mode = "never"
        else:
            rag_mode = options.get("rag_mode") or self.config.rag.generation.rag_trigger_mode

        files = options.get("files", [])
        attachment = False
        if files:
            from src.utilities.file_parser import parse_multiple_files

            logger.info(f"Processing {len(files)} uploaded file(s)")
            try:
                file_context, parsed = await asyncio.to_thread(
                    parse_multiple_files, files, config=self.config, max_per_file=5000  # Limit chars per file
                )
            except Exception as e:
                raise ValueError(f"the uploaded files can't be read: {e}") from e
            if file_context:
                message = f"{file_context}\n\n**User Question:**\n{message}"
            attachment = any(file.get("text_length") for file in parsed)

        question = {
            "message": message,
            "include_sources": options.get("include_sources", False),
            "voice_mode": voice_mode,
            "attachment": attachment,
        }
        if options.get("temperature") is not None:
            question["temperature"] = options["temperature"]
        logger.info(
            f"Processing message in session {self.session_id}: '{message[:50]}...' "
            f"(rag_mode={rag_mode}, sources={question['include_sources']}, files={len(files)})"
        )
        return rag_mode, question

    async def _generate(self, request_id: str, **question) -> GenerationResult:
        """
        Generate the answer in a worker thread and send its words in order.

        generate_chat_response() blocks for the whole answer, so on the event loop it would hold up
        every other request, /health included. It saves the question and the answer itself.
        """
        words: ThreadSafeEventQueue[str] = ThreadSafeEventQueue()
        words.bind_loop(asyncio.get_running_loop())

        async def generate() -> GenerationResult:
            try:
                return await asyncio.to_thread(
                    self.generator.generate_chat_response,
                    session_id=self.session_id,
                    session_manager=self.session_manager,
                    on_token=words.put_threadsafe,
                    request_id=request_id,
                    stream=True,
                    **question,
                )
            finally:
                words.close()

        answer = asyncio.create_task(generate())
        while (word := await words.get()) is not None:
            await self.send_message("token", word, request_id=request_id)
        return await answer

    async def handle_ping(self):
        """Handle ping message (keepalive)."""
        await self.send_message(message_type="pong")

    async def listen(self):
        """
        Main message loop - listen for incoming messages and handle them.

        Runs until the connection is closed or an error occurs.
        """
        try:
            while self.connected:
                # Receive message from client
                raw_message = await self.websocket.receive_text()

                # Parse message
                try:
                    data = json.loads(raw_message)
                    message_type = data.get("type", "message")
                    content = data.get("content")
                    options = data.get("data", {})

                    # Handle different message types
                    if message_type == "message":
                        if not content:
                            await self.send_error("Message content is required", code=400)
                            continue

                        self._start(self.handle_user_message(content, options))
                        await asyncio.sleep(0)  # it takes the chat now, so that a stop right behind it finds it

                    elif message_type == "stop":
                        stop_answer(self.session_id, stopped_by=self)

                    elif message_type == "ping":
                        await self.handle_ping()

                    else:
                        logger.warning(f"Unknown message type: {message_type}")
                        await self.send_error(f"Unknown message type: {message_type}", code=400)

                except json.JSONDecodeError:
                    logger.error(f"Invalid JSON received: {raw_message}")
                    await self.send_error("Invalid JSON format", code=400)

        except WebSocketDisconnect:
            logger.info(f"Client disconnected from session: {self.session_id}")
            self.connected = False

        except Exception as e:
            logger.error(f"WebSocket error in session {self.session_id}: {e}", exc_info=True)
            await self.send_error(f"WebSocket error: {str(e)}")
            self.connected = False

        finally:
            await self.disconnect()


async def chat_websocket_endpoint(
    websocket: WebSocket,
    session_id: str,
    session_manager: SessionManager,
    generator: AnswerGenerator,
    config: OrionConfig,
):
    """
    WebSocket endpoint for real-time chat.

    Compatible with HuggingFace chat-ui and standard WebSocket clients.

    Args:
        websocket: WebSocket connection
        session_id: Chat session identifier
        session_manager: Session manager instance
        generator: Answer generator instance
        config: Configuration instance

    Message format (client → server):
        {
            "type": "message",
            "content": "What is machine learning?",
            "data": {
                "rag_mode": "auto",
                "include_sources": true,
                "temperature": 0.7
            }
        }
        {"type": "stop"}              # ends the chat's answer, whichever socket asked for it

    Message format (server → client):
        {
            "type": "token",         # "started" first, then "sources", "metadata", "done" or "error"
            "content": "Machine",     # token content (for type="token")
            "data": {...},            # additional data
            "request_id": "..."       # the answer it belongs to; the title and a refusal have none
        }

    A refused question isn't saved. The error's data.code is 409 while the chat is still answering,
    "ollama_off" or "model_missing".

    An answer goes on, and is saved, when the socket closes. A chat takes one question at a time, and
    is free as soon as its answer is stopped. "done" has data.stopped, and also goes to the socket
    that stopped the answer. Nothing follows "error".
    """
    handler = ChatWebSocketHandler(
        websocket=websocket,
        session_id=session_id,
        session_manager=session_manager,
        generator=generator,
        config=config,
    )

    # Connect and verify session
    if not await handler.connect():
        return

    # Start message loop
    await handler.listen()
