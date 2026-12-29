# 04 Chats don't mix

Two answers at once share one history, because `generate.py:321` writes it into the one `PromptBuilder`. The search mode of a request is written into the shared settings for a moment (`generate.py:329-334`), so one chat can change it for another. An answer lives and ends with the socket that asked for it.

This ticket is the server's part; the page changes in ticket 05.

## Behaviour
1. **History is an argument:** `build_chat_prompt(query, contexts, history)`. `PromptBuilder` keeps no conversation: `conversation_history`, `add_to_history` and `clear_history` are removed. `run.py chat` keeps its own list and passes it on.
2. **The search mode is an argument** of `should_retrieve_rag`. A request never writes to the settings.
3. **The question is saved when the answer starts**, once. The history is what was there before it.
4. **An answer belongs to its chat, not to a socket.** If the socket closes, the answer is finished and saved. `GET /api/chat/sessions/{id}` returns `"answering": true` meanwhile. After a restart of the API it is false.
5. **The server listens while it answers.** Everything it sends for an answer (`token`, `sources`, `metadata`, `done`, `error`) carries that answer's `request_id`, and `{"type": "started", "request_id": …}` comes first.
6. **One answer per chat.** A second question to a chat that is answering gets `error` with code 409 and isn't saved. Different chats may answer at once.
7. **The title** is made beside the loop. It doesn't count as answering and doesn't hold up the next question.
8. **Asking without the socket:** `POST …/sessions/{id}/message` follows the same rules, for tests from outside. `POST …/sessions/{id}/stream` is removed: the page doesn't use it, and the socket does the same. `/message`, `/api/ask`, `/api/ask/stream` and `/api/query` do their work outside the event loop.
9. **Voice mode** keeps its behaviour. It uses the same socket and ignores the new fields.

**May touch:** `src/generation/generate.py`, `prompt_builder.py`, `session_manager.py`, `backend/websockets/chat.py`, `backend/api/chat.py`, `backend/api/rag.py`, `backend/models/chat.py`, `run.py`, `test/`

**Must not touch:** `frontend/`, `src/retrieval/`, `src/core/`
