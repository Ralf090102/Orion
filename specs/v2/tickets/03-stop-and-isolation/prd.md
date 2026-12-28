# 03 Stop stops, and chats don't mix

Two answers at once share one history, because `generate.py:321` writes it into the one `PromptBuilder`. Stop only sets a flag in the page: the server never hears of it, the model goes on, and its words can land in the next answer.

## Spike first
How to end a running Ollama request from another thread, both before the first token and after it: closing the stream, closing the client. Written to `specs/v2/evidence/stop-spike.md` with what Ollama does afterwards.

## Behaviour
1. **History is an argument.** `build_chat_prompt(query, contexts, history)`. `PromptBuilder` keeps no conversation: `conversation_history`, `add_to_history` and `clear_history` are removed. The history holds the messages before the current question.
2. **The question is saved when the answer starts**, not when it ends, once per question. If the answer fails, the question stays, as today.
3. **Messages of the socket.** The server puts the `request_id` of the answer on `token`, `sources`, `metadata`, `done` and `error`. The first message of an answer is `{"type": "started", "request_id": …}`. The page ignores what belongs to another answer than the one it shows.
4. **Stop:** the page sends `{"type": "stop"}`. The server listens while it answers, ends the model's request within 2 seconds, and sends `done` with `"stopped": true`. If the spike shows that a request can't be ended before the first token, Stop takes effect at the first token; the page is free at once either way.
5. **What was written stays.** The part of the answer is saved with `stopped: true` in its metadata and shown with a small "Stopped" under it, also after a reload. If there is no word yet, no answer is saved and the empty bubble goes away. The next question sees the part in its history.
6. **Leaving a chat doesn't stop it.** Another chat, the settings page or a closed socket: the answer is finished and saved. `GET /api/chat/sessions/{id}` returns `"answering": true` meanwhile. Whoever comes back sees the question with "Still answering…"; the page asks every 2 seconds and shows the answer when it is saved. Following it word by word again is left out.
7. **One answer per chat.** A second question to a chat that is answering gets `error` with code 409 and isn't saved. Different chats may answer at once.
8. **Deleting a chat that is answering** stops the answer first; nothing of it is saved after the delete.
9. **An error in the middle of an answer** keeps the part already written, with the error under it.
10. **Voice mode** keeps its behaviour. It uses the same socket and ignores the new fields.

## Edge cases
Stop twice; Stop after the end (no effect, no error); Stop and at once a new question; the app is closed during an answer (the question is there at the next start, without an answer, and "answering" is false).

**May touch:** `src/generation/generate.py`, `prompt_builder.py`, `session_manager.py`, `src/core/llm.py`, `backend/websockets/chat.py`, `backend/api/chat.py`, `backend/models/chat.py`, `frontend/src/routes/conversation/[id]/+page.svelte`, `frontend/src/routes/conversation/[id]/+page.ts`, `frontend/src/lib/utils/websocketChat.ts`, `frontend/src/lib/components/chat/ChatMessage.svelte`, `frontend/src/lib/types/`, `test/`

**Must not touch:** `frontend/src/lib/utils/voiceMode.ts`, `src/retrieval/`
