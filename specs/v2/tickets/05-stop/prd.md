# 05 Stop stops

Stop only sets a flag in the page (`conversation/[id]/+page.svelte:338`): the server never hears of it, the model goes on, and its words can land in the next answer.

## Spike first
How to end a running Ollama request from another thread, before the first token and after it: closing the stream, closing the client. Written to `specs/v2/evidence/stop-spike.md`, with what Ollama does afterwards.

## Behaviour
1. **Stop:** the page sends `{"type": "stop"}`. It ends the answer of the chat, from whichever socket it comes. The server ends the model's request within 2 seconds and sends `done` with `"stopped": true`. If the spike shows that a request can't be ended before the first token, Ollama is freed at the first token; the rest of this ticket holds either way.
2. **The page is free at once.** From the moment Stop arrives, the chat no longer counts as answering. A question that comes while the stopped request is still ending waits for it and isn't refused. No title is made for a stopped first answer; the next answer makes it.
3. **What was written stays.** The part is saved with `stopped: true` in its metadata and shown with a small "Stopped" under it, also after a reload. Without a word, no answer is saved and the empty bubble goes away. The next question sees the part in its history.
4. **The page shows only what belongs to its answer:** a message with another `request_id` is ignored.
5. **Leaving and coming back:** leaving sends no Stop. While `answering` is true the page shows the question with "Still answering…", the box is blocked and Stop is there. It asks every 2 seconds and shows the answer when it is saved.
6. **A refused question** (409) goes back into the box, and its bubbles go away.
7. **Errors:** the part already written stays, with the error under it, also after a reload. The error is in the answer's metadata, not in its text, and isn't part of the history. Without a word the saved text is empty, and the API's model of a message allows that. `done` doesn't follow `error`. Answers from before v2 with the error as text stay as they are.
8. **Voice mode** ends its turn on `error` as it does on `done`; today it would ignore everything said after one.
9. **Retry and Edit** remove the last question and everything after it, never a fixed two messages, since a question can now stand without an answer. Both are blocked while the chat is answering.
10. **Deleting a chat that is answering** stops the answer first; nothing of it is saved after the delete.

## Edge cases
Stop twice; Stop after the end (no effect, no error); Stop and at once a new question; Stop, then Retry.

**May touch:** `src/generation/generate.py`, `prompt_builder.py`, `session_manager.py`, `src/core/llm.py`, `backend/websockets/chat.py`, `backend/api/chat.py`, `backend/models/chat.py`, `frontend/src/routes/conversation/[id]/+page.svelte`, `frontend/src/routes/conversation/[id]/+page.ts`, `frontend/src/lib/utils/websocketChat.ts`, `frontend/src/lib/components/chat/`, `frontend/src/lib/types/`, `specs/v2/evidence/`, `test/`

**Must not touch:** `frontend/src/lib/utils/voiceMode.ts`, `src/retrieval/`
