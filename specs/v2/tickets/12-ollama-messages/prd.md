# 12 Clear messages about Ollama

4 of 21 answers in the user's log failed, after 2 to 52 seconds, because Ollama wasn't running. Nothing says so beforehand.

## Behaviour
1. **`GET /api/ready`** answers within 2 seconds: `models` (`loading`, `ready`, `failed`), `ollama` (`running`, `off`), `model` (`installed`, `missing`) and the model's name. It asks Ollama each time and doesn't use the helpers in `llm.py`, which keep their answer for a while.
2. **Before each answer** the server checks the same. If Ollama is off or the model is missing, the socket gets `error` with the code `ollama_off` or `model_missing`, and nothing is saved. `/message`, `/api/ask` and `/api/ask/stream` answer 503 with the same code.
3. **Nothing is lost:** the question and its attached files go back into the box. The home page asks `/api/ready` before it creates a chat, so no empty chat stays behind.
4. **The page shows:**
   - off: "Ollama isn't running. Start it and try again.", with "Try again", which sends what is in the box
   - missing: "The model mistral:latest isn't installed. Run: ollama pull mistral:latest", with a copy button
   - models loading: "Getting ready…" above the box; a question can be sent and waits
   - models failed: the reason, and the button that opens the logs
   - a message goes away by itself within 10 seconds of its cause
5. **Ollama stops during an answer:** as in ticket 05, rule 7.
6. **Voice mode** says the same message as text and is ready for the next question.

## Non-goals
Starting Ollama or downloading a model from Orion.

**May touch:** `backend/api/health.py`, `backend/api/rag.py`, `backend/api/chat.py`, `backend/websockets/chat.py`, `backend/dependencies.py`, `src/generation/generate.py`, `src/core/llm.py`, `frontend/src/routes/+layout.svelte`, `frontend/src/routes/+page.svelte`, `frontend/src/routes/conversation/[id]/+page.svelte`, `frontend/src/lib/components/chat/`, `frontend/src/lib/utils/websocketChat.ts`, `frontend/src/lib/stores/`, `test/`

**Must not touch:** `src/retrieval/`, `src/core/ingest.py`, `frontend/src/lib/utils/voiceMode.ts`
