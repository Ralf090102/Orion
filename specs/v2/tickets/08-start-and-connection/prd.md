# 08 Start and connection

The API listens on every network address without a login, and any website open in the browser can change its settings. The warm-up loads another copy of the models than chat uses, so the first question waited 17 and 50 seconds in the user's log. 4 of 21 answers there failed because Ollama wasn't running.

## Behaviour
1. **This PC only:** the API listens on `127.0.0.1:8000`. `ORION_HOST` and `ORION_PORT` change that, for tests.
2. **Other websites are refused:** a request that isn't `GET`, `HEAD` or `OPTIONS`, or a socket, whose `Origin` isn't Orion's page (the Tauri addresses and the development server) gets 403. Without an `Origin` (command line, Lyra, Libra) it passes. A `Host` header other than `localhost`, `127.0.0.1` or `ORION_HOST` gets 400.
3. **One set of models:** the answer generator uses the shared retriever and doesn't build its own. Resetting one resets the other.
4. **The warm-up** after the start loads the embedding model and the reranker of that retriever. A question that comes earlier waits for it and doesn't load a second copy.
5. **No internet needed:** models on the disk load without any request to huggingface.co. Only a missing model is downloaded; if that fails, the message says that the first start needs the internet.
6. **`GET /api/ready`** answers within 2 seconds: `models` (`loading`, `ready`, `failed`), `ollama` (`running`, `off`), `model` (`installed`, `missing`) and the model's name.
7. **Before each answer** the server checks Ollama. If it is off or the model is missing, the socket gets `error` with the code `ollama_off` or `model_missing`, nothing is saved, and the question goes back into the box. `/api/ask` answers 503 with the same code.
8. **The page:**
   - off: "Ollama isn't running. Start it and try again." with "Try again", which sends the question in the box
   - missing: "The model mistral:latest isn't installed. Run: ollama pull mistral:latest", with a copy button
   - the models are loading: "Getting ready…" above the box; a question can be sent and waits
   - the banner goes away by itself within 10 seconds of the cause
9. **Port 8000 is taken:** the API ends with exit code 3 and one clear line in the log. The window shows "Port 8000 is used by another program" and doesn't connect to that program.
10. **Ollama stops during an answer:** as in ticket 03, rule 9.
11. The log line "CORS SMOKE TEST" for each request is removed.

## Non-goals
Starting Ollama. A login. Another port for the installed app.

**May touch:** `backend/app.py`, `backend/dependencies.py`, `backend/api/health.py`, `backend/api/rag.py`, `backend/websockets/chat.py`, `src/generation/generate.py`, `src/core/llm.py`, `src/retrieval/embeddings.py`, `src/retrieval/reranker.py`, `src/retrieval/retriever.py`, `frontend/src/routes/+layout.svelte`, `frontend/src/routes/+page.svelte`, `frontend/src/routes/conversation/[id]/+page.svelte`, `frontend/src/lib/components/chat/`, `frontend/src/lib/utils/websocketChat.ts`, `frontend/src-tauri/src/backend.rs`, `frontend/src-tauri/src/commands.rs`, `README.md`, `test/`

**Must not touch:** `src/core/ingest.py`, `backend/api/ingestion.py`
