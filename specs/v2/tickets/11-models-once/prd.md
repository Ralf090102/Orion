# 11 The models are loaded once

The warm-up loads one copy of the search models and chat uses another (`generate.py:55`), so the first question waited 17 and 50 seconds in the user's log. Every ingest throws the shared copy away. Each load asks huggingface.co dozens of times, although the models are on the disk.

## Behaviour
1. **One copy per process:** a loaded model is kept by name and device, in `embeddings.py` and `reranker.py`. Whoever needs it gets the same one: search, chat, ingestion, the watcher. Two that ask at once wait for one load.
2. **A reset keeps the models.** After an ingest, a clear or a changed setting, the store and the searchers are renewed, the models only if their name or device changed.
3. **Chat uses the shared retriever.** `AnswerGenerator` takes it as an optional argument and builds its own only without one, as in `run.py`. Resetting the retriever reaches chat as well, on an open socket too.
4. **The warm-up** after the start loads the embedding model and the reranker. A question that comes earlier waits for it.
5. **No internet needed:** models on the disk load without a request to huggingface.co. Only a missing one is downloaded. If that fails, the error says that the first start needs the internet.

**May touch:** `src/retrieval/embeddings.py`, `src/retrieval/reranker.py`, `src/retrieval/retriever.py`, `src/generation/generate.py`, `backend/dependencies.py`, `run.py`, `test/`

**Must not touch:** `src/core/ingest.py`, `backend/api/ingestion.py`, `frontend/`
