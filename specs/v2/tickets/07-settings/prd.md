# 07 Settings that work and stay

The switches for reranking and hybrid search change nothing in chat and `/api/ask`, because `retriever.query()` takes them as arguments that nobody passes. Changes are gone after a restart. "Reset to defaults" also resets the index folder (`settings.py:529`), so the documents seem gone.

## Behaviour
1. **The retriever reads the switches itself:** in `retriever.query()`, `enable_reranking` and `search_type` default to `None`, which means "as configured", as `enable_mmr` does since PR #2. Hybrid off means semantic search only. An argument that is given still wins; Lyra gives them.
2. **Saved on "Save":** `PUT` and `PATCH /api/settings` write `settings.json` in the data folder, with only the values that differ from the defaults, so that a better default in a later version arrives. Written to a second file first and then renamed.
3. **Read at start.** Order: an environment variable (`ORION_*`, as documented) wins over a saved value, which wins over the default. Each value is checked on its own: an unknown or invalid one is left out with a log line, the others count.
4. **A damaged file:** the app starts with the defaults, renames the file to `settings.damaged.json`, and the settings page says so once.
5. **Never saved and never reset:** the index folder and other paths, and the embedding model.
6. **The embedding model is read-only** on the page, with "Changing it needs a new index". The API refuses a change with 409. `ORION_EMBEDDING_MODEL` still sets it, for tests on a fresh folder.
7. **A value set by an environment variable** is shown but can't be changed; the API names them in `locked`.
8. **Reset**, for all and for each category, removes the saved values and takes effect at once in chat, `/api/ask` and `/api/query`, the reranker's settings included.
9. **Saving fails** (disk full, file in use): the API answers 500, the page shows the error and the values from before, and the running app keeps those too.

## Non-goals
Speech settings. New settings. Other default values.

**May touch:** `backend/api/settings.py`, `backend/models/settings.py`, `backend/dependencies.py`, `src/utilities/config.py`, `src/retrieval/retriever.py`, `src/generation/generate.py`, `backend/api/rag.py`, `frontend/src/routes/settings/rag/+page.svelte`, `run.py`, `README.md`, `test/`

**Must not touch:** `backend/api/speech.py`, `src/core/`, the default values in `config.py`
