# 10 Settings that work and stay

The switches for reranking and hybrid search change nothing in chat and `/api/ask`, because `retriever.query()` takes them as arguments that nobody passes. Changes are gone after a restart. "Reset to defaults" also resets the index folder (`settings.py:529`), so the documents seem gone.

## Behaviour
1. **The retriever reads the switches itself:** in `retriever.query()`, `enable_reranking` and `search_type` default to `None`, which means "as configured", as `enable_mmr` does since PR #2. Hybrid off means semantic search only. An argument that is given still wins; Lyra gives them.
2. **Saved on "Save":** `PUT` and `PATCH /api/settings` write `settings.json` in the data folder, with only the values that differ from the defaults, so that a better default in a later version arrives. Written to a second file first and then renamed.
3. **Only valid combinations:** `PUT` and `PATCH` check the settings as a whole, with the rules the config already has (such as: the overlap is smaller than the size, and the size isn't above the maximum). An invalid combination gives 400 with the reason and changes nothing.
4. **Read at start.** Order: an environment variable (`ORION_*`, as documented) wins over a saved value, which wins over the default. Each value is checked on its own: an unknown or invalid one is left out with a log line, the others count. A category that is invalid as a whole falls back to its defaults with a log line. The app always starts.
5. **A damaged file:** the app starts with the defaults, renames the file to `settings.damaged.json`, and the settings page says so once.
6. **Never saved and never reset:** the index folder and other paths, and the embedding model.
7. **The embedding model is read-only** on the page, with "Changing it needs a new index". The API refuses a change with 409. `ORION_EMBEDDING_MODEL` still sets it, for tests on a fresh folder. The key of the embedding cache contains the model's name.
8. **The language model and its parameters**, which are set through `/api/models/…`, are saved in the same way.
9. **A value set by an environment variable** is shown but can't be changed; the API names them in `locked`.
10. **Reset**, for all and for each category, removes the saved values and takes effect at once in chat, `/api/ask` and `/api/query`, also on an open socket, the settings of the reranker and of the answers included. "All" leaves the choice of the language model alone, since that is made on another page.
11. **`/api/settings/save` and `/api/settings/load`** are removed. Nothing uses them, and they write all values into the same file.
12. **Saving fails** (disk full, file in use): the API answers 500, the page shows the error and the values from before, and the running app keeps those too.

## Non-goals
Speech settings. New settings. Other default values.

**May touch:** `backend/api/settings.py`, `backend/api/models.py`, `backend/models/settings.py`, `backend/dependencies.py`, `src/utilities/config.py`, `src/retrieval/retriever.py`, `src/retrieval/embeddings.py`, `src/generation/generate.py`, `backend/api/rag.py`, `frontend/src/routes/settings/rag/+page.svelte`, `run.py`, `README.md`, `test/`

**Must not touch:** `backend/api/speech.py`, `src/core/`, the default values in `config.py`
