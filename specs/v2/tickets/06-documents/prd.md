# 06 Documents: replace, list, delete

An edited file becomes a second set of passages, because ids come from its content (`ingest.py:938`) and the old ones are never removed. Ingesting an unchanged file again changes nothing, because Chroma's `add` ignores ids it knows, so new cleaning or chunking never reaches it. A single document can't be removed at all, except by the folder watcher.

## Behaviour
1. **A document is its full path.** `document_id` = the first 16 hex digits of the SHA-256 of the resolved path after `os.path.normcase`. Passage ids are `{document_id}_{index}`. `document_id` is in each passage's metadata.
2. **Ingesting a file replaces it,** whether or not it changed: the new passages are written with `upsert`, then every other passage of that document is deleted, those from before v2 included (found by `source_file`, compared after `normcase`).
3. **A failure keeps the old version.** Reading, cleaning, chunking and embedding are finished before the first write. If writing fails, the passages are put back as they were, and the file counts as failed.
4. **The folder watcher:** a new or changed file is ingested by the same function. A file that is deleted on the disk stays in Orion as "File not found", as the plan decides; today the watcher removes it. A file that is renamed or moved within watched folders keeps its place: it is ingested under the new path, and the document of the old path is removed.
5. **The command line's `skip_existing`** skips a file only if the content hash stored for this path equals the file's.
6. **API:**
   - `GET /api/documents`: `id`, `name`, `folder`, `type`, `passages`, `ingested_at`, `on_disk` (`true`, `false`, or `null` when the check takes over a second, as with a sleeping network drive). Sorted by name.
   - `DELETE /api/documents/{id}`: 200 with the number of passages, 404 if unknown. It never touches the file.
7. **One writer at a time.** Ingesting, deleting and clearing share one lock, taken once for a whole ingest and not for each file. Whoever comes second gets 409 "Another change is running". The watcher waits instead.
8. **"Clear existing" with an ingest:** the old passages go after the new ones are written. If no file could be read, nothing is cleared.
9. **The ingestion page** gets a section "Your documents", above "Clear Knowledge Base": name, folder, passages, date, and a delete button in each row.
   - empty: "No documents yet"; loading: grey rows; error: the message and "Try again"
   - more than 10: a search box, and the list scrolls
   - `on_disk: false`: "File not found", nothing else happens
   - the question before deleting: "Remove <name> from Orion? The file on your disk stays. It comes back if you ingest its folder again."
   - the list refreshes after an ingest, a delete and a clear

## Non-goals
Old versions, previews, opening a file, several knowledge bases. What Chroma leaves in its files after a delete is measured here and not fixed.

**May touch:** `src/retrieval/vector_store.py`, `src/retrieval/watchdog.py`, `src/core/ingest.py`, `backend/api/ingestion.py`, `backend/api/documents.py`, `backend/models/ingestion.py`, `backend/app.py`, `frontend/src/routes/settings/ingestion/+page.svelte`, `frontend/src/lib/api.ts`, `run.py`, `test/`, `specs/backlog.md`

**Must not touch:** `src/generation/`, the cleaning and chunking rules in `ingest.py`
