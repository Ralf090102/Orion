# 07 Ingestion: a true report, more files, no freezing

The page says "Successfully ingested" and leaves out the failures. "Search subfolders" isn't passed on. A normal ingest runs inside the server's event loop, so the whole app waits. Some files never get in, without a word.

## Behaviour
1. **The report:** `added`, `replaced`, `failed` and `unsupported` as numbers, and `failures`, a list with the file and a reason for each failed one, complete. The page shows "18 added, 2 replaced, 2 failed" and the first 10 failures, with "Show all" for more. All failed: shown as an error, not as a success.
2. **Reasons in plain words:** the file is empty; no text found (a scan?); the file is in use or can't be opened; damaged or protected; everything else with the error's text.
3. **Unsupported files** in a folder are counted, not listed, and aren't failures. A single unsupported file named directly is a failure. Word's hidden `~$` files are left out altogether. A folder without a supported file: "No supported files in this folder".
4. **`recursive`** reaches the search for files, on all ways in.
5. **No freezing:** the work runs outside the event loop, for the normal and the background way.
6. **Every kind of file on the list can be read:**
   - `.h`, `.hpp`, `.cs`, `.scss`, `.conf` are read as text. `.doc` leaves the list.
   - text files: by byte order mark, else strict UTF-8, else UTF-16 if at least a quarter of the bytes are zero, else Windows-1252, else Latin-1
   - Word files: tables too, in the order of the document, a row per line, cells joined with " | "
7. **Nothing readable is dropped:** a file with at least one word gives at least one passage. No page or part of a file is dropped for being short or for resembling another (today: under 50 characters, or 85% similar, such as two price tables); only an identical page of the same file is.
8. **The background task's message** uses the same report.

## Non-goals
Text recognition for scans. Progress within a file. The rule for short last parts of long files: ticket 08.

**May touch:** `src/core/ingest.py`, `backend/api/ingestion.py`, `backend/models/ingestion.py`, `frontend/src/routes/settings/ingestion/+page.svelte`, `src/retrieval/vector_store.py`, `src/utilities/config.py`, `test/`

**Must not touch:** `src/generation/`, the replacements in `ingest.py`'s text cleaner
