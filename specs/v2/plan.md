---
version: 2
status: done
build: sequential
---

# Orion v2: keeps, updates and deletes correctly, and says when it found nothing

## Goal
Orion keeps, updates and deletes what you give it correctly, says when it found nothing, and can be tested from outside.

## Why now
- Orion is the test system for Libra (memory that is stale, leaks or doesn't delete) and Lyra (does a change make a RAG better). Decided by the user on 2026-12-28; it is not a product of its own.
- The review of 2026-12-28 found one bug of each kind Libra tests for: an edited file keeps its old version in the index, two answers at once share one history, and a deleted chat stays in the database.
- For 30 of 108 test questions no passage reaches the model. It then answered from general knowledge and said so in 2 of 30 cases. One sentence in the prompt made that 21 of 30.

The numbers R1 to R16 in the tickets are the rows of that review.

## In scope
1. **Backend checks on GitHub** that run and can be green (R15).
2. **This PC only, and a port for tests** (R5). Early, so that no check can reach the installed app.
3. **Chats are kept**, and a deleted chat is deleted fully (R1, R13).
4. **Chats don't mix** (R9).
5. **Stop stops** the answer and keeps what was written.
6. **Documents:** an edited file replaces its old version; list and delete single documents (R3).
7. **Ingestion:** a true report, more kinds of files, no freezing (R7, R12).
8. **Cleaner text and a new development index** (R14, R16).
9. **A label when nothing was found** (R2).
10. **Settings** that have an effect and survive a restart (R8, R11).
11. **The models are loaded once**, and the first question is as fast as the second (R10).
12. **Clear messages about Ollama** (R6).
13. **Version 0.2.0 installed on the user's PC**, without a public release.

## Non-goals
- The reranker's cutoff (R4). It needs answers to be measured, which is Lyra v4. It stays at −3.
- Several knowledge bases. Libra marks that test "not supported".
- Speech, attached files, another embedding model: `specs/backlog.md`.
- A login or use from other devices.
- Removing questions from the log files: no redaction, as decided on 2026-09-11. They go when the log rotates.
- A public release.

## Decisions
- **The program sets the "Not from your documents" label, not the model.** Beat: relying on the prompt alone, which the model followed in 21 of 30 cases. The prompt sentence comes on top.
- **Chat still answers from general knowledge when nothing was found** (user, 2026-12-28). Beat: refusing, as `/api/ask` does and keeps doing.
- **A document is its full path.** Beat: its content hash, which makes an edited file a second document and gives two copies of a file the same ids.
- **A file that is gone from the disk stays in Orion, marked "file not found"** (user). Why: an unplugged drive would otherwise empty the knowledge base. This holds for the folder watcher too, which removes such a document today.
- **Leaving a chat doesn't stop its answer; Stop keeps the part already written** (user).
- **Orion tells the user that Ollama is off and doesn't start it** (user).
- **Leftovers of deleted chats are removed for good at the first start** (user).
- **The embedding model is read-only on the settings page.** Why: with settings that survive a restart, a changed model would leave the old index unreadable, and search would fall back to keywords without a word.
- **`pre-v2` marks today's `main` (`a2dfd52`)**, so that Libra can test before and after.

## How it is checked
- Every bug fix starts with a test that fails on `pre-v2`.
- Checks never use the real data folders or port 8000, since the installed app stays open in the tray and holds the user's chats. `ORION_DATA_DIR` points to a temporary folder, `ORION_PORT` is 8100, and the page gets its address through `VITE_BACKEND_URL` and `VITE_BACKEND_WS`. Before the first call that changes something, a check confirms that `persist_directory` in `/api/status` is the temporary folder. The installed app is touched in ticket 13 only, after a backup.
- Outside check: `lyra compare` with the 108 questions, which stay in `~/.lyra` and out of this repo, also in evidence files.
- One heavy process at a time (Ollama, the API, a comparison): the PC has 16 GB.

## Amendments
- 2026-12-28, 01: no `.git-blame-ignore-revs`. The pull request is squashed on merge, so the hashes of its commits won't exist on `main`.
- 2026-12-28, 01: the commit with Ruff's automatic fixes doesn't pass the tests by itself: it turned `Optional[callable]` into `callable | None`, which fails at import. The commit after it corrects the type. The git guard blocks rewriting it, and the squash removes it.
- 2026-12-28, 02: `/api/status` never reports the index: it reads `retriever.vector_store`, which only the tests' fake has. Until ticket 12, which owns `health.py`, fixes that, checks confirm the temporary folder with `vectorstore.persist_directory` in `/api/settings`.
- 2026-12-28, 02: the tests get a temporary data folder of their own (`test/conftest.py`). Before, `/api/ready` opened the checkout's chats and index during a test run, with the 7-day cleanup.
- 2026-12-29, 03: every delete is followed by `VACUUM`. With chats of 240 messages, `secure_delete` alone left entries of deleted chats in 3 of 7 runs. It took 18 to 39 ms for files of 1 to 2 MB.
- 2026-12-29, 04: one new file, `backend/running_answers.py`, which the socket and `/message` share, and a corrected description in `backend/streaming_queue.py`.
- 2026-12-29, 04: `SessionManager` has a lock. A title that is saved while the next question is being written made that question vanish from the chat's memory, in every try.
- 2026-12-29, 04: "Max history" from the settings now counts in the app's chats too: the last 10 questions and answers. Until now only the command line followed it, and the app cut by length alone.
- 2026-12-29, 11: an ingest during the warm-up failed with "Cannot copy out of meta tensor", and the API ended a moment later. Two threads loaded the same model at once. Added to the ticket's checks.
- 2026-12-29, 05: before the first word Ollama can't be stopped at once: it reads the prompt to its end first, 2.4 to 2.8 s here. The ticket allows for this case.
- 2026-12-29, 05: three files outside its list. `run.py` prints the error of an answer, since it is no longer in the text. `backend/running_answers.py` from ticket 04 holds the stop. `pyproject.toml` ends a test run that hangs for 60 seconds.
- 2026-12-29, 05: Retry and Edit are only offered at the last question. At an older one they replaced the newest exchange by the old question.
- 2026-12-29, 05: Retry sends the attached files again. Until now it lost them without a word.
- 2026-12-29, 06: ingests in the background wait for their turn instead of getting 409. The page sends one request per folder, so the second folder would have been refused. A single ingest, a delete and a clear do get 409.
- 2026-12-29, 06: "Clear existing" keeps the old version of a file that is in the new folder but can't be read, as an ingest without it does.
- 2026-12-29, 06: the watcher is rewritten, with one list of changed files and one thread. Windows reports a move to another folder as a deletion plus a new file, and a file saved through a temporary one as a deletion plus a rename of a file that was ignored: that removed the document. Moved between two drives, a file is still two documents, the old one with "File not found".
- 2026-12-29, 06: one new file for the page, `YourDocuments.svelte` beside `+page.svelte`. The sections of that page are tabs, so "above Clear Knowledge Base" is the tab before it.
- 2026-12-29, 07: Word keeps a hidden `~$name.docx` beside an open file. A folder ingest counts it as a failure. Added to the ticket: such files are left out.
- 2026-12-29, 07: the limit of 0.2 seconds for `/health` holds except for single answers (0.3 to 0.5 seconds, 1 of 140 and 1 of 392), because some writes inside Chroma take that long and nothing else runs meanwhile. In the backlog with the numbers.
- 2026-12-29, 07: passages are written and deleted 50 at a time with a pause of 0.01 seconds. A file with 1,500 passages held up the app for a whole second. Writing it now takes 3 seconds instead of 1, after 32 in the embedding model.
- 2026-12-29, 07: the check for UTF-16 without a mark comes before UTF-8. The ticket had them the other way round, but such a file is also valid UTF-8, with a zero after each letter.
- 2026-12-29, 07: four files outside its list. `src/retrieval/chroma_events.py` is new (see the board). `run.py` shows the new report, and a watch follows `--no-recursive`. `run.py` and `backend/api/health.py` no longer list `.doc`. The page has a new part, `IngestReport.svelte`.
- 2026-12-29, 07: JSON with mistakes or comments is read as text, and its letters are no longer written as `\u00e9`.
- 2026-12-29, 07: with several paths, a wrong one no longer ends the ingest: the others are tried, and each has its own report. The page asked for the tasks every 2 seconds even after it was left; that ends now.
- 2026-12-29, 07: `test/api/test_documents.py` is now `test_documents_api.py`. GitHub runs both test folders in one go, where two files of the same name clash. That failed the run of ticket 06, and was hidden here by running the folders separately.
- 2026-12-29, 08: the cleaner leaves a little more alone than the ticket lists, for the same reason: `../src` became `.../src`, `??` became `?`, and "a .NET app" became "a.NET app".
- 2026-12-29, 08: the results named `v2-…` are in a copy of Lyra's home, since the real one stays as it is. Saving `v2-ends` there is for the user to decide at the end.
- 2026-12-29, 09: the text in the prompt also says why there is nothing (nothing matched, nothing added, search failed) and gives an example of the first sentence. Without the example, 17 of 31 answers said it; with it, 25.
- 2026-12-29, 09: the default system prompt is also replaced for `attachment` and `off`, since it asks for citations.
- 2026-12-29, 09: one file outside its list, `frontend/src/lib/utils/websocketChat.ts`, which passes the value on to the page. `/api/chat/sessions/{id}/message` has it as well.
- 2026-12-29, 09: the socket sends `metadata` before an error too. The part of an answer that was written before the error then has its label at once, and not only after a reload.
- 2026-12-29, 09: an index of nothing but numbers and signs made the keyword search divide by zero. It was hidden before, and would now be `failed`. Such an index is searched by meaning alone.
- 2026-12-29, 11: during an ingest, `/api/query` answered every question with an error, because each one loads the models again beside the ingest. Added to the ticket's checks: no search fails while files come in.
- 2026-12-29, 10: two files outside its list. `backend/saved_settings.py` is new and holds the order, the checks and the file. `frontend/src/routes/models/+page.svelte`: a refused choice of a model made that page ask again without an end.
- 2026-12-29, 10: the app reads the variables of the values on the settings page and of the language model, and no others from `config.py`, such as the address of Ollama. Until now it read none.
- 2026-12-29, 10: Lyra can't show "no question changed" between two runs, because Chroma's search is approximate (numbers on the board). Checked in one process instead.
- 2026-12-29, 10: a citation format or a collection name that would make every answer or search fail is refused.
- 2026-12-29, 10: the settings page no longer shows values of its own when the backend can't be reached, since "Save" would now keep them, and it no longer turns the GPU on by itself. It says when there is one.
- 2026-12-29, 11: two files outside its list. `src/retrieval/loaded_models.py` is new and keeps the loaded models, because one lock has to guard both kinds: the embedding model and the reranker can't load at the same time either. In `backend/api/settings.py` one name changed, since a reset now reaches chat by itself.
- 2026-12-29, 11: before a download, one short request asks whether huggingface.co can be reached. Without it the message about the first start came after 25 to 72 seconds of retries.
- 2026-12-29, 11: models are no longer updated by themselves. Each start used to ask for a newer version, which would not have fitted the vectors in the index.
- 2026-12-29, 12: one file outside its list, `backend/models/ingestion.py`, which describes the new answer of `/api/ready`. The old fields (`ready`, `status`, `checks`) are gone; nothing read them.
- 2026-12-29, 12: Orion tries to load the search models again every 3 seconds after a failure. Otherwise "failed" would stay until a restart, and the ticket wants a message to go away within 10 seconds of its cause.
- 2026-12-29, 12: when Ollama ends in the middle of an answer, the error says so. Before, it was the text of the network library.
- 2026-12-29, 12: the messages above the box covered the last answer and its Retry button, so the chat now leaves as much room as the box needs.
- 2026-12-29, 12: the same file can be attached twice in a row. Before, the second time did nothing, which mattered once a refused question came back.
- 2026-12-29, 12: `/api/status` always said there were no documents, because it asked the index for a function that doesn't exist. A stand-in in the tests hid it. It now shows the real numbers.
- 2026-12-29, 13: files outside its list. `backend/app.py`, `backend/api/health.py` and `backend/models/ingestion.py` said version 1.0.0 as well. `test/unit/test_version.py` is new and compares all the places.
- 2026-12-29, 13, belongs to 11: the installer has newer libraries than the `.venv`, so the tests and the checks of tickets 03 and 06 to 12 ran again on the bundled Python. One bug: without the internet, a first start didn't say so, because huggingface_hub 1 raises other errors than 0.36. Fixed in `src/retrieval/loaded_models.py`.
- 2026-12-29, 13, belongs to 06: "Your Documents", opened in the seconds after a start, could show an error, because the search models open the index at the same moment and Chroma can't be opened by two threads at once. Now one waits for the other (`src/retrieval/vector_store.py`, `test/unit/test_index_opened_at_once.py`).
- 2026-12-29, 13, belongs to 12: the page asks for the state every 5 seconds, and each time a line about Ollama went into both log files. It no longer does (`backend/logging_setup.py`, `test/unit/test_quiet_log.py`).
- 2026-12-29, bug sweep over the whole version (10 findings, then 8 about the fixes), each with a test that failed first:
  - belongs to 06: "Clear existing" with several folders removed nothing if the first one brought nothing in. Each request now names the other folders, and the first that brings something in clears. The watcher went on writing into the old collection after its name was changed, and held up other changes for files that it doesn't take in.
  - belongs to 07: PDFs are read one at a time, since PyMuPDF doesn't support several threads. No crash was seen, its manual warns of it.
  - belongs to 09: without the reranker, the keyword search handed on passages that share no word with the question, and the answer was said to rest on the documents. With MMR on, every answer had `reranked: false`.
  - belongs to 10: if `settings.json` couldn't be opened, the next save replaced all saved values. Now it is refused, and opening the settings page reads them again. Another distance metric gave wrong scores for good: the index now keeps its own until it is cleared. "Candidates" above 20 changed nothing in the search by meaning.
  - belongs to 12: with only the reranker missing, the page said that the documents can't be searched. The models page could say for 90 seconds that Ollama is off when it was on again.
  - Lyra gives the same numbers as before, 0 questions won or lost.

## Post-release
- 2027-01-01 (the user): the chat prompt ends with a stricter rule when there are passages: every fact from the documents, or one sentence that they don't have it (`ONLY_FROM_DOCUMENTS` in `src/generation/prompt_builder.py`).
  - **Measured with Lyra 0.4.0** on a copy of the index, 108 questions, `mistral:latest`, one answer each, judged by Claude without knowing the prompt: something serious is made up in 36 of 108 answers instead of 56 (23 questions won, 3 lost, p < 0.001). 65 of 84 are right instead of 66 (2 won, 3 lost). Of the 24 questions that the documents don't answer, 21 are told so instead of 18. The user read ten answers of that comparison, one of them with this rule, and agreed with each label.
  - **Messages that aren't questions to the documents** (follow-ups, "what are my cats called?", small tasks, an attached file) get the rule too if a passage is found, which happened for 10 of 23. 96 answers, half with the old prompt, read without knowing which: one failed with the old prompt and two with the new, each by saying that the documents don't have what the user had told in the chat. So a large harm is ruled out, a small one isn't.
  - **Not covered:** voice, and the prompt of `/api/ask` (backlog).
