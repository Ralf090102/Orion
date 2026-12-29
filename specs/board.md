# Board

## v2: done, merged on 2026-12-29 (sequential)

| Ticket | Status | Depends on | Wave | Evidence |
|---|---|---|---|---|
| 01-backend-checks | done | none | 1 | [below](#01-backend-checks) |
| 02-address-and-port | done | 01 | 2 | [below](#02-address-and-port) |
| 03-chats-kept | done | 02 | 3 | [below](#03-chats-kept) |
| 04-chats-apart | done | 03 | 4 | [below](#04-chats-apart) |
| 05-stop | done | 04 | 5 | [below](#05-stop) |
| 06-documents | done | 02 | 3 | [below](#06-documents) |
| 07-ingestion-report | done | 06 | 4 | [below](#07-ingestion-report) |
| 08-cleaner-text | done | 07 | 5 | [below](#08-cleaner-text) |
| 09-nothing-found | done | 05, 08 | 6 | [below](#09-nothing-found) |
| 10-settings | done | 07, 09 | 7 | [below](#10-settings) |
| 11-models-once | done | 10 | 8 | [below](#11-models-once) |
| 12-ollama-messages | done | 11 | 9 | [below](#12-ollama-messages) |
| 13-smoke-run | done | all | 10 | [below](#13-smoke-run) |

`ready` = specified and buildable once its dependencies are `done`. v1 is the app up to `a2dfd52` (tag `pre-v2`), built before this folder existed.

## Evidence

### 01-backend-checks
2026-12-28, pull request [#3](https://github.com/Ralf090102/Orion/pull/3), [run 52313821168](https://github.com/Ralf090102/Orion/actions/runs/52313821168) on `e9c5d91`.
- **Behaviour unchanged:** Black changed 52 of 83 files, 0 of them with another syntax tree. 143 tests pass before and after. One commit in between, Ruff's automatic fixes, fails by itself (see Amendments in the plan).
- **Linters:** `black@26.1.0 --check .` and `ruff@0.14.14 check .` end with 0 on a clean copy in fresh environments, and in the job `lint`.
- **On GitHub:** `test-unit` on Windows with Python 3.12.10: 143 passed. `frontend-test`: 84 type errors and 7 of 10 test files shown as failing without blocking, 28 tests pass, the build succeeds. It runs on Ubuntu 24.04, because the frontend's Playwright doesn't support 26.04.
- **It can fail:** throwaway pull request [#4](https://github.com/Ralf090102/Orion/pull/4) with one failing test: `test-unit` red, 1 failed, 143 passed ([run 52313310588](https://github.com/Ralf090102/Orion/actions/runs/52313310588)). Closed, branch deleted.
- **Tag:** `git ls-remote --tags origin pre-v2` gives `a2dfd52`.

### 02-address-and-port
2026-12-29. Real API processes with temporary folders (`pre-v2` on port 8101, v2 on 8100), and the real window as `OrionCheck` (`com.orion.check`), with a data folder of its own.
- **Address:** `pre-v2` answers on the PC's own network addresses, v2 only on `127.0.0.1`. `ORION_PORT` is followed. With `ORION_HOST` set to the network address, it answers there and no longer on `127.0.0.1`.
- **Websites:** with three foreign `Origin`s, resetting the settings, deleting a chat and the socket all work on `pre-v2`; v2 gives 403 and the chat is still there. Orion's own addresses and no `Origin` work. A foreign `Host` gets 400.
- **Port:** exit code 98, one line, no database, with another program on `127.0.0.1`, `0.0.0.0` and `::` (Node's default), with and without `ORION_PACKAGED=1`: `test/api/test_port_taken.py`. Windows lets `127.0.0.1` be opened beside a program on `0.0.0.0` even in exclusive mode, so the API first tries every address. Three restarts right after a kill, with three open connections each, got the port within 2 seconds.
- **Window, port taken:** [message](v2/evidence/02-port-taken.png), state `ended`, code 98, no database. The other program, which answers every request, was asked nothing.
- **Window, another start error** (a file where the chat folder belongs): [message with button](v2/evidence/02-other-error.png), code 3. The button opened the folder with the logs.
- **Window, normal start:** "Orion is starting…", then [the page](v2/evidence/02-running.png) after 5 seconds, neither message.
- **Data folder:** nothing changed in the repo's `data/` and `temp/`.
- 182 tests pass.

### 03-chats-kept
2026-12-29. Real API processes on temporary folders, chats of 240 messages each, `pre-v2` and v2.
- **Kept:** a chat idle for two months and its 240 messages are there after two restarts. On `pre-v2` it is gone after the first.
- **Deleted:** one of two chats, its marker in 11,389 places of the file: on `pre-v2` they all stay, on v2 none does, in any file of the folder. The other chat is the same, row by row, in all four tables.
- **All:** three renamed chats, with and without a restart in between: 3 deleted, all tables empty. `pre-v2` answers 500, it calls a method that doesn't exist.
- **Leftovers:** a database written by `pre-v2`, two of three chats deleted there: after one start their markers are gone (11,449 before for the first), the third is the same row by row. The second start leaves the file byte for byte as it is.
- **A change:** renamed, another title and model: 240 messages. Creating it again: 409.
- **Failure:** with the database locked, for writing and also for reading: 500, "database is locked", the chat is listed and readable afterwards.
- **Search** for `cleanup_old_sessions`, `auto_cleanup`, `session_expiry_days`, `INSERT OR REPLACE INTO sessions`: nothing.
- `test/unit/test_chats_kept_and_deleted.py`, `test/api/test_delete_chats.py`. They fail if the memory is changed before the database.

### 04-chats-apart
2026-12-29. The tests below fail on `pre-v2`, two of them by hanging, because the old server doesn't listen while it answers.
- **No mixing:** `test/unit/test_chats_do_not_mix.py`, 20 rounds with two answers held together: each prompt has its own history and search mode, the settings are unchanged. On `pre-v2` the first round already gives one chat the history of the other.
- **Leaving:** `test/api/test_answers_belong_to_chats.py`, and with the real Ollama: the socket closed after 3 words, 6 seconds later the answer of 966 characters was saved, `answering` true and then false, the question there once from the start. The API killed in the middle of an answer: after the restart the question is there, `answering` is false.
- **One answer per chat:** a second question by the same socket, another one and `/message`: 409, not saved. A question right after `done`, and one while a slow title is being made: answered. A name the user gives meanwhile stays.
- **Usable meanwhile:** `test/api/test_app_stays_usable.py`: `/health` within 0.2 seconds during all four requests. With the real Ollama and two answers at once, the slowest took 170 ms.
- **Command line:** `test/unit/test_command_line_chat.py`.
- **Real Ollama, two sockets at once:** both got the answer to their own question, and what is saved equals what was sent.
- **The page as it is:** question, answer with source and title, also [after a reload](v2/evidence/04-reload.png). It logs "Unknown message type: started", which ticket 05 changes.
- 212 tests pass.

### 05-stop
2026-12-29. The spike: [stop-spike.md](v2/evidence/stop-spike.md). Only closing the request's own client ends it from another thread.
- **Stop with the real Ollama,** 5 times after 5 words: `done` with `stopped` after 18 to 33 ms, Ollama free for the next question after 0.26 to 0.37 s. 5 times before the first word, with a prompt of 1,400 tokens: `done` after 7 to 12 ms, Ollama free after 2.4 to 2.8 s, because it first reads the prompt to its end. The graphics card goes to 0 % both times. The saved text equals the words received, 10 of 10.
- **No late words,** and everything else about the server: `test/api/test_stop.py`, 16 tests, with `test/unit/test_stop_ends_the_request.py` for the request itself. On `pre-v2` the two main ones fail: the server doesn't hear the stop, and refuses the next question. Each rule was taken out of the code once, and a test failed each time.
- **Retry and Edit:** two exchanges, a third question stopped without a word, then Edit: the first two are unchanged. It fails with "the last two messages".
- **Errors:** the model process killed while it wrote, and Ollama off: words and error, or only the error, [in the page](v2/evidence/05-error.png), also after a reload. The next prompt has the words, not the error.
- **Voice:** with Ollama off and a sound file as the microphone, three spoken questions in a row are taken, each after an error.
- **Deleting an answering chat:** no session, message or trace is left once the answer has ended. **Another socket** can stop it, and gets the same `done`.
- **In the real page** (19 checks by script): [stopped, after a reload](v2/evidence/05-stopped-reload.png); [left and come back](v2/evidence/05-still-answering.png), then the answer by itself, and once Stop; the box is free 54 to 71 ms after Stop; [refused](v2/evidence/05-refused.png), with the question back in the box.
- 230 tests pass. 85 type errors in the frontend before and after.

### 06-documents
2026-12-29. Real API processes on temporary folders, with the real embedding model and Chroma.
- **Edited:** on `pre-v2`, a price list ingested, edited and ingested again: the search gives 4 passages with the old price and 4 with the new one. v2 on that same index: one document, and after the next edit the new price only, also with 50 results and no reranking. The same for a file that got shorter, for a path in capitals, and through the watcher.
- **Unchanged:** with chunks of 300 instead of 512 characters, 8 passages in place of 4.
- **Copies:** two documents; with one deleted, the search still finds the other.
- **Failure:** the file held open by another program: "Permission denied", and the old version is found and listed as before. A write that fails halfway, at each of its two steps and on an index of `pre-v2`: every passage, its metadata and its vector as before.
- **Deleted:** 200, then 404; search, list and Chroma's `get` know nothing of it, the file is there. [What stays in Chroma's files](v2/evidence/chroma-residue.md).
- **Watcher,** real file events: edited, saved through a temporary file, renamed, renamed twice, moved to another folder, its folder renamed or moved, two files that swap names: always one document per file. Deleted on the disk: `on_disk` false, and still found.
- **`skip_existing`,** with `run.py ingest`: of three files, only the one that got the content of another is read again.
- **Clearing with an ingest:** a folder with a damaged file only: all documents still there. With a good one: only the new one.
- **One change at a time:** during an ingest of 20 files with four workers, a delete, a clear and a second ingest get 409 and the list answers in 26 ms. The ingest ends, and then the delete works.
- **The page:** [six screenshots](v2/evidence/06-your-documents.png), and driven by script through 25 checks, 200 documents and a window 420 pixels wide among them.
- **The tests notice:** 23 rules broken one at a time, a test fails or runs into its time limit each time. `test/unit/test_documents.py`, `test/api/test_documents_api.py`. 270 tests pass.
- **A mistake while checking:** `run.py` ignores `ORION_DATA_DIR`, so one check wrote three test documents into the index in this checkout's `data/`. They are removed; its other 232 passages are the same as before in text, metadata and vector. The installed app wasn't involved.

### 07-ingestion-report
2026-12-29. Real API processes on temporary folders, with the real embedding model and Chroma. **One limit isn't met at single moments, see "No freezing".**
- **Every kind of file:** one folder with 53 files, among them each of the 36 kinds on the list, five encodings, a table in Word, a note of three words, two price pages that differ only in the numbers, and a file in a subfolder. All 48 marker words are found. An empty, a damaged and a protected file, a scan, and a file held open by another process are in `failures`, each with its reason. The four numbers add up to the 52 files that count (Word's `~$` file doesn't). Without subfolders, the file in the subfolder isn't there.
- **Both ways** give the same report, apart from the time.
- **No freezing:** `/health` every 0.1 seconds during ingests of 15 to 43 seconds. On `pre-v2` a normal ingest of 35 seconds held up the one question asked meanwhile for 34.9 seconds. On v2 the slowest answer took 0.10 and 0.15 seconds the normal way, but 0.32 and 0.53 seconds in the background, one answer of 140 and one of 392. The next slowest took 0.07 and 0.14. The cause is inside Chroma, not in the way: about 1 of 100 writes takes 0.3 to 1 second and holds Python's lock. It happens with Chroma's saving of the index turned off too, so the reason isn't known.
- **The page:** [six screenshots](v2/evidence/07-report.png), and 13 checks by script, among them "Show all" for 23 failures, a wrong path between two right ones, a second ingest during the first, a failed task, and a window 420 pixels wide.
- **Command line,** `run.py ingest` in a temporary folder: the same numbers and reasons, and it ends with an error if no file got in.
- **Found by these checks:** at random, one file in a folder failed with `KeyError: '…CollectionGetEvent0'`. Chroma counts its calls for its usage statistics, also with those turned off, and not safely with several threads. Orion now gives it a class that counts nothing.
- **The tests notice:** 25 rules broken one at a time, a test fails each time. `test/unit/test_files_get_in.py`, `test/api/test_ingest_report.py`, `test/api/test_app_stays_usable.py`. 330 tests pass. 82 type errors in the frontend (84 before).

### 08-cleaner-text
2026-12-29. The numbers: [retrieval.md](v2/evidence/retrieval.md).
- **Search:** found 66 of 84 (58 before), silent 18 of 24 (19 before), the right passage among the candidates for 82 (71 before). Counted by Lyra, and the same by a script without it.
- **Text:** 88 words and names come out of the cleaner unchanged, a bullet list, a piece of Python and headings keep their lines. **Nothing lost:** 200 generated texts, every word in a passage and in its place. Both fail with the old cleaner and splitter. `test/unit/test_cleaner_text.py`.
- **Test documents:** 0 of 15,014 words in no passage, all 84 quotes in the index.
- **Built twice** with `scripts/build_test_index.py`: the same 276 passages, ids and texts. The old index is kept in `data/chroma-data-pre-v2`, byte for byte.
- **Git** ignores `data/test-docs/` and `data/chroma-data-pre-v2` by a rule each (`git check-ignore -v`), and no question or quote is in the diff.
- **The tests notice:** 8 rules broken one at a time, a test fails each time. 347 tests pass.

### 09-nothing-found
2026-12-29. With Mistral: [nothing-found.md](v2/evidence/nothing-found.md).
- **The six values,** through the socket and in the saved message, with a file in each case, over the real generator, retriever and Chroma: `test/api/test_grounding.py`. The same in `/api/ask`, `/api/ask/stream` and `/message`.
- **Real errors,** real models and really damaged files: the vector index gone, a table gone, the file cut off, a vector of another size, no embedding model: `failed`, each with its reason in the metadata. No reranker model: `documents` with `reranked: false`. Nothing added: `empty`. On `pre-v2`, a vector of another size looked like "nothing found", and a damaged index said "No documents found".
- **Mistral:** of the 31 questions that find nothing, 25 answers say that the documents don't have it (81%; with another seed 26). `grounding` is `none` for all.
- **No harm:** 12 questions that find their passage have the same prompt as before, letter by letter. Of all 65, one or two differ, and between two runs of the old code as well: Chroma's search is approximate (in the backlog).
- **Prompts** for `none`, `empty` and `failed`, in chat and voice, without "provided context" and "cite sources": `test/unit/test_prompt_without_passages.py`. "As I mentioned before" is in none of the answers.
- **The page:** [the three labels](v2/evidence/09-labels.png), light and dark, after a reload, 1200 and 400 pixels wide. By script with the real Ollama: the label comes only at the end, stays while the next answer is written, and is under a stopped answer too. After 60 reloads it was there 60 times.
- **Not disturbed by an ingest:** 171 questions while 61 files came in four times, twice after clearing: all found their passage, no search failed. That is with the models already loaded. `/api/query` loads them anew after every ingest and then fails with "Cannot copy out of meta tensor", which ticket 11 ends.
- **The tests notice:** 22 rules broken one at a time, a test fails each time. 415 tests pass. 82 type errors in the frontend, as before.

### 10-settings
2026-12-29. Real API processes on temporary folders, with the real models, Chroma and Ollama, on 34 small documents. The same script on `pre-v2` fails 17 of the 22 checks that it can run.
- **The switches,** through chat, `/api/ask` and `/api/query`: reranking off, and the reranker isn't called; hybrid off, and a word that only the keyword search finds isn't found; on again, both are back, without a restart. `pre-v2` ignores both, except reranking in `/api/query`.
- **Every value:** all 42 of the page and the 6 of the language model changed, saved, the process started again: all there. Never saved: the embedding model and the folder of the index.
- **Combinations:** a chunk size of 800 alone gives 400 with the reason and changes nothing. The same in the file: chunking has its defaults, the other saved values count.
- **Order:** default, saved value and variable, for a number, a switch and a text. `locked` names the three, a change gives 409.
- **Reset,** on one socket that was open all the time: a changed value for retrieval, reranker, answers, vector store and chunking takes effect and is gone after the reset; for embedding and GPU, which nothing in a chat shows, the value is read. After each category and after "all", chat, `/api/ask` and `/api/query` find the same documents as at the start. On `pre-v2`, the resets of the reranker, the answers and the vector store don't reach the open chat, and nothing is found any more.
- **Files:** cut off, empty, with an unknown key, with text for a number: the app starts, the good values count, one line in the log each. A damaged file is renamed, and the page says so once. A saved collection name or reranker model that fails only in use: the app starts, and a reset brings the documents back.
- **Write-protected file:** 500 with the reason, also for the reset and the language model, and the old values run. Afterwards it works again.
- **Lyra:** all 108 questions give the same passages and scores as with the old defaults, asked both ways in one process. Between processes that can't be shown, because Chroma's search is approximate: six starts of the old code gave five different sets of candidates. Four runs of Lyra with the old code found 66 of 84, three with the new one 65, 66 and 66.
- **The page:** [nine screenshots](v2/evidence/10-settings.png), and 18 checks by script, light and dark, 1200 and 400 pixels wide: saved, save failed, locked values, the read-only model, the note about a damaged file, a value out of its range on another tab, no backend. On the page of the models: the choice is there after a restart, and a limit for the answer can be taken away again.
- **The tests notice:** 33 rules broken one at a time, a test fails each time. `test/api/test_settings.py`, `test/unit/test_retriever_candidate_pool.py`, `test/unit/test_embedding_cache.py`. 478 tests pass. 82 type errors in the frontend, as before.

### 11-models-once
2026-12-29. Real API processes on temporary folders, with the real models, Chroma and Ollama. The same script on the state before this ticket fails 9 of its checks.
- **One copy:** three questions during the warm-up, an ingest, a question, a clear and two questions: each model is loaded once, as Orion's log and that of sentence-transformers say. Before: the embedding model 5 times and the reranker twice, and the last search failed.
- **Busy start:** an ingest and two searches the moment the API answers, 5 starts: all three work each time, each model is loaded once, the API is still there. Before: something failed or was loaded twice in all 5, with "Cannot copy out of meta tensor".
- **During an ingest:** 27 searches while 61 files came in twice, once after clearing: all found their passage. Before, the searches failed, and the ingests with them.
- **Speed,** 5 starts, median time to the first word: 0.68 s for the first question after the warm-up, 0.59 s for the second, 0.41 s for the first after an ingest. Before: 0.82, 0.60 and 0.39 s, but without the requests to huggingface.co, which this check turns off. They took 4.0 s for the embedding model and 3.2 s for the reranker; a load from the disk takes 0.1 to 0.2 s.
- **Memory** after questions, an ingest and more questions: 1.54 GB. Before 2.21 GB, `pre-v2` 2.17 GB.
- **No internet,** with a proxy that writes down who asks: start and search work, and it wasn't asked once. With an empty model folder: a search, an ingest and the log say that the first start of Orion needs the internet, and the app keeps running. A search during the warm-up got this answer after 5.5 s, an ingest after it at once. With an empty folder and the internet, both models are downloaded while the first question waits, and the next start needs no internet.
- **A changed setting on an open socket:** a cutoff counts for the next question, another reranker too, loaded once.
- **Lyra:** all 108 questions give the same vectors, passages and scores with the models loaded the old and the new way, in one process. Between two runs of Lyra one question more was found, which is the usual noise.
- **What an incomplete download does,** with each file taken away once: without the weights, the configuration or the pooling file, loading fails, and the model is downloaded again. Without `modules.json` or `sentence_bert_config.json` the embedding model loads without an error and gives other vectors, so these two are looked for first.
- **The tests notice:** 24 rules broken one at a time, 23 make a test fail. The other one, the length limit of the reranker, was there before and equals the model's own. `test/unit/test_models_loaded_once.py`, `test/api/test_settings.py`. 492 tests pass.

### 12-ollama-messages
2026-12-29. Real API processes on temporary folders, with an Ollama of the check's own on another port, started and ended by the script. "Missing" is that Ollama with an empty model folder.
- **`/api/ready`:** every value of every field seen. 0.8 to 1.06 s with Ollama off, 0.01 to 0.03 s otherwise. Asked 134 times during an answer, the slowest took 0.05 s.
- **Refused:** off through the socket, `/message`, `/api/ask` and `/api/ask/stream` gives `ollama_off` after 0.80 to 0.83 s, a missing model gives `model_missing` within 0.02 s. No message is saved.
- **Changes count at once:** Ollama started after a refusal, and the next question is answered. Ended after an answer, and the next question is refused after 0.81 s.
- **Ollama ends in the middle of an answer:** the words so far and "Ollama stopped before the answer was complete" are saved, and are there after a reload.
- **The page,** [light and dark, wide and narrow](v2/evidence/12-ollama-messages.png): the four messages. Question and file are back in the box, on the home page and in a chat. "Try again" sends both, and the answer uses the file. On the home page no chat is left behind. Retry and Edit with Ollama off keep the old answer. The command for a missing model is copied. Each message goes away within 5 s of its cause (limit 10).
- **Models that can't load:** the reason is shown, "Open logs" opens the folder (with a stand-in for the desktop shell, see the backlog on `isTauri()`), a question is still answered with "Search failed", and the models load by themselves 4.5 s after the cause is gone. A question sent during "Getting ready…" waits and is answered from the document.
- **Voice:** the message is shown, the next question is sent, and it is answered once Ollama runs. The microphone and the speech recognition were stand-ins.
- **"Backend not connected"** comes 5 s after the API ends and goes within 4.5 s of its start.
- **The tests notice:** 23 rules broken one at a time, 23 make a test fail. `test/unit/test_ollama_is_asked_first.py`, `test/api/test_ollama_messages.py`, `test/api/test_health.py`. 504 tests pass. The type errors of the frontend are 82, as before.

### 13-smoke-run
2026-12-29. Details in [`evidence/smoke.md`](v2/evidence/smoke.md), before and after in [`evidence/summary.md`](v2/evidence/summary.md).
- **Backup first:** 12 files, 8,591,969 bytes, each the same as the original, and its chat database opens. Deleted on 2026-12-29 on the user's word, after the installed data was checked once more.
- **Installed over 0.1.2:** the app reports 0.2.0. The chat reads the same (compared by fingerprint), 6 documents and 829 passages as before, cosine as before. 40 messages and 4 traces of deleted chats are gone.
- **Nothing was ingested again:** the folder of the 6 documents no longer exists. They stay, marked "File not found".
- **The walk** through the installed window, by script: add, edit, delete, a question with and one without an answer in the documents, stop, a setting over a restart, reset, Ollama off and on, offline. All as expected.
- **The commands in "Testing Orion from outside"** were run as written in a fresh PowerShell.
- **On the bundled Python,** which has newer libraries: all 582 tests, and the checks of tickets 03 and 06 to 12.
- **Bug sweep** over the whole version, then over its fixes: 18 findings, all fixed, each with a test that failed first. The installer was then built again and installed.
- **Two chats at once** and the time to the first word were checked in the test window, once the graphics card was free: both answers complete, each in its own chat. The first word comes 17 s after the first question when Ollama has just started, about 9 s when Mistral is in memory, and 1 s after the second question.
- **The user looked at the installed app** on 2026-12-29: good. Then "ship" on `0689d4a`, merged as `0dd1fb6`.
