# Board

## v2: building (sequential)

| Ticket | Status | Depends on | Wave | Evidence |
|---|---|---|---|---|
| 01-backend-checks | done | none | 1 | [below](#01-backend-checks) |
| 02-address-and-port | done | 01 | 2 | [below](#02-address-and-port) |
| 03-chats-kept | done | 02 | 3 | [below](#03-chats-kept) |
| 04-chats-apart | done | 03 | 4 | [below](#04-chats-apart) |
| 05-stop | building | 04 | 5 | |
| 06-documents | ready | 02 | 3 | |
| 07-ingestion-report | ready | 06 | 4 | |
| 08-cleaner-text | ready | 07 | 5 | |
| 09-nothing-found | ready | 05, 08 | 6 | |
| 10-settings | ready | 07, 09 | 7 | |
| 11-models-once | ready | 10 | 8 | |
| 12-ollama-messages | ready | 11 | 9 | |
| 13-smoke-run | ready | all | 10 | |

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
