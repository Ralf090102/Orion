# Spec critic, 2026-12-28

One fresh reader (Opus, read-only) compared the ten draft tickets with the code and gave 30 findings, 5 of them blockers. The claims behind the changes were checked in the code first. Numbers are those of the 13 tickets as they are now.

| Finding | Settled |
|---|---|
| Checks could reach the installed app on port 8000 | fixed: ticket 02 comes early, rule in the plan |
| Retry and Edit delete a fixed two messages | fixed: 05, rule 9 |
| Search errors are swallowed, so `failed` would never show | fixed: 09, rule 2 |
| A reranker error should count as failed too | rejected: passages were found and used, so `documents` is true; `reranked: false` and a log error say the rest |
| Settings that are valid one by one and invalid together stop the start | fixed: 10, rules 3 and 4 |
| Stop, then a new question: refused with 409 | fixed: 05, rule 2; title in 04, rule 7 |
| Voice hangs after an `error` | fixed: 05, rule 8 |
| Each ingest throws the loaded models away | fixed: 11, rules 1 and 2 |
| 04 and 07 needed the index that 09 builds | fixed: new order |
| Other ways to ask block the event loop | fixed: 04, rule 8; the unused `/stream` route goes |
| Exit code 3 is uvicorn's own; the port is tested too late | fixed: 02, rules 3 and 4 |
| An error before the first word makes a chat unreadable | fixed: 05, rule 7 |
| `INSERT OR REPLACE` deletes messages once foreign keys are on | fixed: 03, rule 3 |
| The watcher removes documents whose file is gone | fixed: 06, rule 4, as the user decided |
| The embedding cache is outside the data folder, its key without the model | fixed: 02, rule 5; 10, rule 7 |
| The moved index wasn't ignored by Git | fixed: 08, step 1 |
| Short and similar PDF pages are dropped | fixed: 07, rule 7 |
| "Use the provided context" is also in the default system prompt | fixed: 09, rule 6 |
| The language model's settings are lost at a restart | fixed: 10, rule 8 |
| Ollama off: an empty chat is left behind | fixed: 12, rule 3 |
| `run.py` uses what is removed | fixed: 04 and 11 |
| Deleting all chats counts the memory | fixed: 03, rule 6 |
| Questions stand in the log files | rejected: decided on 2026-09-11, named as a non-goal |
| State after coming back to a chat | fixed: 05, rules 5 and 6 |
| The search mode is written into shared settings | fixed: 04, rule 2 |
| The `grounding` values overlap | fixed: 09, rule 1 |
| Reset doesn't reach an open chat; `/save` and `/load` | fixed: 10, rules 10 and 11 |
| Syntax trees differ after Black; no CI run without a pull request | fixed: 01 |
| `skip_existing`, "clear first" and the lock | fixed: 06, rules 5, 7 and 8 |
| Two tickets too large | fixed: 03 became 04 and 05, 08 became 02, 11 and 12 |
| Backup without an end, distance unchecked, cached Ollama helpers | fixed: 13, steps 3 and 5; 12, rule 1 |
