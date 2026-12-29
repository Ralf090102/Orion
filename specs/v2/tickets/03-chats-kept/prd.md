# 03 Chats are kept, and deleted fully

At every start `SessionManager` deletes chats that haven't changed for 7 days (`session_manager.py:84`). A delete only removes the row in `sessions`: SQLite's foreign keys are off, so messages and sources stay, and the search traces were never covered.

## Behaviour
1. **No automatic cleanup.** `cleanup_old_sessions`, `auto_cleanup` and `session_expiry_days` are removed, in both places of `backend/dependencies.py` too. No setting replaces them.
2. **One way to open the database:** a private `_connect()` that turns on `foreign_keys` and `secure_delete`. No other `sqlite3.connect` in `session_manager.py`.
3. **No `INSERT OR REPLACE` on `sessions`.** With foreign keys on, it would delete the chat's messages. A new chat is a plain `INSERT`, a change is an `UPDATE`. Creating a chat with an id that exists gives 409.
4. **Deleting a chat** removes its row, messages, sources and the `query_traces` rows with its `session_id`, in one transaction. Traces without a session stay. Then `VACUUM` rewrites the file; if that is cut off or fails, the next start does it.
5. **The database first, then the memory.** If the database fails, nothing is removed from memory, the method raises, the API answers 500 with a reason, and the chat stays in the list. The page already shows the error and keeps the chat when the API says no.
6. **`DELETE /api/chat/sessions`** works: it calls `delete_all_sessions`, which follows rules 4 and 5. What is deleted, and the number returned, come from the database and not from the memory, which doesn't hold every chat.
7. **Leftovers from before v2:** at start, messages, sources and traces whose chat no longer exists are removed, and only if there were any, `VACUUM` rewrites the file. A log line gives the numbers, no content. If this fails, the app starts anyway and logs a warning; the next start tries again.
8. A database from v0.1.2 opens without a change to its remaining chats.

## Non-goals
An archive, an undo, a limit on the number of chats. Deleting a chat while it is answering: ticket 05. Questions in the log files: they stay until the log rotates (decision of 2026-09-11: no redaction).

**May touch:** `src/generation/session_manager.py`, `backend/dependencies.py`, `backend/api/chat.py`, `backend/models/chat.py`, `test/`

**Must not touch:** `src/retrieval/`, `src/core/`, `frontend/`
