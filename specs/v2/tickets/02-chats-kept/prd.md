# 02 Chats are kept, and deleted fully

At every start `SessionManager` deletes chats that haven't changed for 7 days (`session_manager.py:84`). A delete only removes the row in `sessions`: SQLite's foreign keys are off, so messages and sources stay, and the search traces were never covered.

## Behaviour
1. **No automatic cleanup.** `cleanup_old_sessions`, `auto_cleanup` and `session_expiry_days` are removed, in both places of `backend/dependencies.py` too. No setting replaces them.
2. **One way to open the database:** a private `_connect()` that turns on `foreign_keys` and `secure_delete`. No other `sqlite3.connect` in `session_manager.py`.
3. **Deleting a chat** removes its row, messages, sources and the `query_traces` rows with its `session_id`, in one transaction. Traces without a session stay.
4. **The database first, then the memory.** If the database fails, nothing is removed from memory, the method raises, the API answers 500 with a reason, and the chat stays in the list. The page already shows the error and keeps the chat when the API says no.
5. **`DELETE /api/chat/sessions`** works: it calls `delete_all_sessions`, which follows rules 3 and 4, and returns the number deleted.
6. **Leftovers from before v2:** at start, messages, sources and traces whose chat no longer exists are removed, and only if there were any, `VACUUM` rewrites the file. A log line gives the numbers, no content. If this fails, the app starts anyway and logs a warning; the next start tries again.
7. A database from v0.1.2 opens without a change to its remaining chats.

## Non-goals
An archive, an undo, a limit on the number of chats. Deleting a chat while it is answering: ticket 03.

**May touch:** `src/generation/session_manager.py`, `backend/dependencies.py`, `backend/api/chat.py`, `backend/models/chat.py`, `test/`

**Must not touch:** `src/retrieval/`, `src/core/`, `frontend/`
