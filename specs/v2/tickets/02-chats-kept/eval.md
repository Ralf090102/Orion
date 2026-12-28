# 02 Eval

All on a temporary folder. The first four fail on `pre-v2`.

- **Claude-runs, kept:** a chat last changed 30 days ago is still there, with its messages, after two restarts of the real API process.
- **Claude-runs, deleted:** a chat with a marker text in a message, a source and a trace; after `DELETE /api/chat/sessions/{id}` no table holds a row for it, and the marker isn't in the bytes of `sessions.db` or a `-wal` or `-journal` file beside it. Another chat with its own marker is unchanged.
- **Claude-runs, all:** `DELETE /api/chat/sessions` with three chats returns 3, and all four tables are empty but for traces without a chat.
- **Claude-runs, leftovers:** a database written by the code of `pre-v2`, with two chats deleted there and one kept: after one start the markers of the two are gone from the file and the third chat reads the same as before. A second start doesn't run `VACUUM`.
- **Claude-runs, failure:** with the database locked by another connection, the delete answers 500, and the chat is in the list and readable afterwards.
- **Claude-runs:** a search in `src` and `backend` for `cleanup_old_sessions`, `auto_cleanup` and `session_expiry_days` finds nothing.

Done when all pass.
