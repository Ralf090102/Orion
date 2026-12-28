# 03 Eval

All on a temporary folder and port 8100. The first four fail on `pre-v2`.

- **Claude-runs, kept:** a chat last changed 30 days ago is still there, with its messages, after two restarts of the real API process.
- **Claude-runs, deleted:** a chat with a marker text in a message, a source and a trace; after `DELETE /api/chat/sessions/{id}` no table holds a row for it, and the marker isn't in the bytes of `sessions.db` or a `-wal` or `-journal` file beside it. Another chat with its own marker is unchanged.
- **Claude-runs, all:** three chats, all renamed first; `DELETE /api/chat/sessions` returns 3, and all four tables are empty but for traces without a chat. The same with a restart in between.
- **Claude-runs, leftovers:** a database written by the code of `pre-v2`, with two chats deleted there and one kept: after one start the markers of the two are gone from the file and the third chat reads the same as before. A second start doesn't run `VACUUM`.
- **Claude-runs, nothing lost on a change:** a chat with four messages is renamed, gets a new title and another model: four messages. Creating a chat with its id: 409, four messages.
- **Claude-runs, failure:** with the database locked by another connection, deleting a renamed chat answers 500, and the chat is in the list and readable afterwards.
- **Claude-runs:** a search in `src` and `backend` for `cleanup_old_sessions`, `auto_cleanup`, `session_expiry_days` and `INSERT OR REPLACE INTO sessions` finds nothing.

Done when all pass.
