# 04 Eval

- **Claude-runs, no mixing (fails on `pre-v2`):** two chats with a marker each in their history answer at the same time, held together by a fake model, one with the search mode "never" and one with "always"; neither prompt contains the other's marker, each uses its own mode, and the settings are the same afterwards. 20 rounds.
- **Claude-runs, leaving:** the socket closes after the third word; the full answer is in the database at the end, `answering` goes from true to false, and the question was there from the start, once. The API is ended in the middle: after the restart the question is there and `answering` is false.
- **Claude-runs:** a second question to an answering chat, by socket and by `/message`: 409, one question in the database. A question right after `done`, while a slow title is being made: answered.
- **Claude-runs, the app stays usable:** with a fake model that takes 3 seconds, `/health` answers within 0.2 seconds during `/message`, `/api/ask`, `/api/ask/stream` and `/api/query`.
- **Claude-runs:** in `run.py chat` the prompt of the second question holds the first.
- **Claude-runs, with the real Ollama:** two chats ask at once through two sockets, and both get a full answer to their own question.
- **Claude-runs:** the page as it is still works: ask, get the answer with sources, reload. The existing tests for the socket, voice and titles pass.

Done when all pass.
