# What a deleted document leaves in Chroma's files

2026-12-29, Chroma 1.4.1, real embedding model, an index in a temporary folder. A document with a made-up word in it six times was ingested beside another one and deleted over `DELETE /api/documents/{id}`. Search, the list and Chroma's `get` know nothing of it from then on. This is what its files still hold:

| When | Places in `chroma.sqlite3` | Tables that still give the text |
|---|---|---|
| ingested | 28 | `embedding_metadata`, both full-text tables, `embeddings_queue` |
| deleted | 27 | `embeddings_queue` |
| after a restart | 27 | `embeddings_queue` |
| after 50 other documents | 8 | none |

- `embeddings_queue` is Chroma's log of changes, with the whole text of each passage. It is emptied after enough other writes, not by a delete or a restart.
- The 8 places left are in pages of the file that SQLite has given up and not yet written over. Someone who opens the file with a text editor finds them.
- The other files (`*.bin`, the vectors) never hold text.

Not fixed in v2: see the backlog. For chats, ticket 03 removes the same kind of leftover.
