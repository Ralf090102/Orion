# 06 Eval

With the real embedding model and a real Chroma in a temporary folder.

- **Claude-runs, edited (fails on `pre-v2`):** a price list with an old price is ingested, edited and ingested again: search and `GET /api/documents` know the new price only, one document. The same with a file that got shorter, with one written by `pre-v2`, and through the watcher.
- **Claude-runs, unchanged:** ingest again with another chunk size: the passages are the new ones.
- **Claude-runs, copies:** the same content under two paths is two documents; deleting one leaves the other findable. `C:\X\a.txt` and `c:\x\A.TXT` are one.
- **Claude-runs, failure:** a file that can't be read the second time, and a write that fails halfway (forced): the old version is still found, complete.
- **Claude-runs, delete:** a document with a marker: 200; search, `GET /api/documents` and Chroma's `get` know nothing of it, the file is on disk, a second delete gives 404.
- **Claude-runs, what stays on disk:** whether the marker is still in Chroma's files after the delete, after a restart, and after 50 other documents. Written to `specs/v2/evidence/chroma-residue.md`, with a line in the backlog if it stays. This one informs, it can't fail the ticket.
- **Claude-runs, the watcher:** a file deleted on the disk is still found and has `on_disk: false`; a renamed one is one document under its new path.
- **Claude-runs, `skip_existing`:** file A gets the content of file B, both known: A is ingested again. An unchanged file is skipped.
- **Claude-runs, clear with an ingest:** a folder whose only file is damaged: the old documents are all there. With a good file: only the new one.
- **Claude-runs, one writer:** a delete during an ingest gives 409, and works afterwards; an ingest of 20 files with four workers ends.
- **Claude-runs, in the real page** (screenshots in the evidence): empty, 3 documents, 200 documents with the search box, one with "File not found", an error, and the question before deleting.

Done when all pass.
