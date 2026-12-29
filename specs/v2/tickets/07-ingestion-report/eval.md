# 07 Eval

- **Claude-runs, a folder with one file of each kind** (written by the test, a marker word in each): every extension on the list of supported files; UTF-8 with and without a mark, UTF-16 with and without, Windows-1252 with "é" and "€"; a Word file with a marker inside a table; a note of three words; an empty file; a damaged PDF; a PDF with a page of one line and two price pages that differ only in the numbers, with a marker on each; a file another process holds open; an `.exe`; a file in a subfolder. Each marker is found by search, or its file is in `failures` with the right reason. The four numbers add up to the number of files.
- **Claude-runs:** the same with `recursive: false`: the file in the subfolder is not there.
- **Claude-runs, no freezing (fails on `pre-v2`):** `/health` every 0.1 seconds during an ingest of at least 5 seconds: the slowest answer takes at most 0.2 seconds, on both ways.
- **Claude-runs:** the normal way and the background way give the same report for the same folder.
- **Claude-runs, in the real page** (screenshots in the evidence): all added, some failed, more than 10 failed with "Show all", all failed, no supported file, a second ingest during the first.

Done when all pass.
