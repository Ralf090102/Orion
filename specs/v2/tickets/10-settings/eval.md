# 10 Eval

- **Claude-runs, the switches (fail on `pre-v2`):** through chat, `/api/ask` and `/api/query`, on a small real index: reranking off, and the reranker is never called; hybrid off, and a word that only keyword search finds isn't found. On again: both are back, without a restart.
- **Claude-runs, every value on the page:** a test goes through all fields of the settings model: change, save, restart the real API process, read; each is kept, or is on the list of rule 6. The same for the language model and its parameters.
- **Claude-runs, combinations:** a chunk size of 800 alone gives 400 and changes nothing; the same in the file: the app starts with the defaults for chunking, and the other saved values count.
- **Claude-runs, order:** default, saved value and environment variable for one number, one switch and one text: the winner is right, `locked` names it, and a change gives 409.
- **Claude-runs, reset (fails on `pre-v2`):** after "all" and after each category the same documents are found, without a restart; the reranker used by chat has the default cutoff again. One changed value per category is back at its default in chat, on a socket that was open all the time.
- **Claude-runs, files:** a cut-off file, an empty one, one with an unknown key and one with a text where a number belongs. The app starts each time, and the good values count.
- **Claude-runs:** the settings file is write-protected: 500, and the running value is the old one.
- **Claude-runs, Lyra:** no question changed against a run saved right before this ticket, on the same index.
- **Claude-runs, in the real page** (screenshots in the evidence): saved, save failed, a locked value, the read-only model, the note about a damaged file.

Done when all pass.
