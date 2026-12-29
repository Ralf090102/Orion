# Rules that must always hold

2026-12-29, after ticket 12. **Proven** means that a check ran that could fail: the rule was broken in a copy of the code, and a test failed. The fixes of v2 each came with such a test (see the [board](../../board.md)), so this step looked for rules between them: random actions in a row, compared with a plain model of what must be there.

| Rule | State | By |
|---|---|---|
| A chat reads the same in the list, in memory and in the file, after any actions and restarts | proven | `test_random_sequences.py`, 12 sequences of 40 actions |
| Nothing of a deleted chat is in any file: title, question, answer, passage, trace | proven | the same |
| Retry removes the last question and what follows it, also after a stop without a word | proven | the same |
| The index has the version of each file that was taken in last, and no other | proven | the same, 10 sequences of 50 actions |
| A file that can't be read changes nothing, also when the ingest clears the rest | proven | the same |
| Two chats that answer at once don't touch each other: words, order, stop, what is saved | proven | `test_random_chats.py`, 10 sequences of 40 actions |
| A chat takes one question at a time, and retry waits for its answer | proven | the same |
| Every word of a document is in a passage | proven | `test_cleaner_text.py`, 200 generated texts |
| Each search model is loaded once, one at a time | proven | `test_models_loaded_once.py` |
| One thread at a time opens the index | proven for the connection | `test_index_opened_at_once.py` |
| ... and creates the collection | read from the code | the same lock; without it, the test didn't fail |
| Everything that opens the index uses the same settings, or Chroma refuses | read from the code | one place in `vector_store.py` |
| Every place says the same version | proven | `test_version.py` |
| What the page shows, such as the labels and messages | checked by script, not on GitHub | the checks of tickets 05 to 12 |
| The installer runs the libraries that were tested | **broken** | Chroma 1.5.9 and 1.4.1, huggingface_hub 1.25 and 0.36: in the [backlog](../../backlog.md) |

- **15 rules broken** one at a time in the chats, documents and running answers: 15 noticed. At first 2 of the document rules weren't, so the sequences got more copies and more deleted files.
- **260 more sequences** with other seeds: no counterexample.
- **One assumption was wrong,** in the test and not in the code: "started" may arrive a few milliseconds before the question is in the file.
