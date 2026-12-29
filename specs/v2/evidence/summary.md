# `pre-v2` against v2

2026-12-29. `pre-v2` is the tag on `a2dfd52`, v2 is version 0.2.0. Lyra 0.3.0, 108 questions that stay out of this repo, the same cutoff (-3) for both. Details and checks: [board.md](../../board.md).

| What was counted | `pre-v2` | v2 |
|---|---|---|
| Right passage in the prompt, of 84 | 58 | **66** (65 to 66 between runs) |
| Right passage among the 20 candidates, of 84 | 71 | **82** |
| Nothing returned when the documents have no answer, of 24 | 19 | 18 |
| Model says that nothing was found | 2 of 30 | **25 of 31**, and the page says it each time |
| Longest wait of another question during an ingest | 34.9 s | **0.1 s**, rarely 0.5 s |
| Memory after questions and an ingest | 2.17 GB | **1.54 GB** |
| Same checks on the settings | 17 of 22 fail | all pass |

The gain in search is likely and not proven: 12 questions won, 4 lost (p = 0.077).

**Bugs of `pre-v2` that are gone,** each with a test:
- An edited file kept its old version in the index, and both were found.
- A chat was deleted after 7 days without use. A deleted chat stayed in the database, and "delete all" gave an error.
- Two answers at once shared one history. An answer was lost when its chat was left.
- Stop didn't stop Ollama. Retry and Edit could remove another question's answer.
- Any website could reset the settings and delete chats, and other PCs could reach Orion.
- Settings were lost at each restart. Resetting some of them made search find nothing.
- A search that failed looked like one that found nothing.
- Files were skipped without a word. The app didn't answer during an ingest.
- Models were loaded up to five times. Two loading at once failed, and each start asked huggingface.co.
- With Ollama off, an answer failed after 2 to 52 seconds, and the question was gone.

**Not better:** silence for questions without an answer. That is the reranker's cutoff, for v3.
