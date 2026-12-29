# Search, step by step (ticket 08)

2026-12-29. `lyra compare orion query` 0.3.0 with 108 questions: 84 that the test documents answer, 24 that they don't. The questions are not in this repo. The index comes from `scripts/build_test_index.py`, and the model, the number of candidates (20) and the cutoff (-3) are the same in every row.

| Step | What changed | Passages | Candidates (of 84) | Found (of 84) | Silent (of 24) | Rank |
|---|---|---|---|---|---|---|
| before | the old index, from before the fix of the distance | 232 | 71 | 58 | 19 | 0.64 |
| `v2-distance` | new index, everything readable gets in | 260 | 80 | 59 | 17 | 0.65 |
| `v2-cleaner` | words and lines stay as they are | 275 | 78 | 61 | 18 | 0.65 |
| `v2-ends` | every word in a passage, **a short end joined to the passage before** | 276 | 82 | **66** | **18** | 0.72 |
| not taken | the same, a short end as a passage of its own | 293 | 80 | 64 | 18 | 0.68 |

- **Candidates:** the right passage is among the 20 that go to the reranker. **Found:** it is among the 3 that go into the prompt. **Silent:** nothing is returned for a question without an answer. **Rank:** 1 if the right passage comes first, 0.5 if second, on average.
- **Lyra's verdicts,** each against the row before: "can't tell" for found and silent in all of them, "better" for the rank in `v2-ends` (p = 0.041; found: 6 won, 1 lost). From the first row to the last: found 12 won, 4 lost (p = 0.077), silent 1 lost. So the gain is likely, not proven.
- **The limits of the ticket hold:** at least 60 found, at least 18 silent.
- **Quotes:** all 84 are in the final index, 81 after the cleaner alone.
- **Words of the test documents in no passage:** 254 of 15,014 before `v2-ends`, 0 after.
- **A second way,** a script that calls Orion's retriever and reranker without Lyra: 82, 66 and 18. The way the app asks (`OrionRetriever.query` with its defaults): 67 and 18.
- **Built twice:** the same 276 passages with the same ids and texts.
