# 08 Cleaner text, new development index

The cleaner writes "in formation" and "User Name 2", and takes out line breaks. Chunking drops short last parts and sentence ends: 68 of 3,000 words in a test were in no passage. The development index is from before the fix of the distance and finds 71 of 84 passages where a right one finds 81.

## Steps, each measured with `lyra compare` against the one before and saved under the name given
1. **`v2-distance`:** the old index is moved to `data/chroma-data-pre-v2` and kept. Git ignores that folder too, by a rule added before the move. The test documents come back from Git into `data/test-docs/`, also ignored by Git: `Test_Ingest/` as in `ba0d7d5^`, and `README.md` as in `4cdb135` (check that all 84 quotes are in the new index; if one isn't, try the neighbouring versions of the README). A script, `scripts/build_test_index.py`, does this in one go, so that the index can be built again.
2. **`v2-cleaner`:** the cleaner no longer
   - splits words at "of", "in", "the", "and" (`ingest.py:646-649`)
   - puts spaces between letters and digits or at capitals inside a word
   - joins lines: line breaks stay, three or more become two
3. **`v2-ends`:** every word of the cleaned text is in at least one passage. Two variants are measured, and the one with more right passages in the prompt goes in (a tie: the first):
   - a short last part is joined to the part before it
   - a short last part is a passage of its own

## What goes in
- A step for which Lyra says "worse" for found or for silent doesn't go in; its result goes into the evidence and the backlog.
- "Can't tell" goes in for steps 2 and 3, since they repair text that is visibly wrong.
- At the end, the right passage is in the prompt for at least 60 of 84, and at least 18 of 24 unanswerable questions stay silent. The review reached 64 and 18.

## Non-goals
The cutoff. Another chunk size (57 of 232 passages are longer than the 128 tokens the embedding model reads; goes to the backlog). Another embedding model.

**May touch:** `src/core/ingest.py`, `scripts/build_test_index.py`, `.gitignore`, `specs/v2/evidence/`, `specs/backlog.md`, `test/`

**Must not touch:** `src/retrieval/`, `src/generation/`, `src/utilities/config.py`. No question or passage goes into the repo.
