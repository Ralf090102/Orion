# 08 Eval

- **Claude-runs, text (fails on `pre-v2`):** a list of at least 60 words and names ("information", "often", "theory", "android", `getUserName2`, `BM25`, `k1`, "H2O", `C:\Users\a_b`) comes out of the cleaner unchanged; a bullet list and a piece of Python keep their lines.
- **Claude-runs, nothing lost (fails on `pre-v2`):** for 200 generated texts and the test documents, every word of the cleaned text is in at least one passage, in the right order.
- **Claude-runs:** `scripts/build_test_index.py` run twice gives the same number of passages and the same ids; all 84 quotes are in the index.
- **Claude-runs, Lyra:** the three comparisons with their verdicts and the numbers for found, in the prompt and silent in `specs/v2/evidence/retrieval.md`. The limits above hold.
- **Claude-runs:** `git check-ignore` names a rule for a file in both folders, and `git log -p` of this ticket holds no passage.
- **Claude-runs, a second way:** the final numbers from a script that calls Orion without Lyra are the same.

Done when all pass.
