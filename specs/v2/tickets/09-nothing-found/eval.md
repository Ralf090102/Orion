# 09 Eval

- **Claude-runs:** one test for each of the six values, through the socket and through the saved message; `grounded` is true for the first only. A question with a file in each of the other cases gives `attachment`.
- **Claude-runs, real errors (fails on `pre-v2`):** with the real retriever: a broken collection, an embedding of the wrong size and a store that can't be counted each give `failed`; an empty store gives `empty`; a broken reranker gives `documents` with `reranked: false`.
- **Claude-runs, with Mistral:** every question of the Orion set for which search returns nothing (30 in the review; the number may differ on the new index), once each with seed 1 and up to 80 tokens. `grounding` is `none` for all. Claude reads the answers: at least 70% say in their own words that the documents don't have it (the review: 2 of 30 before, 21 of 30 with such a sentence). The evidence holds counts, no questions.
- **Claude-runs, no harm:** 12 questions that find their passage give the same prompt as before this ticket, but for the phrase in rule 7.
- **Claude-runs:** the whole prompt for `none`, `empty` and `failed` holds neither "provided context" nor "cite sources", in chat and in voice.
- **Claude-runs:** "As I mentioned before" is in none of those answers.
- **Claude-runs, in the real page** (screenshots in the evidence): each of the three labels, in light and dark, after a reload, and in a narrow window.

Done when all pass.
