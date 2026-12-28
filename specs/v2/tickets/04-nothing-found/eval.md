# 04 Eval

- **Claude-runs:** one test for each of the six values, through the socket and through the saved message; `grounded` is true for the first only.
- **Claude-runs, with Mistral:** every question of the Orion set for which search returns nothing (30 in the review, on an index with the right distance; the number may differ), once each with seed 1 and up to 80 tokens. `grounding` is `none` for all. Claude reads the answers: at least 70% say in their own words that the documents don't have it (the review: 2 of 30 before, 21 of 30 with such a sentence). The evidence holds counts, no questions.
- **Claude-runs, no harm:** 12 questions that find their passage give the same prompt as before this ticket, but for the phrase in rule 6.
- **Claude-runs:** "As I mentioned before" is in none of those answers.
- **Claude-runs, in the real page** (screenshots in the evidence): each of the three labels, in light and dark, after a reload, and in a narrow window.

Done when all pass.
