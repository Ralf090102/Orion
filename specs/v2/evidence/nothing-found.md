# When nothing is found, does the model say so? (ticket 09)

2026-12-29. `mistral:latest`, the whole chat prompt, up to 80 tokens, one answer per question. The questions are the 31 of Lyra's 108 for which the app's search returns nothing on the index of ticket 08 (18 that the test documents don't answer, 13 that they do). They are not in this repo. Every answer was read.

| Prompt | Says that the documents don't have it | "As I mentioned before" |
|---|---|---|
| before (the review of 2026-12-28, 30 questions) | 2 of 30 | 11 of 30 |
| first wording: what happened, and "say so in your first sentence" | 17 of 31 | 0 |
| **as built,** the same with an example of that sentence, seed 1 | **25 of 31 (81%)** | 0 |
| as built, seed 2 | 26 of 31 (84%) | 0 |

- **The limit of the ticket:** at least 70%. "I don't have access to your documents" doesn't count.
- **No answer** has a citation mark.
- **The other cases,** a few questions with both seeds: 11 of 12 in voice, 4 of 8 for `empty`, 8 of 8 for `failed`. The label in the page doesn't come from the text, so it is right in all of them.
- **"Hello!" and "Thanks a lot"** get such a sentence too, since the app searches for every message by default. With "auto" there is no search for them, and no label.
