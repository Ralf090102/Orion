# 03 Eval

- **Claude-runs, no mixing (fails on `pre-v2`):** two chats with a marker each in their history answer at the same time, held together by a fake model; neither prompt contains the other's marker. 20 rounds.
- **Claude-runs, Stop with the real Ollama:** 5 times after the first word and 5 times before it. Time from `stop` until Ollama has no running request (its log and its CPU or GPU use), each at most 2 seconds, or as the spike allows for the second kind. The saved text equals the words the client received.
- **Claude-runs, no late words (fails on `pre-v2`):** Stop, then at once a new question: every `token` after it carries the new `request_id`, and the second answer in the database has no word of the first (the fake model gives each answer its own words).
- **Claude-runs, leaving:** the socket closes after the third word; the full answer is in the database at the end, and `answering` goes from true to false.
- **Claude-runs:** a second question to an answering chat: 409, one question in the database. Deleting an answering chat: no row for it 5 seconds later.
- **Claude-runs:** the model fails after five words: five words and the error are saved and returned.
- **Claude-runs, in the real page** (the backend on a temporary folder, a browser driven by script, screenshots in the evidence): Stop shows "Stopped", also after a reload; leaving and coming back shows "Still answering…" and then the answer; the question box is free at once after Stop.
- **Claude-runs:** the existing tests for the socket, voice and titles pass.

Done when all pass.
