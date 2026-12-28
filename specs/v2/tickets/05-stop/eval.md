# 05 Eval

- **Claude-runs, Stop with the real Ollama:** 5 times after the first word and 5 times before it. Time from `stop` until Ollama works on nothing (its log, and its use of the processor and graphics card), each at most 2 seconds, or as the spike allows for the second kind. The saved text equals the words the client received.
- **Claude-runs, no late words (fails on `pre-v2`):** with a fake model that needs 2 seconds to end and gives each answer its own words: Stop, and at once a new question. It isn't refused, every `token` after it carries the new `request_id`, and the second answer in the database has no word of the first.
- **Claude-runs, Retry and Edit (fails with the old rule):** two exchanges, a third question stopped before the first word, then Edit: the first two exchanges are unchanged in the database.
- **Claude-runs, errors:** the model fails after five words, and before the first: the chat opens after a reload, with the words and the error, and the next prompt holds the words but not the error.
- **Claude-runs, voice:** after an `error` the voice controller is ready for the next question.
- **Claude-runs:** deleting an answering chat: no row for it 5 seconds later. Stop from a second socket ends the answer.
- **Claude-runs, in the real page** (the API on a temporary folder and port 8100, a browser driven by script, screenshots in the evidence): Stop shows "Stopped", also after a reload; leaving and coming back shows "Still answering…", then the answer; leave, come back, Stop; the box is free at once after Stop.

Done when all pass.
