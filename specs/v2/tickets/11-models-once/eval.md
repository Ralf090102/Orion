# 11 Eval

With the real API process on a temporary folder and port 8100.

- **Claude-runs, one copy (fails on `pre-v2`):** the log of a start, two questions, an ingest, a question, a clear and a question names each model as loaded once. Two questions during the warm-up: still once.
- **Claude-runs, speed:** time to the first word for the first and the second question after the warm-up, with Ollama's model already loaded, 5 starts: the median of the first is at most 1 second above that of the second. The same for the first question after an ingest.
- **Claude-runs, memory:** the process after the warm-up and two questions, beside `pre-v2`.
- **Claude-runs, no internet:** with a proxy address that doesn't exist, start and search work, and the log has no failed request. With an empty model folder: the message about the first start, and the app keeps running.
- **Claude-runs:** a changed reranker setting counts for the next question on an open socket.
- **Claude-runs, Lyra:** no question changed against a run saved right before this ticket.

- **Claude-runs, busy start (fails on 04's state):** an ingest and two searches sent the moment the API answers, during the warm-up: all three work, each model is loaded once, and the API is still there. 5 starts.
- **Claude-runs, during an ingest (fails on 09's state):** `/api/query` sent again and again while 61 files come in twice, once after clearing: no search fails.

Done when all pass.
