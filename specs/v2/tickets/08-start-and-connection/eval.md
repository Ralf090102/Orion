# 08 Eval

With the real API process on a temporary folder.

- **Claude-runs, address (fails on `pre-v2`):** a connection to the PC's own network address is refused, one to `127.0.0.1` works. `ORION_HOST` and `ORION_PORT` are followed.
- **Claude-runs, websites (fails on `pre-v2`):** `POST /api/settings/reset`, `DELETE /api/chat/sessions` and the socket with a foreign `Origin`: 403. With the Tauri addresses, the development server and without `Origin`: they work. A foreign `Host`: 400.
- **Claude-runs, one copy (fails on `pre-v2`):** the log of a start and two questions names each model as loaded once. Two questions during the warm-up: still once.
- **Claude-runs, speed:** time to the first word for the first and second question after "ready", with Ollama's model already loaded, 5 starts: the median of the first is at most 1 second above that of the second.
- **Claude-runs, offline:** with the network for the process blocked by a proxy address that doesn't exist, start and search work, and nothing is asked for (the proxy setting would make each request fail and show in the log). With an empty model folder: the message about the first start.
- **Claude-runs, Ollama:** off, model missing, and off in the middle of an answer, each through the socket and `/api/ask`: the right code, within 3 seconds, and no message saved in the first two.
- **Claude-runs, port:** another program holds the port: exit code 3 within 10 seconds.
- **Claude-runs, in the real page** (screenshots in the evidence): the three messages, the question back in the box, "Try again" after starting Ollama, the banner gone.
- **Claude-runs, in the app window** (over its debugging port, as in the Eru note on Orion): the message about the taken port.

Done when all pass.
