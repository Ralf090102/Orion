# 02 Eval

With the real API process on a temporary folder. Runs of `pre-v2` start it through `uvicorn` on port 8100, or on 8000 only after a check that nothing listens there.

- **Claude-runs, address (fails on `pre-v2`):** a connection to the PC's own network address is refused, one to `127.0.0.1` works. `ORION_HOST` and `ORION_PORT` are followed.
- **Claude-runs, websites (fails on `pre-v2`):** `POST /api/settings/reset`, `DELETE /api/chat/sessions/{id}` and the socket with a foreign `Origin`: 403, and nothing changed. With each of Orion's own addresses and without `Origin`: they work. A foreign `Host`: 400.
- **Claude-runs, port:** with another program on `127.0.0.1` and then on `0.0.0.0`, with and without `ORION_PACKAGED=1`: exit code 98 within 10 seconds, no database file made, and the other program still answers.
- **Claude-runs, in the app window** (over its debugging port, as in the Eru note on Orion; screenshots in the evidence): the message for a taken port; another start error (an unreadable data folder) shows the other message; after a normal start neither shows.
- **Claude-runs:** after a run with `ORION_DATA_DIR` set, `git status --ignored` in the repo shows no new or changed file under `temp/` and `data/` but for the log of the tests.

Done when all pass.
