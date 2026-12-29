# 02 This PC only, and a port of one's own

The API listens on every network address without a login (`app.py:283`), and any website open in the browser can change its settings. The port is fixed, so a check of this version could reach the user's installed app, which stays open in the tray. That is why this ticket comes first.

## Behaviour
1. **Address:** `python -m backend.app` listens on `127.0.0.1:8000`. `ORION_HOST` and `ORION_PORT` change that, for tests. The installed app keeps 8000.
2. **Other websites are refused:** a socket, or a request other than `GET`, `HEAD` and `OPTIONS`, whose `Origin` isn't Orion's page (the Tauri addresses, and the development server as `localhost:5173` and `127.0.0.1:5173`) gets 403. Without an `Origin` (command line, Lyra, Libra) it passes. A `Host` header other than `localhost`, `127.0.0.1` or `ORION_HOST`, with any port, gets 400.
3. **The port is taken:** the API tests this before anything else, also before it opens the database, and ends with exit code 98 and one clear line. It never shares a port with another program.
4. **The window** learns from the shell whether its own API is starting, running, or ended, and with which code; a listener on the port alone doesn't count. The page asks for this before its first request. For code 98: "Port 8000 is used by another program. Close it and start Orion again." For any other code: "Orion's service didn't start", with the button that opens the logs.
5. **All data in one folder:** with `ORION_DATA_DIR` set, `temp_directory` (the embedding cache) lies in it too.
6. The log line "CORS SMOKE TEST" for each request is removed.

## Non-goals
A login. Another port for the installed app.

**May touch:** `backend/app.py`, `backend/dependencies.py`, `frontend/src-tauri/src/backend.rs`, `commands.rs`, `lib.rs`, `frontend/src/routes/+layout.ts`, `frontend/src/routes/+layout.svelte`, `frontend/src/lib/utils/backendUrl.ts`, `README.md`, `test/`

**Must not touch:** `src/`
