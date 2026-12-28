# 13 Version 0.2.0 on the user's PC

## Steps
1. **Version 0.2.0** in `tauri.conf.json`, `Cargo.toml`, `package.json`, `package-lock.json`, and `version` in `config.py`, which says 1.0.0 today.
2. **`README.md`:** what changed for the user, the settings order, and "Testing Orion from outside": start it on a temporary folder and another port, ingest, search, ask, list, delete, with commands that were run.
3. **Backup:** `%APPDATA%\com.orion.app` is copied to `%APPDATA%\com.orion.app.before-v2` after Orion was quit from the tray; closing the window isn't enough. It still holds the leftovers of deleted chats, so the final report asks the user when it may be deleted.
4. **Build and install** as the README says, over v0.1.2. Not signed for release, no tag for a release, nothing published.
5. **The installed app's index** must have the distance `cosine`; if it doesn't, it is built anew.
6. **The installed app's documents** are ingested again from their own paths. Those whose file is gone stay as they are, marked "File not found".
7. **Go through the installed app** (over its debugging port) with a few made-up files and the user's documents, without writing down what is in them:
   add, edit and add again, delete, ask something that is in the documents and something that isn't, stop, leave and come back, two chats at once, change a setting, restart, reset, Ollama off and on, offline.
8. A bug found here is fixed under the ticket it belongs to and logged in the plan.

## Non-goals
A public release, the updater, signing keys.

**May touch:** `README.md`, `CONTEXT.md`, `frontend/src-tauri/tauri.conf.json`, `frontend/src-tauri/Cargo.toml`, `frontend/package.json`, `frontend/package-lock.json`, `src/utilities/config.py`, `specs/v2/evidence/`

**Must not touch:** `~/.lyra/questions/`, the default values in `config.py` other than `version`
