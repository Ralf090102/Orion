# Board

## v2: building (sequential)

| Ticket | Status | Depends on | Wave | Evidence |
|---|---|---|---|---|
| 01-backend-checks | done | none | 1 | [below](#01-backend-checks) |
| 02-address-and-port | building, paused 2026-12-28 | 01 | 2 | [so far](#02-address-and-port) |
| 03-chats-kept | ready | 02 | 3 | |
| 04-chats-apart | ready | 03 | 4 | |
| 05-stop | ready | 04 | 5 | |
| 06-documents | ready | 02 | 3 | |
| 07-ingestion-report | ready | 06 | 4 | |
| 08-cleaner-text | ready | 07 | 5 | |
| 09-nothing-found | ready | 05, 08 | 6 | |
| 10-settings | ready | 07, 09 | 7 | |
| 11-models-once | ready | 10 | 8 | |
| 12-ollama-messages | ready | 11 | 9 | |
| 13-smoke-run | ready | all | 10 | |

`ready` = specified and buildable once its dependencies are `done`. v1 is the app up to `a2dfd52` (tag `pre-v2`), built before this folder existed.

## Evidence

### 01-backend-checks
2026-12-28, pull request [#3](https://github.com/Ralf090102/Orion/pull/3), [run 52313821168](https://github.com/Ralf090102/Orion/actions/runs/52313821168) on `e9c5d91`.
- **Behaviour unchanged:** Black changed 52 of 83 files, 0 of them with another syntax tree. 143 tests pass before and after. One commit in between, Ruff's automatic fixes, fails by itself (see Amendments in the plan).
- **Linters:** `black@26.1.0 --check .` and `ruff@0.14.14 check .` end with 0 on a clean copy in fresh environments, and in the job `lint`.
- **On GitHub:** `test-unit` on Windows with Python 3.12.10: 143 passed. `frontend-test`: 84 type errors and 7 of 10 test files shown as failing without blocking, 28 tests pass, the build succeeds. It runs on Ubuntu 24.04, because the frontend's Playwright doesn't support 26.04.
- **It can fail:** throwaway pull request [#4](https://github.com/Ralf090102/Orion/pull/4) with one failing test: `test-unit` red, 1 failed, 143 passed ([run 52313310588](https://github.com/Ralf090102/Orion/actions/runs/52313310588)). Closed, branch deleted.
- **Tag:** `git ls-remote --tags origin pre-v2` gives `a2dfd52`.

### 02-address-and-port
Paused on 2026-12-28, not done.

**Checked, on real API processes with temporary folders** (`pre-v2` on port 8101, v2 on 8100):
- **Address:** `pre-v2` answers on the PC's own network addresses, v2 only on `127.0.0.1`. `ORION_PORT` is followed.
- **Websites:** with three foreign `Origin`s, resetting the settings, deleting a chat and the socket all work on `pre-v2`; v2 gives 403 and the chat is still there. Orion's own addresses and no `Origin` work. A foreign `Host` gets 400.
- **Port:** exit code 98, one line, no database, with another program on `127.0.0.1`, `0.0.0.0` and `::` (Node's default), with and without `ORION_PACKAGED=1`: `test/api/test_port_taken.py`. Windows lets `127.0.0.1` be opened beside a program on `0.0.0.0` even in exclusive mode, so the API first tries every address.
- **Data folder:** nothing changed in the repo's `data/` and `temp/` during these runs.
- 182 tests pass.

**Written, but never compiled or tried:** the window's part, in `frontend/src-tauri/src/`, `+layout.ts`, `+layout.svelte` and `backendUrl.ts`. The type check of the page shows no new error (84).

**Left:**
1. `cargo check --release` in `frontend/src-tauri`. The first run takes minutes.
2. A test window with its own identifier (`com.orion.check`, by `tauri build --no-bundle --config <file>`), so that it can't open the user's data folder. `ORION_PORT=8100`, and `VITE_BACKEND_URL` and `VITE_BACKEND_WS` at build time. Then the three window checks of the eval, over the debugging port.
3. In that window: `isTauri()` in `frontend/src/lib/tauri.ts` looks for `window.__TAURI__`, which `tauri.conf.json` doesn't switch on. If it is false there, the service buttons, the folder picker and the update check of the settings never show. That file isn't in this ticket: to the backlog, or ask.
4. `ORION_HOST` is followed, and a restart right after a kill with an open connection gets the port.
5. `README.md`: the address, `ORION_HOST` and `ORION_PORT`.
