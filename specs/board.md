# Board

## v2: building (sequential)

| Ticket | Status | Depends on | Wave | Evidence |
|---|---|---|---|---|
| 01-backend-checks | done | none | 1 | [below](#01-backend-checks) |
| 02-address-and-port | building | 01 | 2 | |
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
