# Board

## v2: planning (sequential)

| Ticket | Status | Depends on | Wave | Evidence |
|---|---|---|---|---|
| 01-backend-checks | ready | none | 1 | |
| 02-chats-kept | ready | 01 | 2 | |
| 03-stop-and-isolation | ready | 02 | 3 | |
| 04-nothing-found | ready | 03 | 4 | |
| 05-documents | ready | 01 | 2 | |
| 06-ingestion-report | ready | 05 | 3 | |
| 07-settings | ready | 04, 06 | 5 | |
| 08-start-and-connection | ready | 07 | 6 | |
| 09-cleaner-text | ready | 06 | 4 | |
| 10-smoke-run | ready | all | 7 | |

`ready` = specified and buildable once its dependencies are `done`. v1 is the app up to `a2dfd52` (tag `pre-v2`), built before this folder existed.
