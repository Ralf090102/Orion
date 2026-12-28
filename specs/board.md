# Board

## v2: building (sequential)

| Ticket | Status | Depends on | Wave | Evidence |
|---|---|---|---|---|
| 01-backend-checks | building | none | 1 | |
| 02-address-and-port | ready | 01 | 2 | |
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
