# Version 0.2.0 on the user's PC

2026-12-29. Nothing here says what is in the user's chat or documents: they are compared by number and by fingerprint.

## Before installing
- **On the bundled Python,** which has newer libraries than the `.venv`: all tests, and the checks of tickets 03 and 06 to 12 on real processes. Three bugs found and fixed, see the plan's amendments.
- **Rehearsal:** the installed 0.1.2, started on a temporary folder, wrote chats, a deleted chat, an edited document and one without its file. v2 opened that folder: the chat reads the same and goes on, nothing is left of the deleted one, the documents can be added again and deleted. Then the whole walk below in a test window.
- **Backup:** `%APPDATA%\com.orion.app.before-v2`, 12 files and 8,591,969 bytes like the original, each with the same content. Both databases open and pass their own check.

## After installing over 0.1.2
| | Before | After |
|---|---|---|
| Version | 0.1.2 | 0.2.0 |
| Chats, messages in them | 1, 2 | 1, 2, the same fingerprint |
| Leftovers of deleted chats | 40 messages, 4 traces | 0, 0 |
| Documents, passages | 6, 829 | 6, 829 |
| Distance of the index | cosine | cosine |

**None of the 6 documents was ingested again:** the folder they came from no longer exists. They are marked "File not found", as decided, and are still found.

## The walk
Driven by script in the installed window, with three made-up files, which are removed again.

| | |
|---|---|
| Add three files | "3 added" after 0.9 s |
| Edit one and add it again | still three, only the new text is found |
| "Your Documents" | all nine, six say "File not found" |
| Remove one | gone from the list and the search, the file is still there |
| A question that a document answers | right, with its source, no label |
| One that nothing answers | "Not from your documents" |
| Stop | the box is free after 0.01 s, the part stays with "Stopped" |
| Ollama off | said after 2.4 s, the question stays in the box, nothing is saved |
| Ollama on, "Try again" | answered, the message goes away |
| Change a setting, restart | still there |
| Reset | the default is back, the documents are found |
| Offline, with a proxy that refuses and writes down who asks | answered from the document, nobody was asked |
| At the end | chat, documents and settings as before the walk |

## Installed again after the bug sweep
The installer was built anew from `2ceb432` and run over the first 0.2.0, silently: 176 s, and no file in the data folder changed. The installed `backend` and `src` are the same as in the repository. Opened once: chat, documents, passages and settings have the same fingerprints as before.

## Still to repeat
- **Leaving a chat while it answers, and asking in another one:** the first chat's answer was complete, the second's took longer than the 90 seconds the script waited, because a game was using the graphics card. In the test window both passed.
- **The first question after a start,** three times, for the same reason.
