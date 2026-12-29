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

## Two chats at once, and three starts
Later the same day, with the graphics card free. In the installed app, the second chat's answer had taken longer than the 90 seconds that the script waited, because a game was using the card. These ran in the test window (the same backend, search and Python on made-up data), because the backup of the installed app's data was already deleted. Its page was built before the last fixes, which changed one message and the ingestion page.

- **Leave a chat while it answers, and ask in another one:** both answers are complete, each in its own chat. The first one has 1,119 characters.
- **The whole walk again,** except offline: all as expected, and what was there before is the same.
- **The first question,** asked as soon as the page was there, 2.0 to 2.2 s after the start:

| | First word of the first answer | Of the second answer |
|---|---|---|
| Ollama just started, 3 starts | 17.1, 17.2 and 17.5 s | 1.1 to 1.2 s |
| Mistral already in memory, 3 starts | 9.2, 9.3 and 9.4 s | 1.0 s |

The first question waits for the search models, and with Ollama just started also for Mistral. In `pre-v2` it waited 17 and 50 s in the user's log, for the search models alone, which were loaded twice.

- **A slow first start:** the first one of these, three hours after the last in this window and with a game in between, needed 57 s until the search models were ready. The embedding model took 39 s of them, and 7 s at the next start. The likely reason is that Windows had to read the files from the disk again; that wasn't measured.
