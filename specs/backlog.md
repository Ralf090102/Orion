# Backlog

## For v3 (after Lyra v4 and Libra v2)
- **The reranker's cutoff.** Without it, 76 of 84 right passages are in the prompt instead of 60, and 15 of 16 questions gained got a right answer instead of 2; but 2 of 12 good answers got worse, in 7 of 10 repeats. In between, at -5, 72 of 84 are found instead of 67, and 14 of 24 questions without an answer get no passage instead of 18 (2026-12-31, up to five passages). At -8, measured with Lyra 0.4.0 and the old prompt: 74 of 84 answers are right instead of 66, and 44 of 108 make something up instead of 56, neither of them proven (p = 0.172 and 0.071). Next: -8 against -3 with the stricter prompt.
- **The stricter rule of the chat prompt** (since 2027-01-01, `specs/v2/plan.md`, Post-release) is only in the text chat with passages. Voice has no such rule, and the prompt of `/api/ask` has its old, weaker one. Why later: neither was measured with it. In the text chat, 36 of 108 answers still make something up, some right after saying that the documents don't have it.
- **Chunk size.** 57 of 232 passages are longer than the 128 tokens the embedding model reads, so their ends don't count in semantic search.
- **The keyword search hardly counts.** It weighs 0.2 and the search by meaning 0.8, so each of the 20 passages found by meaning ranks above every passage that only the keyword search finds. For 62 of the 108 test questions, no such passage reaches the reranker (2026-12-29).
- What Libra finds in Orion.

## Deferred from v2 (2026-12-28)
- The 84 type errors of the frontend. Why: the app works, and v2 is about the backend.
- 7 of the 10 frontend test files fail: they import `mongodb`, `uuid` and `$lib/server`, left over from the chat page Orion's frontend was built on. Delete them with the code they test, then let the frontend tests block in CI. Why: outside ticket 01, which doesn't touch `frontend/`.
- Speech recognition settings, which do nothing, and the microphone that may hear Orion speak. Why: voice doesn't help Libra or Lyra.
- Attached files: the whole text is used as the search query, and a file that can't be read is skipped without a word. Why: no test needs it.
- Changing the embedding model on the settings page, with a new index made for it. Why: read-only in v2.
- Several knowledge bases. Why: large, and Libra can mark it "not supported".
- Following a running answer word by word after coming back to its chat. Why: it is shown when it's finished.
- **What a deleted document leaves in Chroma's files:** its text, until enough other changes follow, and pieces of it after that ([measured](v2/evidence/chroma-residue.md)). Emptying `embeddings_queue` and a `VACUUM` after a delete would remove it, as for chats. Why: it changes Chroma's own tables, so it needs a check with every new version of Chroma.
- `run.py` doesn't know `ORION_DATA_DIR` or the other variables: it always uses `./data` of the folder it is started in. A test from outside can hit the wrong index that way. Its help also ends with an error when the output goes into a file or another program, because of a "→" in it. Why: found in tickets 06 and 13, and none of the tickets covers it.
- Text that isn't read (checked 2026-12-29): headers and footers in Word; tables, notes and grouped shapes in PowerPoint. The report doesn't mention it unless a file has nothing else. Why: found in ticket 07, which is about Word tables only.
- Single writes in Chroma take 0.3 to 1 second, about 1 of 100, and the whole app waits meanwhile. Writing from a process of its own would end that. Why: a big change for a rare short wait.
- Chroma's search is approximate: the 20 candidates differ a little from one start to the next (for 11 to 31 of 108 questions), so the same question can get another weak passage. Lyra's numbers vary by about one question for the same reason. More thorough search settings may end it. Why: found in ticket 09, and older than v2.
- Settings that nothing reads (checked 2026-12-29): the timeouts of the embedding model, the reranker and the language model, the reranker's Top K, Max Chunk Size except as a limit for Chunk Size, Max K except as a limit for Default K, the mode, "Enable RAG Augmentation", the batch size of the vector store, and for the GPU "Auto Detect", "Preferred Device" and "Fallback to CPU". Remove them or make them work. Why: ticket 10 is about keeping the settings.
- Mistral says "as we discussed earlier" in the first answer of a new chat, when it has passages. Ticket 09 ended that only for answers without any. Why: that prompt was to stay as it is, so that good answers stay the same.
- While an answer is written, the sources under the older answers of the chat disappear, and come back when it is done. Why: found in ticket 09, which leaves the sources as they are.
- **The installer has other versions of the libraries than the `.venv`** (Chroma 1.5.9 and 1.4.1, huggingface_hub 1.25 and 0.36 on 2026-12-29), because `requirements.txt` names none for most of them. One message was missing for that reason, which only a check on the bundled Python showed. A file with fixed versions for the `.venv`, GitHub and the installer would end it. Why: found in ticket 13, and it changes how everything is installed.
- A reranker that can't be loaded is only said above the chat box if it was so at the start. After a change on the settings page it is in the log, and the answers have `reranked: false`. Why: rare, and the search goes on.
- The progress of a background ingest stays at 10 % until it is done. Why: the ticket leaves progress out.
- Starting Ollama from Orion. Why: the message may be enough.
- The "VM" mode of `scripts/full_stack.*`, which serves Orion to other PCs. Ticket 02 refuses those by their `Host` and `Origin`. Remove the mode, or give it a login.
- **Decided for the next version (the user, 2026-12-29):** `isTauri()` in `frontend/src/lib/tauri.ts` is false in the real window, so the start, stop and logs buttons of the settings, the folder picker, the notifications and the update check have never worked there. Fix the detection, and keep updates that install themselves at the start switched off: the one-line fix alone would turn them on.

## From before
- A "why this answer" panel that reads the `QueryTrace`.
- Text recognition for scanned PDFs.
- Packages and frontend files that nothing uses.
