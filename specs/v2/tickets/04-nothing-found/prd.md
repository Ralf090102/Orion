# 04 Orion says when it found nothing

When search returns nothing, the chat prompt still says "Use the provided context … cite sources", and the model answers from general knowledge without saying so.

## Behaviour
1. **Every answer has a `grounding`:**

   | Value | When | Label under the answer |
   |---|---|---|
   | `documents` | at least one passage was in the prompt | none, the sources are shown as today |
   | `none` | search ran and nothing passed | "Not from your documents" |
   | `empty` | the knowledge base holds no documents | "Not from your documents: you haven't added any yet" |
   | `failed` | search raised an error | "Search failed, so this isn't from your documents" |
   | `attachment` | no passage, but the question came with a file whose text was used | none |
   | `off` | search is switched off (trigger mode, or voice's own switch) | none |

2. **Set by the program** from what went into the prompt, never from the answer's text. "Thanks" and "hello" get the label too when nothing was found.
3. **In the API:** `grounding`, and `grounded` (true only for `documents`), in the socket's `metadata` message, in the messages of `GET /api/chat/sessions/{id}`, and in the answers of `/api/ask` and `/api/ask/stream`. Those two keep their fixed sentence when nothing is found.
4. **In the page:** the label appears when the answer is finished and stays after a reload. A stopped answer has it as well. Answers from before v2 have none.
5. **In the prompt,** for `none`, `empty` and `failed`: no "use the provided context", no citation rules. Instead: nothing in the user's documents matched; say so in the first sentence; general knowledge may follow, marked as such; cite nothing.
6. **The phrase "As I mentioned before"** leaves the chat prompt. In the review the model repeated it in 11 of 30 first answers.

## Non-goals
The reranker's cutoff. Whether a cited page really says what the answer claims.

**May touch:** `src/generation/prompt_builder.py`, `src/generation/generate.py`, `backend/websockets/chat.py`, `backend/api/rag.py`, `backend/api/chat.py`, `backend/models/rag.py`, `backend/models/chat.py`, `frontend/src/lib/components/chat/ChatMessage.svelte`, `frontend/src/routes/conversation/[id]/+page.svelte`, `frontend/src/routes/conversation/[id]/+page.ts`, `frontend/src/lib/types/`, `test/`

**Must not touch:** `src/retrieval/`, `src/utilities/config.py`
