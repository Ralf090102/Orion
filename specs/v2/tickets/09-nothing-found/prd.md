# 09 Orion says when it found nothing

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

   The first that fits counts, in this order: `documents`, `attachment`, `failed`, `empty`, `none`, `off`. `off` means that no search ran, whatever the reason: the mode "never", or "auto" and "manual" deciding against it.

2. **Errors are raised, not hidden.** Today an error in Chroma, the embedding model or one of the two searches gives an empty list, which would look like `none`, and an error while counting looks like `empty`. The search raises them, and an empty knowledge base has an exception of its own. One exception to this: if only the reranker fails, the first 5 passages of the search are used, the value stays `documents`, `reranked: false` goes into the metadata, and the log has an error.
3. **Set by the program** from what went into the prompt, never from the answer's text. "Thanks" and "hello" get the label too when nothing was found.
4. **In the API:** `grounding`, and `grounded` (true only for `documents`), in the socket's `metadata` message, in the messages of `GET /api/chat/sessions/{id}`, and in the answers of `/api/ask` and `/api/ask/stream`. Those two keep their fixed sentence when nothing is found.
5. **In the page:** the label appears when the answer is finished and stays after a reload. A stopped answer has it as well. Answers from before v2 have none.
6. **In the prompt,** for `none`, `empty` and `failed`, in chat and voice: the default system prompt, which says "Use the provided context" (`config.py:297`), is replaced by a text of its own without citation rules; one the user changed is kept, and the text is added to it. It says: nothing in the user's documents matched; say so in the first sentence; general knowledge may follow, marked as such; cite nothing. `attachment` and `off` get no context text and no citation rules either.
7. **The phrase "As I mentioned before"** leaves the chat prompt. In the review the model repeated it in 11 of 30 first answers.

## Non-goals
The reranker's cutoff. Whether a cited page really says what the answer claims.

**May touch:** `src/generation/prompt_builder.py`, `src/generation/generate.py`, `src/retrieval/vector_store.py`, `src/retrieval/search.py`, `src/retrieval/retriever.py`, `src/retrieval/reranker.py`, `backend/websockets/chat.py`, `backend/api/rag.py`, `backend/api/chat.py`, `backend/models/rag.py`, `backend/models/chat.py`, `frontend/src/lib/components/chat/ChatMessage.svelte`, `frontend/src/routes/conversation/[id]/+page.svelte`, `frontend/src/routes/conversation/[id]/+page.ts`, `frontend/src/lib/types/`, `test/`

**Must not touch:** `src/utilities/config.py`, `src/core/`
