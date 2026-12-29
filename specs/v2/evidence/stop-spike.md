# Ending a running Ollama request from another thread

2026-12-29, Ollama 0.40.23, Python client 0.6.1, `mistral:latest`, all 33 layers on the RX 6600. One thread reads the
answer, another one ends it. "Next question" is a one-word question sent at once after the stop; alone it takes 0.13 s.
Ollama answers one question at a time, so it shows when the stopped one is really gone.

| Way | Moment | Reading thread ends | Words after the stop | Next question answered |
|---|---|---|---|---|
| close the stream (`generator.close()`) | before the first word | not at all: `ValueError: generator already executing` | 701 | after 20.6 s |
| | after 5 words | not at all, same error | 696 | after 15.5 s |
| close the client (`client._client.close()`) | before the first word | at once, `httpx.ReadError` | 0 | after 4.1 s |
| | after 5 words | at once, `httpx.ReadError` | 0 | after 0.23 s |
| shut down the socket | before the first word | at once, `httpx.ReadError` | 0 | after 4.2 s |
| | after 5 words | at once, `ResponseError: context canceled` | 0 | after 0.23 s |

**Used: close the client.** Each answer gets a client of its own, so nothing else ends with it. The library has no public
`close`, so the call goes to the `httpx` client inside.

**Before the first word** Orion's side ends at once, but Ollama first reads the prompt to its end (1,400 tokens take 5.5 s
here, and the stop came after 1.2 s) and then stops without writing. A new question waits for that inside Ollama. This is
the case the ticket allows for: "Ollama is freed at the first token".
