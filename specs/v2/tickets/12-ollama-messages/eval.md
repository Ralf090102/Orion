# 12 Eval

With the real API process on a temporary folder and port 8100. "Off" is an address without Ollama, so that the check doesn't depend on what runs on the PC.

- **Claude-runs:** off, and model missing, each through the socket, `/message`, `/api/ask` and `/api/ask/stream`: the right code within 3 seconds, and no message saved.
- **Claude-runs:** Ollama is started after a refusal: the next question is answered, without a wait for an old answer to run out. Ollama is stopped after an answer: the next question is refused at once.
- **Claude-runs:** Ollama ends in the middle of a real answer: the words so far and the error are saved.
- **Claude-runs, `/api/ready`:** each value of each field, within 2 seconds, also during an answer.
- **Claude-runs, in the real page** (screenshots in the evidence, light and dark): the four messages; question and an attached file back in the box; "Try again" after starting Ollama; the message gone; a first question on the home page with Ollama off leaves no new chat in the list; voice's next question is sent after a refusal.

Done when all pass.
