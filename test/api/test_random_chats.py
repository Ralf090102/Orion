"""Two chats at once, over the real app, socket and session manager: random questions, stops, retries, leaving and
coming back. Afterwards each chat must hold exactly what a plain model of it says.

The model is faked, see chat_app.py. Here each answer has a pace of its own. The number in a failure's name is
the seed that repeats it.
"""

import random
import threading
import time
from collections import defaultdict

import pytest
from chat_app import HeldModel, ask, new_chat, state, until

pytestmark = pytest.mark.unit


class OwnPace(HeldModel):
    """Lets one answer go on at a time, and not whichever comes first."""

    def __init__(self):
        super().__init__()
        self.paces = defaultdict(lambda: threading.Semaphore(0))
        self.of_this_thread = threading.local()

    # Where HeldModel takes its words from
    go_on = property(lambda self: self.of_this_thread.pace, lambda self, _: None)

    def generate(self, messages, **options):
        self.of_this_thread.pace = self.paces[messages[-1]["content"]]
        return super().generate(messages, **options)

    def let_go(self, words=1000):
        for pace in list(self.paces.values()):
            pace.release(words)


@pytest.fixture
def model():
    return OwnPace()


class Chat:
    def __init__(self, client, chats, model, name):
        self.client, self.model, self.name = client, model, name
        self.id = new_chat(chats)
        self.saved, self.count = [], 0  # [(role, text)]
        self.question = None  # the one that is being answered
        self.words = 0  # that were let go
        self.mine = True  # whether the present socket asked
        self.enter()

    def enter(self):
        self.ws = self.client.websocket_connect(f"ws://localhost:8000/ws/chat/{self.id}").__enter__()
        assert self.ws.receive_json()["type"] == "connected"

    def leave(self):
        self.ws.__exit__(None, None, None)

    def ask(self):
        self.count += 1
        question = f"{self.name}{self.count}"
        ask(self.ws, question)
        if self.question:
            assert until(self.ws, "error")[-1]["data"]["code"] == 409
        else:
            assert self.ws.receive_json()["type"] == "started"
            self.question, self.words, self.mine = question, 0, True
            self.saved.append(("user", question))
            self._wait_until(lambda saved: question in saved[1])  # a moment after "started"

    def a_word(self):
        if self.question and self.mine and self.words < 3:
            self.model.paces[self.question].release()
            event = self.ws.receive_json()
            assert (event["type"], event["content"]) == ("token", self._words()[self.words])
            self.words += 1

    def _wait_until(self, right):
        end = time.monotonic() + 5
        while not right(state(self.client, self.id)) and time.monotonic() < end:
            time.sleep(0.005)

    def _words(self):
        return [self.question, " 1", " 2", " 3"]

    def _over(self, answer):
        self.saved += [("assistant", answer)] if answer else []
        self.question = None

    def finish(self):
        if self.question:
            self.model.paces[self.question].release(4)
            if self.mine:
                rest = until(self.ws, "done")
                assert [e["content"] for e in rest if e["type"] == "token"] == self._words()[self.words :]
                assert rest[-1]["data"]["stopped"] is False
            else:
                self._wait_until(lambda saved: not saved[0])
            self._over("".join(self._words()))

    def stop(self):
        self.ws.send_json({"type": "stop"})
        if self.question:
            events = until(self.ws, "done")
            assert "token" not in [e["type"] for e in events]
            assert events[-1]["data"]["stopped"] is True
            self._over("".join(self._words()[: self.words]))

    def leave_and_come_back(self):
        self.leave()
        self.enter()
        self.mine = False

    def take_back_the_last_question(self):
        """As Retry and Edit do."""
        answer = self.client.delete(f"/api/chat/sessions/{self.id}/messages/last")
        questions = [i for i, (role, _) in enumerate(self.saved) if role == "user"]
        if self.question:
            assert answer.status_code == 409
        elif questions:
            assert answer.status_code == 200
            del self.saved[questions[-1] :]
        else:
            assert answer.status_code == 400

    def check(self):
        assert state(self.client, self.id) == (self.question is not None, [text for _, text in self.saved])
        self.ws.send_json({"type": "ping"})
        assert self.ws.receive_json()["type"] == "pong", "the server had more to say"


@pytest.mark.parametrize("seed", range(10))
def test_two_chats_after_any_sequence(client, chats, model, seed):
    dice, done = random.Random(seed), []
    both = [Chat(client, chats, model, name) for name in ("left", "right")]
    actions = (
        ["ask"] * 4 + ["a_word"] * 5 + ["finish"] * 3 + ["stop"] * 2 + ["leave_and_come_back", "take_back_the_last_question"]
    )
    try:
        for _ in range(40):
            chat, action = dice.choice(both), dice.choice(actions)
            done.append(f"{chat.name}: {action}")
            getattr(chat, action)()
            for chat in both:
                chat.check()
    except BaseException as e:
        raise AssertionError(f"after {done}") from e
    finally:
        model.let_go()
        for chat in both:
            chat.leave()
