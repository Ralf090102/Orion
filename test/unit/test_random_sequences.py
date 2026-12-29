"""Random actions, one after another, against a plain model of what must be there afterwards.

The other tests check one action at a time. Here an action meets whatever the ones before it left:
a retry after a restart, a file that is added again after it was deleted and cleared. The number in
a failure's name is the seed that repeats it.
"""

import random
import sqlite3
from contextlib import closing

import pytest

from src.core.ingest import clear_knowledge_base, delete_document, ingest_documents
from src.generation.session_manager import SessionManager
from src.generation.trace import QueryTrace
from src.retrieval.vector_store import create_vector_store, document_id

pytestmark = pytest.mark.unit


# ========== CHATS ==========
class Chats:
    """`expected`: {chat: [title, [(role, text, sources)]]}. Every text has a word of its own, its marker."""

    def __init__(self, folder, seed):
        self.folder, self.random = folder, random.Random(seed)
        self.expected, self.deleted, self.count = {}, [], 0
        self.start()

    def start(self):
        self.manager = SessionManager(persist_to_disk=True, storage_dir=self.folder)

    def _marker(self):
        self.count += 1
        return f"mark{self.count:04}x"

    def _some_chat(self):
        return self.random.choice(list(self.expected))

    def create(self):
        title = self._marker()
        self.expected[self.manager.create_session(metadata={"title": title})] = [title, []]

    def ask(self, answered=True):
        chat, question = self._some_chat(), self._marker()
        self.manager.add_message(chat, "user", question)
        self.expected[chat][1].append(("user", question, []))
        if answered:
            answer = self._marker()
            passages = [self._marker() for _ in range(self.random.randint(0, 2))]
            sources = [{"citation": "a.pdf", "text": text, "score": 0.5} for text in passages]
            self.manager.add_message(chat, "assistant", answer, sources=sources, message_id=f"request-{answer}")
            self.manager.save_query_trace(QueryTrace(request_id=f"request-{answer}", session_id=chat, query_text=question))
            self.expected[chat][1].append(("assistant", answer, passages))

    def ask_and_stop_before_a_word(self):
        self.ask(answered=False)

    def rename(self):
        chat = self._some_chat()
        self.expected[chat][0] = title = self._marker()
        assert self.manager.update_session_metadata(chat, {"title": title})

    def retry(self):
        chat = self._some_chat()
        messages = self.expected[chat][1]
        questions = [i for i, (role, *_) in enumerate(messages) if role == "user"]
        assert self.manager.delete_last_question(chat) == bool(questions)
        if questions:
            del messages[questions[-1] :]

    def _forget(self, chat):
        title, messages = self.expected.pop(chat)
        self.deleted += [title, *(text for _, text, _ in messages), *(text for *_, texts in messages for text in texts)]

    def delete(self):
        chat = self._some_chat()
        assert self.manager.delete_session(chat)
        self._forget(chat)

    def delete_all(self):
        assert self.manager.delete_all_sessions() == len(self.expected)
        for chat in list(self.expected):
            self._forget(chat)

    def step(self):
        actions = [self.create, self.start]
        if self.expected:
            actions += [self.ask] * 5 + [self.ask_and_stop_before_a_word, self.rename, self.retry, self.retry, self.delete]
            actions += [self.delete_all] if self.random.random() < 0.2 else []
        (action := self.random.choice(actions))()
        return action.__name__

    def check(self):
        listed = {s["session_id"]: (s["metadata"]["title"], s["message_count"]) for s in self.manager.list_sessions()}
        assert listed == {chat: (title, len(messages)) for chat, (title, messages) in self.expected.items()}
        for chat, (_, messages) in self.expected.items():
            seen = self.manager.get_session(chat).messages
            assert [(m["role"], m["content"], [s["content"] for s in m["sources"]]) for m in seen] == messages
        left = b"".join(file.read_bytes() for file in self.folder.iterdir())
        assert not [marker for marker in self.deleted if marker.encode() in left]


@pytest.mark.parametrize("seed", range(12))
def test_chats_after_any_sequence(tmp_path, seed):
    chats, done = Chats(tmp_path, seed), []
    for _ in range(40):
        done.append(chats.step())
        try:
            chats.check()
        except AssertionError as e:
            raise AssertionError(f"after {done}") from e

    chats.start()
    chats.check()
    with closing(sqlite3.connect(chats.manager.db_path)) as conn:
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []


# ========== DOCUMENTS ==========
class Documents:
    """`expected`: {file: the marker of the version that Orion took in last}. The passages of a version all have its marker."""

    def __init__(self, config, folder, seed):
        self.config, self.folder, self.random = config, folder, random.Random(seed)
        self.files = [folder / name for name in ("a.txt", "b.md", "sub/a.txt", "sub/c.md")]
        self.on_disk, self.expected, self.count = {}, {}, 0
        (folder / "sub").mkdir(parents=True)

    def write(self):
        file = self.random.choice(self.files)
        self.count += 1
        self.on_disk[file] = marker = self.random.choice([f"v{self.count:04}x"] * 3 + list(self.on_disk.values()) + [""])
        lines = [f"Line {i} of version {marker}, with a few more words so that it fills some space." for i in range(30)]
        length = random.Random(marker).randint(1, 30)  # the same marker is the same content, a copy
        file.write_text("\n\n".join(lines[:length]) if marker else "", "utf-8")

    def _taken_in(self, files):
        good = {file: self.on_disk[file] for file in files if self.on_disk[file]}  # an empty file fails and changes nothing
        self.expected |= good
        return bool(good)

    def ingest_a_file(self):
        if self.on_disk:
            file = self.random.choice(list(self.on_disk))
            ingest_documents(file, self.config, skip_existing=self.random.random() < 0.5)
            self._taken_in([file])

    def ingest_the_folder(self):
        ingest_documents(self.folder, self.config, skip_existing=self.random.random() < 0.5)
        self._taken_in(self.on_disk)

    def ingest_only_the_top(self):
        ingest_documents(self.folder, self.config, recursive=False)
        self._taken_in([file for file in self.on_disk if file.parent == self.folder])

    def ingest_the_folder_and_clear(self):
        ingest_documents(self.folder, self.config, clear_existing=True)
        if self._taken_in(self.on_disk):
            self.expected = {file: marker for file, marker in self.expected.items() if file in self.on_disk}

    def delete_the_file(self):
        if self.on_disk:
            file = self.random.choice(list(self.on_disk))
            file.unlink()
            del self.on_disk[file]

    def delete_the_document(self):
        file = self.random.choice(self.files)
        assert bool(delete_document(document_id(file), self.config)) == (file in self.expected)
        self.expected.pop(file, None)

    def clear(self):
        assert clear_knowledge_base(self.config)
        self.expected = {}

    def step(self):
        actions = [self.write] * 6 + [self.ingest_a_file, self.ingest_the_folder, self.ingest_only_the_top] * 2
        actions += [self.ingest_the_folder_and_clear, self.delete_the_file] * 2 + [self.delete_the_document]
        actions += [self.clear] if self.random.random() < 0.3 else []
        (action := self.random.choice(actions))()
        return action.__name__

    def check(self):
        store = create_vector_store(config=self.config)
        stored = store.collection.get(include=["documents", "metadatas"])
        found = {}
        for text, metadata in zip(stored["documents"], stored["metadatas"]):
            found.setdefault(metadata["source_file"], []).append((text, metadata))
        assert set(found) == {str(file) for file in self.expected}
        for file, marker in self.expected.items():
            passages = found[str(file)]
            assert all(marker in text for text, _ in passages), f"{file.name} has passages of another version"
            assert sorted(m["chunk_index"] for _, m in passages) == list(range(len(passages)))
            assert {m["total_chunks"] for _, m in passages} == {len(passages)}
        assert {d.path: len(d.passage_ids) for d in store.documents().values()} == {f: len(p) for f, p in found.items()}


@pytest.mark.parametrize("seed", range(10))
def test_documents_after_any_sequence(library, tmp_path, seed):
    documents, done = Documents(library, tmp_path / "Papers", seed), []
    for _ in range(50):
        done.append(documents.step())
        try:
            documents.check()
        except AssertionError as e:
            raise AssertionError(f"after {done}") from e
    assert documents.count, "nothing was ever written"
