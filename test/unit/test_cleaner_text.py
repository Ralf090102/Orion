"""The text of a document gets into the index as it was written, and all of it."""

import random

import pytest
from langchain_core.documents import Document

from src.core.ingest import TextChunker, TextPreprocessor

WORDS = """
information often theory android offer office official inform inside into index input install instead
interest integer inbox income then there these their them they thesis thermal andrew anderson offset
offline intern invoice insight inherit thematic theology
getUserName2 userId OrionConfig PowerPoint JavaScript GitHub iPhone eBay McDonald LaTeX YouTube
BM25 k1 b2 H2O CO2 MP3 UTF-8 v2.1 3D 4K 10kg 5pm 2nd A4 COVID-19 GPT-4 mp4 x86_64 0x1F sha256 int32
C:\\Users\\a_b ../src/core ./data .gitignore .NET foo.bar() --no-recursive user@example.org
https://example.org/a?b=1&c=2 #hashtag C++ C# a_b_c __init__ $HOME 50% 12:30 1,234.56 e.g. snake_case2
""".split()


@pytest.fixture
def clean():
    return TextPreprocessor().normalize_text


def test_words_and_names_stay_as_they_are(clean):
    assert len(WORDS) > 60

    changed = {word: clean(f"Here is {word} in a line") for word in WORDS}

    assert {word: text for word, text in changed.items() if text != f"Here is {word} in a line"} == {}


@pytest.mark.parametrize(
    "text",
    [
        "Bring along:\n- a lamp\n- two ropes, 10m each\n- the key",
        "def total(prices):\n    if not prices:\n        return 0\n    return sum(p.net for p in prices)",
        "# Opening hours\n\nMonday to Friday.\nClosed on Sunday.",
    ],
)
def test_lines_stay_lines(clean, text):
    assert clean(text) == text


def test_what_only_takes_up_room_goes(clean):
    text = "  One   two\u00a0three \t four  \r\n\n\n\n\nfive\x00\x07 six\n \n \nChapter one .......... 12  \n"

    assert clean(text) == "One two three four\n\nfive six\n\nChapter one ... 12"


def test_a_space_before_a_comma_goes(clean):
    assert clean("lamps , ropes ; and keys .") == "lamps, ropes; and keys."


def some_text(seed):
    """A text of sentences, lists, code and long lines without an end, in which each word comes once."""
    chance = random.Random(seed)
    count = 0

    def words(least, most):
        nonlocal count
        numbers = range(count, count := count + chance.randint(least, most))
        return [chance.choice(["w", "word", "_a_long_word_with_", "(", "Nr."]) + str(number) for number in numbers]

    parts = []
    for _ in range(chance.randint(1, 25)):
        kind = chance.choice(["sentences", "sentences", "list", "code", "line"])
        if kind == "sentences":
            parts.append(" ".join(" ".join(words(1, 40)) + chance.choice(".?!") for _ in range(chance.randint(1, 8))))
        elif kind == "list":
            parts.append("\n".join("- " + " ".join(words(1, 12)) for _ in range(chance.randint(1, 15))))
        elif kind == "code":
            parts.append("\n".join("    " * chance.randint(0, 3) + "; ".join(words(1, 6)) for _ in range(20)))
        else:
            parts.append(" ".join(words(1, 300)))
    return chance.choice(["\n", "\n\n"]).join(parts)


@pytest.mark.parametrize("group", range(10))
def test_every_word_is_in_a_passage_and_in_its_place(group):
    for seed in range(group * 20, group * 20 + 20):
        text = TextPreprocessor().normalize_text(some_text(seed))
        words, covered = text.split(), 0

        for passage in TextChunker().chunk_documents([Document(page_content=text)]):
            part = passage.page_content.split()
            start = words.index(next(word for word in part if word != "-")) - (part[0] == "-")
            assert start <= covered, f"text {seed}: words {covered} to {start} are in no passage"
            assert words[start : start + len(part)] == part, f"text {seed}"
            covered = start + len(part)

        assert covered == len(words), f"text {seed}: the end is missing from word {covered} of {len(words)}"


def test_only_a_short_end_goes_with_the_passage_before():
    """A passage has up to 512 characters, here five sentences, and the next one repeats the last of them.
    An end under 256 characters is short: that sentence and one more, but not two more."""

    def passages(sentences):
        text = " ".join(
            f"Sentence {number} is a hundred characters long, so that five fit".ljust(98, "_") + "."
            for number in range(sentences)
        )
        return [
            passage.page_content.split("Sentence ")[1:]
            for passage in TextChunker().chunk_documents([Document(page_content=text)])
        ]

    assert [len(passage) for passage in passages(6)] == [6]
    assert [len(passage) for passage in passages(7)] == [5, 3]
