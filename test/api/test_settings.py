"""The settings page's API: what is saved, what is there after a restart, and what is refused.

A restart is the app's own way of building its configuration, in the same process. That a real process does the
same was checked on 2026-12-29 (specs/board.md, 10-settings).
"""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend import dependencies, saved_settings
from backend.models.settings import SettingsResponse
from src.generation.generate import AnswerGenerator
from src.utilities.config import OrionConfig


class Orion:
    """The API over the settings of one data folder."""

    def __init__(self, client, folder):
        self.client, self.file = client, folder / "settings.json"
        client.app.dependency_overrides[dependencies.get_config_dependency] = lambda: self.config
        self.restart()

    def restart(self):
        self.config = dependencies._build_config()

    def get(self, name=None):
        settings = self.client.get("/api/settings").json()
        if name is None:
            return settings
        category, field = name.split(".")
        return settings[category][field]

    def change(self, name, value):
        category, field = name.split(".")
        return self.client.patch(f"/api/settings/{category}", json={field: value})

    def saved(self):
        return json.loads(self.file.read_text(encoding="utf-8"))

    def language_model(self):
        return self.client.get("/api/models/config").json()


@pytest.fixture
def orion(client, tmp_path, monkeypatch):
    for name in list(os.environ):
        if name.startswith("ORION_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("ORION_DATA_DIR", str(tmp_path))
    return Orion(client, tmp_path)


# Every value of the page, each different from its default
OTHER_VALUES = {
    "embedding": {"batch_size": 32, "timeout": 45, "cache_embeddings": False},
    "chunking": {
        "strategy": "smart",
        "chunk_size": 700,
        "chunk_overlap": 90,
        "max_chunk_size": 900,
        "min_chunk_size": 200,
    },
    "retrieval": {
        "default_k": 7,
        "max_k": 30,
        "similarity_threshold": 0.3,
        "enable_reranking": False,
        "enable_hybrid_search": False,
        "semantic_weight": 0.6,
        "keyword_weight": 0.4,
        "enable_mmr": True,
        "mmr_diversity_bias": 0.7,
        "mmr_fetch_k": 40,
        "mmr_threshold": 0.2,
    },
    "reranker": {"model": "another/model", "batch_size": 8, "timeout": 60, "top_k": 12, "score_threshold": -8.0},
    "generation": {
        "mode": "chat",
        "enable_citations": False,
        "citation_format": "({source})",
        "max_context_chunks": 3,
        "validate_citations": False,
        "expand_citations": True,
        "max_history_messages": 4,
        "enable_rag_augmentation": False,
        "rag_trigger_mode": "auto",
        "max_total_tokens": 8192,
        "reserve_tokens_for_response": 512,
    },
    "vectorstore": {"collection_name": "another", "distance_metric": "l2", "batch_size": 32},
    "gpu": {"enabled": True, "auto_detect": False, "preferred_device": "cuda:0", "fallback_to_cpu": False},
}
NEVER_SAVED = {"embedding.model", "vectorstore.persist_directory"}


@pytest.mark.unit
class TestSaved:
    def test_the_values_of_this_test_are_all_that_the_page_has(self, orion):
        names = {f"{category}.{field}" for category, fields in OTHER_VALUES.items() for field in fields}
        defaults = orion.get()

        assert names | NEVER_SAVED == {
            f"{category}.{field}"
            for category in defaults
            if isinstance(defaults[category], dict)
            for field in defaults[category]
        }
        assert set(OTHER_VALUES) == {c for c in SettingsResponse.model_fields if isinstance(defaults[c], dict)}
        assert not [name for name in names if orion.get(name) == OTHER_VALUES[name.split(".")[0]][name.split(".")[1]]]

    @pytest.mark.parametrize("category", OTHER_VALUES)
    def test_a_changed_value_is_there_after_a_restart(self, orion, category):
        before = orion.get()

        response = orion.client.put("/api/settings", json={category: OTHER_VALUES[category]})
        orion.restart()

        assert response.status_code == 200, response.json()
        after = orion.get()
        assert after[category] == {**before[category], **OTHER_VALUES[category]}
        assert {**after, category: None} == {**before, category: None}

    def test_only_what_differs_from_the_default_is_in_the_file(self, orion):
        """Otherwise a better default in a later version would never arrive."""
        orion.client.put("/api/settings", json=orion.get())
        assert orion.saved() == {}

        orion.change("retrieval.default_k", 7)
        orion.change("gpu.enabled", True)
        assert orion.saved() == {"retrieval": {"default_k": 7}, "gpu": {"enabled": True}}

        orion.change("retrieval.default_k", 5)
        assert orion.saved() == {"gpu": {"enabled": True}}

    def test_saving_the_page_without_a_change_is_accepted(self, orion):
        """The page sends back every setting it got, so one default that the update model refuses breaks each save."""
        settings = orion.get()

        response = orion.client.put("/api/settings", json=settings)

        assert response.status_code == 200, response.json()
        assert {**response.json()["settings"], "last_updated": None} == settings
        assert response.json()["updated_categories"] == []

    def test_a_failed_save_changes_nothing(self, orion, monkeypatch):
        """The file's last step fails here, as with a full disk or a write-protected file."""
        orion.change("retrieval.default_k", 7)

        def full(*_):
            raise OSError(28, "No space left on device")

        with monkeypatch.context() as patch:
            patch.setattr("os.replace", full)
            changed = orion.change("retrieval.default_k", 9)
            reset = orion.client.post("/api/settings/reset")

        assert (changed.status_code, reset.status_code) == (500, 500)
        assert "No space left on device" in changed.json()["detail"]
        assert orion.get("retrieval.default_k") == 7
        assert orion.saved() == {"retrieval": {"default_k": 7}}
        assert [path.name for path in orion.file.parent.glob("settings*")] == ["settings.json"]


@pytest.mark.unit
class TestRefused:
    @pytest.mark.parametrize("cutoff", [-8.0, 2.5])
    def test_the_reranker_cutoff_can_be_any_logit(self, orion, cutoff):
        response = orion.change("reranker.score_threshold", cutoff)

        assert response.status_code == 200, response.json()
        assert orion.get("reranker.score_threshold") == cutoff

    def test_a_reranker_cutoff_that_is_no_number_is_refused(self, orion):
        """Every comparison with NaN is false, so the reranker would drop every passage."""
        headers = {"Content-Type": "application/json"}

        response = orion.client.patch("/api/settings/reranker", content='{"score_threshold": NaN}', headers=headers)

        assert response.status_code == 400

    @pytest.mark.parametrize(
        "category, values, reason",
        [
            ("chunking", {"chunk_size": 800}, "max_chunk_size"),
            ("chunking", {"chunk_overlap": 512}, "chunk_overlap"),
            ("retrieval", {"semantic_weight": 0.5}, "keyword_weight"),
            ("retrieval", {"default_k": 30}, "max_k"),
            ("generation", {"max_total_tokens": 1024}, "reserve_tokens_for_response"),
        ],
    )
    def test_values_that_do_not_go_together_change_nothing(self, orion, category, values, reason):
        before = orion.get()

        put = orion.client.put("/api/settings", json={category: values, "gpu": {"enabled": True}})
        patch = orion.client.patch(f"/api/settings/{category}", json=values)

        assert (put.status_code, patch.status_code) == (400, 400)
        assert reason in put.json()["detail"] and reason in patch.json()["detail"]
        assert orion.get() == before
        assert not orion.file.exists()

    @pytest.mark.parametrize(
        "name, value",
        [
            ("generation.citation_format", "[{number}]"),
            ("vectorstore.collection_name", "my documents"),
            ("chunking.chunk_size", 5),
        ],
    )
    def test_a_value_that_breaks_every_answer_is_refused(self, orion, name, value):
        """The prompt can't be built with the first, and Chroma refuses the second."""
        before = orion.get()

        assert orion.change(name, value).status_code == 400
        assert orion.get() == before

    def test_another_embedding_model_is_refused(self, orion):
        """The index is made with this one, so no document would be found any more."""
        response = orion.change("embedding.model", "another-model")

        assert response.status_code == 409
        assert "index" in response.json()["detail"]
        assert orion.get("embedding.model") == "all-MiniLM-L12-v2"

    @pytest.mark.parametrize("path", ["/api/settings/save", "/api/settings/load"])
    def test_the_old_ways_to_save_are_gone(self, orion, path):
        assert orion.client.post(path).status_code == 405


@pytest.mark.unit
class TestAtTheStart:
    """A variable wins over a saved value, which wins over the default. The app always starts."""

    @pytest.mark.parametrize(
        "name, default, saved, variable, text, value",
        [
            ("retrieval.default_k", 5, 7, "ORION_RETRIEVAL_DEFAULT_K", "9", 9),
            ("retrieval.enable_reranking", True, True, "ORION_RETRIEVAL_ENABLE_RERANKING", "false", False),
            ("generation.rag_trigger_mode", "always", "auto", "ORION_GENERATION_RAG_TRIGGER", "never", "never"),
        ],
    )
    def test_the_order(self, orion, monkeypatch, name, default, saved, variable, text, value):
        assert orion.get(name) == default

        orion.change(name, saved)
        orion.restart()
        assert (orion.get(name), orion.get()["locked"]) == (saved, [])

        monkeypatch.setenv(variable, text)
        orion.restart()
        assert (orion.get(name), orion.get()["locked"]) == (value, [name])

    def test_a_value_that_a_variable_sets_cannot_be_changed(self, orion, monkeypatch):
        monkeypatch.setenv("ORION_RETRIEVAL_DEFAULT_K", "9")
        orion.restart()

        refused = orion.change("retrieval.default_k", 3)
        whole_page = orion.client.put("/api/settings", json=orion.get())
        reset = orion.client.post("/api/settings/reset")

        assert refused.status_code == 409
        assert "ORION_RETRIEVAL_DEFAULT_K" in refused.json()["detail"]
        assert (whole_page.status_code, reset.status_code) == (200, 200)
        assert orion.get("retrieval.default_k") == 9

    def test_what_was_saved_is_back_when_the_variable_is_gone(self, orion, monkeypatch):
        orion.change("retrieval.default_k", 7)
        monkeypatch.setenv("ORION_RETRIEVAL_DEFAULT_K", "9")
        orion.restart()

        orion.change("gpu.enabled", True)
        monkeypatch.delenv("ORION_RETRIEVAL_DEFAULT_K")
        orion.restart()

        assert orion.get("retrieval.default_k") == 7

    def test_every_value_has_the_variable_that_config_py_reads(self, orion, monkeypatch):
        """The names are in both places, because the command line and scripts read them with from_env()."""
        llm = {"model": "a", "timeout": 5, "temperature": 0.1, "top_p": 0.2, "max_tokens": 9, "system_prompt": "b"}
        values = {**OTHER_VALUES, "embedding": {**OTHER_VALUES["embedding"], "model": "another"}, "llm": llm}
        names = {f"{category}.{field}": value for category in values for field, value in values[category].items()}
        for name, value in names.items():
            monkeypatch.setenv(saved_settings.variable(name), str(value))

        orion.restart()

        assert set(orion.get()["locked"]) == set(names)
        for config in (orion.config, OrionConfig.from_env()):
            for name, value in names.items():
                category, field = name.split(".")
                section = config.gpu if category == "gpu" else getattr(config.rag, category)
                assert getattr(section, field) == value, name

    @pytest.mark.parametrize("variable, text", [("ORION_RETRIEVAL_DEFAULT_K", "many"), ("ORION_CHUNK_SIZE", "800")])
    def test_a_variable_that_cannot_be_used_is_left_out(self, orion, monkeypatch, variable, text):
        """800 is more than the maximum chunk size, so it doesn't go together with the defaults."""
        before = orion.get()
        monkeypatch.setenv(variable, text)

        orion.restart()

        assert orion.get() == before

    @pytest.mark.parametrize(
        "content",
        [
            '{"retrieval": {"default_k": 7, "max_k": "a lot"}}',
            '{"retrieval": {"default_k": 7, "max_k": null}}',
            '{"retrieval": {"default_k": 7, "of_a_later_version": 1}, "also_new": {"a": 1}}',
            '{"retrieval": {"default_k": 7}, "chunking": {"chunk_size": 800}}',
            '{"retrieval": {"default_k": 7}, "chunking": 5}',
            '{"retrieval": {"default_k": 7}, "embedding": {"model": "another"}, "vectorstore": {"persist_directory": "x"}}',
            '\ufeff{"retrieval": {"default_k": 7}}',
        ],
    )
    def test_what_is_wrong_in_the_file_is_left_out_and_the_rest_counts(self, orion, content):
        """The last one is how Notepad can save it."""
        before = orion.get()
        orion.file.write_text(content, encoding="utf-8")

        orion.restart()

        after = orion.get()
        assert after["retrieval"] == {**before["retrieval"], "default_k": 7}
        assert {**after, "retrieval": None} == {**before, "retrieval": None}

    @pytest.mark.parametrize("content", [b"", b'{"retrieval": {"default_k"', b"[]", b"\xff\xfe\x00"])
    def test_a_damaged_file_is_put_aside_and_the_page_says_so_once(self, orion, content):
        before = orion.get()
        orion.file.write_bytes(content)

        orion.restart()

        first, second = orion.get(), orion.get()
        assert "settings.damaged.json" in first["notice"]
        assert {**first, "notice": None} == second == before
        assert not orion.file.exists()
        assert orion.file.with_name("settings.damaged.json").read_bytes() == content

        orion.change("retrieval.default_k", 7)
        orion.restart()
        assert (orion.get("retrieval.default_k"), orion.get()["notice"]) == (7, None)

    @pytest.fixture
    def held(self, orion, monkeypatch):
        """Another program, such as a backup, has the file with these saved values. It is held while this is True."""
        orion.change("retrieval.default_k", 7)
        orion.change("vectorstore.collection_name", "another")
        held = SimpleNamespace(now=True)
        read_text = Path.read_text

        def read(path, *args, **options):
            if held.now and path == orion.file:
                raise PermissionError(13, "Permission denied")
            return read_text(path, *args, **options)

        monkeypatch.setattr(Path, "read_text", read)
        orion.restart()
        return held

    @pytest.mark.parametrize("still_held", [True, False])
    def test_nothing_is_saved_over_values_that_could_not_be_read(self, orion, held, still_held):
        assert "couldn't be opened" in orion.get()["notice"]
        assert orion.get("retrieval.default_k") == 5

        held.now = still_held
        answers = [orion.change("reranker.batch_size", 8), orion.client.post("/api/settings/reset")]
        held.now = False

        assert [answer.status_code for answer in answers] == [500, 500]
        assert "saving now would replace them" in answers[0].json()["detail"]
        orion.restart()
        assert (orion.get("retrieval.default_k"), orion.get("reranker.batch_size")) == (7, 16)

    def test_a_file_in_use_at_the_moment_of_saving_is_not_replaced(self, orion, held, monkeypatch):
        """It has a value of which only the file knows: the one that the variable covers."""
        held.now = False
        monkeypatch.setenv("ORION_RETRIEVAL_DEFAULT_K", "9")
        orion.restart()

        held.now = True
        refused = orion.change("reranker.batch_size", 8)
        held.now = False

        assert (refused.status_code, orion.get("reranker.batch_size")) == (500, 16)
        assert "Permission denied" in refused.json()["detail"]
        assert orion.saved()["retrieval"] == {"default_k": 7}

    def test_they_are_read_as_soon_as_the_page_can(self, orion, held, monkeypatch):
        opened = []
        monkeypatch.setattr("backend.api.settings.reset_retriever", lambda: opened.append(True))
        orion.get()
        assert not opened

        held.now = False
        assert (orion.get("retrieval.default_k"), orion.get()["notice"]) == (7, None)
        assert len(opened) == 1  # it searches in the saved collection now
        assert orion.change("reranker.batch_size", 8).status_code == 200
        assert orion.saved()["retrieval"] == {"default_k": 7}


@pytest.mark.unit
class TestTheLanguageModel:
    PARAMETERS = {"temperature": 0.1, "top_p": 0.5, "max_tokens": 300, "timeout": 30, "system_prompt": "You are a parrot."}

    @pytest.fixture(autouse=True)
    def ollama(self, monkeypatch):
        models = SimpleNamespace(models=[SimpleNamespace(model="mistral:latest"), SimpleNamespace(model="other:1b")])
        monkeypatch.setattr("backend.api.models.check_ollama_connection", lambda: True)
        monkeypatch.setattr("backend.api.models.ollama.list", lambda: models)

    def test_the_model_and_its_parameters_are_there_after_a_restart(self, orion):
        before = orion.language_model()

        model = orion.client.patch("/api/models/config", json={"model": "other:1b"})
        parameters = orion.client.patch("/api/models/parameters", json=self.PARAMETERS)
        orion.restart()

        assert (model.status_code, parameters.status_code) == (200, 200)
        assert orion.language_model() == {**before, "model": "other:1b", **self.PARAMETERS}

    def test_the_limit_for_the_answer_can_be_taken_away_again(self, orion):
        orion.client.patch("/api/models/parameters", json={"max_tokens": 300})
        orion.client.patch("/api/models/parameters", json={"temperature": 0.1})
        assert orion.language_model()["max_tokens"] == 300

        orion.client.patch("/api/models/parameters", json={"max_tokens": None})

        assert orion.language_model()["max_tokens"] is None
        assert orion.saved() == {"llm": {"temperature": 0.1}}

    def test_a_variable_or_a_failed_save_refuses_the_change(self, orion, monkeypatch):
        monkeypatch.setenv("ORION_LLM_MODEL", "mistral:latest")
        orion.restart()

        def full(*_):
            raise OSError(28, "No space left on device")

        monkeypatch.setattr("os.replace", full)
        before = orion.language_model()

        assert orion.client.patch("/api/models/config", json={"model": "other:1b"}).status_code == 409
        assert orion.client.patch("/api/models/parameters", json={"temperature": 0.1}).status_code == 500
        assert orion.language_model() == before
        assert orion.get()["locked"] == ["llm.model"]


@pytest.mark.unit
class TestReset:
    @pytest.mark.parametrize("category", [*OTHER_VALUES, "all"])
    def test_the_defaults_are_back_also_after_a_restart(self, orion, category):
        before = orion.get()
        orion.client.put("/api/settings", json=OTHER_VALUES)
        orion.client.patch("/api/models/parameters", json={"temperature": 0.1})
        changed = orion.get()

        response = orion.client.post(f"/api/settings/reset?category={category}")

        expected = before if category == "all" else {**changed, category: before[category]}
        assert response.json()["settings"] == orion.get() == expected
        orion.restart()
        assert orion.get() == expected
        assert orion.language_model()["temperature"] == 0.1

    def test_the_folder_of_the_index_stays(self, orion):
        """It was reset to a folder without an index, so the documents seemed gone."""
        folder = orion.get("vectorstore.persist_directory")
        assert folder == str(orion.file.with_name("chroma-data"))

        for category in ("all", "vectorstore"):
            orion.client.post(f"/api/settings/reset?category={category}")
            assert orion.config.rag.vectorstore.persist_directory == folder

    def test_the_language_model_has_its_own_reset(self, orion):
        orion.client.patch("/api/models/parameters", json={"temperature": 0.1})

        orion.client.post("/api/settings/reset?category=llm")

        assert orion.language_model()["temperature"] == 0.7
        assert orion.saved() == {}


@pytest.mark.unit
class TestInUse:
    """A change and a reset reach the answers at once. The generator stays the same one, as in an open chat."""

    @pytest.mark.parametrize(
        "name, value", [("reranker.score_threshold", 0.0), ("generation.max_context_chunks", 1), ("retrieval.default_k", 1)]
    )
    def test_the_next_answer_follows(self, orion, make_retriever, name, value):
        """The models and Chroma are faked: see make_retriever."""
        generator = AnswerGenerator(orion.config)
        generator.retriever = make_retriever({"first": (0.9, 5.0), "second passage": (0.5, -2.0)}, orion.config)
        generator.llm_client = SimpleNamespace(generate=lambda **_: {"message": {"content": "An answer [1]"}})
        orion.client.app.dependency_overrides[dependencies.get_generator_dependency] = lambda: generator

        def sources():
            return len(orion.client.post("/api/ask", json={"query": "question"}).json()["sources"])

        assert sources() == 2
        orion.change(name, value)
        assert sources() == 1
        orion.client.post("/api/settings/reset")
        assert sources() == 2

    def test_a_model_that_is_loaded_once_is_loaded_again(self, orion, monkeypatch):
        loaded = []
        for part in ("ChromaVectorStore", "EmbeddingManager", "MMRSearcher"):
            monkeypatch.setattr(f"src.retrieval.retriever.{part}", lambda *_: SimpleNamespace(get_collection_stats=dict))
        monkeypatch.setattr("src.retrieval.retriever.RerankerManager", lambda c: loaded.append(c.rag.reranker.model))
        for shared, value in {"_config": orion.config, "_generator": None, "_retriever": None}.items():
            monkeypatch.setattr(dependencies, shared, value)
        chat = dependencies.get_generator_dependency(orion.config)

        def search_in_chat_and_api():
            loaded.clear()
            chat.retriever.get_status()
            dependencies.get_retriever_dependency(orion.config).get_status()
            return loaded

        default = orion.get("reranker.model")
        assert search_in_chat_and_api() == [default]
        orion.change("reranker.batch_size", 8)
        assert search_in_chat_and_api() == []
        orion.change("reranker.model", "another/model")
        assert search_in_chat_and_api() == ["another/model"]
        orion.client.post("/api/settings/reset")
        assert search_in_chat_and_api() == [default]
