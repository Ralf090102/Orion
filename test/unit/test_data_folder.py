"""With ORION_DATA_DIR set, everything Orion writes lies in that one folder."""

from pathlib import Path

from backend.dependencies import _build_config


def test_index_and_caches_lie_in_the_data_folder(monkeypatch, tmp_path):
    monkeypatch.setenv("ORION_DATA_DIR", str(tmp_path))

    config = _build_config()

    written = [config.rag.vectorstore.persist_directory, config.tts.cache_dir, config.system.storage.temp_directory]
    assert [path for path in written if not Path(path).is_relative_to(tmp_path)] == []
