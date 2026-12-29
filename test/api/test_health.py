"""Tests for backend/api/health.py -- the health/status/config/metrics endpoints."""

import pytest


@pytest.mark.unit
def test_health_check(client):
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert body["service"] == "orion-backend-api"


@pytest.mark.unit
@pytest.mark.parametrize("reachable, says", [(True, "healthy"), (False, "degraded")])
def test_status_tells_ollama_and_the_index(client, library, tmp_path, monkeypatch, reachable, says):
    monkeypatch.setattr("backend.api.health.check_ollama_connection", lambda: reachable)
    folder = tmp_path / "Papers"
    folder.mkdir()
    for name in ("a.txt", "b.txt"):
        (folder / name).write_text(f"The workshop of {name} opens at nine and closes at five. " * 5)
    client.post("/api/ingest", json={"path": str(folder)})

    body = client.get("/api/status").json()

    assert (body["status"], body["ollama_available"]) == (says, reachable)
    assert (body["knowledge_base"]["total_chunks"], body["knowledge_base"]["unique_files"]) == (2, 2)


@pytest.mark.unit
def test_status_survives_a_broken_index(client, monkeypatch):
    def broken(config):
        raise RuntimeError("ChromaDB unreachable")

    monkeypatch.setattr("backend.api.health.create_vector_store", broken)

    response = client.get("/api/status")

    assert response.status_code == 200
    assert response.json()["knowledge_base"]["total_chunks"] == 0


@pytest.mark.unit
def test_get_config_summary(client):
    response = client.get("/api/config")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "success"
    assert "embedding" in body["config"]
    assert "llm" in body["config"]


@pytest.mark.unit
def test_get_config_detailed(client):
    response = client.get("/api/config?detailed=true")

    assert response.status_code == 200
    body = response.json()
    assert "rag" in body["config"]
    assert "system" in body["config"]


@pytest.mark.unit
def test_get_formats(client):
    response = client.get("/api/formats")

    assert response.status_code == 200
    body = response.json()
    assert body["total_formats"] > 0
    assert ".pdf" in body["all_formats"]


@pytest.mark.unit
def test_get_db_stats(client):
    response = client.get("/api/db/stats")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "success"
    assert "total_sessions" in body["stats"]
