"""Tests for backend/api/settings.py: the reranker cutoff through the API."""

import pytest


@pytest.mark.unit
def test_saving_the_settings_page_without_a_change_is_accepted(client):
    """The page sends back every setting it got, so one default that the update model refuses breaks each save."""
    settings = client.get("/api/settings").json()

    response = client.put("/api/settings", json=settings)

    assert response.status_code == 200, response.json()
    saved = response.json()["settings"]
    assert {**saved, "last_updated": None} == settings


@pytest.mark.unit
@pytest.mark.parametrize("cutoff", [-8.0, 2.5])
def test_the_reranker_cutoff_can_be_any_logit(client, cutoff):
    response = client.patch("/api/settings/reranker", json={"score_threshold": cutoff})

    assert response.status_code == 200, response.json()
    assert client.get("/api/settings/reranker").json()["score_threshold"] == cutoff


@pytest.mark.unit
def test_a_reranker_cutoff_that_is_no_number_is_refused(client):
    """Every comparison with NaN is false, so the reranker would drop every passage."""
    body = '{"score_threshold": NaN}'

    response = client.patch("/api/settings/reranker", content=body, headers={"Content-Type": "application/json"})

    assert response.status_code == 400
