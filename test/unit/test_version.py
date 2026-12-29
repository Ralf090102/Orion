"""One version number: what the installer, the packages, the API and `run.py` say is the same."""

import json
import tomllib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app import app
from src.utilities.config import OrionConfig

FRONTEND = Path(__file__).parents[2] / "frontend"
INSTALLER = json.loads((FRONTEND / "src-tauri/tauri.conf.json").read_text("utf-8"))["version"]


def _package_lock():
    lock = json.loads((FRONTEND / "package-lock.json").read_text("utf-8"))
    return {lock["version"], lock["packages"][""]["version"]}


@pytest.mark.parametrize(
    ("place", "read"),
    [
        ("package.json", lambda: {json.loads((FRONTEND / "package.json").read_text("utf-8"))["version"]}),
        ("package-lock.json", _package_lock),
        ("Cargo.toml", lambda: {tomllib.loads((FRONTEND / "src-tauri/Cargo.toml").read_text("utf-8"))["package"]["version"]}),
        ("config.py", lambda: {OrionConfig().version, OrionConfig.from_env().version}),
    ],
)
def test_every_place_says_the_version_of_the_installer(place, read):
    assert read() == {INSTALLER}, place


def test_the_api_says_the_version_of_the_installer():
    client = TestClient(app, base_url="http://127.0.0.1:8000")

    said = {client.get(path).json()["version"] for path in ("/health", "/")} | {app.version}

    assert said == {INSTALLER}
