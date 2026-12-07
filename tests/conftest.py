import json

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.model import MODELS_DIR


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:  # "with" déclenche le chargement du modèle (lifespan)
        yield c


@pytest.fixture(scope="session")
def examples() -> dict:
    """Clients du jeu de validation et probabilités calculées par le modèle d'origine."""
    return json.loads((MODELS_DIR / "input_example.json").read_text(encoding="utf-8"))
