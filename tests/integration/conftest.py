"""Client HTTP des tests d'intégration : l'application complète lancée en mémoire, avec le vrai modèle."""
import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:  # "with" déclenche le chargement du modèle (lifespan)
        yield c
