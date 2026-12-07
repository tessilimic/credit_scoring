"""Client HTTP des tests d'intégration.

- Par défaut : l'application est lancée en mémoire (TestClient), avec le vrai modèle.
- Si API_URL est définie (ex. http://localhost:8000) : les mêmes tests sont joués
  contre une API réellement déployée, par exemple le conteneur Docker construit en CI.
"""
import os

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import app

API_URL = os.getenv("API_URL")

distant = pytest.mark.skipif(
    API_URL is not None, reason="Nécessite l'application en mémoire (API_URL définie)")


@pytest.fixture(scope="session")
def client():
    if API_URL:
        with httpx.Client(base_url=API_URL, timeout=30) as c:
            yield c
    else:
        with TestClient(app) as c:  # "with" déclenche le chargement du modèle (lifespan)
            yield c
